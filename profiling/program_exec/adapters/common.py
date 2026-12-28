"""Dense GEMM, quantization, mHC, MoE, and small operations that have no L1 kind."""

from __future__ import annotations

import dataclasses

from profiling.db.args import DType
from profiling.program_exec.adapters.base import (
    BF16,
    FP8,
    FP32,
    Adapter,
    Launch,
    Value,
    output_address,
    output_buffer,
    register,
    workspace_buffer,
)
from profiling.program_exec.ir import ProgramError

# ───── GEMM ─────


@register
class TorchLinear(Adapter):
    kind, backend = "single_gemm", "torch_linear_vllm"
    interval_union = frozenset({""})

    def shapes(self, args):
        m, n, k, dtype = args["m"], args["n"], args["k"], args["dtype"]
        return {"input": ((m, k), dtype), "weight": ((n, k), dtype), "output": ((m, n), dtype)}

    def prepare(self, torch, args):
        from profiling.runners.gemm.torch import LinearLaunch, prepare_linear

        own = prepare_linear(
            torch, args["m"], args["n"], args["k"], DType.from_value(args["dtype"])
        )

        def run(inputs, segment):
            source, weight = inputs["input"].tensor, inputs["weight"].tensor
            out = output_address("output", (source.shape[0], weight.shape[0]), source.dtype)
            if out is None:
                launch = LinearLaunch(source, weight).run
            else:  # what F.linear calls; F.linear itself does not expose out=

                def launch():
                    return torch._C._nn.linear(source, weight, out=out)

            return {"output": Value(segment("", launch))}

        # randn weights scale the output by sqrt(k); shrink them so a whole layer stays finite.
        return Launch(run, owned={"weight": Value(own.weight.mul_(args["k"] ** -0.5))})


@register
class DeepGemmFp8(Adapter):
    kind, backend = "single_gemm", "deepgemm"
    supplies = (
        "the input's packed UE8M0 scale (from the upstream quantization kernel)",
        "the weight's 128×128 block scale",
    )

    def shapes(self, args):
        m, n, k = args["m"], args["n"], args["k"]
        return {"input": ((m, k), FP8), "weight": ((n, k), FP8), "output": ((m, n), BF16)}

    def prepare(self, torch, args):
        from profiling.runners.gemm.deepgemm import _prime, prepare_dense_fp8

        own = prepare_dense_fp8(torch, args["m"], args["n"], args["k"])
        _prime(own.run, torch)
        weight, weight_scale = own.b_fp8

        def run(inputs, segment):
            source = inputs["input"]
            expect_scale(source, "ue8m0_packed_int32")
            bound = dataclasses.replace(
                own,
                a_fp8=(source.tensor, source.aux["scale"]),
                b_fp8=(inputs["weight"].tensor, inputs["weight"].aux["scale"]),
                out=output_buffer("output", torch.empty_like(own.out)),
            )
            return {"output": Value(segment("", bound.run))}

        return Launch(run, owned={"weight": Value(weight, {"scale": weight_scale})})


@register
class GemmFp32Output(Adapter):
    kind, backend = "gemm_fp32_output", "torch_cublas"

    def shapes(self, args):
        m, n, k = args["m"], args["n"], args["k"]
        return {
            "input": ((m, k), args["input_dtype"]),
            "weight": ((n, k), args["input_dtype"]),
            "output": ((m, n), FP32),
        }

    def prepare(self, torch, args):
        from profiling.runners.gemm import gemm_fp32_output_torch_cublas as runner

        own = runner._prepare(torch, runner._validate_args(**args))

        def run(inputs, segment):
            source, weight = inputs["input"].tensor, inputs["weight"].tensor.T
            bound = dataclasses.replace(own, input_tensor=source, weight_transposed=weight)
            launch = bound.run
            shape = (source.shape[0], weight.shape[1])
            out = output_address("output", shape, torch.float32)
            if out is not None:

                def launch():
                    return torch.mm(source, weight, out_dtype=torch.float32, out=out)

            return {"output": Value(segment("", launch))}

        return Launch(run, owned={"weight": Value(own.weight_transposed.T)})


# ───── Quantization ─────


def expect_scale(value: Value, scale_format: str) -> None:
    if value.aux.get("scale_format") != scale_format:
        raise ProgramError(
            f"needs a {scale_format} scale, upstream gives {value.aux.get('scale_format')}"
        )


@register
class Fp8GroupQuant(Adapter):
    kind, backend = "fp8_per_token_group_quant", "vllm_cuda"
    supplies = ("the quantization scale output (the IR has only the quantized data)",)

    def shapes(self, args):
        shape = (args["num_tokens"], args["hidden_size"])
        return {"input": (shape, args["input_dtype"]), "output": (shape, FP8)}

    def prepare(self, torch, args):
        from profiling.runners.elementwise import fp8_per_token_group_quant as runner

        tokens, hidden, group, _, scale_format = runner._validate_args(**args)
        quant = runner._load_vllm_quant_op(torch, scale_format)

        def run(inputs, segment):
            data, scale = runner._allocate_outputs(
                torch,
                num_tokens=tokens,
                hidden_size=hidden,
                group_size=group,
                scale_format=scale_format,
            )
            data = output_buffer("output", data)
            scale = output_buffer("output", scale, "scale")
            source = inputs["input"].tensor
            segment(
                "", lambda: runner._launch_quant(quant, source, data, scale, group, scale_format)
            )
            return {"output": Value(data, {"scale": scale, "scale_format": scale_format})}

        return Launch(run)


# ───── mHC ─────


@register
class MhcFusedPostPre(Adapter):
    kind, backend = "mhc_fused_post_pre_rms_norm", "vllm_tilelang"
    supplies = (
        "the first post mix / comb mix of the program (from the reference implementation)",
        "values of mHC's fn, hc_scale, hc_base and of the RMSNorm weight",
    )
    notes = (
        "eps and sinkhorn iterations are the runner's constants (norm eps 1e-6), not the IR's "
        "math; this affects only values",
    )

    def shapes(self, args):
        tokens, hidden, dtype = args["num_tokens"], args["hidden_size"], args["hidden_dtype"]
        streams = args["hc_mult"]
        rows = streams * (streams + 2)
        post_mix, comb_mix = ((tokens, streams, 1), FP32), ((tokens, streams, streams), FP32)
        return {
            "sublayer_output": ((tokens, hidden), dtype),
            "residual_stream": ((tokens, streams, hidden), dtype),
            "post_mix": post_mix,
            "comb_mix": comb_mix,
            "fn": ((rows, streams * hidden), FP32),
            "scale": ((3,), FP32),
            "base": ((rows,), FP32),
            "norm": ((hidden,), dtype),
            "output": ((tokens, hidden), dtype),
            "next_post_mix": post_mix,
            "next_comb_mix": comb_mix,
        }

    def prepare(self, torch, args):
        from vllm.model_executor.kernels.mhc.tilelang import mhc_fused_post_pre_tilelang

        from profiling.runners.mhc import mhc_fused_post_pre_rms_norm_vllm_tilelang as runner
        from profiling.runners.mhc._common import CommonInputs, prepare_common, reference_pre

        own = prepare_common(torch, runner._validate_args(**args))
        post_mix, comb_mix, _ = reference_pre(torch, own)

        def run(inputs, segment):
            weights = ("residual_stream", "fn", "scale", "base", "norm")
            bound = runner._Launch(
                mhc_fused_post_pre_tilelang,
                inputs["sublayer_output"].tensor,
                inputs["post_mix"].tensor,
                inputs["comb_mix"].tensor,
                CommonInputs(*(inputs[name].tensor for name in weights)),
            )
            residual, post, comb, normalized = segment("", bound.run)
            return {
                "output": Value(normalized),
                "residual_stream": Value(residual),
                "next_post_mix": Value(post),
                "next_comb_mix": Value(comb),
            }

        return Launch(
            run,
            owned={
                "fn": Value(own.fn),
                "scale": Value(own.hc_scale),
                "base": Value(own.hc_base),
                "norm": Value(own.norm_weight),
            },
            port_values={"post_mix": Value(post_mix), "comb_mix": Value(comb_mix)},
        )


# ───── MoE ─────


@register
class Fp8BlockFusedMoe(Adapter):
    kind, backend = "nvfp4_fused_moe", "flashinfer_trtllm_fp8_block_sm100"
    interval_union = frozenset({""})
    supplies = (
        "the input's row-major UE8M0 scale (from upstream quantization) and its transposed copy",
        "the expert weights' 128×128 block scale",
        "values of the routing bias (all 0) and the SwiGLU clamp",
        "router logits, forced to the expert distribution of the prediction "
        "(the gate still launches, its output is not used)",
    )
    notes = ("expert weights: TRT-LLM's shuffled BlockMajorK layout, element count as in the IR",)

    def shapes(self, args):
        tokens, hidden, inner = args["num_tokens"], args["hidden_size"], args["intermediate_size"]
        experts = args["num_local_experts"]
        return {
            "quantized": ((tokens, hidden), args["weight_format"]),
            "router_logits": ((tokens, args["num_experts"]), FP32),
            "gate_up": ((experts, 2 * inner, hidden), args["weight_format"]),
            "down": ((experts, hidden, inner), args["weight_format"]),
            "score_bias": ((args["num_experts"],), FP32),
            "output": ((tokens, hidden), args["input_dtype"]),
        }

    def prepare(self, torch, args):
        from flashinfer.autotuner import autotune

        from profiling.runners import tactic_labels
        from profiling.runners.autotune_cache import autotune_cached
        from profiling.runners.moe import fp8_block_fused_moe as runner

        _, own, _ = runner._build_case(runner._validate_args(**args))
        with autotune_cached(autotune, tactic_labels.fp8_block_fused_moe()):
            runner._call(own)

        def run(inputs, segment):
            source = inputs["quantized"]
            scale = source.aux["scale"].t()
            if (
                not scale.is_contiguous()
            ):  # already contiguous, so no kernel, when the scale is column-major (as in vLLM)
                expect_scale(source, "ue8m0_row_major")
                scale = segment("scale_transpose", scale.contiguous)
            bound = {
                **own,
                "hidden_states": source.tensor,
                "hidden_states_scale": scale,
                "gemm1_weights": inputs["gate_up"].tensor,
                "gemm1_weights_scale": inputs["gate_up"].aux["scale"],
                "gemm2_weights": inputs["down"].tensor,
                "gemm2_weights_scale": inputs["down"].aux["scale"],
                "routing_bias": inputs["score_bias"].tensor,
            }
            out = output_address("output", source.tensor.shape, torch.bfloat16)
            if out is not None:
                bound["output"] = out
            if (workspace := workspace_buffer("trtllm_moe")) is not None:
                bound["workspace_buffer"] = workspace
            output = segment("", lambda: runner._call(bound))
            return {"output": Value(output[0] if isinstance(output, (list, tuple)) else output)}

        shapes = self.shapes(args)
        # The runner builds one set of weights per shape; copy it so each layer reads its own.
        owned = {
            name: Value(
                own[f"{weights}_weights"].clone(),
                {"scale": own[f"{weights}_weights_scale"].clone()},
                ir_shape=shapes[name][0],
            )
            for name, weights in (("gate_up", "gemm1"), ("down", "gemm2"))
        }
        owned["score_bias"] = Value(own["routing_bias"])
        return Launch(run, owned=owned)


@register
class ClampedSwiglu(Adapter):
    kind, backend = "clamped_swiglu", "vllm_inductor"
    notes = ("the clamp is the runner's constant, not the IR's math; affects only values",)

    def derive_args(self, operands, given):
        rows, hidden = operands["output"].shape
        return {"num_rows": rows, "hidden_dim": hidden, "dtype": operands["output"].dtype}

    def shapes(self, args):
        rows, hidden, dtype = args["num_rows"], args["hidden_dim"], args["dtype"]
        return {"input": ((rows, 2 * hidden), dtype), "output": ((rows, hidden), dtype)}

    def prepare(self, torch, args):
        from vllm.model_executor.layers.fused_moe.utils import swiglu_limit_func

        from profiling.runners.moe import clamped_swiglu_vllm_inductor as runner

        own = runner._prepare(torch, swiglu_limit_func, *runner._validate_args(**args))

        def run(inputs, segment):
            bound = dataclasses.replace(
                own,
                output_tensor=output_buffer("output", torch.empty_like(own.output_tensor)),
                input_tensor=inputs["input"].tensor,
            )
            segment("", bound.run)
            return {"output": Value(bound.output_tensor)}

        return Launch(run)


# ───── Real operations without an L1 kind ─────


@register
class TorchAdd(Adapter):
    """vLLM's plain ``a + b`` (shared experts plus routed output)."""

    kind, backend = "tensor_add", "torch"
    registered = False

    def derive_args(self, operands, given):
        return {"shape": operands["output"].shape, "dtype": operands["output"].dtype}

    def shapes(self, args):
        return dict.fromkeys(("left", "right", "output"), (tuple(args["shape"]), args["dtype"]))

    def prepare(self, torch, args):
        def run(inputs, segment):
            left, right = inputs["left"].tensor, inputs["right"].tensor
            out = output_address("output", left.shape, left.dtype)
            return {"output": Value(segment("", lambda: torch.add(left, right, out=out)))}

        return Launch(run)


@register
class TensorToFp32(Adapter):
    kind, backend = "tensor_to_fp32", "torch"
    registered = False

    def derive_args(self, operands, given):
        return {"shape": operands["input"].shape, "dtype": operands["input"].dtype}

    def shapes(self, args):
        shape = tuple(args["shape"])
        return {"input": (shape, args["dtype"]), "output": (shape, FP32)}

    def prepare(self, torch, args):
        def run(inputs, segment):
            source = inputs["input"].tensor
            out = output_address("output", source.shape, torch.float32)
            launch = source.float if out is None else lambda: out.copy_(source)
            return {"output": Value(segment("", launch))}

        return Launch(run)


# ───── Placeholders ─────


class _ElementwisePlaceholder(Adapter):
    kind = "elementwise"
    supplies = ("a contiguous uint8 input buffer", "finite output data for downstream reads")
    notes = (
        "placeholder: launches only a uint8 elementwise of the bytes the simulator prices, does "
        "not read the IR's input tensors, and its result means nothing; "
        "the bytes are a simulator constant and can differ from the IR tensors' size",
    )

    def check_call(self, call, operands, batch):
        if len(call.slots) != 1 or len(call.slots[0].launches) != 1:
            raise ProgramError("a placeholder supports only one slot with one set of args")

    def byte_launch(self, torch, input_size_bytes, output_size_bytes):
        """The same single launch as the registered runner."""
        raise NotImplementedError

    def prepare_call(self, torch, call, batch):
        (slot,) = call.slots
        (args,) = slot.launches
        once = self.byte_launch(torch, args["input_size_bytes"], args["output_size_bytes"])

        def launch():
            for _ in range(slot.repeat):
                once()

        def run(inputs, segment):
            segment("", launch)
            return {}

        return Launch(run)


@register
class TritonPlaceholder(_ElementwisePlaceholder):
    backend = "triton"

    def byte_launch(self, torch, input_size_bytes, output_size_bytes):
        from profiling.runners.elementwise.triton import prepare_elementwise

        return prepare_elementwise(torch, input_size_bytes, output_size_bytes).run


@register
class TorchPlaceholder(_ElementwisePlaceholder):
    backend = "torch_vllm"

    def byte_launch(self, torch, input_size_bytes, output_size_bytes):
        from profiling.runners.elementwise.torch import prepare_elementwise

        return prepare_elementwise(torch, input_size_bytes, output_size_bytes)
