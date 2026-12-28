"""KDA attention kernels.

The recurrent state pool is [requests + 1, heads, head_dim, head_dim]; slot 0 is vLLM's NULL slot.
"""

from __future__ import annotations

import dataclasses
import functools
import importlib
import itertools

from profiling.db.args import DType
from profiling.program_exec.adapters.base import (
    BF16,
    FP32,
    Adapter,
    Launch,
    Value,
    check_shapes,
    only_launch,
    output_address,
    output_buffer,
    register,
)
from profiling.program_exec.ir import ProgramError


def _decay_shapes(heads, head_dim):
    """The two parameters of the forget gate."""
    return {"a_log": ((heads,), FP32), "dt_bias": ((heads * head_dim,), FP32)}


def _owned_decay(own, shape):
    """The runner's copy: same elements, with extra length-1 dimensions or the heads split out."""
    expected = _decay_shapes(shape.num_heads, shape.head_dim)
    return {
        name: Value(getattr(own, name), ir_shape=ir_shape)
        for name, (ir_shape, _) in expected.items()
    }


@register
class CausalConvDecode(Adapter):
    kind, backend = "gdn_causal_conv_decode", "vllm_triton"
    supplies = (
        "values of the convolution weight",
        "slot indices of the state pool and NULL slot 0",
    )
    notes = (
        "vLLM's convolution overwrites its input (math.decode_writes_input in the IR); "
        "the IR's output is still a new tensor",
    )

    def shapes(self, args):
        if args.get("num_tokens") not in (None, args["batch_size"]):
            raise ProgramError("supports only 1 token per request")
        rows = (args["batch_size"], args["channels"])
        return {
            "input": (rows, args["dtype"]),
            "weight": (
                (args["channels"], args["kernel_size"]),
                args.get("weight_dtype", args["dtype"]),
            ),
            "conv_state": ((*rows, args["kernel_size"] - 1), args["state_dtype"]),
            "output": (rows, args["dtype"]),
        }

    def prepare(self, torch, args):
        from profiling.runners.attention import gdn_causal_conv_decode_vllm_triton as runner
        from profiling.runners.attention._gdn_common import conv_state_dim_first

        given = {key: value for key, value in args.items() if key != "num_tokens"}
        validated = runner._validate_args(**given)
        fused = runner._load_fused_callable()
        device = torch.device("cuda", torch.cuda.current_device())
        own = runner._build_operands(
            torch, validated, device=device, state_dim_first=conv_state_dim_first()
        )
        ir_state = self.shapes(args)["conv_state"][0]

        def run(inputs, segment):
            state = inputs["conv_state"]
            bound = dataclasses.replace(
                own, x=inputs["input"].tensor, weight=inputs["weight"].tensor, state=state.tensor
            )
            source = bound.x
            launch = fused
            # The engine passes no out and overwrites the input; a static run has its own output.
            if (out := output_address("output", source.shape, source.dtype)) is not None:
                launch = functools.partial(fused, out=out)
            output = segment("", lambda: runner._invoke_fused(launch, bound))
            return {"output": Value(output), "conv_state": state}

        owned = {
            "weight": Value(own.weight),
            "conv_state": Value(own.state, ir_shape=ir_state),
        }
        return Launch(run, owned=owned)


@register
class KdaRecurrentDecode(Adapter):
    kind, backend = "kda_recurrent_decode", "vllm_triton"
    supplies = (
        "values of A_log and dt_bias",
        "slot indices of the state pool and NULL slot 0",
        "cu_seqlens",
    )

    def shapes(self, args):
        if args.get("num_tokens") not in (None, args["batch_size"]):
            raise ProgramError("supports only 1 token per request")
        batch, heads, dim, dtype = (
            args["batch_size"],
            args["num_heads"],
            args["head_dim"],
            args["dtype"],
        )
        wide = ((batch, heads * dim), dtype)
        state = ((batch, heads, dim, dim), args.get("state_dtype") or FP32)
        return {
            **dict.fromkeys(("query", "key", "value", "gate", "output"), wide),
            "beta": ((batch, heads), dtype),
            **_decay_shapes(heads, dim),
            "state": state,
        }

    def prepare(self, torch, args):
        from profiling.runners.attention import kda_recurrent_decode_vllm_triton as runner

        shape = runner.validate_args(**args)
        callable_ = getattr(importlib.import_module(runner._MODULE), runner._CALLABLE)
        device = torch.device("cuda", torch.cuda.current_device())
        runner.pin_autotune(torch, callable_, shape, device=device)
        own = runner.build_operands(torch, shape, device=device)
        heads = (1, shape.batch_size, shape.num_heads, shape.head_dim)

        def run(inputs, segment):
            state = inputs["state"]
            q, k, v, g = (
                inputs[name].tensor.reshape(heads) for name in ("query", "key", "value", "gate")
            )
            bound = dataclasses.replace(
                own,
                q=q,
                k=k,
                v=v,
                g=g,
                beta=inputs["beta"].tensor.unsqueeze(0),
                a_log=inputs["a_log"].tensor,
                dt_bias=inputs["dt_bias"].tensor,
                state_pool=state.tensor,
                out=output_buffer("output", torch.empty_like(own.out)),
            )
            output, _ = segment("", lambda: runner.invoke(callable_, bound))
            return {"output": Value(output.reshape(shape.batch_size, -1)), "state": state}

        owned = {
            **_owned_decay(own, shape),
            "state": Value(own.state_pool, ir_shape=self.shapes(args)["state"][0]),
        }
        return Launch(run, owned=owned)


@register
class SigmoidGatedRmsNorm(Adapter):
    kind, backend = "sigmoid_gated_rms_norm", "vllm_fla_triton"
    notes = (
        "the kernel normalizes [rows·heads, head_dim] and writes the output over its input; "
        "the IR records a new tensor",
    )

    def check(self, args, operands):
        if set(operands) != {"input", "gate", "weight", "output"}:
            raise ProgramError(f"the operands are {sorted(operands)}")
        if operands["weight"].shape != (args["hidden"],):
            raise ProgramError(f"weight must be [{args['hidden']}]")
        elements = args["m"] * args["hidden"]
        for name in ("input", "gate", "output"):
            if (operands[name].elements, operands[name].dtype) != (elements, args["dtype"]):
                raise ProgramError(f"{name} must have {elements} elements of {args['dtype']}")

    def prepare(self, torch, args):
        from vllm.third_party.flash_linear_attention.ops.kda import rms_norm_gated

        from profiling.runners.norm.sigmoid_gated_rms_norm_vllm_fla_triton import _invoke

        weight = torch.ones(
            args["hidden"], dtype=DType.from_value(args["dtype"]).torch(), device="cuda"
        )
        rows = (args["m"], args["hidden"])

        def run(inputs, segment):
            source, gate = (inputs[name].tensor for name in ("input", "gate"))
            weight = inputs["weight"].tensor
            output = segment(
                "",
                lambda: _invoke(rms_norm_gated, source.reshape(rows), gate.reshape(rows), weight),
            )
            return {"output": Value(output.reshape(source.shape))}

        return Launch(run, owned={"weight": Value(weight)})


# ───── Iterations with prefill ─────


def _boundaries(torch, batch, *, device):
    """First row of each sequence (vLLM's query_start_loc): one per decode, then prefill chunks."""
    lengths = [1] * batch.decode_rows + [tokens for _, tokens in batch.prefill_chunks]
    return torch.tensor([0, *itertools.accumulate(lengths)], dtype=torch.int32, device=device)


def _state_slots(torch, batch):
    """Each sequence's (state slot, has old state); a prefill that starts at 0 has none."""
    has_state = [True] * batch.decode_rows + [prefix > 0 for prefix, _ in batch.prefill_chunks]
    slots = torch.arange(1, len(has_state) + 1, dtype=torch.int32, device="cuda")
    return slots, torch.tensor(has_state, dtype=torch.bool, device="cuda")


@register
class CausalConvPrefill(Adapter):
    kind, backend = "gdn_causal_conv_prefill", "vllm_triton"
    supplies = (
        "values of the convolution weight",
        "slot indices of the state pool and NULL slot 0",
        "each sequence's bounds, whether it has an old window, and chunk metadata "
        "(from this iteration's requests)",
    )
    notes = (
        "one launch handles the whole batch, each decode request a sequence of length 1; "
        "the registered runner treats as many rows as one sequence",
    )

    def shapes(self, args):
        rows = (args["batch_size"] * args["sequence_length"], args["channels"])
        weight = ((args["channels"], args["kernel_size"]), args.get("weight_dtype", args["dtype"]))
        return {
            "input": (rows, args["dtype"]),
            "weight": weight,
            "output": (rows, args["dtype"]),
        }

    def check_call(self, call, operands, batch):
        args = only_launch(call)
        requests = batch.decode_rows + len(batch.prefill_chunks)
        window = (requests, args["channels"], args["kernel_size"] - 1)
        check_shapes({**self.shapes(args), "conv_state": (window, args["state_dtype"])}, operands)

    def prepare_call(self, torch, call, batch):
        from profiling.runners.attention import gdn_causal_conv_prefill_vllm_triton as runner
        from profiling.runners.attention._gdn_common import conv_state_dim_first

        args = runner._validate_args(**only_launch(call))
        fused, metadata_helper = runner._load_vllm_components()
        device = torch.device("cuda", torch.cuda.current_device())
        requests = batch.decode_rows + len(batch.prefill_chunks)
        # This shape only sets the state pool slots and weights; the rest is this iteration's.
        pool = dataclasses.replace(args, batch_size=requests, sequence_length=1)
        own = runner._build_operands(
            torch, pool, metadata_helper, device=device, state_dim_first=conv_state_dim_first()
        )
        starts = _boundaries(torch, batch, device="cpu")
        slots, has_state = _state_slots(torch, batch)
        own = dataclasses.replace(
            own,
            semantic_x=None,
            packed_x=None,
            slot_indices=slots,
            query_start_loc_cpu=starts,
            query_start_loc_gpu=starts.to(device),
            has_initial_state=has_state,
            metadata=runner._ConvMetadata(*metadata_helper(starts, device=device)),
        )

        def run(inputs, segment):
            state = inputs["conv_state"]
            packed = inputs["input"].tensor.transpose(0, 1)
            bound = dataclasses.replace(
                own, packed_x=packed, weight=inputs["weight"].tensor, state=state.tensor
            )
            output = segment("", lambda: runner._invoke_fused(fused, bound))
            return {"output": Value(output.transpose(0, 1)), "conv_state": state}

        window = (requests, args.channels, args.kernel_size - 1)
        owned = {
            "weight": Value(own.weight),
            "conv_state": Value(own.state, ir_shape=window),
        }
        return Launch(run, owned=owned)


@register
class KdaBetaSigmoid(Adapter):
    """vLLM's ``_cast_sigmoid``: bf16 logits → fp32 beta, one torch.compile kernel."""

    kind, backend = "kda_beta_sigmoid", "vllm_glm5next"
    registered = False

    def derive_args(self, operands, given):
        return {"shape": operands["output"].shape}

    def shapes(self, args):
        shape = tuple(args["shape"])
        return {"input": (shape, BF16), "output": (shape, FP32)}

    def prepare(self, torch, args):
        from vllm.models.glm5next.common.kda import _cast_sigmoid

        def run(inputs, segment):
            return {"output": Value(segment("", lambda: _cast_sigmoid(inputs["input"].tensor)))}

        return Launch(run)


class _StateCopy(Adapter):
    registered = False

    def derive_args(self, operands, given):
        return {"shape": operands["state"].shape, "dtype": operands["state"].dtype}

    def shapes(self, args):
        return {"state": (tuple(args["shape"]), args["dtype"])}


@register
class KdaStateGather(_StateCopy):
    """Gather the recurrent states for the chunk kernel into one buffer, 0 for new requests."""

    kind, backend = "kda_state_gather", "vllm_triton"
    supplies = ("slot indices of the state pool, NULL slot 0, whether each request has old state",)

    def prepare_call(self, torch, call, batch):
        from vllm.model_executor.layers.mamba.ops.gather_initial_states import (
            gather_initial_states,
        )

        args = only_launch(call)
        requests, *state = args["shape"]
        slots, has_state = _state_slots(torch, batch)
        generator = torch.Generator(device="cuda").manual_seed(42)
        pool = torch.randn(
            requests + 1,
            *state,
            generator=generator,
            dtype=DType.from_value(args["dtype"]).torch(),
            device="cuda",
        )

        def run(inputs, segment):
            pool = inputs["state"]
            gathered = segment("", lambda: gather_initial_states(pool.tensor, slots, has_state))
            return {"state": dataclasses.replace(pool, aux={"initial_state": gathered})}

        return Launch(run, owned={"state": Value(pool, ir_shape=tuple(args["shape"]))})


@register
class KdaStateScatter(_StateCopy):
    """Write the chunk kernel's new states back to the state pool."""

    kind, backend = "kda_state_scatter", "vllm_triton"
    supplies = ("slot indices of the state pool",)

    def prepare_call(self, torch, call, batch):
        from vllm.model_executor.layers.mamba.ops.scatter_states import scatter_states

        slots, _ = _state_slots(torch, batch)

        def run(inputs, segment):
            pool = inputs["state"]
            segment("", lambda: scatter_states(pool.tensor, pool.aux["final_state"], slots))
            return {"state": dataclasses.replace(pool, aux={})}

        return Launch(run)


class _KdaChunkPrefill(Adapter):
    kind = "kda_chunk_prefill"
    beta_dtype: str

    def check_call(self, call, operands, batch):
        args = only_launch(call)
        rows, heads, dim = args["num_tokens"], args["num_heads"], args["head_dim"]
        requests = batch.decode_rows + len(batch.prefill_chunks)
        wide = ((rows, heads * dim), args["dtype"])
        check_shapes(
            {
                **dict.fromkeys(("query", "key", "value", "gate", "output"), wide),
                "beta": ((rows, heads), self.beta_dtype),
                **_decay_shapes(heads, dim),
                "state": ((requests, heads, dim, dim), FP32),
            },
            operands,
        )

    @staticmethod
    def _views(inputs, heads):
        """q, k, v, gate as [1, rows, heads, head_dim]; q/k/v are strided convolution outputs."""
        return [inputs[name].tensor.reshape(heads) for name in ("query", "key", "value", "gate")]


@register
class KdaChunkPrefillTriton(_KdaChunkPrefill):
    backend = "vllm_triton"
    beta_dtype = FP32
    supplies = ("values of A_log and dt_bias", "the bounds of each sequence")
    notes = (
        "the chunk kernel allocates its output and vLLM copies it into the layer's output buffer "
        "(segment merge_copy, not in the IR)",
    )

    def prepare_call(self, torch, call, batch):
        from profiling.runners.attention import kda_chunk_prefill_vllm_triton as runner

        shape = runner.validate_args(**only_launch(call))
        callable_ = getattr(importlib.import_module(runner._MODULE), runner._CALLABLE)
        device = torch.device("cuda", torch.cuda.current_device())
        runner.pin_autotune(torch, callable_, shape, device=device)
        own = runner.build_operands(torch, shape, device=device)
        own = runner._Operands(
            **dict.fromkeys(("qkv", "q", "k", "v", "raw_g", "beta", "initial_state")),
            a_log=own.a_log,
            dt_bias=own.dt_bias,
            cu_seqlens=_boundaries(torch, batch, device=device),
            boundaries=(),
        )
        heads = (1, shape.num_tokens, shape.num_heads, shape.head_dim)

        def run(inputs, segment):
            pool = inputs["state"]
            q, k, v, gate = self._views(inputs, heads)
            bound = dataclasses.replace(
                own,
                q=q,
                k=k,
                v=v,
                raw_g=gate,
                beta=inputs["beta"].tensor.unsqueeze(0),
                a_log=inputs["a_log"].tensor,
                dt_bias=inputs["dt_bias"].tensor,
                initial_state=pool.aux["initial_state"],
            )
            attended, final_state = segment("", lambda: runner.invoke(callable_, bound))
            output = torch.empty(heads, dtype=attended.dtype, device=device)
            segment("merge_copy", lambda: output.copy_(attended))
            return {
                "output": Value(output.reshape(shape.num_tokens, -1)),
                "state": dataclasses.replace(pool, aux={"final_state": final_state}),
            }

        return Launch(run, owned=_owned_decay(own, shape))


@register
class KdaChunkPrefillFlashKda(_KdaChunkPrefill):
    backend = "flashkda"
    beta_dtype = BF16
    supplies = (
        "values of A_log and dt_bias",
        "the bounds of each sequence",
        "FlashKDA's workspace and the buffer for the new states",
    )
    notes = (
        "q/k/v follow the IR's strided_qkv: when true, views strided by row are passed directly, "
        "as in vLLM 5629b2614; when absent, each is first copied to a contiguous tensor",
    )

    def check_call(self, call, operands, batch):
        # The kernel applies the sigmoid: the IR's beta dtype is the result's, the input is bf16.
        beta = dataclasses.replace(operands["beta"], dtype=BF16)
        super().check_call(call, {**operands, "beta": beta}, batch)

    def prepare_call(self, torch, call, batch):
        from profiling.runners.attention import kda_chunk_prefill_flashkda as runner

        args = dict(only_launch(call))
        strided_qkv = args.pop("strided_qkv", False)
        shape = runner.validate_args(**args)
        fwd, workspace_size = runner.load_fwd(torch)
        device = torch.device("cuda", torch.cuda.current_device())
        own = runner.build_operands(torch, shape, workspace_size, device=device)
        starts = _boundaries(torch, batch, device=device)
        requests = batch.decode_rows + len(batch.prefill_chunks)
        workspace = torch.empty(
            int(workspace_size(shape.num_tokens, shape.num_heads, requests)),
            dtype=torch.uint8,
            device=device,
        )
        state = (requests, shape.num_heads, shape.head_dim, shape.head_dim)
        final_state = torch.empty(state, dtype=torch.float32, device=device)
        heads = (1, shape.num_tokens, shape.num_heads, shape.head_dim)

        def launch(q, k, v, gate, beta, a_log, dt_bias, initial_state, output):
            fwd(
                q,
                k,
                v,
                gate,
                beta,
                shape.head_dim**-0.5,
                output,
                workspace,
                a_log,
                dt_bias,
                runner.LOWER_BOUND,
                initial_state,
                final_state,
                starts,
                None,
                None,
            )

        # Strided inputs and contiguous copies must give the same result.
        initial_state = torch.zeros(state, dtype=torch.float32, device=device)
        results = []
        for q, k, v in (
            (own.q, own.k, own.v),
            (own.q.contiguous(), own.k.contiguous(), own.v.contiguous()),
        ):
            launch(q, k, v, own.g, own.beta, own.a_log, own.dt_bias, initial_state, own.out)
            results.append((own.out.clone(), final_state.clone()))
        if not all(torch.equal(left, right) for left, right in zip(*results, strict=True)):
            raise ProgramError("FlashKDA gives different results for strided and contiguous q/k/v")

        def run(inputs, segment):
            pool = inputs["state"]
            output = torch.empty(heads, dtype=torch.bfloat16, device=device)
            views = self._views(inputs, heads)
            beta = inputs["beta"].tensor.unsqueeze(0)
            decay = [inputs[name].tensor for name in ("a_log", "dt_bias")]
            state = pool.aux["initial_state"]

            def prefill():
                qkv = views[:3] if strided_qkv else [part.contiguous() for part in views[:3]]
                launch(*qkv, views[3], beta, *decay, state, output)

            segment("", prefill)
            return {
                "output": Value(output.reshape(shape.num_tokens, -1)),
                "state": dataclasses.replace(pool, aux={"final_state": final_state}),
            }

        return Launch(run, owned=_owned_decay(own, shape))
