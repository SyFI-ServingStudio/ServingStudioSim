"""BF16 or FP32 matrix multiplication with FP32 output."""

from __future__ import annotations

from dataclasses import dataclass

from profiling.db.args import DType, KernelArgs
from profiling.db.doc import CUPTI_METHOD, BackendDoc, KernelDoc, arg
from profiling.db.outlier import BatchOutlierPolicy
from profiling.db.registry import (
    BackendSupport,
    KernelProfilerSpec,
    MetricFamily,
    RunnerRef,
    register,
)

KIND = "gemm_fp32_output"


@dataclass(frozen=True)
class GemmFp32OutputArgs(KernelArgs):
    m: int = arg(unit="tokens", doc="Token rows in the activation.")
    n: int = arg(unit="elements", doc="Output features in the weight.")
    k: int = arg(unit="elements", doc="Input features, the reduction dimension.")
    input_dtype: DType = arg(doc="Element type of the activation and weight; output is fp32.")


DOC = KernelDoc(
    title="FP32-output GEMM",
    summary="Multiply bf16 or fp32 activations and weights while writing an fp32 result.",
    description=(
        "Some call sites need an fp32 result. vLLM computes attention "
        "KV-compressor projections and MoE router logits from bf16 inputs with "
        "torch.mm and out_dtype=float32, and the DSA indexer's head weights "
        "from fp32 inputs with a plain torch.mm; both are measured by "
        "torch_cublas. SGLang's linear_bf16_fp32, which its KV compressors call, is "
        "measured by sglang_linear_bf16_fp32; its MoE router, which takes another "
        "kernel at few tokens, by sglang_router_auto. The alignment vLLM fork's "
        "_linear_with_fp32_out, which picks cute-DSL ll_bf16 or cuBLAS by m, is "
        "measured by vllm_ll_bf16_auto; vLLM's MoE GateLinear (ll_bf16 up to 16 "
        "tokens, cuBLAS above) by vllm_gate_linear. DeepInfer's lm_head "
        "(sampler_utils.get_logits, target and DFlash draft) calls DeepGEMM's "
        "bf16_gemm_nt into an fp32 buffer, measured by deepgemm_cublaslt. m is the tokens; n "
        "and k are the output and input features."
    ),
    category="GEMM",
    formula=(
        "C[m, n] = A[m, k] · B[n, k]ᵀ, with fp32 output",
        "TFLOPS = 2·m·n·k / time",
        "GB/s = [bytes(input_dtype)·(m·k + n·k) + 4·m·n] / time",
    ),
    default_metric="tflops",
    method=(
        f"{CUPTI_METHOD} torch_cublas counts every launch of the call, one kernel "
        "or a split-K pair. The SGLang backends and vllm_ll_bf16_auto count "
        "overlapping launches once, by the time the GPU is busy."
    ),
    caveats=(
        "The fp32 form runs at float32 matmul precision highest; the cast of "
        "the activation to fp32 is a separate launch, not timed here.",
        "sglang_linear_bf16_fp32, and sglang_router_auto outside its dedicated "
        "shapes, call linear_bf16_fp32, whose kernel (cuBLAS, HPC-Ops or DeepGEMM) is chosen by "
        "SGLANG_OPT_BF16_FP32_GEMM_ALGO in the profiling environment.",
        "vllm_ll_bf16_auto switches kernels at m = 64 (cute-DSL ll_bf16 at "
        "or below, cuBLAS above); within ll_bf16 it runs the dot-product kernel "
        "when m ≤ 4 or k < 2048 and split-K otherwise, so its time is not smooth "
        "across those points.",
    ),
    # The measured library calls have no separate PyTorch reference module.
    reference=None,
)


register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="torch_cublas",
        runner_ref=RunnerRef(
            module_name="profiling.runners.gemm.gemm_fp32_output_torch_cublas",
            function_name="profile_gemm_fp32_output_torch_cublas",
        ),
        table_name=KIND,
        args_schema=GemmFp32OutputArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        # No capability rule: torch.mm/cuBLAS runs on any CUDA GPU.
        supports=BackendSupport(
            compute=frozenset({DType.BF16, DType.FP32}),
        ),
        subprocess_env="vllm_env",
        doc=BackendDoc(
            summary=(
                "torch.mm with out_dtype=torch.float32 on bf16 inputs, as vLLM calls "
                "it for KV-compressor projections and router logits, or plain "
                "torch.mm on fp32 inputs."
            ),
            url="https://github.com/vllm-project/vllm/blob/main/vllm/models/deepseek_v4/attention.py",
        ),
    )
)

register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="sglang_router_auto",
        runner_ref=RunnerRef(
            module_name="profiling.runners.gemm.gemm_fp32_output_sglang_router",
            function_name="profile_gemm_fp32_output_sglang_router",
        ),
        table_name=KIND,
        args_schema=GemmFp32OutputArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        supports=BackendSupport(
            compute=frozenset({DType.BF16}),
        ),
        subprocess_env="sglang_env",
        doc=BackendDoc(
            summary=(
                "SGLang's router dispatch (MoEGate.forward): tiny_gemm_bf16 when m is "
                "at most tiny_router_gemm_max_tokens (16 on SM90+ for a BF16 weight "
                "can_use_tiny_gemm accepts, else never); otherwise linear_bf16_fp32."
            ),
            url="https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/models/deepseek_v2.py",
        ),
    )
)

register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="sglang_linear_bf16_fp32",
        runner_ref=RunnerRef(
            module_name="profiling.runners.gemm.gemm_fp32_output_sglang_router",
            function_name="profile_gemm_fp32_output_sglang_linear",
        ),
        table_name=KIND,
        args_schema=GemmFp32OutputArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        supports=BackendSupport(
            compute=frozenset({DType.BF16}),
        ),
        subprocess_env="sglang_env",
        doc=BackendDoc(
            summary=(
                "SGLang's linear_bf16_fp32 at every m: by default torch.mm with "
                "out_dtype=float32, in SGLang's pinned environment."
            ),
            url="https://github.com/sgl-project/sglang/blob/main/python/sglang/kernels/ops/gemm/bf16_fp32.py",
        ),
    )
)

register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="vllm_ll_bf16_auto",
        runner_ref=RunnerRef(
            module_name="profiling.runners.gemm.gemm_fp32_output_vllm_ll_bf16",
            function_name="profile_gemm_fp32_output_vllm_ll_bf16",
        ),
        table_name=KIND,
        args_schema=GemmFp32OutputArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        # No capability rule: the call itself falls back to torch.mm below SM90
        # (moe.py _linear_with_fp32_out checks has_device_capability(90)).
        supports=BackendSupport(
            compute=frozenset({DType.BF16}),
        ),
        # _linear_with_fp32_out exists only in the upstream-rebased alignment fork.
        subprocess_env="vllm_env",
        doc=BackendDoc(
            summary=(
                "The alignment fork's _linear_with_fp32_out dispatch: "
                "cute-DSL ll_bf16_gemm when m ≤ 64 on SM90+ (dot-product kernel at "
                "m ≤ 4 or k < 2048, else split-K), otherwise torch.mm with "
                "out_dtype=float32."
            ),
            url=None,
        ),
    )
)

register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="vllm_gate_linear",
        runner_ref=RunnerRef(
            module_name="profiling.runners.gemm.gemm_fp32_output_vllm_gate_linear",
            function_name="profile_gemm_fp32_output_vllm_gate_linear",
        ),
        table_name=KIND,
        args_schema=GemmFp32OutputArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        # The runner refuses below SM90, where GateLinear takes F.linear.
        supports=BackendSupport(
            compute=frozenset({DType.BF16}),
        ),
        subprocess_env="vllm_env",
        doc=BackendDoc(
            summary=(
                "vLLM's MoE GateLinear with a bf16 weight and fp32 logits: cute-DSL "
                "ll_bf16_gemm when m ≤ 16 (LL_BF16_MAX_TOKENS) on SM90+, otherwise "
                "torch.mm with out_dtype=float32."
            ),
            url="https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/fused_moe/router/gate_linear.py",
        ),
    )
)

register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="deepgemm_cublaslt",
        runner_ref=RunnerRef(
            module_name="profiling.runners.gemm.gemm_fp32_output_deepgemm",
            function_name="profile_gemm_fp32_output_deepgemm",
        ),
        table_name=KIND,
        args_schema=GemmFp32OutputArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        # No capability rule: the plain-store path goes to cuBLASLt on any
        # architecture (gemm.hpp bf16_gemm_nt checks cuBLASLt before arch).
        supports=BackendSupport(
            compute=frozenset({DType.BF16}),
        ),
        subprocess_env="deepinfer_env",
        doc=BackendDoc(
            summary=(
                "DeepGEMM bf16_gemm_nt(a, b, d) with an fp32 d, as DeepInfer's lm_head "
                "calls it; DeepGEMM forwards a plain store to cuBLASLt (32F_FAST_TF32, "
                "all-SM target, first heuristic algorithm)."
            ),
            url="https://github.com/deepseek-ai/DeepGEMM",
        ),
    )
)

__all__ = ["KIND"]
