"""Single-GEMM kernel kind.

All Python-side per-kernel knowledge for ``single_gemm`` lives here: the wire
string ``KIND``, the ``SingleGemmArgs`` schema, and the ``register(...)`` call
that wires this kernel into ``profiling.db.registry``.

Wire string: ``"single_gemm"`` — matches Rust ``KernelSpec::KIND`` in
``simulator/kernel/kernels/single_gemm.rs`` and the Python facade stem used
by ``profiling.facade`` to generate ``get_single_gemm_times`` /
``count_missing_single_gemm``.

Fourteen backends share this kind/table/schema: ``torch`` (contiguous-RHS
``torch.mm``), ``torch_linear`` (model-weight-layout ``F.linear`` in the main
environment), ``torch_linear_vllm`` (the same expression in vLLM's pinned
environment), ``torch_linear_sglang`` (the same in SGLang's),
``sglang_tiny_or_linear`` (that call behind SGLang's few-row BF16 kernel, as its sparse
indexer projects),
``sglang_bf16_auto`` and ``sglang_fused_a_auto`` (SGLang's
production BF16 dispatches, SM100 only), ``deepgemm`` (FP8 dense GEMM,
``dtype = fp8_e4m3``), ``flashinfer_fp8_tensor`` (vLLM's static per-tensor FP8
linear on SM10x, ``dtype = fp8_e4m3``), ``vllm_cutlass_fp8_tensor`` (the same
linear on SM90), ``vllm_marlin_nvfp4`` (vLLM's weight-only NVFP4 linear on SM90,
``dtype = nvfp4_e2m1``), ``flashinfer_cutedsl`` (vLLM's default NVFP4 W4A4
linear on SM10x, ``dtype = nvfp4_e2m1``), and ``flashinfer_mxfp8`` (MXFP8 dense
linear: activation quant + FlashInfer CuTe-DSL block-scaled GEMM,
``dtype = mxfp8_e4m3``), ``flashinfer_mxfp8_prequantized`` (the same linear
fed an already-quantized MXFP8 activation: the GEMM alone),
``flashinfer_cutedsl_bf16`` (vLLM's BF16 linear under
``--linear-backend=flashinfer_cutedsl``: tuned ``mm_bf16``, SM10x),
``deepgemm_mxfp8`` (DeepInfer's FP8 linear: DeepGEMM ``fp8_fp4_gemm_nt`` on an
already-cast activation, UE8M0 per 32, ``dtype = mxfp8_e4m3``), and
``sglang_triton_block32_fp8`` (SGLang's FP8 linear for weights scaled per 32x32
block, ``dtype = fp8_e4m3``).
BF16/FP16 model defaults offer both generic Torch variants and the timing cache
selects the faster one per shape.

Importing this module has a side effect: it appends ``KernelProfilerSpec`` rows
to the registry. The runner modules under ``profiling.runners.gemm``
are referenced lazily via ``RunnerRef`` so the main process never eager-imports
torch/cuda.
"""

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
from profiling.runners import tactic_labels

KIND: str = "single_gemm"


@dataclass(frozen=True)
class SingleGemmArgs(KernelArgs):
    m: int = arg(unit="tokens", doc="Rows of the activation: tokens in the batch.")
    n: int = arg(unit="elements", doc="Output features of the weight.")
    k: int = arg(unit="elements", doc="Input features, the reduction dimension.")
    dtype: DType = arg(
        doc="Element type of A and B. fp8_e4m3, nvfp4_e2m1 and mxfp8_e4m3 write bf16 output."
    )


DOC = KernelDoc(
    title="Dense GEMM",
    summary="One matrix multiply: an activation block of m tokens times a weight matrix.",
    description=(
        "Every linear layer in a transformer is a dense GEMM: QKV and output "
        "projections, dense MLPs, the LM head. m is the number of tokens in the "
        "batch; n and k come from the weight shape. Backends that share this table "
        "differ in how the weight is laid out and which library dispatches the "
        "multiply, and the simulator picks the fastest measured backend per shape."
    ),
    category="GEMM",
    formula=(
        "C[m, n] = A[m, k] · B[k, n]",
        "TFLOPS = 2·m·n·k / time",
        "GB/s = (m·k + k·n + m·n) · bytes per element / time",
        "deepgemm, flashinfer_fp8_tensor (fp8 in, bf16 out): GB/s = (m·k + k·n + 2·m·n) / time",
        "sglang_triton_block32_fp8 (bf16 in, bf16 out): "
        "GB/s = (4·m·k + k·n·(1 + 4/32²) + 2·m·n) / time",
        "flashinfer_cutedsl (nvfp4 in, bf16 out): GB/s = ((m·k + k·n)·(1/2 + 1/16) + 2·m·n) / time",
        "flashinfer_mxfp8_prequantized, deepgemm_mxfp8 (mxfp8 in, bf16 out): "
        "GB/s = ((m·k + k·n)·(1 + 1/32) + 2·m·n) / time",
    ),
    default_metric="tflops",
    caveats=(
        "Inputs are random normal tensors, so data-dependent effects such as "
        "sparsity are not measured.",
        "deepgemm scales fp8_e4m3 operands per 128-element block; "
        "flashinfer_fp8_tensor scales each operand by one FP32 scalar; "
        "sglang_triton_block32_fp8 scales the weight per 32x32 block and its time "
        "includes quantizing the bf16 activation.",
        "torch and torch_linear compute the same product. They are separate rows "
        "because the weight layout changes which cuBLAS kernel runs.",
        "flashinfer_mxfp8 takes bf16 activations and includes their MXFP8 "
        "quantization in the time; its GB/s adds the bf16 read and the "
        "quantized write of the activation. flashinfer_mxfp8_prequantized is "
        "the same call on an activation its producer already quantized, so it "
        "times the GEMM alone. deepgemm_mxfp8 is the same operand format "
        "through DeepGEMM's fp8_fp4_gemm_nt on a prequantized activation, the "
        "GEMM alone.",
        "A time holds for a GPU below its power limit: L2 is cleared between two calls, and the "
        "GPU rests meanwhile. On one B200, flashinfer_fp8_tensor run back to back without the "
        "clears took 15 to 26% longer at 512 to 4,608 tokens, 11% at 6,784 tokens, and 4 to 11% "
        "with a 16,384 x 5,120 weight, from a sample of 18 shapes. The other backends were not "
        "compared this way.",
        "68 B200 rows of flashinfer_fp8_tensor keep an earlier time and are not checked, all at "
        "256 to 3,200 tokens with a weight of 14,336 x 5,120, 16,384 x 5,120 or 5,120 x 6,144: "
        "back to back they would draw more than 1,000 W and run slower than the time read, so the "
        "timer refuses them. Rows it took at the same token counts moved by up to 22%.",
        "38 B200 rows of flashinfer_cutedsl of 20 us and more that deployments read keep the "
        "times of an earlier timer. 162 pairs of an old and a new time in the same ranges of "
        "duration differ by at most 2.9% in a range's median; the largest single difference is "
        "21%.",
    ),
    method=(
        f"{CUPTI_METHOD} The torch and SGLang backends count overlapping launches "
        "once, by the time the GPU is busy, because Blackwell can split one logical "
        "GEMM into several; deepgemm, flashinfer_fp8_tensor, flashinfer_cutedsl and "
        "flashinfer_mxfp8 sum their launches. flashinfer_cutedsl times only the GEMM: "
        "the activation quantization before it is the nvfp4_quant kind. flashinfer_mxfp8 includes "
        "its activation quantization and autotunes the call once before timing; "
        "flashinfer_mxfp8_prequantized passes a QuantizedActivation and times the GEMM only; "
        "deepgemm_mxfp8 times DeepInfer's apply_weight_fp8 on an (e4m3, sf) pair, the GEMM only. "
        "flashinfer_fp8_tensor times only the GEMM on already-quantized fp8 input, "
        "after autotuning FlashInfer's hybrid token buckets as vLLM's warmup does."
    ),
    # torch.mm is its own reference: the torch backend measures exactly it.
    reference=None,
)


register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="torch",
        supports=BackendSupport(compute=frozenset({DType.BF16, DType.FP16})),
        runner_ref=RunnerRef(
            module_name="profiling.runners.gemm.torch",
            function_name="profile_single_gemm",
        ),
        table_name=KIND,
        args_schema=SingleGemmArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        doc=BackendDoc(
            summary="torch.mm on a contiguous right-hand side.",
            url="https://pytorch.org/docs/stable/generated/torch.mm.html",
        ),
    )
)

register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="torch_linear_vllm",
        supports=BackendSupport(
            compute=frozenset({DType.BF16}),
        ),
        runner_ref=RunnerRef(
            module_name="profiling.runners.gemm.torch",
            function_name="profile_single_gemm_linear",
        ),
        table_name=KIND,
        args_schema=SingleGemmArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        doc=BackendDoc(
            summary="The same F.linear call, run in vLLM's pinned environment.",
            url="https://github.com/vllm-project/vllm",
        ),
        subprocess_env="vllm_env",
    )
)

register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="torch_linear",
        supports=BackendSupport(compute=frozenset({DType.BF16, DType.FP16})),
        runner_ref=RunnerRef(
            module_name="profiling.runners.gemm.torch",
            function_name="profile_single_gemm_linear",
        ),
        table_name=KIND,
        args_schema=SingleGemmArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        doc=BackendDoc(
            summary="F.linear with the (n, k) weight layout used by vLLM and Transformers.",
            url="https://pytorch.org/docs/stable/generated/torch.nn.functional.linear.html",
        ),
    )
)

register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="torch_linear_sglang",
        supports=BackendSupport(
            compute=frozenset({DType.BF16}),
        ),
        runner_ref=RunnerRef(
            module_name="profiling.runners.gemm.torch",
            function_name="profile_single_gemm_linear",
        ),
        table_name=KIND,
        args_schema=SingleGemmArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        doc=BackendDoc(
            summary="The same F.linear call, run in SGLang's pinned environment.",
            url="https://github.com/sgl-project/sglang",
        ),
        subprocess_env="sglang_env",
    )
)

register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="sglang_tiny_or_linear",
        supports=BackendSupport(
            compute=frozenset({DType.BF16}),
        ),
        runner_ref=RunnerRef(
            module_name="profiling.runners.gemm.sglang_bf16_dispatch",
            function_name="profile_single_gemm_sglang_tiny_or_linear",
        ),
        table_name=KIND,
        args_schema=SingleGemmArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        doc=BackendDoc(
            summary=(
                "SGLang's sparse-indexer projection: tiny_gemm_bf16 up to 32 rows for the shapes "
                "it lists (32 x 5120 and 128 x 512), F.linear for every other call."
            ),
            url="https://github.com/sgl-project/sglang",
        ),
        subprocess_env="sglang_env",
    )
)

register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="sglang_triton_block32_fp8",
        # SGLang sends [32, 32] blocks to this kernel wherever DeepGEMM does not serve them
        # (dispatch_w8a8_block_fp8_linear): DeepGEMM does on SM90 and, on request, on SM100.
        # Triton reads float8e4nv from SM89.
        supports=BackendSupport(
            compute=frozenset({DType.FP8_E4M3}),
            min_compute_capability=(8, 9),
        ),
        runner_ref=RunnerRef(
            module_name="profiling.runners.gemm.sglang_block32_fp8",
            function_name="profile_single_gemm_sglang_triton_block32_fp8",
        ),
        table_name=KIND,
        args_schema=SingleGemmArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        doc=BackendDoc(
            summary=(
                "SGLang's triton_w8a8_block_fp8_linear with one scale per 32x32 weight block "
                "and act_scale_ue8m0: it quantizes the bf16 activation to FP8 with a "
                "power-of-two scale per 32 elements, then multiplies, bf16 output. The time "
                "covers both launches."
            ),
            url="https://github.com/sgl-project/sglang",
        ),
        subprocess_env="sglang_env",
    )
)

register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="sglang_bf16_auto",
        # SGLang's initialize_bf16_gemm_config resolves `auto` to cutedsl when
        # is_sm100_supported(): compute capability major 10.
        supports=BackendSupport(
            compute=frozenset({DType.BF16}),
            sm_targets=frozenset({"sm_100f"}),
        ),
        runner_ref=RunnerRef(
            module_name="profiling.runners.gemm.sglang",
            function_name="profile_single_gemm_sglang_bf16",
        ),
        table_name=KIND,
        args_schema=SingleGemmArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        doc=BackendDoc(
            summary=(
                "SGLang's BF16 dispatch with bf16_gemm_backend='auto': cutedsl_bf16_gemm "
                "when use_cutedsl_bf16_gemm(m, n, k) accepts the shape, otherwise "
                "F.linear. SM100 only."
            ),
            url="https://github.com/sgl-project/sglang",
        ),
        subprocess_env="sglang_env",
    )
)

register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="sglang_fused_a_auto",
        # SGLang's initialize_bf16_gemm_config resolves `auto` to cutedsl when
        # is_sm100_supported(): compute capability major 10.
        supports=BackendSupport(
            compute=frozenset({DType.BF16}),
            sm_targets=frozenset({"sm_100f"}),
        ),
        runner_ref=RunnerRef(
            module_name="profiling.runners.gemm.sglang",
            function_name="profile_single_gemm_sglang_fused_a",
        ),
        table_name=KIND,
        args_schema=SingleGemmArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        doc=BackendDoc(
            summary=(
                "SGLang's full fused-A dispatch: dsv3_fused_a_gemm when 1 ≤ m ≤ 16, "
                "n % 16 == 0 and k % 256 == 0; otherwise cutedsl_bf16_gemm when "
                "use_cutedsl_bf16_gemm(m, n, k) accepts the shape; otherwise F.linear. "
                "SM100 only."
            ),
            url="https://github.com/sgl-project/sglang",
        ),
        subprocess_env="sglang_env",
    )
)

# SGLang's BF16 linear since its low-row tuning, on the image that has it: up to 16 rows a CUDA
# graph captures FlashInfer's mm_bf16, whose kernel is tuned per shape and row bucket.
register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="sglang_bf16_dispatch",
        # `auto` is the CuTe DSL backend on SM100 and SM103 only.
        supports=BackendSupport(
            compute=frozenset({DType.BF16}),
            sm_targets=frozenset({"sm_100f"}),
        ),
        runner_ref=RunnerRef(
            module_name="profiling.runners.gemm.sglang_bf16_dispatch",
            function_name="profile_single_gemm_sglang_bf16_dispatch",
        ),
        tactic_label=tactic_labels.sglang_bf16_dispatch,
        table_name=KIND,
        args_schema=SingleGemmArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        doc=BackendDoc(
            summary=(
                "A BF16 linear layer of SGLang inside a CUDA graph: up to 16 rows FlashInfer's "
                "mm_bf16(backend='cute-dsl'), tuned once per weight shape at 1, 2, 4, 8 and 16 "
                "rows (k a multiple of 128); above, SGLang's CuTe DSL GEMM where "
                "use_cutedsl_bf16_gemm(m, n, k) takes the shape, else F.linear. SM10x only."
            ),
            url="https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/layers/quantization/unquant.py",
        ),
        subprocess_env="sglang_hy41_env",
    )
)

register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="sglang_fused_a_dispatch",
        supports=BackendSupport(
            compute=frozenset({DType.BF16}),
            sm_targets=frozenset({"sm_100f"}),
        ),
        runner_ref=RunnerRef(
            module_name="profiling.runners.gemm.sglang_bf16_dispatch",
            function_name="profile_single_gemm_sglang_fused_a_dispatch",
        ),
        table_name=KIND,
        args_schema=SingleGemmArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        doc=BackendDoc(
            summary=(
                "SGLang's linear_with_fused_a_gemm, MLA's fused query and KV down projection: "
                "dsv3_fused_a_gemm up to 16 rows (n a multiple of 16, k of 256), above that the "
                "same layer as sglang_bf16_dispatch. SM10x only."
            ),
            url="https://github.com/sgl-project/sglang/blob/main/python/sglang/kernels/ops/gemm/fused_a_gemm.py",
        ),
        subprocess_env="sglang_hy41_env",
    )
)

# DeepGEMM FP8 dense kernel — same wire schema / table, FP8 compute
# (dtype = fp8_e4m3, fp8 in / bf16 out). subprocess_env=None (default env;
# deep_gemm is a pinned project dep, see CLAUDE.md / `just sync`).
register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="deepgemm",
        supports=BackendSupport(compute=frozenset({DType.FP8_E4M3})),
        runner_ref=RunnerRef(
            module_name="profiling.runners.gemm.deepgemm",
            function_name="profile_single_gemm",
        ),
        table_name=KIND,
        args_schema=SingleGemmArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        doc=BackendDoc(
            summary=(
                "DeepGEMM fp8_gemm_nt: fp8 A with one scale per token per 128 "
                "k-elements, fp8 B with one scale per 128×128 block, bf16 output. "
                "On Blackwell the scales are UE8M0, packed into DeepGEMM's layout "
                "before timing, as vLLM passes them."
            ),
            url="https://github.com/deepseek-ai/DeepGEMM",
        ),
    )
)

# vLLM's static per-tensor FP8 linear (ModelOpt FP8) on SM10x:
# FlashInferFP8ScaledMMLinearKernel heads _POSSIBLE_FP8_KERNELS and its
# is_supported requires compute capability 100+; flashinfer.bmm_fp8's common
# check (_check_bmm_fp8_problem_size) admits 100/103/107, the sm_100f family.
register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="flashinfer_fp8_tensor",
        supports=BackendSupport(
            compute=frozenset({DType.FP8_E4M3}),
            sm_targets=frozenset({"sm_100f"}),
        ),
        runner_ref=RunnerRef(
            module_name="profiling.runners.gemm.flashinfer_fp8_tensor",
            function_name="profile_single_gemm_flashinfer_fp8_tensor",
        ),
        tactic_label=tactic_labels.flashinfer_fp8_tensor,
        table_name=KIND,
        args_schema=SingleGemmArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="vllm_env",
        doc=BackendDoc(
            summary=(
                "vLLM's FlashInferFP8ScaledMMLinearKernel after its activation "
                "quantization: flashinfer bmm_fp8(backend='auto') on fp8 A and the "
                "column-major fp8 weight, one FP32 scale each, bf16 output, tactic "
                "autotuned per hybrid token bucket. Timed as replays of a CUDA graph, "
                "because the cuDNN kernels the tuner picks for some buckets need about "
                "80 us of host work a call. SM10x only."
            ),
            url="https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/kernels/linear/scaled_mm/flashinfer.py",
        ),
    )
)

# vLLM's static per-tensor FP8 linear (ModelOpt FP8) on SM90, where the FlashInfer
# kernel above does not run: ops.cutlass_scaled_mm, which launches
# cutlass_3x_gemm_sm90_fp8.
register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="vllm_cutlass_fp8_tensor",
        supports=BackendSupport(
            compute=frozenset({DType.FP8_E4M3}),
            sm_targets=frozenset({"sm_90a"}),
        ),
        runner_ref=RunnerRef(
            module_name="profiling.runners.gemm.vllm_cutlass_fp8_tensor",
            function_name="profile_single_gemm_vllm_cutlass_fp8_tensor",
        ),
        table_name=KIND,
        args_schema=SingleGemmArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="vllm_env",
        doc=BackendDoc(
            summary=(
                "vLLM's CutlassFP8ScaledMMLinearKernel after its activation quantization: "
                "ops.cutlass_scaled_mm on fp8 A and the column-major fp8 weight, one FP32 "
                "scale each, bf16 output. Hopper path."
            ),
            url="https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/kernels/linear/scaled_mm/cutlass.py",
        ),
    )
)

# vLLM's NVFP4 (ModelOpt) dense linear on GPUs without FP4 tensor cores:
# MarlinNvFp4LinearKernel, weight-only W4A16. The bf16 activation is not quantized;
# Marlin dequantizes the packed E2M1 weight in-register.
register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="vllm_marlin_nvfp4",
        supports=BackendSupport(
            compute=frozenset({DType.NVFP4_E2M1}),
            sm_targets=frozenset({"sm_90a"}),
        ),
        runner_ref=RunnerRef(
            module_name="profiling.runners.gemm.vllm_marlin_nvfp4",
            function_name="profile_single_gemm_vllm_marlin_nvfp4",
        ),
        table_name=KIND,
        args_schema=SingleGemmArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="vllm_env",
        doc=BackendDoc(
            summary=(
                "vLLM's MarlinNvFp4LinearKernel: apply_fp4_marlin_linear on the bf16 "
                "activation and the Marlin-repacked E2M1 weight (per-16 E4M3 scales, "
                "FP32 global scale), bf16 output; no activation quantization (W4A16). "
                "Hopper path for NVFP4 checkpoints."
            ),
            url="https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/kernels/linear/nvfp4/marlin.py",
        ),
    )
)

# vLLM's default NVFP4 (ModelOpt W4A4, group 16) dense linear on SM10x:
# FlashInferCuteDslNvFp4LinearKernel heads _POSSIBLE_NVFP4_KERNELS and its
# is_supported requires is_device_capability_family(100); FlashInfer's
# _cute_dsl_gemm_fp4_requirement accepts SM100/103/107, all in the sm_100f family.
register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="flashinfer_cutedsl",
        supports=BackendSupport(
            compute=frozenset({DType.NVFP4_E2M1}),
            sm_targets=frozenset({"sm_100f"}),
        ),
        runner_ref=RunnerRef(
            module_name="profiling.runners.gemm.flashinfer_fp4",
            function_name="profile_single_gemm",
        ),
        table_name=KIND,
        args_schema=SingleGemmArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        doc=BackendDoc(
            summary=(
                "vLLM's FlashInferCuteDslNvFp4LinearKernel after its activation "
                "quantization: flashinfer mm_fp4(backend='cute-dsl') on packed FP4 A "
                "and B with swizzled E4M3 scales per 16 k-elements, bf16 output, "
                "heuristic tactic (vLLM skips fp4_gemm autotuning). SM10x only."
            ),
            url="https://github.com/flashinfer-ai/flashinfer",
        ),
        subprocess_env="vllm_env",
    )
)

# vLLM's BF16 linear under --linear-backend=flashinfer_cutedsl on SM10x:
# dispatch_unquantized_gemm -> cuda_flashinfer_bf16_gemm -> flashinfer_bf16_mm
# (mm_bf16 backend "cute-dsl"), autotuned per hybrid token bucket at warmup.
register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="flashinfer_cutedsl_bf16",
        supports=BackendSupport(
            compute=frozenset({DType.BF16}),
            sm_targets=frozenset({"sm_100f"}),
        ),
        runner_ref=RunnerRef(
            module_name="profiling.runners.gemm.flashinfer_bf16",
            function_name="profile_single_gemm_flashinfer_cutedsl_bf16",
        ),
        tactic_label=tactic_labels.flashinfer_cutedsl_bf16,
        table_name=KIND,
        args_schema=SingleGemmArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="vllm_env",
        doc=BackendDoc(
            summary=(
                "vLLM's unquantized BF16 linear with --linear-backend=flashinfer_cutedsl: "
                "flashinfer mm_bf16(backend='cute-dsl') on the [n, k] weight, tactic "
                "autotuned once per hybrid token bucket and loaded from the persisted "
                "tactic file (single_gemm.flashinfer_cutedsl_bf16). SM10x only; m must be "
                "at most 32 and k a multiple of 128, otherwise vLLM runs F.linear."
            ),
            url="https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/utils.py",
        ),
    )
)

# MXFP8 dense linear: one slot = the swizzled MXFP8 activation quant +
# FlashInfer CuTe-DSL block-scaled GEMM that
# FlashInferCutedslMxfp8LinearKernel.apply_weights issues, bf16 out.
register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="flashinfer_mxfp8",
        # vLLM's FlashInferCutedslMxfp8LinearKernel.is_supported():
        # is_device_capability_family(100), the SM10x family.
        supports=BackendSupport(
            compute=frozenset({DType.MXFP8_E4M3}),
            sm_targets=frozenset({"sm_100f"}),
        ),
        runner_ref=RunnerRef(
            module_name="profiling.runners.gemm.flashinfer_mxfp8",
            function_name="profile_single_gemm_flashinfer_mxfp8",
        ),
        tactic_label=tactic_labels.flashinfer_mxfp8,
        table_name=KIND,
        args_schema=SingleGemmArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="vllm_env",
        doc=BackendDoc(
            summary=(
                "vLLM's FlashInferCutedslMxfp8LinearKernel: FlashInfer MXFP8 "
                "quantization of the bf16 activation (UE8M0 per 32, swizzled) and "
                "the CuTe-DSL block-scaled GEMM mm_mxfp8, bf16 output."
            ),
            url="https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/kernels/linear/mxfp8/flashinfer.py",
        ),
    )
)

# The same linear fed a QuantizedActivation (e4m3 + F8_128x4 ue8m0 scales) that
# its producer wrote, so apply_weights skips the quant and one slot = the GEMM.
# A separate backend, like flashinfer_cutedsl beside nvfp4_quant: the args are
# the GEMM shape either way, and which call runs is the backend's identity.
register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="flashinfer_mxfp8_prequantized",
        supports=BackendSupport(
            compute=frozenset({DType.MXFP8_E4M3}),
            sm_targets=frozenset({"sm_100f"}),
        ),
        runner_ref=RunnerRef(
            module_name="profiling.runners.gemm.flashinfer_mxfp8",
            function_name="profile_single_gemm_flashinfer_mxfp8_prequantized",
        ),
        table_name=KIND,
        args_schema=SingleGemmArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="vllm_env",
        doc=BackendDoc(
            summary=(
                "vLLM's FlashInferCutedslMxfp8LinearKernel on an already-quantized "
                "MXFP8 activation (QuantizedActivation): the CuTe-DSL block-scaled "
                "GEMM mm_mxfp8 alone, bf16 output."
            ),
            url="https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/kernels/linear/mxfp8/flashinfer.py",
        ),
    )
)

# DeepInfer's FP8 dense linear: ReplicatedLinear.apply_weight_fp8 on an
# activation its producer already cast (e4m3 + packed UE8M0 per 32), one
# DeepGEMM fp8_fp4_gemm_nt(recipe=(1, 1, 32)) launch, bf16 out. mxfp8_e4m3 is
# that operand format (e4m3, UE8M0 per 32 along K); the backend is the GEMM
# alone, like flashinfer_mxfp8_prequantized.
register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="deepgemm_mxfp8",
        # DeepGEMM's fp8_fp4_gemm_nt dispatches packed-int UE8M0 scales only on
        # arch_major == 10 (sm100_fp8_fp4_gemm_1d1d, csrc/apis/gemm.hpp); its
        # SM90 path takes fp32 scales and no per-32 recipe.
        supports=BackendSupport(
            compute=frozenset({DType.MXFP8_E4M3}),
            sm_targets=frozenset({"sm_100f"}),
        ),
        runner_ref=RunnerRef(
            module_name="profiling.runners.gemm.deepgemm_mxfp8",
            function_name="profile_single_gemm_deepgemm_mxfp8",
        ),
        table_name=KIND,
        args_schema=SingleGemmArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="deepinfer_env",
        doc=BackendDoc(
            summary=(
                "DeepInfer's ReplicatedLinear.apply_weight_fp8 on an already-cast "
                "activation: DeepGEMM fp8_fp4_gemm_nt with e4m3 A and B, UE8M0 scales "
                "per 32 along K (packed, TMA-aligned), recipe (1, 1, 32), bf16 output. "
                "One sm100_fp8_fp4_gemm_1d1d launch. SM10x only."
            ),
            url="https://github.com/deepseek-ai/DeepGEMM",
        ),
    )
)
