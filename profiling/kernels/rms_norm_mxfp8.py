"""DeepInfer's RMSNorm with a fused MXFP8 cast (``tilelang_ops/norm.py`` ``norm``).

Wire string: ``"rms_norm_mxfp8"``.

One ``_norm_kernel`` launch. With ``fp8_attn`` (asserted on in
``mla_attn.py``) DeepInfer's ``RMSNorm`` passes ``get_fp8_cast_params()``:
E4M3, 32 elements per scale, rounded UE8M0 scales packed into int32 in the
TMA-aligned column-major layout DeepGEMM reads. DeepSeek-V4.1 prefill runs it
as ``q_a_norm`` ([T, q_lora_rank], FP8 only) and as the attention layer norm
after a shifted mHC pre ([T, hidden], FP8 plus the bf16 rows,
``return_bf16=True``).

With ``nvfp4_out`` it also writes the routed experts' NVFP4 operand (MegaMoE's
format, ``profiling/runners/moe/mega_moe_nvfp4_reference.py``), so that operand
needs no separate quantization launch.
With ``residual`` the same launch first adds the residual stream and writes the
sum back: a residual-stream norm whose MXFP8 output feeds an MXFP8 GEMM
directly. With ``extra_sf_layout = "mega_moe"`` it also writes a second copy of
the scales in the row order DeepGEMM's MegaMoE reads for its fused MXFP8 shared
expert (``extra_sf_out``), so that expert's operand needs no separate cast.
Why a new kind: ``rms_norm`` writes bf16 only; this boundary also quantizes.
"""

from __future__ import annotations

from dataclasses import dataclass

from profiling.db.args import DType, KernelArgs
from profiling.db.doc import CUPTI_METHOD, BackendDoc, KernelDoc, arg, optional_arg
from profiling.db.outlier import BatchOutlierPolicy
from profiling.db.registry import (
    BackendSupport,
    KernelProfilerSpec,
    MetricFamily,
    RunnerRef,
    register,
)

KIND = "rms_norm_mxfp8"


@dataclass(frozen=True)
class RmsNormMxfp8Args(KernelArgs):
    num_tokens: int = arg(unit="tokens", doc="Rows normalized.")
    hidden: int = arg(unit="elements", doc="Features normalized per row.")
    return_bf16: bool = arg(doc="Whether the bf16 normalized rows are written too.")
    dtype: DType = arg(doc="Input and weight element type (bf16).")
    residual: bool | None = optional_arg(
        absent=False,
        doc=(
            "Whether a residual is added first (x + residual, in the input dtype) and the "
            "sum written back as the new residual; absent means a plain RMSNorm."
        ),
    )
    extra_sf_layout: str | None = optional_arg(
        absent="none",
        doc=(
            "Second scale copy written by the same launch: none, or mega_moe (the "
            "UE8M0 scales again, int32-packed, in MegaMoE's per-block row order for its "
            "fused MXFP8 shared expert). Absent means none."
        ),
    )
    nvfp4_out: bool | None = optional_arg(
        absent=False,
        doc=(
            "Whether the same launch also writes MegaMoE's routed NVFP4 copy of the "
            "normalized rows: packed E2M1 [T, hidden/2], E4M3 scale per 16 elements, "
            "FP32 per-token scale amax/(6*448); absent means no NVFP4 copy."
        ),
    )


DOC = KernelDoc(
    title="RMSNorm with MXFP8 cast",
    summary="RMSNorm whose output is cast to E4M3 with packed UE8M0 scales in one launch.",
    description=(
        "Each row is RMS-normalized, scaled by the weight and cast to E4M3 with "
        "one rounded UE8M0 scale per 32 elements; the scales are packed four to "
        "an int32 in the TMA-aligned column-major layout. Optionally the bf16 "
        "normalized row is written too, optionally a residual is added first "
        "and the sum written back as the new residual, and optionally the scales "
        "are written a second time in another consumer's layout (extra_sf_layout)."
    ),
    category="Normalization",
    subcategory="RMSNorm",
    formula=(
        "bytes = 2·T·hidden read (+ 2·T·hidden residual) + T·hidden (+ 2·T·hidden for bf16)"
        " (+ 2·T·hidden residual sum) + T·hidden/32 written (+ T·hidden/32 extra scales)"
        " (+ T·hidden/2 + T·hidden/16 + 4·T NVFP4 copy)",
    ),
    caveats=(
        "extra_sf_layout = mega_moe is timed with MegaMoE block_m = 128: block_m only "
        "permutes which row each scale lands in (the bytes written are the same), and "
        "real block_m depends on the deployment (EP size, experts, token cap, top-k).",
        "Every residual form (residual or nvfp4_out) is profiled on DeepInfer's TileLang "
        "norm patched for nvfp4_out (derived image deepinfer_norm_nvfp4_env); that patch "
        "also caps registers at 128 (__launch_bounds__(128, 4)) for at most 56 elements "
        "per thread, which moves those rows too. The plain forms stay on the base image.",
        "nvfp4_out E2M1 codes match the reference on at least 99.9 % of values (a fast "
        "reciprocal at rounding boundaries); scales and per-token factors are bitwise.",
    ),
    default_metric="time_ms",
    method=CUPTI_METHOD,
)


def _residual_form_env(specs: list[dict]) -> str | None:
    """The patched-norm image for the residual forms (M4's in_norm and post_norm),
    the base image for the plain forms. One chunk runs one image, so a chunk mixing
    the two is refused rather than timing either on the wrong kernel build."""
    patched = [bool(s.get("residual")) or bool(s.get("nvfp4_out")) for s in specs]
    if all(patched):
        return "deepinfer_norm_nvfp4_env"
    if any(patched):
        raise ValueError(
            "rms_norm_mxfp8:tilelang chunk mixes residual / nvfp4_out specs (patched norm image) "
            "with plain specs (base image); profile them as separate spec lists"
        )
    return None


register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="tilelang",
        supports=BackendSupport(compute=frozenset({DType.BF16}), min_compute_capability=(9, 0)),
        runner_ref=RunnerRef(
            module_name="profiling.runners.attention.deepinfer_kv_tilelang",
            function_name="profile_rms_norm_mxfp8_tilelang",
        ),
        table_name=KIND,
        args_schema=RmsNormMxfp8Args,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="deepinfer_env",
        batch_env=_residual_form_env,
        doc=BackendDoc(
            summary=(
                "DeepInfer's TileLang norm with get_fp8_cast_params(), checked by "
                "DeepInfer's test_norm at the same hidden size and output form."
            ),
        ),
    )
)
