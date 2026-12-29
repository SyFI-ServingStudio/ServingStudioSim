"""Fused per-head q/k RMSNorm, NeoX RoPE, fp8 query quant and fp8 K/V paged-cache write.

One launch takes a GQA layer's packed ``qkv`` projection output for ``num_tokens``
rows: every query and key head is RMS-normalized with its own weight and rotated
by NeoX RoPE at the row's position; queries are written as fp8 (static scale)
for an fp8 attention call, and the rotated keys with the raw values are written
as fp8 into a paged FlashAttention-layout cache (``[pages, kv_heads, page,
2 * head_dim]``, K then V) at each row's slot. It replaces q_norm, k_norm, RoPE,
the query QuantFP8 and ``reshape_and_cache_flash``.

Optional args select the shared-K/V MQA form (one KV vector per head,
used as both key and value): ``rope_dim`` rotates only the leading ``rope_dim``
elements of each head (absent = the whole head), and ``shared_kv`` writes one
vector per KV head (the normalized, partially rotated key, whose trailing
``head_dim - rope_dim`` elements are the value) into a ``[pages, kv_heads,
page, head_dim]`` cache instead of separate K and V planes; the packed input is
then ``[T, (Hq + Hkv) * head_dim]``. Absent, both keep the keys of the rows
written before they existed. Same contract otherwise (per-head RMSNorm, static
per-tensor fp8 scales), so a variant of this kind, not a new one.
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

KIND = "qk_norm_rope_fp8_kv_write"


@dataclass(frozen=True)
class QkNormRopeFp8KvWriteArgs(KernelArgs):
    num_tokens: int = arg(unit="tokens", doc="Rows of the packed qkv projection output.")
    num_qo_heads: int = arg(unit="heads", doc="Query heads per row.")
    num_kv_heads: int = arg(unit="heads", doc="Key and value heads per row.")
    head_dim: int = arg(unit="elements", doc="Elements per head.")
    page_size: int = arg(unit="tokens", doc="Tokens per KV-cache page.")
    input_dtype: DType = arg(doc="Element type of the qkv input.")
    kv_dtype: DType = arg(doc="Element type of the query output and the KV cache.")
    rope_dim: int | None = optional_arg(
        unit="elements",
        same_as="head_dim",
        doc="Leading elements of each head NeoX RoPE rotates; absent when the whole head is rotated.",
    )
    shared_kv: bool | None = optional_arg(
        absent=False,
        doc=(
            "One cached vector per KV head serves as key and value (the value is its "
            "non-rotated tail): no value plane is read or written. Absent: separate K and V."
        ),
    )


DOC = KernelDoc(
    title="Q/K norm, RoPE, fp8 query and KV cache write",
    summary=(
        "Normalize and rotate queries and keys, quantize them to fp8 and write "
        "K/V into the paged cache."
    ),
    description=(
        "Between a GQA layer's qkv projection and an fp8 attention call, one "
        "Triton launch normalizes each query and key head, applies NeoX RoPE, "
        "writes the queries as fp8 and scatters the rotated keys and the values "
        "as fp8 into the paged cache. The DFlash2 draft uses it in place of five "
        "launches."
    ),
    category="Attention",
    subcategory="MHA / GQA",
    formula=(
        "q' = fp8(RoPE(RMSNorm(q))), k' = fp8(RoPE(RMSNorm(k))), v' = fp8(v)",
        "GB/s = num_tokens · head_dim · ((Hq + 2 Hkv) · 2 + Hq + 2 Hkv) / time",
        "shared_kv: GB/s = num_tokens · head_dim · (Hq + Hkv) · 3 / time",
    ),
    default_metric="time_ms",
    method=(
        f"{CUPTI_METHOD} Before timing, the query and cache fp8 codes are "
        "compared with the incumbent sequence (native norm/RoPE/quant plus vLLM "
        "reshape_and_cache_flash): at least 90% of codes must match."
    ),
    caveats=(
        "Not bit-exact with the incumbent: about 95% of fp8 codes match, the "
        "rest differ by bf16 rounding of small values.",
        "Scales are 1.0 (the draft is unquantized).",
        "The shared-K/V form (rope_dim / shared_kv set) is an in-repo Triton kernel "
        "(runners/attention/qk_norm_rope_fp8_shared_kv.py) checked against an unfused "
        "torch reference; no serving framework ships this boundary for the model yet.",
    ),
    reference=None,
)

register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="triton",
        supports=BackendSupport(compute=frozenset({DType.BF16}), kv=frozenset({DType.FP8_E4M3})),
        runner_ref=RunnerRef(
            module_name="profiling.runners.dflash2.draft_chain",
            function_name="profile_qk_norm_rope_fp8_kv_write_triton",
        ),
        table_name=KIND,
        args_schema=QkNormRopeFp8KvWriteArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="vllm_env",
        doc=BackendDoc(
            summary=(
                "In-repo qk_norm_rope_fp8 Triton kernel (runners/dflash2/draft_chain_vendor.py): "
                "whole-head RoPE, separate K/V planes."
            )
        ),
    )
)

register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="triton_shared_kv",
        # Plain Triton (no arch-specific instructions); bf16 in, fp8 out.
        supports=BackendSupport(
            compute=frozenset({DType.BF16}),
            kv=frozenset({DType.FP8_E4M3}),
            min_compute_capability=(8, 9),
        ),
        runner_ref=RunnerRef(
            module_name="profiling.runners.attention.qk_norm_rope_fp8_shared_kv",
            function_name="profile_qk_norm_rope_fp8_kv_write_triton_shared_kv",
        ),
        table_name=KIND,
        args_schema=QkNormRopeFp8KvWriteArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        # Needs only torch + triton; the DeepInfer image also serves the
        # indexer kinds this boundary runs beside.
        subprocess_env="deepinfer_env",
        doc=BackendDoc(
            summary=(
                "In-repo Triton kernel for the shared-K/V MQA form "
                "(runners/attention/qk_norm_rope_fp8_shared_kv.py): per-head RMSNorm, NeoX "
                "RoPE on the leading rope_dim elements, fp8 query, one fp8 cache vector per "
                "KV head."
            )
        ),
    )
)

__all__ = ["KIND", "QkNormRopeFp8KvWriteArgs"]
