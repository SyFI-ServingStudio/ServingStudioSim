"""KV compression: save partial states, then compress, normalize, rotate and store keys."""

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

KIND = "kv_compress_store"
# Bytes of one fp8_ds_mla cache row, as this kind stores it and the gather,
# insert and decode kinds read it: 448 fp8 values, 64 bf16 rope values and 8
# scale bytes. Rust: kernel/kernels/kv_compress_store.rs FP8_DS_MLA_ROW_BYTES.
FP8_DS_MLA_ROW_BYTES = 448 + 64 * 2 + 8
# Bytes of one fp8_indexer cache row, the 128-wide indexer head the Triton
# backend stores on C4 layers: 128 fp8 values and one fp32 scale. Rust:
# kernel/kernels/kv_compress_store.rs FP8_INDEXER_ROW_BYTES.
FP8_INDEXER_ROW_BYTES = 128 + 4


@dataclass(frozen=True)
class KvCompressStoreArgs(KernelArgs):
    """Exact token topology plus the production model/cache identity."""

    row_positions: tuple[int, ...] = arg(unit="tokens", doc="Absolute position of each input row.")
    row_request_ids: tuple[int, ...] = arg(
        unit="requests", doc="Request index associated with each input row."
    )
    state_block_table_width: int = arg(
        unit="blocks", doc="Partial-state block-table entries allocated per request."
    )
    compress_ratio: int = arg(
        unit="tokens", doc="Source tokens represented by one compressed cache position."
    )
    num_kv_heads: int = arg(unit="heads", doc="KV heads in the compressed cache.")
    head_dim: int = arg(unit="elements", doc="Elements in each compressed key.")
    rope_head_dim: int = arg(unit="elements", doc="Compressed-key elements rotated by RoPE.")
    logical_block_size: int = arg(unit="tokens", doc="Source tokens in a logical cache block.")
    rms_eps: float = arg(unit="unitless", doc="Stabilizer added to the RMS variance.")
    state_dtype: DType = arg(doc="Element type of saved partial states.")
    norm_dtype: DType = arg(doc="Element type of the normalization weight.")
    cache_dtype: str = arg(doc="Packed compressed-cache format.")
    cache_layout: str = arg(doc="Ordering of cache data and scales within a block.")
    scale_format: str = arg(doc="Encoding of the compressed-key scales.")


DOC = KernelDoc(
    title="KV compression and store",
    summary="Save partial states, then compress and store keys at compression boundaries.",
    description=(
        "A compressed KV cache is built incrementally: every token saves a "
        "partial state, and at every compress_ratio-th position a window of saved "
        "states is combined with softmax weights, RMS-normalized, rotated with "
        "RoPE, quantized and stored as one compressed key. row_positions and "
        "row_request_ids give each row's position and request; a row stores a "
        "key when position + 1 is divisible by compress_ratio. The 512-element "
        "attention cache uses a CuTe DSL kernel at ratios 4 and 128; the 128-element indexer cache "
        "uses Triton. At ratio 1 there is nothing to pool: every row is normalized, rotated and "
        "stored. At ratio 2 a key is made of two rows. SGLang stores both of these, and keeps the "
        "rows that wait for their pair in a ring per request, with no block table."
    ),
    category="Attention",
    subcategory="Compressed sparse MLA",
    formula=(
        "compressed = Σwindow state_key · softmax(state_score); key = RoPE(RMSNorm(compressed))",
        "N = len(row_positions); A = number of boundary rows; "
        "W = compress_ratio·(2 if compress_ratio = 4 else 1)",
        "TFLOPS = [A·(W·head_dim·5 + head_dim·8) + N·state_width] / time",
        "GB/s = [A·W·head_dim·2·4 + A·cache_row_bytes + N·(4 + 8 + 8 + 8) "
        "+ N·(state_width·5·4 + 16)] / time",
        "SGLang: GB/s = [N·compress_ratio·head_dim·bytes(state_dtype) + A·(cache_row_bytes "
        "+ 2·head_dim)] / time; no TFLOPS",
    ),
    default_metric="memory_bandwidth_gbps",
    method=(
        f"{CUPTI_METHOD} "
        "Every launch is counted: saving the partial states, then compressing "
        "and storing the boundary rows. The 512-element C128 path takes three "
        "launches; the C4 paths take two. SGLang's calls take one, or two for a prefill at ratio 2."
    ),
    caveats=(
        "state_width is 1024 for C4 with CuTe DSL and 512 otherwise; "
        f"cache_row_bytes is {FP8_DS_MLA_ROW_BYTES} for CuTe DSL and SGLang and "
        f"{FP8_INDEXER_ROW_BYTES} for Triton.",
        "Partial states and the RoPE table are generated values, not model activations.",
    ),
    # The PyTorch correctness calculation is local to a measured runner.
    reference=None,
)


register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="vllm_cutedsl",
        runner_ref=RunnerRef(
            module_name=("profiling.runners.attention.kv_compress_store_cutedsl"),
            function_name="profile_kv_compress_store_cutedsl",
        ),
        table_name=KIND,
        args_schema=KvCompressStoreArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        # The kernel packs e4m3 with cvt.rn.satfinite.e4m3x2.f32, PTX that exists
        # only on SM89+.
        supports=BackendSupport(
            compute=frozenset({DType.BF16, DType.FP32}),
            kv=frozenset({DType.FP8_E4M3}),
            min_compute_capability=(8, 9),
        ),
        subprocess_env="vllm_env",
        doc=BackendDoc(
            summary=(
                "vLLM's save_partial_states, then the CuTe DSL "
                "SparseAttnCompressorCuteDSL, writing the 512-element FP8 "
                "attention cache."
            ),
            url="https://github.com/vllm-project/vllm/blob/main/vllm/models/deepseek_v4/nvidia/ops/sparse_attn_compress_cutedsl.py",
        ),
    )
)

register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="vllm_triton",
        runner_ref=RunnerRef(
            module_name=("profiling.runners.attention.kv_compress_store_triton"),
            function_name="profile_kv_compress_store_triton",
        ),
        table_name=KIND,
        args_schema=KvCompressStoreArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        # compress_norm_rope_store_triton stores tl.float8e4nv, which Triton lowers
        # only on SM89+.
        supports=BackendSupport(
            compute=frozenset({DType.BF16, DType.FP32}),
            kv=frozenset({DType.FP8_E4M3}),
            min_compute_capability=(8, 9),
        ),
        subprocess_env="vllm_env",
        doc=BackendDoc(
            summary=(
                "vLLM's save_partial_states, then the Triton "
                "compress_norm_rope_store_triton, writing the 128-element FP8 indexer "
                "cache."
            ),
            url="https://github.com/vllm-project/vllm/blob/main/vllm/models/deepseek_v4/common/ops/fused_compress_quant_cache.py",
        ),
    )
)

register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="sglang_decode",
        supports=BackendSupport(
            compute=frozenset({DType.BF16, DType.FP32}),
            kv=frozenset({DType.FP8_E4M3}),
        ),
        runner_ref=RunnerRef(
            module_name="profiling.runners.attention.kv_compress_store_sglang",
            function_name="profile_kv_compress_store_sglang_decode",
        ),
        table_name=KIND,
        args_schema=KvCompressStoreArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="sglang_env",
        doc=BackendDoc(
            summary=(
                "SGLang's c1_decode_norm_rope_store (ratio 1) and c2_decode_norm_rope_store (ratio "
                "2)."
            ),
            url="https://github.com/sgl-project/sglang/blob/main/python/sglang/kernels/ops/attention/dsv4/low_ratio_compress.py",
        ),
    )
)

register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="sglang_prefill",
        supports=BackendSupport(
            compute=frozenset({DType.BF16, DType.FP32}),
            kv=frozenset({DType.FP8_E4M3}),
        ),
        runner_ref=RunnerRef(
            module_name="profiling.runners.attention.kv_compress_store_sglang",
            function_name="profile_kv_compress_store_sglang_prefill",
        ),
        table_name=KIND,
        args_schema=KvCompressStoreArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="sglang_env",
        doc=BackendDoc(
            summary=(
                "SGLang's c1_decode_norm_rope_store (ratio 1) and c2_prefill_norm_rope_store "
                "(ratio 2)."
            ),
            url="https://github.com/sgl-project/sglang/blob/main/python/sglang/kernels/ops/attention/dsv4/low_ratio_compress.py",
        ),
    )
)

__all__ = ["KvCompressStoreArgs", "KIND"]
