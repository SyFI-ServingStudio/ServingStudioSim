"""Paged KV-cache append kernel kind.

``kv_cache_append`` writes the newly produced K/V rows for ``num_tokens`` into
the paged cache slots selected by ``slot_mapping``.  The semantic operation is
framework-independent; the ``vllm_cuda`` backend wraps vLLM's
``reshape_and_cache_flash_kernel`` (separate K and V caches of one head size),
``vllm_cuda_packed_kv`` the same kernel over the two halves of one packed cache,
``vllm_triton_diffkv`` wraps vLLM's ``triton_reshape_and_cache_flash_diffkv``
(K and V packed into one cache, key head size ``head_dim`` and value head size
``head_dim_v``), and ``torch`` is the small executable reference used to
validate the write contract.

The runtime sweep axis is ``num_tokens``.  KV-head count, key and value head
sizes, page size, input/cache dtypes, physical cache layout, and scale
granularity are static kernel identity because each can select a different
implementation branch.  ``head_dim_v`` is optional: absent means symmetric
K/V (equal to ``head_dim``), so symmetric rows keep the keys they had before
the field existed and only asymmetric rows carry it.
"""

from __future__ import annotations

from profiling.db.args import DType, KvCacheAppendArgs
from profiling.db.doc import BackendDoc, KernelDoc
from profiling.db.outlier import BatchOutlierPolicy
from profiling.db.registry import (
    BackendSupport,
    KernelProfilerSpec,
    MetricFamily,
    RunnerRef,
    register,
)

KIND: str = "kv_cache_append"
_RUNNER_MODULE = "profiling.runners.attention.kv_cache_append"

DOC = KernelDoc(
    title="Paged KV cache append",
    summary=("Write the keys and values of new tokens into their slots in a paged KV cache."),
    description=(
        "After the K and V projections, each new token's key and value are "
        "stored in the paged cache for later attention. A slot mapping names "
        "one cache slot per token, and block_size is the tokens per page. The "
        "measurement writes num_tokens tokens into distinct random slots of a "
        "cache with at least 256 pages. Keys have head_dim elements per head and "
        "values head_dim_v, which is left out when the two are equal."
    ),
    category="Attention",
    subcategory="MHA / GQA",
    formula=(
        "key_cache[slot[t]] ← key[t], value_cache[slot[t]] ← value[t], for each new token t",
        "GB/s = [num_tokens · num_kv_heads · (head_dim + head_dim_v) · (bytes(input_dtype)"
        " + bytes(kv_dtype)) + 8 · num_tokens] / time",
    ),
    default_metric="memory_bandwidth_gbps",
    method=(
        "vllm_cuda: GPU kernel time from CUPTI, averaged over repeated launches"
        " of reshape_and_cache_flash_kernel after five warm-ups, with the L2 "
        "cache flushed before each launch. vllm_cuda_packed_kv: the same, after one "
        "checked write. vllm_triton_diffkv: the same for the "
        "Triton reshape_and_cache_kernel_flash_diffkv, after one checked write. "
        "torch: the same over both of its launches."
    ),
    caveats=(
        "The torch backend only covers matching input and cache dtypes with one scale per tensor.",
        "vllm_cuda and vllm_cuda_packed_kv use K and V scales of 1.",
        "vllm_cuda writes K and V into separate halves of a page, so with the NHD layout "
        "the heads of a row are contiguous and the kernel copies the row as one run. An "
        "engine whose cache is [num_blocks, block_size, num_kv_heads, 2 * head_dim] runs "
        "the kernel's per-head branch: vllm_cuda_packed_kv.",
        "vllm_cuda and vllm_cuda_packed_kv need head_dim_v == head_dim; "
        "vllm_triton_diffkv writes one packed "
        "[num_blocks, block_size, num_kv_heads, head_dim + head_dim_v] cache.",
        "GB/s counts the K and V reads and writes and the int64 slot map, not the scales.",
        "80 H200 vllm_cuda rows that no deployment reads are of an earlier timer and may read "
        "low: 12 others of that age, measured again, came out 3% lower to 43% higher, median "
        "15% higher.",
        "319 B200 rows of vllm_cuda that deployments read keep the times of an earlier timer. "
        "116 pairs of an old and a new time in the same ranges of duration differ by at most "
        "2.1% in a range's median; the largest single difference is 14%.",
    ),
    # The torch backend is the PyTorch reference; it lives in the runner module.
    reference=None,
)


register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="torch",
        # First-pass registry support is the BF16 alignment path. Keeping this
        # narrow avoids claiming unsupported cross-products on BackendSupport's
        # independent compute/KV axes (e.g. bf16 input + fp16 cache).
        supports=BackendSupport(
            compute=frozenset({DType.BF16}),
            kv=frozenset({DType.BF16}),
        ),
        runner_ref=RunnerRef(
            module_name=_RUNNER_MODULE,
            function_name="profile_kv_cache_append_torch",
        ),
        table_name=KIND,
        args_schema=KvCacheAppendArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        doc=BackendDoc(summary="PyTorch indexed assignment writes K and V in two launches."),
    )
)

register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="vllm_cuda",
        supports=BackendSupport(
            compute=frozenset({DType.BF16}),
            kv=frozenset({DType.BF16, DType.FP8_E4M3}),
        ),
        runner_ref=RunnerRef(
            module_name=_RUNNER_MODULE,
            function_name="profile_kv_cache_append_vllm_cuda",
        ),
        table_name=KIND,
        args_schema=KvCacheAppendArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="vllm_env",
        doc=BackendDoc(
            summary=(
                "vLLM's reshape_and_cache_flash CUDA kernel writes both K and V to mapped slots."
            ),
            url="https://github.com/vllm-project/vllm/blob/main/csrc/libtorch_stable/cache_kernels.cu",
        ),
    )
)

register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="vllm_cuda_packed_kv",
        supports=BackendSupport(
            compute=frozenset({DType.BF16}),
            kv=frozenset({DType.BF16, DType.FP8_E4M3}),
        ),
        runner_ref=RunnerRef(
            module_name=_RUNNER_MODULE,
            function_name="profile_kv_cache_append_vllm_cuda_packed_kv",
        ),
        table_name=KIND,
        args_schema=KvCacheAppendArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="vllm_env",
        doc=BackendDoc(
            summary=(
                "vLLM's reshape_and_cache_flash CUDA kernel over one cache whose last "
                "dimension holds K then V, as FlashAttentionImpl.do_kv_cache_update calls it."
            ),
            url="https://github.com/vllm-project/vllm/blob/v0.36.0/csrc/cache_kernels.cu",
        ),
    )
)

register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="vllm_triton_diffkv",
        # Source: vllm/v1/attention/ops/triton_reshape_and_cache_flash.py in the
        # alignment vLLM checkout. A plain Triton store kernel with no
        # architecture-specific path, so no compute-capability gate. Its fp8
        # cache path is not measured or claimed yet.
        supports=BackendSupport(
            compute=frozenset({DType.BF16}),
            kv=frozenset({DType.BF16}),
        ),
        runner_ref=RunnerRef(
            module_name=_RUNNER_MODULE,
            function_name="profile_kv_cache_append_vllm_triton_diffkv",
        ),
        table_name=KIND,
        args_schema=KvCacheAppendArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="vllm_env",
        doc=BackendDoc(
            summary=(
                "vLLM's Triton diffkv kernel writes K and V, of their own head sizes, "
                "into one packed cache in a single launch."
            ),
            url="https://github.com/vllm-project/vllm/blob/main/vllm/v1/attention/ops/triton_reshape_and_cache_flash.py",
        ),
    )
)
