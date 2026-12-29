"""Time a paged, block-selected FP8 MQA call, including any split merge."""

from functools import lru_cache

from profiling.db.args import DType
from profiling.profilers.energy import Energy
from profiling.profilers.timer import Timer
from profiling.runners.exceptions import KernelLaunchFailed, OOMError, ProfilerNotImplemented
from profiling.runners.metrics import ComputeMetrics


def make_umma_launch(args, page):
    """Choose the orientation by geometry, not a fitted timing switch."""
    q = args[0]
    if q.shape[1] == 16:
        from profiling.runners.attention.sparse_shared_kv_pipeline import make_launch

        # All selected physical page IDs are prefetched by one warp. Keep one
        # warp's token reduction local to its heads (no inter-warp softmax).
        return make_launch(args, page, perpage=True, width=q.shape[-1], swiz=128, lookup=2, soft=3)
    from profiling.runners.attention.sparse_shared_kv_ping import make_launch

    return make_launch(args, page, normal=True)


def _logical_bytes(tokens, num_rows, num_q_heads, qk_dim, v_dim):
    """Each selected FP8 KV token once, however many rows select it, plus the
    FP8 queries and bf16 outputs."""
    return tokens * qk_dim + num_rows * num_q_heads * (qk_dim + 2 * v_dim)


def moved_bytes(*, backend, num_rows, num_q_heads, qk_dim, v_dim, **args):
    """The bytes a stored row's call moves, from its args alone."""
    tokens = _tokens(
        num_rows,
        args["context_len"],
        qk_dim,
        args["block_size"],
        args["top_k_blocks"],
        args["rows_per_request"],
    )
    return _logical_bytes(tokens, num_rows, num_q_heads, qk_dim, v_dim)


@lru_cache(maxsize=64)
def _tokens(num_rows, context_len, qk_dim, block_size, top_k_blocks, rows_per_request):
    """Distinct selected tokens, which the backend and head count do not change."""
    import torch

    from profiling.runners.attention.sparse_shared_kv_inputs import select_blocks, tokens_read

    selection = select_blocks(
        num_rows, context_len, qk_dim, block_size, top_k_blocks, rows_per_request
    )
    return tokens_read(*map(torch.from_numpy, selection), block_size)[1]


def _profile(
    backend,
    num_rows,
    context_len,
    num_q_heads,
    qk_dim,
    rope_dim,
    v_dim,
    block_size,
    top_k_blocks,
    rows_per_request,
    q_dtype,
    kv_dtype,
):
    if DType(q_dtype) != DType.FP8_E4M3 or DType(kv_dtype) != DType.FP8_E4M3:
        raise ProfilerNotImplemented("requires unscaled FP8 E4M3 queries and cache")
    if (
        min(num_rows, context_len, num_q_heads, block_size, top_k_blocks) < 1
        or rows_per_request < 0
    ):
        raise ValueError("invalid sparse attention geometry")
    if (
        (qk_dim, rope_dim, v_dim) != (256, 64, 192)
        or num_q_heads not in (16, 128)
        or block_size != 16
    ):
        raise ProfilerNotImplemented(
            "verified geometry: 16 or 128 heads, QK256/rope64/V192, block 16"
        )
    if backend == "msa2_official_q8kv8" and (num_q_heads != 128 or top_k_blocks > 128):
        raise ProfilerNotImplemented(
            "the official MSA v2 wrapper runs 128 heads and top-128 or fewer"
        )
    import torch

    from profiling.runners.attention.sparse_shared_kv_inputs import make_inputs, tokens_read
    from profiling.runners.attention.sparse_shared_kv_oracle import check_output, reference_rows

    try:
        args = make_inputs(
            num_rows,
            context_len,
            num_q_heads,
            qk_dim,
            v_dim,
            block_size,
            top_k_blocks,
            rows_per_request,
        )
        q, cache, blocks, table, req, pos, out = args
        if backend == "triton":
            from profiling.runners.attention.sparse_shared_kv_triton import make_launch

            launch = make_launch(args, block_size)
        elif backend == "fa4_paged_prefill":
            from profiling.runners.attention.sparse_shared_kv_fa4 import make_launch

            launch = make_launch(args, block_size)
        elif backend == "sm100_paged_umma":
            launch = make_umma_launch(args, block_size)
        elif backend == "cute_paged_decode":
            from profiling.runners.attention.sparse_shared_kv_cute_decode import make_launch

            launch = make_launch(args, block_size)
        elif backend == "gluon_paged_tcgen05":
            from profiling.runners.attention.sparse_shared_kv_gluon import make_launch

            launch = make_launch(args, block_size)
        elif backend == "msa2_official_q8kv8":
            from profiling.runners.attention.sparse_shared_kv_msa2 import make_launch

            launch = make_launch(args, block_size)
        elif backend == "split_decode":
            from profiling.runners.attention.sparse_shared_kv_decode import make_launch

            launch = make_launch(args, block_size)
        else:
            from profiling.runners.attention.sparse_shared_kv_tilelang import compile_kernel

            kernel = compile_kernel(num_q_heads, qk_dim, v_dim, block_size, blocks.shape[-1])

            def launch():
                return kernel(*args)

        launch()
        idx = sorted({0, num_rows // 2, num_rows - 1})
        precision = torch.get_float32_matmul_precision()
        try:
            torch.set_float32_matmul_precision("highest")
            expected = reference_rows(args, block_size, idx)
        finally:
            torch.set_float32_matmul_precision(precision)
        check_output(out[idx], expected, require_signal=True)
        flush_bytes = max(256 << 20, 2 * torch.cuda.get_device_properties(q.device).L2_cache_size)
        # The official wrapper chains PDL kernels (preprocess, then the decode or
        # prefill kernel), whose CUPTI intervals overlap: time their union.
        time_ms = Timer.cupti(
            launch,
            warmup=3,
            clear_l2_bytes=flush_bytes,
            interval_union=backend == "msa2_official_q8kv8",
        )
        energy = Energy.perf(launch, warmup=3, per_iter_time_ms=time_ms)
        pairs, tokens = tokens_read(blocks, table, req, pos, block_size)
    except torch.OutOfMemoryError as exc:
        raise OOMError("sparse shared-vector attention ran out of CUDA memory") from exc
    except Exception as exc:
        raise KernelLaunchFailed(f"sparse shared-vector attention: {exc}") from exc

    flops = 2 * pairs * num_q_heads * (qk_dim + v_dim)
    nbytes = _logical_bytes(tokens, num_rows, num_q_heads, qk_dim, v_dim)
    return ComputeMetrics(
        time_ms=time_ms,
        tflops=flops / (1e9 * time_ms),
        memory_bandwidth_gbps=nbytes / (1e6 * time_ms),
        energy_j=energy,
    )


def profile_triton(**kwargs):
    return _profile("triton", **kwargs)


def profile_tilelang(**kwargs):
    return _profile("tilelang", **kwargs)


def profile_split_decode(**kwargs):
    return _profile("split_decode", **kwargs)


def profile_sm100_paged_umma(**kwargs):
    return _profile("sm100_paged_umma", **kwargs)


def profile_cute_paged_decode(**kwargs):
    return _profile("cute_paged_decode", **kwargs)


def profile_gluon_paged_tcgen05(**kwargs):
    return _profile("gluon_paged_tcgen05", **kwargs)


def profile_fa4_paged_prefill(**kwargs):
    return _profile("fa4_paged_prefill", **kwargs)


def profile_msa2_official_q8kv8(**kwargs):
    return _profile("msa2_official_q8kv8", **kwargs)
