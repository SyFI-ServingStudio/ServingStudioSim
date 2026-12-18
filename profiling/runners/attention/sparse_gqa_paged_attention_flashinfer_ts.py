"""Profile vLLM's FlashInfer sparse GQA prefill (``qsa_sparse_paged_prefill``).

On SM100 with a BF16 or FP8 cache, vLLM sends a step's prefill rows to
FlashInfer's ``QTokenKvBlockSparsePagedTSWrapper`` instead of the Triton
split-K kernel (``models/qwen4_exp/nvidia/qsa.py`` ``Qwen4ExpQSAImpl.forward``;
``ops/qsa_flashinfer.py``). One public call is three launches: a Triton kernel
that zeroes the open group's unwritten cache slots, the TS attention kernel,
and a Triton sigmoid-gate multiply. All three are timed. The wrapper's host
``plan()``, which vLLM repeats per layer per step, is not GPU time and is not
counted.

Every row sees about ``context_len`` tokens, as in the Triton runner's prefill
table and the sim's per-row context. The kernel packs up to ``GROUP_SIZE``
rows of one request into a route and treats them as consecutive positions, so
rows that repeat one position read the wrong groups whenever the selection is
not saturated. The rows are therefore split into requests of one route each:
``min(GROUP_SIZE, context_len)`` consecutive positions ending at
``context_len - 1``, each row selecting ``min((p + 1) // ratio, block_topk)``
random completed groups below its own position. All requests share one
prefix's pages, as the routes of one real prefill chunk do.

The kernel's metadata pass silently gives ``seq_len = 0`` to any multi-row route
whose positions are not strictly consecutive, and the launch then writes all
zeros in a few microseconds. A small reference (``max|expected|`` below the
tolerance, as at ``context_len`` >= ~1500) would let that pass an elementwise
check, so ``_check_output`` also rejects any all-zero output row and bounds the
relative error ``||out - expected|| / ||expected||``. A failure raises, so the
profiler records no row.
"""

from __future__ import annotations

import math
from typing import Any

from profiling.db.args import DType
from profiling.profilers.energy import Energy
from profiling.profilers.timer import Timer
from profiling.runners.attention.sparse_gqa_paged_attention_vllm_triton import (
    _launch_table_flag,
    _packed_tokens,
    _validate,
)
from profiling.runners.exceptions import KernelLaunchFailed, OOMError, ProfilerNotImplemented
from profiling.runners.metrics import ComputeMetrics

_BACKEND = "sparse_gqa_paged_attention:flashinfer_ts"
_PAGE_SIZE = 1024
_POOL_BYTES = 4 * 1024**3
_CHECK_ROWS = 3
_ROW_CHUNK = 1024
# Bounds on ||out - expected|| / ||expected|| over the checked rows.
_REL_TOL_FP8 = 5e-2
_REL_TOL_BF16 = 1e-2


def _check_output(torch: Any, out: Any, expected: Any, check_rows: list[int], is_fp8: bool) -> None:
    """Raise unless ``out`` matches ``expected`` on ``check_rows`` and no row is dead.

    ``out`` holds every row; ``expected`` the reference for ``check_rows``.
    """
    dead = (~out.flatten(1).any(dim=1)).nonzero().flatten()
    if dead.numel():
        raise AssertionError(
            f"{dead.numel()} of {out.shape[0]} output rows are all zero "
            f"(first: {dead[:4].tolist()}): the kernel skipped their route"
        )
    got = out[check_rows].float()
    want = expected.float()
    want_norm = float(want.norm())
    if not want_norm:
        raise AssertionError("reference output is all zero; the check cannot tell a no-op")
    rel = float((got - want).norm()) / want_norm
    rel_tol = _REL_TOL_FP8 if is_fp8 else _REL_TOL_BF16
    if not rel <= rel_tol:
        raise AssertionError(f"relative error {rel:.3g} exceeds {rel_tol:g}")
    # FlashInfer's FP8 path also rounds the softmax weights to e4m3 before the
    # PV product, so a few outputs land up to ~0.065 off the reference; a
    # wrong selection or row mapping misses by 0.1 to 1.8.
    tol = 8e-2 if is_fp8 else 3e-2
    torch.testing.assert_close(got, want, rtol=tol, atol=tol)


def _prefill_rows(
    torch: Any,
    num_rows: int,
    context_len: int,
    rows_per_request: int,
    block_topk: int,
    compress_ratio: int,
    device: Any,
    generator: Any,
) -> tuple[Any, Any, Any, int]:
    """Return ``(blocks, positions, token_to_req, num_requests)``.

    Rows fill requests of ``rows_per_request`` from the end, each request's rows
    ending at position ``context_len - 1``; the first request may be partial.
    """
    from_end = torch.arange(num_rows - 1, -1, -1, device=device)
    num_requests = math.ceil(num_rows / rows_per_request)
    positions = context_len - 1 - from_end % rows_per_request
    token_to_req = (num_requests - 1 - from_end // rows_per_request).to(torch.int32)
    visible = (positions + 1) // compress_ratio
    blocks = torch.full((num_rows, block_topk), -1, dtype=torch.int32, device=device)
    width = min(context_len // compress_ratio, block_topk)
    if width:
        columns = torch.arange(block_topk, device=device)
        for start in range(0, num_rows, _ROW_CHUNK):
            stop = min(start + _ROW_CHUNK, num_rows)
            seen = visible[start:stop, None]
            scores = torch.rand(
                (stop - start, context_len // compress_ratio), device=device, generator=generator
            )
            scores.masked_fill_(torch.arange(scores.shape[1], device=device) >= seen, -1.0)
            picked = scores.topk(width, dim=1).indices.to(torch.int32)
            chunk = blocks[start:stop]
            chunk[:, :width] = picked
            chunk.masked_fill_(columns[None, :] >= torch.clamp(seen, max=block_topk), -1)
            del scores, picked
    return blocks, positions, token_to_req, num_requests


def profile_sparse_gqa_paged_attention_flashinfer_ts(
    num_rows: int,
    context_len: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    token_topk: int,
    compress_ratio: int,
    q_dtype: Any,
    kv_dtype: Any,
    prefill_config: bool,
) -> ComputeMetrics:
    _, kv_dtype = _validate(
        num_rows,
        context_len,
        num_q_heads,
        num_kv_heads,
        head_dim,
        token_topk,
        compress_ratio,
        q_dtype,
        kv_dtype,
    )
    if not _launch_table_flag(prefill_config):
        raise ProfilerNotImplemented(f"{_BACKEND} runs prefill rows only")
    try:
        import torch
        from flashinfer.attention.prims_ts import make_q_token_kv_block_sparse_qo_indptr
        from vllm.models.qwen4_exp.nvidia.ops.qsa_flashinfer import (
            GROUP_SIZE,
            get_workspace_size,
            is_flashinfer_qsa_supported,
            qsa_sparse_paged_prefill,
        )
    except ImportError as exc:
        raise ProfilerNotImplemented(f"{_BACKEND} requires vLLM with FlashInfer QSA") from exc

    from profiling.runners.attention.sparse_gqa_paged_attention_reference import (
        sparse_gqa_paged_attention_reference,
    )

    is_fp8 = kv_dtype is DType.FP8_E4M3
    # An FP8 cache is uint8 storage, as vLLM allocates it.
    storage_dtype = torch.uint8 if is_fp8 else torch.bfloat16
    if not is_flashinfer_qsa_supported(
        storage_dtype,
        compress_ratio,
        token_topk // compress_ratio,
        head_dim,
        num_q_heads,
        num_kv_heads,
    ):
        raise ProfilerNotImplemented(f"{_BACKEND} does not support this geometry or device")
    try:
        device = torch.device("cuda", torch.cuda.current_device())
        generator = torch.Generator(device=device).manual_seed(0)
        kv_bytes = 1 if is_fp8 else 2
        page_bytes = num_kv_heads * _PAGE_SIZE * 2 * head_dim * kv_bytes
        pages = math.ceil(context_len / _PAGE_SIZE)
        blocks, positions, token_to_req, num_requests = _prefill_rows(
            torch,
            num_rows,
            context_len,
            min(GROUP_SIZE, context_len),
            token_topk // compress_ratio,
            compress_ratio,
            device,
            generator,
        )
        pool = max(_POOL_BYTES // page_bytes, pages)
        shape = (pool, num_kv_heads, _PAGE_SIZE, 2 * head_dim)
        if is_fp8:
            # e4m3 bytes with magnitude below 2 and a random sign.
            cache = torch.randint(
                0, 0x40, shape, dtype=torch.uint8, device=device, generator=generator
            )
            cache |= (
                torch.randint(0, 2, shape, dtype=torch.uint8, device=device, generator=generator)
                << 7
            )
        else:
            cache = torch.randn(shape, dtype=torch.bfloat16, device=device, generator=generator)
        base = int(torch.randint(0, pool - pages + 1, (1,), device=device, generator=generator))
        block_table = (
            torch.arange(base, base + pages, dtype=torch.int32, device=device)
            .unsqueeze(0)
            .expand(num_requests, pages)
            .contiguous()
        )
        seq_lens = torch.full((num_requests,), context_len, dtype=torch.int32, device=device)
        rows_per_request = torch.bincount(token_to_req.cpu().long(), minlength=num_requests)
        query_start_loc = torch.zeros(num_requests + 1, dtype=torch.int32)
        query_start_loc[1:] = rows_per_request.cumsum(0)
        q = torch.randn(
            (num_rows, num_q_heads, head_dim),
            dtype=torch.bfloat16,
            device=device,
            generator=generator,
        )
        if is_fp8:
            q = q.to(torch.float8_e4m3fn)
        gate = torch.randn(
            (num_rows, num_q_heads, head_dim),
            dtype=torch.bfloat16,
            device=device,
            generator=generator,
        )
        out = torch.empty_like(q, dtype=torch.bfloat16)
        qo_indptr = make_q_token_kv_block_sparse_qo_indptr(
            query_start_loc, num_rows, group_size=GROUP_SIZE, device="cpu"
        ).to(device)
        max_seq_len_kv = pages * _PAGE_SIZE
        workspace_size = get_workspace_size(
            num_rows,
            num_requests,
            num_q_heads,
            num_kv_heads,
            head_dim,
            _PAGE_SIZE,
            max_seq_len_kv,
            compress_ratio,
            token_topk // compress_ratio,
            storage_dtype,
            device,
        )

        def launch() -> None:
            qsa_sparse_paged_prefill(
                q,
                cache,
                block_table,
                0,
                seq_lens,
                blocks,
                token_to_req,
                positions,
                qo_indptr,
                compress_ratio,
                max_seq_len_kv,
                workspace_size,
                1.0 / math.sqrt(head_dim),
                gate,
                out,
            )

        launch()
        torch.cuda.synchronize()
        key_cache, value_cache = cache.transpose(1, 2).split(head_dim, dim=-1)
        if is_fp8:
            key_cache = key_cache.view(torch.float8_e4m3fn)
            value_cache = value_cache.view(torch.float8_e4m3fn)
        check_rows = sorted({0, num_rows // 2, num_rows - 1})[:_CHECK_ROWS]
        expected = torch.cat(
            [
                sparse_gqa_paged_attention_reference(
                    torch,
                    q.view(torch.uint8)[[row]].view(q.dtype),
                    key_cache,
                    value_cache,
                    _packed_tokens(torch, blocks[[row]], int(positions[row]) + 1, compress_ratio),
                    block_table,
                    token_to_req[[row]],
                    gate[[row]].flatten(1),
                    [0],
                )
                for row in check_rows
            ]
        )
        _check_output(torch, out, expected, check_rows, is_fp8)

        time_ms = Timer.cupti(launch, warmup=3, kernel_name=None)
        energy_j = Energy.perf(launch, warmup=3, per_iter_time_ms=time_ms)
    except torch.OutOfMemoryError as exc:
        raise OOMError(f"{_BACKEND} ran out of CUDA memory") from exc
    except (ProfilerNotImplemented, ValueError):
        raise
    except Exception as exc:
        raise KernelLaunchFailed(f"{_BACKEND} failed: {exc}") from exc

    # Mean tokens a row attends: its selected groups plus its open tail.
    attended = (
        int((blocks >= 0).sum()) * compress_ratio + int(((positions + 1) % compress_ratio).sum())
    ) / num_rows
    seconds = time_ms / 1000.0
    flops = 4 * num_rows * num_q_heads * head_dim * attended
    kv_traffic = num_rows * attended * num_kv_heads * 2 * head_dim * (1 if is_fp8 else 2)
    return ComputeMetrics(
        time_ms=float(time_ms),
        tflops=float(flops / seconds / 1e12),
        memory_bandwidth_gbps=float(kv_traffic / seconds / 1e9),
        energy_j=float(energy_j),
    )


__all__ = ["profile_sparse_gqa_paged_attention_flashinfer_ts"]
