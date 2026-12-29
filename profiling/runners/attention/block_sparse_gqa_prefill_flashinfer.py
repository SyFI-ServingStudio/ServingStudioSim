"""Profile FlashInfer's grouped block-sparse GQA prefill as vLLM calls it.

Calls ``qsa_sparse_paged_prefill`` (vLLM v0.36.0
``models/qwen4_exp/nvidia/ops/qsa_flashinfer.py``) with the metadata of
``Qwen4ExpQSANvidiaMetadataBuilder.build``: the row routes come from FlashInfer's
own ``make_q_token_kv_block_sparse_qo_indptr`` and the workspace has the size
vLLM reserves.
"""

from __future__ import annotations

import io
import lzma
from functools import cache
from pathlib import Path
from typing import Any

from profiling.db.args import DType
from profiling.profilers.energy import Energy
from profiling.profilers.timer import Timer
from profiling.runners.attention.sparse_selection import packed_token_ids, selected_tokens
from profiling.runners.exceptions import KernelLaunchFailed, OOMError, ProfilerNotImplemented
from profiling.runners.metrics import ComputeMetrics

_BACKEND = "block_sparse_gqa_prefill:flashinfer_prims_ts"
# As in sparse_gqa_paged_attention: not part of the key, on scattered pages of a
# pool far larger than L2.
_PAGE_SIZE = 1024
_POOL_BYTES = 4 * 1024**3
_SELECTION_FILE = Path(__file__).with_name("block_sparse_gqa_prefill_selection.npz.xz")
_RECORDED_TOPK_AND_BLOCK = (512, 4)


@cache
def _recording() -> dict[int, Any]:
    """First position -> ``[rows, blocks / 8]`` packed bits, a set bit per selected block."""
    import numpy as np

    with lzma.open(_SELECTION_FILE) as file:
        arrays = np.load(io.BytesIO(file.read()))
    return {int(first): arrays[first] for first in arrays.files}


def recorded_block_selection(torch: Any, positions: Any, block_topk: int, block_size: int) -> Any:
    """``[rows, block_topk]`` int32 block ids, ascending, ``-1`` padded, of rows at ``positions``.

    The kernel's time follows how many blocks the rows of a group share, so the
    ids are those a served model's indexer selected on a real prompt, recorded at
    512 blocks of 4 tokens. A row's selection depends on the tokens before it
    only, so one prompt gives the rows of every shorter context. A row that has
    no more complete blocks than ``block_topk`` selects them all.
    """
    import numpy as np

    wanted = positions.cpu().numpy()
    ids = np.full((len(wanted), block_topk), -1, dtype=np.int32)
    complete = (wanted + 1) // block_size
    whole = complete <= block_topk
    every_block = np.arange(block_topk, dtype=np.int32)
    ids[whole] = np.where(every_block < complete[whole, None], every_block, -1)
    if whole.all():
        return torch.from_numpy(ids).to(positions.device)
    if (block_topk, block_size) != _RECORDED_TOPK_AND_BLOCK:
        raise ProfilerNotImplemented(
            f"{_BACKEND}: selections are recorded for (block_topk, block_size) = "
            f"{_RECORDED_TOPK_AND_BLOCK}, not {(block_topk, block_size)}"
        )
    found = whole.copy()
    for first, packed in _recording().items():
        rows = np.nonzero(~whole & (wanted >= first) & (wanted < first + len(packed)))[0]
        selected = np.unpackbits(packed[wanted[rows] - first], axis=1).astype(bool)
        ids[rows] = np.nonzero(selected)[1].reshape(len(rows), block_topk)
        found[rows] = True
    if not found.all():
        raise ProfilerNotImplemented(
            f"{_BACKEND}: no selection is recorded at position {int(wanted[~found][0])}"
        )
    return torch.from_numpy(ids).to(positions.device)


def request_rows(num_rows: int, context_len: int) -> list[tuple[int, int]]:
    """``(first position, rows)`` of each request: the last rows of one prompt, or
    whole prompts of ``context_len`` tokens, the last one cut short."""
    if num_rows <= context_len:
        return [(context_len - num_rows, num_rows)]
    return [(0, min(context_len, num_rows - start)) for start in range(0, num_rows, context_len)]


def profile_block_sparse_gqa_prefill_flashinfer_prims_ts(
    num_rows: int,
    context_len: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    block_topk: int,
    block_size: int,
    group_size: int,
    q_dtype: Any,
    kv_dtype: Any,
) -> ComputeMetrics:
    for name, value in (
        ("num_rows", num_rows),
        ("context_len", context_len),
        ("num_q_heads", num_q_heads),
        ("num_kv_heads", num_kv_heads),
        ("head_dim", head_dim),
        ("block_topk", block_topk),
        ("block_size", block_size),
        ("group_size", group_size),
    ):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive int, got {value!r}")
    if num_q_heads % num_kv_heads:
        raise ValueError("num_q_heads must be a multiple of num_kv_heads")
    q_dtype, kv_dtype = DType.from_value(q_dtype), DType.from_value(kv_dtype)
    if q_dtype is not kv_dtype or kv_dtype not in (DType.BF16, DType.FP8_E4M3):
        raise ProfilerNotImplemented(f"{_BACKEND} needs queries of the cache's bf16 or fp8")
    try:
        import torch
        from flashinfer.attention.prims_ts import make_q_token_kv_block_sparse_qo_indptr
        from vllm.models.qwen4_exp.nvidia.ops import qsa_flashinfer
    except ImportError as exc:
        raise ProfilerNotImplemented(f"{_BACKEND} requires vLLM and FlashInfer") from exc
    if group_size != qsa_flashinfer.GROUP_SIZE:
        raise ProfilerNotImplemented(
            f"{_BACKEND} groups {qsa_flashinfer.GROUP_SIZE} rows, got {group_size}"
        )

    from profiling.runners.attention.sparse_gqa_paged_attention_reference import (
        sparse_gqa_paged_attention_reference,
    )

    is_fp8 = kv_dtype is DType.FP8_E4M3
    try:
        device = torch.device("cuda", torch.cuda.current_device())
        generator = torch.Generator(device=device).manual_seed(0)
        # An FP8 cache is uint8 storage holding e4m3 bytes, as vLLM allocates it.
        cache_dtype = torch.uint8 if is_fp8 else torch.bfloat16
        if not qsa_flashinfer.is_flashinfer_qsa_supported(
            cache_dtype, block_size, block_topk, head_dim, num_q_heads, num_kv_heads
        ):
            raise ProfilerNotImplemented(f"{_BACKEND} does not support this geometry or device")

        requests = request_rows(num_rows, context_len)
        positions = torch.cat(
            [torch.arange(first, first + rows, device=device) for first, rows in requests]
        )
        blocks = recorded_block_selection(torch, positions, block_topk, block_size)

        def randn(*shape: int) -> Any:
            return torch.randn(shape, dtype=torch.bfloat16, device=device, generator=generator)

        pages_per_request = -(-context_len // _PAGE_SIZE)
        page_bytes = num_kv_heads * _PAGE_SIZE * 2 * head_dim * (1 if is_fp8 else 2)
        pool = max(_POOL_BYTES // page_bytes, len(requests) * pages_per_request)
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
            cache = randn(*shape)
        # Distinct pages: the call zeroes the tail block of every request in place.
        block_table = torch.randperm(pool, device=device, generator=generator)[
            : len(requests) * pages_per_request
        ]
        block_table = block_table.view(len(requests), pages_per_request).to(torch.int32)
        row_counts = torch.tensor([rows for _, rows in requests], device=device)
        token_to_req = torch.repeat_interleave(
            torch.arange(len(requests), dtype=torch.int32, device=device), row_counts
        )
        seq_lens = torch.tensor(
            [first + rows for first, rows in requests], dtype=torch.int32, device=device
        )
        query_start_loc = torch.zeros(len(requests) + 1, dtype=torch.int32)
        query_start_loc[1:] = row_counts.cumsum(0).cpu()
        qo_indptr = make_q_token_kv_block_sparse_qo_indptr(
            query_start_loc, num_rows, group_size=group_size, device="cpu"
        ).to(device)
        max_seq_len = pages_per_request * _PAGE_SIZE
        workspace_size = qsa_flashinfer.get_workspace_size(
            num_rows,
            len(requests),
            num_q_heads,
            num_kv_heads,
            head_dim,
            _PAGE_SIZE,
            max_seq_len,
            block_size,
            block_topk,
            cache_dtype,
            device,
        )
        q = randn(num_rows, num_q_heads, head_dim)
        gate = randn(num_rows, num_q_heads, head_dim)
        if is_fp8:
            q = q.to(torch.float8_e4m3fn)
        out = torch.empty_like(gate)

        def launch() -> None:
            qsa_flashinfer.qsa_sparse_paged_prefill(
                q,
                cache,
                block_table,
                0,
                seq_lens,
                blocks,
                token_to_req,
                positions,
                qo_indptr,
                block_size,
                max_seq_len,
                workspace_size,
                head_dim**-0.5,
                gate,
                out,
            )

        launch()
        torch.cuda.synchronize()
        keys_and_values = cache.view(torch.float8_e4m3fn) if is_fp8 else cache
        key_cache, value_cache = keys_and_values.transpose(1, 2).split(head_dim, dim=-1)
        check_rows = sorted({0, num_rows // 2, num_rows - 1})
        expected = sparse_gqa_paged_attention_reference(
            torch,
            q[check_rows],
            key_cache,
            value_cache,
            packed_token_ids(torch, blocks[check_rows], positions[check_rows], block_size),
            block_table,
            token_to_req[check_rows],
            gate[check_rows],
            list(range(len(check_rows))),
        )
        torch.testing.assert_close(out[check_rows], expected, rtol=3e-2, atol=3e-2)

        time_ms = Timer.cupti(launch, warmup=3, kernel_name=None)
        energy_j = Energy.perf(launch, warmup=3, per_iter_time_ms=time_ms)
    except torch.OutOfMemoryError as exc:
        raise OOMError(f"{_BACKEND} ran out of CUDA memory") from exc
    except (ProfilerNotImplemented, ValueError):
        raise
    except Exception as exc:
        raise KernelLaunchFailed(f"{_BACKEND} failed: {exc}") from exc

    attended = sum(
        selected_tokens(position + 1, block_topk * block_size, block_size)
        for first, rows in requests
        for position in range(first, first + rows)
    )
    seconds = time_ms / 1000.0
    kv_traffic = attended * num_kv_heads * 2 * head_dim * (1 if is_fp8 else 2)
    return ComputeMetrics(
        time_ms=float(time_ms),
        tflops=float(4 * num_q_heads * head_dim * attended / seconds / 1e12),
        memory_bandwidth_gbps=float(kv_traffic / seconds / 1e9),
        energy_j=float(energy_j),
    )


__all__ = ["profile_block_sparse_gqa_prefill_flashinfer_prims_ts"]
