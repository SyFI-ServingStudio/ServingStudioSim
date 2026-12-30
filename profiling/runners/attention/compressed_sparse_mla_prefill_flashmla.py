"""Profile DeepSeek V4's public BF16 FlashMLA sparse-prefill operation."""

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from profiling.profilers.energy import Energy
from profiling.profilers.timer import Timer
from profiling.runners.attention.distinct_rows import distinct_rows
from profiling.runners.exceptions import KernelLaunchFailed, OOMError, ProfilerNotImplemented
from profiling.runners.metrics import ComputeMetrics

_BACKEND = "compressed_sparse_mla_prefill:vllm_flashmla_bf16"
# FlashMLA sparse prefill (csrc/api/sparse_fwd.h at vLLM's pinned 6bc4941):
# h_q 64 or 128, d_v 512, MQA indices; the bf16 d512 request-slot cache this
# runner builds fixes d_qk = 512. SM90 asserts topk % (2 * B_TOPK) == 0 with
# B_TOPK 64 (sm90/prefill/sparse/phase1.cuh), so the padded index width is a
# multiple of 128.
_NUM_HEADS = frozenset({64, 128})
_CACHE_SHAPE = (1, 512, 512)
_DIM = 512
_TOPK_ALIGNMENT = 128
_STORAGE_IDENTITY = (
    "bf16",
    "bf16",
    "int32",
    "bf16",
    "request_slot_major_flat_mqa_bf16_d512",
)


@dataclass(frozen=True)
class _Shape:
    pairs: tuple[tuple[int, int], ...]
    max_model_len: int
    max_num_batched_tokens: int
    ratio: int
    selected_k: int
    padded_topk: int
    window: int
    chunk_requests: int
    num_heads: int
    softmax_scale: float

    @property
    def num_queries(self) -> int:
        return sum(query for query, _ in self.pairs)

    @property
    def compressed_capacity(self) -> int:
        return 0 if self.ratio == 1 else math.ceil(self.max_model_len / self.ratio)

    @property
    def request_slot_size(self) -> int:
        return self.compressed_capacity + self.window + self.max_num_batched_tokens


@dataclass(frozen=True)
class _Operands:
    q: Any
    cache: Any
    indices: Any
    valid_lengths: Any
    output: Any
    softmax_scale: float


def _validate_args(
    query_context_pairs: tuple[tuple[int, int], ...],
    max_model_len: int,
    max_num_batched_tokens: int,
    prefill_chunk_size: int,
    compress_ratio: int,
    window_size: int,
    selected_k: int,
    selected_index_pattern: str,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    value_dim: int,
    softmax_scale: float,
    q_dtype: object,
    cache_dtype: object,
    index_dtype: str,
    output_dtype: object,
    cache_layout: str,
) -> _Shape:
    if not query_context_pairs:
        raise ValueError("query_context_pairs must hold at least one request")
    for pair in query_context_pairs:
        if (
            not isinstance(pair, tuple)
            or len(pair) != 2
            or any(type(value) is not int for value in pair)
        ):
            raise TypeError("query_context_pairs must contain integer (query, context) pairs")
        query, context = pair
        if query <= 0 or context < query:
            raise ValueError("each pair must satisfy 0 < query <= context")
    total_queries = sum(query for query, _ in query_context_pairs)
    if type(max_model_len) is not int or max_model_len <= 0:
        raise ValueError("max_model_len must be a positive integer")
    if max(context for _, context in query_context_pairs) > max_model_len:
        raise ValueError("context length exceeds max_model_len")
    if type(max_num_batched_tokens) is not int or max_num_batched_tokens < total_queries:
        raise ValueError("max_num_batched_tokens must cover all query tokens")
    for name, value in (
        ("prefill_chunk_size", prefill_chunk_size),
        ("window_size", window_size),
        ("compress_ratio", compress_ratio),
    ):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer, got {value!r}")
    if num_heads not in _NUM_HEADS:
        raise ProfilerNotImplemented(
            f"{_BACKEND} needs num_heads in {sorted(_NUM_HEADS)}, got {num_heads}"
        )
    cache_shape = (num_kv_heads, head_dim, value_dim)
    if cache_shape != _CACHE_SHAPE:
        raise ProfilerNotImplemented(
            f"{_BACKEND} needs (num_kv_heads, head_dim, value_dim) == {_CACHE_SHAPE}, "
            f"got {cache_shape}"
        )
    # softmax_scale is a runtime scalar; it never changes the launch.
    if (
        type(softmax_scale) not in {int, float}
        or not math.isfinite(softmax_scale)
        or softmax_scale <= 0
    ):
        raise ValueError(f"softmax_scale must be a positive finite number, got {softmax_scale!r}")
    # An SWA-only layer (C1) has no compressed top-k; a compressed layer has one.
    if compress_ratio == 1:
        if selected_k != 0:
            raise ValueError("compress_ratio=1 requires selected_k=0")
    elif type(selected_k) is not int or selected_k <= 0:
        raise ValueError(f"C{compress_ratio} needs a positive selected_k, got {selected_k!r}")
    if selected_index_pattern != "request_local_topk_plus_swa":
        raise ProfilerNotImplemented(
            f"{_BACKEND} supports request_local_topk_plus_swa selected indices"
        )
    storage_identity = (
        str(q_dtype),
        str(cache_dtype),
        index_dtype,
        str(output_dtype),
        cache_layout,
    )
    if storage_identity != _STORAGE_IDENTITY:
        raise ProfilerNotImplemented(
            f"{_BACKEND} supports storage identity {_STORAGE_IDENTITY}, got {storage_identity}"
        )
    # vLLM's index width (vllm/models/deepseek_v4/nvidia/flashmla.py):
    # round_up(top_k + window_size, 128).
    padded_topk = -(-(selected_k + window_size) // _TOPK_ALIGNMENT) * _TOPK_ALIGNMENT
    return _Shape(
        query_context_pairs,
        max_model_len,
        max_num_batched_tokens,
        compress_ratio,
        selected_k,
        padded_topk,
        window_size,
        prefill_chunk_size,
        num_heads,
        float(softmax_scale),
    )


def _chunks(shape: _Shape) -> tuple[_Shape, ...]:
    return tuple(
        _Shape(
            shape.pairs[start : start + shape.chunk_requests],
            shape.max_model_len,
            shape.max_num_batched_tokens,
            shape.ratio,
            shape.selected_k,
            shape.padded_topk,
            shape.window,
            shape.chunk_requests,
            shape.num_heads,
            shape.softmax_scale,
        )
        for start in range(0, len(shape.pairs), shape.chunk_requests)
    )


def _build_indices(torch: Any, shape: _Shape, device: Any) -> tuple[Any, Any]:
    indices = torch.full(
        (shape.num_queries, shape.padded_topk), -1, dtype=torch.int32, device=device
    )
    lengths = torch.empty(shape.num_queries, dtype=torch.int32, device=device)
    query_base = 0
    for request, (query_count, context) in enumerate(shape.pairs):
        positions = torch.arange(context - query_count, context, dtype=torch.int64, device=device)
        compressed_available = torch.div(positions + 1, shape.ratio, rounding_mode="floor")
        compressed_lengths = torch.minimum(
            compressed_available,
            torch.full_like(compressed_available, shape.selected_k),
        )
        swa_lengths = torch.minimum(positions + 1, torch.full_like(positions, shape.window))
        rows = indices[query_base : query_base + query_count]
        request_offset = request * shape.request_slot_size
        if shape.selected_k:
            columns = torch.arange(shape.selected_k, dtype=torch.int64, device=device)
            denominators = torch.clamp(compressed_lengths - 1, min=1)
            spread = torch.div(
                columns[None, :] * torch.clamp(compressed_available - 1, min=0)[:, None],
                denominators[:, None],
                rounding_mode="floor",
            )
            rows[:, : shape.selected_k].copy_(
                torch.where(
                    columns[None, :] < compressed_lengths[:, None],
                    request_offset + spread,
                    -1,
                ).to(torch.int32)
            )
        gather_len = query_count + min(context - query_count, shape.window - 1)
        gather_start = context - gather_len
        offsets = torch.arange(shape.window, dtype=torch.int64, device=device)
        columns = compressed_lengths[:, None] + offsets[None, :]
        swa_values = (
            request_offset
            + shape.compressed_capacity
            + positions[:, None]
            - swa_lengths[:, None]
            + 1
            - gather_start
            + offsets[None, :]
        )
        rows.scatter_(
            1,
            columns,
            torch.where(offsets[None, :] < swa_lengths[:, None], swa_values, -1).to(torch.int32),
        )
        lengths[query_base : query_base + query_count] = (compressed_lengths + swa_lengths).to(
            torch.int32
        )
        query_base += query_count
    return indices.unsqueeze(1), lengths


def _build_operands(torch: Any, shape: _Shape, device: Any) -> _Operands:
    indices, valid_lengths = _build_indices(torch, shape, device)
    feature = torch.linspace(-0.5, 0.5, _DIM, dtype=torch.float32, device=device)
    query_rows = torch.arange(shape.num_queries, dtype=torch.float32, device=device)
    heads = torch.arange(shape.num_heads, dtype=torch.float32, device=device)
    q = (
        feature[None, None, :] + query_rows[:, None, None] / 8192.0 + heads[None, :, None] / 2048.0
    ).to(torch.bfloat16)
    cache = torch.zeros(
        (shape.chunk_requests * shape.request_slot_size, 1, _DIM),
        dtype=torch.bfloat16,
        device=device,
    )
    selected_rows = torch.unique(indices[indices >= 0].to(torch.int64))
    for start in range(0, selected_rows.numel(), 4096):
        rows = selected_rows[start : start + 4096]
        values = feature[None, :] + rows.float().remainder(257)[:, None] / 512.0
        cache[rows, 0] = values.to(torch.bfloat16)
    output = torch.empty_like(q)
    return _Operands(q, cache, indices, valid_lengths, output, shape.softmax_scale)


def _launch(flash_mla_sparse_fwd: Any, operands: _Operands) -> Any:
    return flash_mla_sparse_fwd(
        q=operands.q,
        kv=operands.cache,
        indices=operands.indices,
        sm_scale=operands.softmax_scale,
        d_v=_DIM,
        attn_sink=None,
        topk_length=operands.valid_lengths,
        out=operands.output,
    )


def _reference_rows(torch: Any, operands: _Operands, rows: tuple[int, ...]) -> Any:
    expected = []
    for row in rows:
        length = int(operands.valid_lengths[row].item())
        selected = operands.indices[row, 0, :length].to(torch.int64)
        cache = operands.cache[selected, 0].float()
        scores = torch.einsum("hd,kd->hk", operands.q[row].float(), cache)
        probabilities = torch.softmax(scores * operands.softmax_scale, dim=-1)
        expected.append(torch.einsum("hk,kd->hd", probabilities, cache).to(torch.bfloat16))
    return torch.stack(expected)


def _check_output(torch: Any, flash_mla_sparse_fwd: Any, operands: _Operands) -> None:
    returned = _launch(flash_mla_sparse_fwd, operands)
    torch.cuda.synchronize(operands.q.device)
    if not isinstance(returned, (tuple, list)) or len(returned) != 3:
        raise KernelLaunchFailed(f"{_BACKEND} returned an invalid result tuple")
    output, max_logits, lse = returned
    if output.data_ptr() != operands.output.data_ptr():
        raise KernelLaunchFailed(f"{_BACKEND} did not use the preallocated output")
    if max_logits.shape != lse.shape or max_logits.shape != operands.q.shape[:2]:
        raise KernelLaunchFailed(f"{_BACKEND} returned invalid diagnostic shapes")
    sample_rows = tuple(sorted({0, operands.q.shape[0] // 2, operands.q.shape[0] - 1}))
    expected = _reference_rows(torch, operands, sample_rows)
    torch.testing.assert_close(
        output[list(sample_rows)].float(), expected.float(), atol=8e-4, rtol=3.01 / 128
    )


def _logical_work(
    torch: Any, shape: _Shape, selections: Iterable[tuple[Any, Any]]
) -> tuple[int, int]:
    """FLOPs and bytes of the launches whose ``(indices, valid lengths)`` are
    ``selections``: scores and values of every selected (query, key) pair, and
    the KV rows each launch selects, each read once by that launch."""
    query_heads = shape.num_queries * shape.num_heads
    valid_pairs = cache_rows = 0
    for indices, lengths in selections:
        valid_pairs += int(lengths.sum().item())
        cache_rows += distinct_rows(torch, indices)
    flops = 2 * valid_pairs * shape.num_heads * (_DIM + _DIM)
    logical_bytes = (
        2 * query_heads * _DIM
        + 4 * shape.num_queries * shape.padded_topk
        + 4 * shape.num_queries
        + 2 * cache_rows * _DIM
        + 2 * query_heads * _DIM
        + 8 * query_heads
    )
    return flops, logical_bytes


def moved_bytes(*, backend: str, **args: Any) -> int:
    """The bytes a stored row's call moves, from its args alone."""
    import torch

    shape = _validate_args(**args)
    selections = (_build_indices(torch, chunk, "cpu") for chunk in _chunks(shape))
    return _logical_work(torch, shape, selections)[1]


def profile_compressed_sparse_mla_prefill_flashmla(
    query_context_pairs: tuple[tuple[int, int], ...],
    max_model_len: int,
    max_num_batched_tokens: int,
    prefill_chunk_size: int,
    compress_ratio: int,
    window_size: int,
    selected_k: int,
    selected_index_pattern: str,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    value_dim: int,
    softmax_scale: float,
    q_dtype: object,
    cache_dtype: object,
    index_dtype: str,
    output_dtype: object,
    cache_layout: str,
) -> ComputeMetrics:
    shape = _validate_args(
        query_context_pairs,
        max_model_len,
        max_num_batched_tokens,
        prefill_chunk_size,
        compress_ratio,
        window_size,
        selected_k,
        selected_index_pattern,
        num_heads,
        num_kv_heads,
        head_dim,
        value_dim,
        softmax_scale,
        q_dtype,
        cache_dtype,
        index_dtype,
        output_dtype,
        cache_layout,
    )
    try:
        import torch
        from vllm.v1.attention.ops.flashmla import flash_mla_sparse_fwd
    except ImportError as exc:
        raise ProfilerNotImplemented(f"{_BACKEND} requires packaged FlashMLA") from exc
    try:
        device = torch.device("cuda", torch.cuda.current_device())
        operands = tuple(_build_operands(torch, chunk, device) for chunk in _chunks(shape))
        for chunk in operands:
            _check_output(torch, flash_mla_sparse_fwd, chunk)

        def run() -> tuple[Any, ...]:
            return tuple(_launch(flash_mla_sparse_fwd, chunk) for chunk in operands)

        # One semantic prefill slot owns ceil(num_requests / prefill_chunk_size)
        # ordered physical FlashMLA launches, matching the public model loop.
        time_ms = Timer.cupti(run, kernel_name=None)
        energy_j = Energy.perf(run, per_iter_time_ms=time_ms)
        flops, logical_bytes = _logical_work(
            torch, shape, ((chunk.indices, chunk.valid_lengths) for chunk in operands)
        )
        elapsed_s = time_ms / 1000.0
        return ComputeMetrics(
            time_ms=float(time_ms),
            tflops=float(flops / elapsed_s / 1e12),
            memory_bandwidth_gbps=float(logical_bytes / elapsed_s / 1e9),
            energy_j=float(energy_j),
        )
    except torch.OutOfMemoryError as exc:
        raise OOMError(f"{_BACKEND} ran out of memory") from exc
    except (KernelLaunchFailed, ProfilerNotImplemented, TypeError, ValueError):
        raise
    except Exception as exc:
        raise KernelLaunchFailed(f"{_BACKEND} failed: {exc}") from exc


__all__ = ["profile_compressed_sparse_mla_prefill_flashmla"]
