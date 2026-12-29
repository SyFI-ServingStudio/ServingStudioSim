"""Profile vLLM FLASHMLA_SPARSE's prefill path over an FP8 MLA cache.

With an FP8 cache and at least 32 query heads per rank, vLLM's
FlashMLASparseImpl runs prefill rows on the separate prefill/decode path
(`_forward_fp8_kv_separate_prefill_decode`, vllm/v1/attention/backends/mla/
flashmla_sparse.py at the reference engine 5629b261). Per prefill chunk it:

1. gathers every prefill request's whole context from the paged fp8_ds_mla
   cache and upconverts it to a BF16 [sum(context), 576] workspace
   (`ops.cp_gather_and_upconvert_fp8_kv_cache`);
2. runs FlashMLA's BF16 sparse prefill (`flash_mla_sparse_fwd`) with the
   query rows' top-k indices remapped into that workspace and `topk_length`
   holding each row's valid count;
3. copies the head-padded kernel output into the compact attention output.

All three launches are one timed boundary here (CUPTI sum of every launch). The
top-k remap into workspace rows is the arch's separate `index_remap` slot, as
for the FlashInfer path, and is not timed here.

The fp8_ds_mla cache row is 656 bytes: 512 e4m3 NoPE values, 4 fp32 scales
(one per 128 values), then 64 bf16 RoPE values. The kind's `cache_layout`
identity names the deployment's FP8 latent+RoPE MLA cache; this backend
stores it in vLLM's fp8_ds_mla form, which is what FLASHMLA_SPARSE requires.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any

from profiling.db.args import DType
from profiling.profilers.copies import COUNT_COPIES
from profiling.profilers.energy import Energy
from profiling.profilers.timer import Timer
from profiling.runners.attention.dsa_sparse_mla_attention import (
    _LATENT_DIM,
    _ROPE_DIM,
    _SCORE_DIM,
    _VALUE_DIM,
    _logical_flops,
    _row_indices,
)
from profiling.runners.attention.dsa_sparse_mla_prefill import _Shape, _validate_args
from profiling.runners.exceptions import KernelLaunchFailed, OOMError, ProfilerNotImplemented
from profiling.runners.metrics import ComputeMetrics

_BACKEND = "dsa_sparse_mla_prefill:vllm_flashmla_upconvert_bf16"
# FlashMLA sparse_prefill_fwd (vllm/third_party/flashmla): SM100 takes h_q 64
# or 128; vLLM pads other per-rank head counts to a multiple of 64
# (FlashMLASparseImpl.prefill_padding) and only takes this path at >= 32 heads
# (MIN_HEADS_FOR_BF16_PREFILL). Padding is not modeled, so only the native
# counts are accepted.
_NUM_HEADS = frozenset({64, 128})
# FlashMLA's selected-K tile for d_qk 576 on SM10x: 64 at 64 heads, else 128.
_TOPK_TILE = {64: 64, 128: 128}
# fp8_ds_mla: vLLM's FlashMLA sparse KV block size and row bytes.
_BLOCK_SIZE = 64
_NOPE_BYTES = _LATENT_DIM
_SCALE_GROUP = 128
_NUM_SCALES = _LATENT_DIM // _SCALE_GROUP
_ROW_BYTES = _NOPE_BYTES + 4 * _NUM_SCALES + 2 * _ROPE_DIM
# Distinct cache rows in the synthetic template (prime, so neighbouring
# selected rows carry different values).
_TEMPLATE_ROWS = 257
_FILL_ROWS = 1 << 22
# vLLM's prefill workspace: sparse_mla_prefill_workspace_factor x max_model_len
# rows (factor 2 past 256k, else 5). The kind carries no max_model_len, so this
# is the GLM-5.2 deployments' 2 x 1,048,576; a step whose prefill contexts sum
# past it runs as more gather + FlashMLA launches. Without it a 64-request
# 1M-context cell (64M rows) hits a device-side assert.
_WORKSPACE_ROWS = 2 * 1_048_576
_ATOL = 8e-4
_RTOL = 3.01 / 128


@dataclass(frozen=True)
class _Operands:
    cache: Any
    workspace: Any
    block_table: Any
    workspace_starts: Any
    num_requests: int
    q: Any
    indices: Any
    topk_length: Any
    kernel_out: Any
    attn_out: Any
    softmax_scale: float


def _validate(
    query_context_pairs: tuple[tuple[int, int], ...],
    num_heads: int,
    selected_k: int,
    **kwargs: Any,
) -> _Shape:
    shape = _validate_args(
        query_context_pairs,
        num_heads,
        selected_k=selected_k,
        backend=_BACKEND,
        **kwargs,
    )
    if num_heads not in _NUM_HEADS:
        raise ProfilerNotImplemented(
            f"{_BACKEND} needs num_heads in {sorted(_NUM_HEADS)}, got {num_heads}"
        )
    tile = _TOPK_TILE[num_heads]
    if selected_k % tile:
        raise ProfilerNotImplemented(
            f"{_BACKEND} at {num_heads} heads needs selected_k % {tile} == 0, got {selected_k}"
        )
    return shape


def _template(torch: Any, device: Any) -> tuple[Any, Any]:
    """The 656-byte fp8_ds_mla rows and their BF16 upconversion."""
    rows = torch.arange(_TEMPLATE_ROWS, dtype=torch.float32, device=device)
    nope = torch.linspace(-0.5, 0.5, _LATENT_DIM, device=device)[None, :] + rows[:, None] / 512.0
    groups = nope.view(_TEMPLATE_ROWS, _NUM_SCALES, _SCALE_GROUP)
    scales = groups.abs().amax(dim=-1) / 448.0
    nope_fp8 = (groups / scales[..., None]).to(torch.float8_e4m3fn).view(_TEMPLATE_ROWS, -1)
    rope = (
        torch.linspace(-0.25, 0.25, _ROPE_DIM, device=device)[None, :] + rows[:, None] / 1024.0
    ).to(torch.bfloat16)
    packed = torch.cat(
        (
            nope_fp8.view(torch.uint8),
            scales.contiguous().view(torch.uint8),
            rope.view(torch.uint8),
        ),
        dim=1,
    )
    assert packed.shape == (_TEMPLATE_ROWS, _ROW_BYTES)
    dequant = (
        nope_fp8.view(_TEMPLATE_ROWS, _NUM_SCALES, _SCALE_GROUP).float() * scales[..., None]
    ).view(_TEMPLATE_ROWS, _LATENT_DIM)
    upconverted = torch.cat((dequant.to(torch.bfloat16), rope), dim=1)
    return packed, upconverted


def _request_blocks(context: int) -> int:
    return -(-context // _BLOCK_SIZE)


def _chunks(shape: _Shape) -> tuple[_Shape, ...]:
    """vLLM's `split_prefill_chunks`: consecutive requests whose contexts fit
    one workspace of `_WORKSPACE_ROWS` rows share a gather + FlashMLA launch."""
    chunks = []
    start = 0
    query_start = 0
    while start < len(shape.pairs):
        stop = start
        rows = 0
        while stop < len(shape.pairs) and (
            stop == start or rows + shape.pairs[stop][1] <= _WORKSPACE_ROWS
        ):
            rows += shape.pairs[stop][1]
            stop += 1
        pairs = shape.pairs[start:stop]
        queries = sum(query for query, _ in pairs)
        chunks.append(
            _Shape(
                num_heads=shape.num_heads,
                selected_k=shape.selected_k,
                pairs=pairs,
                valid_counts=shape.valid_counts[query_start : query_start + queries],
                request_page_offsets=(),
                num_pages=0,
                index_distribution=shape.index_distribution,
            )
        )
        start = stop
        query_start += queries
    return tuple(chunks)


def _build_operands(
    torch: Any,
    shape: _Shape,
    *,
    softmax_scale: float,
    device: Any,
    workspace_buffer: Any = None,
) -> _Operands:
    contexts = [context for _, context in shape.pairs]
    blocks = [_request_blocks(context) for context in contexts]
    num_blocks = sum(blocks)
    total_context = sum(contexts)

    packed, _ = _template(torch, device)
    cache = torch.empty((num_blocks, _BLOCK_SIZE, _ROW_BYTES), dtype=torch.uint8, device=device)
    flat = cache.view(-1, _ROW_BYTES)
    for start in range(0, flat.shape[0], _FILL_ROWS):
        stop = min(start + _FILL_ROWS, flat.shape[0])
        rows = torch.arange(start, stop, device=device) % _TEMPLATE_ROWS
        flat[start:stop] = packed[rows]

    # Request-contiguous physical pages, as the arch's page_table_mapping.
    block_table = torch.zeros((len(blocks), max(blocks)), dtype=torch.int32, device=device)
    block_offset = 0
    workspace_starts_list = []
    workspace_offset = 0
    for request, (count, context) in enumerate(zip(blocks, contexts, strict=True)):
        block_table[request, :count] = torch.arange(
            block_offset, block_offset + count, dtype=torch.int32, device=device
        )
        block_offset += count
        workspace_starts_list.append(workspace_offset)
        workspace_offset += context
    workspace_starts = torch.tensor(workspace_starts_list, dtype=torch.int32, device=device)
    if workspace_buffer is None:
        workspace = torch.empty((total_context, _SCORE_DIM), dtype=torch.bfloat16, device=device)
    else:
        # vLLM reuses one workspace across chunks; the gather sizes its
        # output by the slice it is handed.
        workspace = workspace_buffer[:total_context]

    feature = torch.linspace(-0.5, 0.5, _SCORE_DIM, dtype=torch.float32, device=device)
    rows = torch.arange(shape.num_queries, dtype=torch.float32, device=device)
    heads = torch.arange(shape.num_heads, dtype=torch.float32, device=device)
    q = torch.empty(
        (shape.num_queries, shape.num_heads, _SCORE_DIM), dtype=torch.bfloat16, device=device
    )
    for start in range(0, shape.num_queries, 1024):
        stop = min(start + 1024, shape.num_queries)
        q[start:stop] = (
            feature[None, None, :]
            + rows[start:stop, None, None] / 8192.0
            + heads[None, :, None] / 2048.0
        ).to(torch.bfloat16)

    indices = torch.full(
        (shape.num_queries, 1, shape.selected_k), -1, dtype=torch.int32, device=device
    )
    query_row = 0
    for (num_queries, context), workspace_start in zip(
        shape.pairs, workspace_starts_list, strict=True
    ):
        first_position = context - num_queries
        if shape.index_distribution == "recent_contiguous":
            # Row at position p selects the min(p + 1, K) most recent tokens.
            positions = torch.arange(first_position, context, dtype=torch.int64, device=device)
            counts = torch.clamp(positions + 1, max=shape.selected_k)
            columns = torch.arange(shape.selected_k, dtype=torch.int64, device=device)
            values = positions[:, None] - counts[:, None] + 1 + columns[None, :]
            block = torch.where(columns[None, :] < counts[:, None], values + workspace_start, -1)
            indices[query_row : query_row + num_queries, 0] = block.to(torch.int32)
            query_row += num_queries
            continue
        for position in range(first_position, context):
            count = shape.valid_counts[query_row]
            selected = _row_indices(
                torch,
                row=query_row,
                count=count,
                num_cache_tokens=position + 1,
                distribution=shape.index_distribution,
                device=device,
            )
            indices[query_row, 0, :count] = (selected + workspace_start).to(torch.int32)
            query_row += 1

    topk_length = torch.tensor(shape.valid_counts, dtype=torch.int32, device=device)
    kernel_out = torch.empty(
        (shape.num_queries, shape.num_heads, _VALUE_DIM), dtype=torch.bfloat16, device=device
    )
    attn_out = torch.empty_like(kernel_out)
    return _Operands(
        cache=cache,
        workspace=workspace,
        block_table=block_table,
        workspace_starts=workspace_starts,
        num_requests=len(blocks),
        q=q,
        indices=indices,
        topk_length=topk_length,
        kernel_out=kernel_out,
        attn_out=attn_out,
        softmax_scale=softmax_scale,
    )


def _load_callables() -> tuple[Any, Any]:
    try:
        ops = importlib.import_module("vllm._custom_ops")
        flashmla = importlib.import_module("vllm.v1.attention.ops.flashmla")
    except (ImportError, ModuleNotFoundError) as exc:
        raise ProfilerNotImplemented(f"{_BACKEND} requires vllm_env with FlashMLA") from exc
    gather = getattr(ops, "cp_gather_and_upconvert_fp8_kv_cache", None)
    sparse_fwd = getattr(flashmla, "flash_mla_sparse_fwd", None)
    if not callable(gather) or not callable(sparse_fwd):
        raise ProfilerNotImplemented(
            f"{_BACKEND} requires cp_gather_and_upconvert_fp8_kv_cache and flash_mla_sparse_fwd"
        )
    return gather, sparse_fwd


def _launch(gather: Any, sparse_fwd: Any, operands: _Operands) -> Any:
    """vLLM's per-chunk prefill sequence (one chunk)."""
    gather(
        operands.cache,
        operands.workspace,
        operands.block_table,
        operands.workspace_starts,
        operands.num_requests,
    )
    returned = sparse_fwd(
        operands.q,
        operands.workspace.view(-1, 1, _SCORE_DIM),
        operands.indices,
        operands.softmax_scale,
        _VALUE_DIM,
        None,
        operands.topk_length,
        operands.kernel_out,
    )
    operands.attn_out.copy_(operands.kernel_out)
    return returned


def _workspace_source_rows(torch: Any, shape: _Shape, workspace_rows: Any) -> Any:
    """Physical cache row (hence template row) behind each sampled workspace row."""
    device = workspace_rows.device
    starts = []
    block_starts = []
    offset = 0
    block_offset = 0
    for _, context in shape.pairs:
        starts.append(offset)
        block_starts.append(block_offset * _BLOCK_SIZE)
        offset += context
        block_offset += _request_blocks(context)
    starts_t = torch.tensor(starts, dtype=torch.int64, device=device)
    block_starts_t = torch.tensor(block_starts, dtype=torch.int64, device=device)
    request = torch.searchsorted(starts_t, workspace_rows, right=True) - 1
    return block_starts_t[request] + workspace_rows - starts_t[request]


def _check_output(
    torch: Any, gather: Any, sparse_fwd: Any, shape: _Shape, operands: _Operands
) -> None:
    operands.attn_out.fill_(float("nan"))
    returned = _launch(gather, sparse_fwd, operands)
    torch.cuda.synchronize(operands.q.device)
    if not isinstance(returned, (tuple, list)) or len(returned) != 3:
        raise KernelLaunchFailed(f"{_BACKEND} returned an invalid result tuple")
    output = returned[0]
    if output.data_ptr() != operands.kernel_out.data_ptr():
        raise KernelLaunchFailed(f"{_BACKEND} did not use the preallocated output")

    # 1. The upconverted workspace equals the Torch dequantization of each
    # row's fp8_ds_mla bytes (sampled rows, spanning every request edge).
    _, upconverted = _template(torch, operands.q.device)
    total = operands.workspace.shape[0]
    sample = torch.unique(
        torch.cat(
            (
                operands.workspace_starts.to(torch.int64),
                torch.clamp(operands.workspace_starts.to(torch.int64) - 1, min=0),
                torch.linspace(0, total - 1, 4096, device=operands.q.device).to(torch.int64),
            )
        )
    )
    source = _workspace_source_rows(torch, shape, sample) % _TEMPLATE_ROWS
    torch.testing.assert_close(
        operands.workspace[sample].float(), upconverted[source].float(), atol=0.0, rtol=1 / 128
    )

    # 2. Sampled query rows match softmax attention over their selected
    # workspace rows (scores over 576 dims, values the first 512).
    num_queries = operands.q.shape[0]
    rows = sorted({0, num_queries // 2, num_queries - 1})
    expected = []
    for row in rows:
        length = int(operands.topk_length[row].item())
        selected = operands.indices[row, 0, :length].to(torch.int64)
        keys = operands.workspace[selected].float()
        scores = torch.einsum("hd,kd->hk", operands.q[row].float(), keys)
        probabilities = torch.softmax(scores * operands.softmax_scale, dim=-1)
        expected.append(torch.einsum("hk,kd->hd", probabilities, keys[:, :_VALUE_DIM]))
    actual = operands.attn_out[rows].float()
    if not torch.isfinite(operands.attn_out).all():
        raise KernelLaunchFailed(f"{_BACKEND} output must be finite")
    torch.testing.assert_close(actual, torch.stack(expected), atol=_ATOL, rtol=_RTOL)


def _logical_bytes(shape: _Shape) -> int:
    """Gather (fp8_ds_mla read + BF16 write over every context token), the
    sparse kernel's BF16 traffic, and the compact output copy."""
    queries = shape.num_queries
    heads = shape.num_heads
    valid = sum(shape.valid_counts)
    context = sum(context for _, context in shape.pairs)
    gather = context * (_ROW_BYTES + 2 * _SCORE_DIM)
    attention = (
        2 * queries * heads * _SCORE_DIM
        + 4 * queries * shape.selected_k
        + 4 * queries
        + 2 * valid * _SCORE_DIM
        + 2 * queries * heads * _VALUE_DIM
        + 8 * queries * heads
    )
    copy = 2 * 2 * queries * heads * _VALUE_DIM
    return gather + attention + copy


def profile_dsa_sparse_mla_prefill_vllm_flashmla_upconvert_bf16(
    query_context_pairs: tuple[tuple[int, int], ...],
    num_heads: int,
    num_kv_heads: int,
    selected_k: int,
    latent_dim: int,
    rope_dim: int,
    value_dim: int,
    softmax_scale: float,
    q_dtype: DType | str,
    cache_dtype: DType | str,
    index_dtype: str,
    output_dtype: DType | str,
    index_distribution: str,
    cache_layout: str,
) -> ComputeMetrics:
    shape = _validate(
        query_context_pairs,
        num_heads,
        selected_k,
        num_kv_heads=num_kv_heads,
        latent_dim=latent_dim,
        rope_dim=rope_dim,
        value_dim=value_dim,
        softmax_scale=softmax_scale,
        q_dtype=q_dtype,
        cache_dtype=cache_dtype,
        index_dtype=index_dtype,
        output_dtype=output_dtype,
        index_distribution=index_distribution,
        cache_layout=cache_layout,
    )
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ProfilerNotImplemented(f"{_BACKEND} requires PyTorch in vllm_env") from exc
    gather, sparse_fwd = _load_callables()
    try:
        device = torch.device("cuda", torch.cuda.current_device())
        chunks = _chunks(shape)
        workspace = torch.empty(
            (max(sum(c for _, c in chunk.pairs) for chunk in chunks), _SCORE_DIM),
            dtype=torch.bfloat16,
            device=device,
        )
        operands = tuple(
            _build_operands(
                torch,
                chunk,
                softmax_scale=float(softmax_scale),
                device=device,
                workspace_buffer=workspace,
            )
            for chunk in chunks
        )
        for chunk, chunk_operands in zip(chunks, operands, strict=True):
            _check_output(torch, gather, sparse_fwd, chunk, chunk_operands)

        def run() -> Any:
            return tuple(_launch(gather, sparse_fwd, chunk) for chunk in operands)

        # Gather + sparse prefill + output copy: every launch counted.
        time_ms = Timer.cupti(run, kernel_name=None, copies=COUNT_COPIES)
        energy_j = Energy.perf(run, warmup=5, per_iter_time_ms=time_ms)
    except (KernelLaunchFailed, ProfilerNotImplemented):
        raise
    except AssertionError as exc:
        raise KernelLaunchFailed(f"{_BACKEND} output check failed: {exc}") from exc
    except torch.OutOfMemoryError as exc:
        raise OOMError(f"{_BACKEND} ran out of GPU memory") from exc
    except Exception as exc:
        raise KernelLaunchFailed(f"{_BACKEND} native callable failed: {exc}") from exc

    flops = _logical_flops(num_heads=shape.num_heads, valid_counts=shape.valid_counts)
    seconds = time_ms / 1000.0
    return ComputeMetrics(
        time_ms=float(time_ms),
        energy_j=float(energy_j),
        tflops=flops / seconds / 1e12,
        memory_bandwidth_gbps=_logical_bytes(shape) / seconds / 1e9,
    )


__all__ = ["profile_dsa_sparse_mla_prefill_vllm_flashmla_upconvert_bf16"]
