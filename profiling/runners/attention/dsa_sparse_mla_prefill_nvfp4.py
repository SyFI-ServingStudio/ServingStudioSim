"""Profile vLLM's sparse-MLA prefill over an NVFP4 KV cache (``nvfp4_ds_mla``).

vLLM's nightly runs prefill rows as four launches
(``FlashInferMLASparseImpl._forward_nvfp4_fa4_chunk``, vLLM c314ea5e
``vllm/v1/attention/backends/mla/flashinfer_mla_sparse.py``), all timed here:

1. gather each request's rows from the paged NVFP4 cache into one contiguous
   FP8 workspace (``triton_gather_nvfp4_to_e4m3``);
2. remap the top-k token ids to workspace rows (``triton_remap_nvfp4_flat_topk``);
3. FlashAttention's one-CTA FP8 sparse MLA kernel (``_fa4_fp8_sparse_prefill``);
4. zero the output rows that selected nothing (``triton_zero_empty_rows``).

A query-context pair is what the launch gathers: a request's whole context, or
the span a sliding window reaches (queries + window - 1 rows) at a selected_k
of the window's width.

A cache row is 352 bytes: 512 E2M1 latent values (two per byte, low nibble
first), 64 E4M3 RoPE values, then 32 E4M3 scales, one per 16 latent values,
scale ``s`` at byte ``8 * (s & 3) + (s >> 2)``.
"""

from __future__ import annotations

from itertools import accumulate
from typing import Any

from profiling.db.args import DType
from profiling.profilers.energy import Energy
from profiling.profilers.timer import Timer
from profiling.runners.attention.distinct_rows import distinct_rows
from profiling.runners.attention.dsa_sparse_mla_attention import (
    _LATENT_DIM,
    _ROPE_DIM,
    _SCORE_DIM,
    _VALUE_DIM,
    _logical_flops,
)
from profiling.runners.attention.dsa_sparse_mla_prefill import (
    _query_indices,
    _Shape,
    _validate_args,
)
from profiling.runners.exceptions import KernelLaunchFailed, OOMError, ProfilerNotImplemented
from profiling.runners.metrics import ComputeMetrics

BACKEND = "vllm_nvfp4_gather_flash_attention"
CACHE_LAYOUT = "paged_mqa_nvfp4_latent_fp8_rope"
_NAME = f"dsa_sparse_mla_prefill:{BACKEND}"
_ROW_BYTES = 352
_BLOCK_SIZE = 64
_SCALE_GROUP = 16
# vLLM `_nvfp4_fa4_chunk_max_kv` at a max_model_len of 131,072 or more: one workspace
# holds at most this many rows, or one request's when that is longer.
_WORKSPACE_ROWS = 524_288
_TEMPLATE_ROWS = 257
_FILL_ROWS = 1 << 22
_CHECK_ROWS = 3
# FP8 queries and keys and bf16 accumulation against an FP32 reference.
_CHECK_MAX_DIFF = 1e-3


def _validate(**args: Any) -> _Shape:
    shape = _validate_args(**args, backend=_NAME, expected_cache=(DType.NVFP4_E2M1, CACHE_LAYOUT))
    # vLLM `_can_use_nvfp4_fa4_prefill`.
    if shape.num_heads > 64 or shape.selected_k % 128:
        raise ProfilerNotImplemented(
            f"{_NAME} needs at most 64 heads and selected_k a multiple of 128"
        )
    if sum(context for _, context in shape.pairs) > _WORKSPACE_ROWS and len(shape.pairs) > 1:
        raise ProfilerNotImplemented(
            f"{_NAME} times one workspace: requests beyond {_WORKSPACE_ROWS} rows run in "
            "further launches"
        )
    return shape


def template(torch: Any, device: Any) -> tuple[Any, Any]:
    """Distinct cache rows as stored bytes, and the FP8 rows the gather must write."""
    gen = torch.Generator(device=device).manual_seed(0)
    values = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=device)
    codes = torch.randint(0, 16, (_TEMPLATE_ROWS, _LATENT_DIM), device=device, generator=gen)
    signs = 1.0 - 2.0 * (codes >> 3)
    num_scales = _LATENT_DIM // _SCALE_GROUP
    scales = (
        0.02 + 0.05 * torch.rand((_TEMPLATE_ROWS, num_scales), device=device, generator=gen)
    ).to(torch.float8_e4m3fn)
    latent = values[codes & 7] * signs * scales.float().repeat_interleave(_SCALE_GROUP, 1)
    rope = (0.1 * torch.randn((_TEMPLATE_ROWS, _ROPE_DIM), device=device, generator=gen)).to(
        torch.float8_e4m3fn
    )
    packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).to(torch.uint8)
    order = torch.arange(num_scales, device=device)
    stored = torch.empty((_TEMPLATE_ROWS, num_scales), dtype=torch.uint8, device=device)
    stored[:, 8 * (order & 3) + (order >> 2)] = scales.view(torch.uint8)
    row = torch.cat((packed, rope.view(torch.uint8), stored), dim=1)
    assert row.shape == (_TEMPLATE_ROWS, _ROW_BYTES)
    return row, torch.cat((latent.to(torch.float8_e4m3fn), rope), dim=1)


def _starts(shape: _Shape) -> list[int]:
    return [0, *accumulate(context for _, context in shape.pairs[:-1])]


def moved_bytes(**args: Any) -> int:
    """The bytes a stored row's call moves, from its args alone."""
    import torch

    return _bytes(torch, _validate(**args), "cpu")


def _bytes(torch: Any, shape: _Shape, device: Any) -> int:
    """Gather, remap, and the attention's query, index, key and output traffic."""
    selected = _query_indices(torch, shape, _starts(shape), device=device)
    context = sum(context for _, context in shape.pairs)
    queries, heads = shape.num_queries, shape.num_heads
    return (
        context * (_ROW_BYTES + _SCORE_DIM)
        + 8 * queries * shape.selected_k
        + queries * heads * _SCORE_DIM
        + 4 * queries * shape.selected_k
        + distinct_rows(torch, selected) * _SCORE_DIM
        + 2 * queries * heads * _VALUE_DIM
    )


class _Launch:
    """One batch's operands and vLLM's launch sequence over them."""

    def __init__(self, torch: Any, shape: _Shape, softmax_scale: float, device: Any) -> None:
        self.torch, self.shape, self.scale = torch, shape, softmax_scale
        contexts = [context for _, context in shape.pairs]
        blocks = [-(-context // _BLOCK_SIZE) for context in contexts]
        rows, self.fp8_rows = template(torch, device)
        self.cache = torch.empty(
            (sum(blocks), _BLOCK_SIZE, _ROW_BYTES), dtype=torch.uint8, device=device
        )
        flat = self.cache.view(-1, _ROW_BYTES)
        for start in range(0, flat.shape[0], _FILL_ROWS):
            stop = min(start + _FILL_ROWS, flat.shape[0])
            flat[start:stop] = rows[torch.arange(start, stop, device=device) % _TEMPLATE_ROWS]
        first = [0, *accumulate(blocks[:-1])]
        self.block_table = torch.zeros((len(blocks), max(blocks)), dtype=torch.int32, device=device)
        for r, (start, count) in enumerate(zip(first, blocks, strict=True)):
            self.block_table[r, :count] = torch.arange(start, start + count, device=device)
        self.first_row = [start * _BLOCK_SIZE for start in first]
        self.starts = torch.tensor(_starts(shape), dtype=torch.int32, device=device)
        self.lens = torch.tensor(contexts, dtype=torch.int32, device=device)
        self.req_ids = torch.repeat_interleave(
            torch.arange(len(contexts), dtype=torch.int32, device=device),
            torch.tensor([queries for queries, _ in shape.pairs], device=device),
        )
        self.topk = _query_indices(torch, shape, [0] * len(contexts), device=device)
        gen = torch.Generator(device=device).manual_seed(1)
        self.query = (
            torch.randn(
                (shape.num_queries, shape.num_heads, _SCORE_DIM), device=device, generator=gen
            )
        ).to(torch.float8_e4m3fn)
        self.workspace = torch.empty(
            (sum(contexts), _SCORE_DIM), dtype=torch.float8_e4m3fn, device=device
        )
        self.one = torch.ones((), device=device)

    def __call__(self) -> Any:
        from vllm.v1.attention.backends.mla.flashinfer_mla_sparse import _fa4_fp8_sparse_prefill
        from vllm.v1.attention.ops.nvfp4_kv_gather import (
            triton_gather_nvfp4_to_e4m3,
            triton_remap_nvfp4_flat_topk,
            triton_zero_empty_rows,
        )

        triton_gather_nvfp4_to_e4m3(
            self.cache, self.workspace, self.block_table, self.starts, len(self.shape.pairs)
        )
        flat, has_valid = triton_remap_nvfp4_flat_topk(
            self.topk, self.req_ids, self.starts, self.lens, 0
        )
        out, _ = _fa4_fp8_sparse_prefill(
            self.query[:, :, :_LATENT_DIM],
            self.query[:, :, _LATENT_DIM:],
            self.workspace,
            flat,
            None,
            self.scale,
            self.one,
            self.one,
            return_lse=False,
        )
        triton_zero_empty_rows(out, has_valid)
        return out

    def check(self) -> None:
        """The gathered rows bit for bit, and sampled queries against FP32 attention."""
        torch, shape = self.torch, self.shape
        out = self()
        torch.cuda.synchronize()
        if tuple(out.shape) != (shape.num_queries, shape.num_heads, _VALUE_DIM):
            raise KernelLaunchFailed(f"{_NAME} returned {tuple(out.shape)}")
        if not torch.isfinite(out).all():
            raise KernelLaunchFailed(f"{_NAME} output must be finite")
        for start, first, (_, context) in zip(
            _starts(shape), self.first_row, shape.pairs, strict=True
        ):
            at = torch.linspace(0, context - 1, min(context, 4096), device=out.device).long()
            want = self.fp8_rows[(first + at) % _TEMPLATE_ROWS].float()
            if not torch.equal(self.workspace[start + at].float(), want):
                raise KernelLaunchFailed(f"{_NAME} gathered other rows than the cache holds")
        last = shape.num_queries - 1
        for q in sorted({last * i // (_CHECK_ROWS - 1) for i in range(_CHECK_ROWS)}):
            chosen = self.topk[q, : shape.valid_counts[q]].long()
            keys = self.workspace[int(self.starts[self.req_ids[q]]) + chosen].float()
            prob = torch.softmax(self.query[q].float() @ keys.t() * self.scale, dim=-1)
            want = (prob @ keys[:, :_LATENT_DIM]).double()
            got = out[q].double()
            diff = float(1 - 2 * (got * want).sum() / (got * got + want * want).sum())
            if diff > _CHECK_MAX_DIFF:
                raise KernelLaunchFailed(f"{_NAME} query {q} differs from Torch: {diff}")


def profile_dsa_sparse_mla_prefill_vllm_nvfp4(softmax_scale: float, **args: Any) -> ComputeMetrics:
    shape = _validate(softmax_scale=softmax_scale, **args)
    try:
        import torch
        import vllm.v1.attention.ops.nvfp4_kv_gather  # noqa: F401
    except ImportError as exc:
        raise ProfilerNotImplemented(f"{_NAME} requires vllm_nightly_env") from exc
    try:
        launch = _Launch(torch, shape, float(softmax_scale), torch.device("cuda"))
        launch.check()
        time_ms = Timer.cupti(launch)
        energy_j = Energy.perf(launch, warmup=5, per_iter_time_ms=time_ms)
    except (KernelLaunchFailed, ProfilerNotImplemented):
        raise
    except torch.OutOfMemoryError as exc:
        raise OOMError(f"{_NAME} ran out of GPU memory") from exc
    except Exception as exc:
        raise KernelLaunchFailed(f"{_NAME} failed: {exc}") from exc
    seconds = time_ms / 1000.0
    flops = _logical_flops(num_heads=shape.num_heads, valid_counts=shape.valid_counts)
    return ComputeMetrics(
        time_ms=float(time_ms),
        energy_j=float(energy_j),
        tflops=flops / seconds / 1e12,
        memory_bandwidth_gbps=_bytes(torch, shape, "cuda") / seconds / 1e9,
    )
