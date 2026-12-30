"""vLLM's candidate blocks -- ``candidate_block_topk`` and ``candidate_block_mask``.

The timed calls are the engine's own ``select_candidate_blocks`` and
``apply_candidate_mask`` (``vllm/model_executor/kernels/attention/dsa/
candidate_blocks.py``) with the operands ``sparse_attn_indexer.py`` gives them:

- decode (``span_mode="uniform"``): no row starts, one end per row, the matrix
  ``max_model_len / ratio`` wide however few keys the rows hold;
- prefill (``span_mode="single_causal_tail"``): a start and an end per row, the
  matrix as wide as the keys of the packed requests. Rows past the context
  (``num_queries > num_keys``, which no request has but a grid cell may) hold
  one key.

``select_candidate_blocks`` takes DeepSelect where ``has_deep_select()`` says
the build and the GPU have it. ``vllm_torch_topk`` answers no there, which is
the path of a vLLM without DeepSelect.

Scores are seeded standard-normal, so block maxima are practically tie-free.
The candidates the mask reads are the ones the selection wrote.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

from profiling.db.args import DType
from profiling.profilers.copies import COUNT_COPIES
from profiling.profilers.energy import Energy
from profiling.profilers.timer import Timer
from profiling.runners.exceptions import KernelLaunchFailed, OOMError, ProfilerNotImplemented
from profiling.runners.metrics import ComputeMetrics

SPAN_MODES = ("uniform", "single_causal_tail")
# DeepGEMM pads logits rows to 256 columns.
_ROW_ALIGNMENT = 256


def validate(
    num_queries: int,
    num_keys: int,
    context_len: int,
    block_size: int,
    candidate_blocks: int,
    logits_dtype: DType | str,
    span_mode: str,
) -> tuple[int, int, int, int, int]:
    if DType.from_value(logits_dtype) is not DType.FP32:
        raise ValueError(f"candidate blocks are profiled on fp32 logits, got {logits_dtype!r}")
    if span_mode not in SPAN_MODES:
        raise ValueError(f"span_mode must be one of {SPAN_MODES}, got {span_mode!r}")
    values = (
        int(num_queries),
        int(num_keys),
        int(context_len),
        int(block_size),
        int(candidate_blocks),
    )
    if min(values) < 1 or values[2] > values[1]:
        raise ValueError(f"need positive sizes and context_len <= num_keys, got {values}")
    if span_mode == "single_causal_tail" and values[2] != values[1]:
        raise ValueError(f"single_causal_tail needs context_len == num_keys, got {values}")
    return values


def row_key_counts(num_queries: int, context_len: int, span_mode: str) -> list[int]:
    if span_mode == "uniform":
        return [context_len] * num_queries
    return [max(1, context_len - (num_queries - 1 - row)) for row in range(num_queries)]


@contextmanager
def _deep_select(module: Any, enabled: bool) -> Iterator[None]:
    """``select_candidate_blocks`` with ``has_deep_select()`` answering no when not ``enabled``."""
    original = module.has_deep_select
    if enabled:
        if not original():
            raise ProfilerNotImplemented("this vLLM build or GPU has no DeepSelect")
        yield
        return
    module.has_deep_select = lambda: False
    try:
        yield
    finally:
        module.has_deep_select = original


def _check_selection(
    torch: Any, logits: Any, key_counts: list[int], out: Any, block_size: int
) -> None:
    """Each checked row holds its best blocks once each, its newest block among them."""
    for row in sorted({0, len(key_counts) // 2, len(key_counts) - 1}):
        keys = key_counts[row]
        blocks = -(-keys // block_size)
        padded = torch.full((blocks * block_size,), -float("inf"), device=logits.device)
        padded[:keys] = logits[row, :keys]
        scores = padded.view(blocks, block_size).amax(1)
        scores[blocks - 1] = float("inf")
        got = out[row][out[row] >= 0].long()
        want = min(out.shape[1], blocks)
        if got.numel() != want or got.unique().numel() != want or int(got.max()) >= blocks:
            raise KernelLaunchFailed(f"candidate row {row}: not {want} distinct valid blocks")
        if not torch.equal(scores[got].sort().values, scores.topk(want).values.sort().values):
            raise KernelLaunchFailed(f"candidate row {row}: not the {want} best blocks")


def _check_mask(
    torch: Any,
    before: dict[int, Any],
    logits: Any,
    key_counts: list[int],
    out: Any,
    block_size: int,
) -> None:
    for row, original in before.items():
        chosen = torch.zeros(
            -(-logits.shape[1] // block_size), dtype=torch.bool, device=logits.device
        )
        chosen[out[row][out[row] >= 0].long()] = True
        cols = torch.arange(logits.shape[1], device=logits.device)
        keep = chosen[cols // block_size] & (cols < key_counts[row])
        if not torch.equal(logits[row], original.masked_fill(~keep, -float("inf"))):
            raise KernelLaunchFailed(f"candidate mask row {row} differs from the reference")


def _profile(
    call: str,
    deep_select: bool,
    num_queries: int,
    num_keys: int,
    context_len: int,
    block_size: int,
    candidate_blocks: int,
    logits_dtype: DType | str,
    span_mode: str,
) -> ComputeMetrics:
    num_queries, num_keys, context_len, block_size, candidate_blocks = validate(
        num_queries, num_keys, context_len, block_size, candidate_blocks, logits_dtype, span_mode
    )
    try:
        import torch
        from vllm.model_executor.kernels.attention.dsa import candidate_blocks as module
    except ImportError as exc:
        raise ProfilerNotImplemented("candidate blocks need vLLM (vllm_env)") from exc
    key_counts = row_key_counts(num_queries, context_len, span_mode)
    try:
        torch.manual_seed(0)
        stride = -(-num_keys // _ROW_ALIGNMENT) * _ROW_ALIGNMENT + _ROW_ALIGNMENT
        logits = torch.randn(num_queries, stride, device="cuda")[:, :num_keys]
        ends = torch.tensor(key_counts, dtype=torch.int32, device="cuda")
        starts = None if span_mode == "uniform" else torch.zeros_like(ends)
        out = torch.empty((num_queries, candidate_blocks), dtype=torch.int32, device="cuda")

        def select() -> None:
            module.select_candidate_blocks(logits, starts, ends, candidate_blocks, block_size, out)

        def mask() -> None:
            module.apply_candidate_mask(logits, starts, ends, out, block_size)

        with _deep_select(module, deep_select):
            select()
            _check_selection(torch, logits, key_counts, out, block_size)
            run_once: Callable[[], None] = select
            if call == "mask":
                rows = sorted({0, num_queries // 2, num_queries - 1})
                before = {row: logits[row].clone() for row in rows}
                mask()
                _check_mask(torch, before, logits, key_counts, out, block_size)
                run_once = mask
            # torch.topk sorts large batches in blocks and fills its buffers first.
            time_ms = Timer.cupti(run_once, warmup=3, copies=COUNT_COPIES)
            energy_j = Energy.perf(run_once, per_iter_time_ms=time_ms)
    except (ProfilerNotImplemented, KernelLaunchFailed):
        raise
    except Exception as exc:
        if exc.__class__.__name__ == "OutOfMemoryError":
            raise OOMError(f"candidate block {call} ran out of memory") from exc
        raise KernelLaunchFailed(f"candidate block {call} failed: {exc}") from exc

    logits_read = sum(key_counts) if call == "select" else num_queries * num_keys
    bytes_accessed = 4 * logits_read + 4 * num_queries * candidate_blocks
    return ComputeMetrics(
        time_ms=float(time_ms),
        tflops=0.0,
        memory_bandwidth_gbps=bytes_accessed / (time_ms / 1000.0) / 1e9,
        energy_j=float(energy_j),
    )


def profile_candidate_block_topk_vllm_torch_topk(**spec: Any) -> ComputeMetrics:
    return _profile("select", False, **spec)


def profile_candidate_block_topk_vllm_deep_select(**spec: Any) -> ComputeMetrics:
    return _profile("select", True, **spec)


def profile_candidate_block_mask_vllm_triton(**spec: Any) -> ComputeMetrics:
    # Which selection wrote the candidates does not change the mask's work.
    return _profile("mask", False, **spec)


__all__ = [
    "profile_candidate_block_mask_vllm_triton",
    "profile_candidate_block_topk_vllm_deep_select",
    "profile_candidate_block_topk_vllm_torch_topk",
    "row_key_counts",
    "validate",
]
