"""Profilers for persistent decode top-k: the DSA indexer (GLM-5.x) and the QSA
indexer (Qwen4Exp) alike.

Every score is a seeded draw from the standard normal. ``uniform_random`` gives
all requests one length and ``ragged_random_*`` different ones
(``_ragged_contexts``); the fork backend's ``max_ragged`` lives in
``dsa_persistent_topk_decode_fork``. The helpers here (operands, reference check,
logical bytes, the call) are shared with ``dsa_persistent_topk_decode_cooperative``,
which times vLLM's ``cooperative_topk`` on the same operands.

The Torch backend times the complete vectorized semantic composite. The
production backend is the image vLLM's own ``persistent_topk``, on every GPU: its
workspace memset and one persistent kernel write all ``top_k`` slots. The
indexer's separate outer global index-buffer fill is excluded.
"""

from __future__ import annotations

import itertools
import re
from dataclasses import dataclass, replace
from typing import Any

from profiling.db.args import DType
from profiling.profilers.copies import COUNT_COPIES
from profiling.profilers.energy import Energy
from profiling.profilers.timer import Timer
from profiling.runners.attention._ragged_contexts import RAGGED_SHAPE, ragged_context_lens
from profiling.runners.exceptions import KernelLaunchFailed, ProfilerNotImplemented
from profiling.runners.metrics import ComputeMetrics

_MIN_BATCH_SIZE = 1
_LOGITS_DTYPE = DType.FP32
_INDEX_DTYPE = "int32"
# Requests of one length, and requests of different lengths.
_CONTEXT_MODE = "uniform_random"
_RAGGED_CONTEXT_MODE = re.compile(rf"ragged_random_({RAGGED_SHAPE})")
# Score sets a row is timed over; its time is their mean. The
# sampled top-k (more than 64 rows, long keys) estimates a cutoff from 4,096
# keys of a row and rescans the whole row when fewer than top_k keys pass it. A
# launch lasts as long as its slowest row, so one score set reads either
# "a row was rescanned" or "none was".
SCORE_SETS = 32
_SCORE_SET_BYTES = 48 * 1024**3
# The callable's K instantiations (vLLM csrc/libtorch_stable/topk.cu dispatch);
# an indexer over 4-token key pools selects 2048 / 4. Every backend but flashinfer_radix,
# the fork's included, shares this bound; all share the workspace below.
VLLM_TOP_K = frozenset({512, 1024, 2048})
# vLLM's RADIX_TOPK_WORKSPACE_SIZE (model_executor/layers/sparse_attn_indexer.py).
WORKSPACE_BYTES = 1024 * 1024


def require_vllm_top_k(label: str, top_k: int) -> None:
    """Refuse a top_k the persistent_topk callable has no instantiation for.

    The spec is valid; the backend has no kernel for it, so this is
    ProfilerNotImplemented, not ValueError.
    """
    if top_k not in VLLM_TOP_K:
        raise ProfilerNotImplemented(f"{label} requires top_k in {sorted(VLLM_TOP_K)}, got {top_k}")


@dataclass(frozen=True)
class _DsaPersistentTopkDecodeOperands:
    logits_backing: Any
    logits: Any
    lengths: Any
    flat_lengths: Any
    out: Any
    valid_mask: Any
    natural_output: Any
    long_row_indices: Any


@dataclass(frozen=True)
class _DsaPersistentTopkDecodeNativeOperands:
    logits_backing: Any
    logits: Any
    lengths: Any
    flat_lengths: Any
    out: Any
    workspace: Any


def validate_args(
    batch_size: int,
    context_len: int,
    next_n: int,
    max_model_len: int,
    top_k: int,
    logits_row_stride: int,
    logits_dtype: DType | str,
    index_dtype: str,
    context_mode: str,
    *,
    vllm_top_k: bool = True,
) -> tuple[int, int, int, int, int, int, DType, str, str]:
    batch_size = int(batch_size)
    context_len = int(context_len)
    next_n = int(next_n)
    max_model_len = int(max_model_len)
    top_k = int(top_k)
    logits_row_stride = int(logits_row_stride)
    logits_dtype = DType.from_value(logits_dtype)
    index_dtype = str(index_dtype)
    context_mode = str(context_mode)

    # No row cap: topk.cu dispatches any row count (<=4, <=8, >32 filtered, else
    # persistent) and sizes its grid from the device SM count.
    if batch_size < _MIN_BATCH_SIZE:
        raise ValueError(f"dsa_persistent_topk_decode requires batch_size >= 1, got {batch_size}")
    if next_n <= 0:
        raise ValueError(f"dsa_persistent_topk_decode requires next_n > 0, got {next_n}")
    if context_len < 0:
        raise ValueError(f"context_len must be >= 0, got {context_len}")
    if context_len < next_n - 1:
        raise ValueError(
            "context_len must be >= next_n - 1 so every speculative row length is "
            f"nonnegative, got context_len={context_len}, next_n={next_n}"
        )
    # `max_model_len` and `logits_row_stride` are KernelConfig fields, i.e. part
    # of the profile.db cache key, so a different value is a different row family
    # rather than an invalid request. They used to be pinned to one measured
    # value; that recorded coverage, not a kernel law, and every context-domain
    # change had to chase the literal. The real laws are kept below.
    if max_model_len <= 0:
        raise ValueError(f"max_model_len must be > 0, got {max_model_len}")
    if context_len > max_model_len:
        raise ValueError(
            f"context_len must be <= max_model_len, got {context_len} and {max_model_len}"
        )
    if vllm_top_k:
        require_vllm_top_k("dsa_persistent_topk_decode", top_k)
    if logits_row_stride <= 0 or logits_row_stride < max_model_len:
        raise ValueError(
            "logits_row_stride must be positive and >= max_model_len, "
            f"got {logits_row_stride} for max_model_len={max_model_len}"
        )
    if logits_dtype is not _LOGITS_DTYPE:
        raise ValueError(
            f"dsa_persistent_topk_decode requires logits_dtype=fp32, got {logits_dtype.value}"
        )
    if index_dtype != _INDEX_DTYPE:
        raise ValueError(
            f"dsa_persistent_topk_decode requires index_dtype='int32', got {index_dtype!r}"
        )
    if context_mode != _CONTEXT_MODE and not _RAGGED_CONTEXT_MODE.fullmatch(context_mode):
        raise ValueError(
            "dsa_persistent_topk_decode requires context_mode "
            f"{_CONTEXT_MODE} or ragged_random_{{power,exp,one_long}}_fill<1-99>, "
            f"got {context_mode!r}"
        )
    return (
        batch_size,
        context_len,
        next_n,
        max_model_len,
        top_k,
        logits_row_stride,
        logits_dtype,
        index_dtype,
        context_mode,
    )


def request_context_lens(
    batch_size: int, context_len: int, next_n: int, context_mode: str
) -> tuple[int, ...]:
    """Each request's context: the valid length of its last row."""
    ragged = _RAGGED_CONTEXT_MODE.fullmatch(context_mode)
    if ragged is None:
        return (context_len,) * batch_size
    return ragged_context_lens(batch_size, context_len, ragged.group(1), least=next_n)


def _fill_scores(torch: Any, logits: Any, *, device: str, seed: int = 0) -> None:
    logits.normal_(generator=torch.Generator(device=device).manual_seed(seed))


def _build_common_operands(
    torch: Any,
    *,
    batch_size: int,
    context_len: int,
    next_n: int,
    max_model_len: int,
    top_k: int,
    logits_row_stride: int,
    device: str,
    context_mode: str = _CONTEXT_MODE,
) -> tuple[Any, Any, Any, Any, Any]:
    """Build exact logits/length/output storage without row-scaled sources."""
    num_rows = batch_size * next_n
    logits_backing = torch.empty(
        (num_rows, logits_row_stride),
        dtype=torch.float32,
        device=device,
    )
    _fill_scores(torch, logits_backing, device=device)
    logits = logits_backing[:, :max_model_len]

    last_rows = torch.tensor(
        request_context_lens(batch_size, context_len, next_n, context_mode),
        dtype=torch.int32,
        device=device,
    )
    rows_before_last = torch.arange(next_n - 1, -1, -1, dtype=torch.int32, device=device)
    lengths = last_rows.unsqueeze(1) - rows_before_last
    flat_lengths = lengths.view(-1)
    out = torch.empty((num_rows, top_k), dtype=torch.int32, device=device)
    return logits_backing, logits, lengths, flat_lengths, out


def _build_operands(
    torch: Any,
    *,
    batch_size: int,
    context_len: int,
    next_n: int,
    max_model_len: int,
    top_k: int,
    logits_row_stride: int,
    device: str,
    context_mode: str = _CONTEXT_MODE,
) -> _DsaPersistentTopkDecodeOperands:
    """Build exact padded logits and pinned row-major decode lengths."""
    logits_backing, logits, lengths, flat_lengths, out = _build_common_operands(
        torch,
        batch_size=batch_size,
        context_len=context_len,
        next_n=next_n,
        max_model_len=max_model_len,
        top_k=top_k,
        logits_row_stride=logits_row_stride,
        device=device,
        context_mode=context_mode,
    )

    key_positions = torch.arange(max_model_len, dtype=torch.int32, device=device)
    valid_mask = key_positions.unsqueeze(0) < flat_lengths.unsqueeze(1)
    output_positions = torch.arange(top_k, dtype=torch.int32, device=device)
    natural_output = torch.where(
        output_positions.unsqueeze(0) < flat_lengths.unsqueeze(1),
        output_positions.unsqueeze(0),
        torch.full((), -1, dtype=torch.int32, device=device),
    )
    long_row_indices = torch.nonzero(flat_lengths > top_k, as_tuple=False).flatten()
    return _DsaPersistentTopkDecodeOperands(
        logits_backing=logits_backing,
        logits=logits,
        lengths=lengths,
        flat_lengths=flat_lengths,
        out=out,
        valid_mask=valid_mask,
        natural_output=natural_output,
        long_row_indices=long_row_indices,
    )


def build_native_operands(
    torch: Any,
    *,
    batch_size: int,
    context_len: int,
    next_n: int,
    max_model_len: int,
    top_k: int,
    logits_row_stride: int,
    device: str,
    context_mode: str = _CONTEXT_MODE,
) -> _DsaPersistentTopkDecodeNativeOperands:
    """Build production operands without Torch-composite mask/top-k tensors."""
    logits_backing, logits, lengths, flat_lengths, out = _build_common_operands(
        torch,
        batch_size=batch_size,
        context_len=context_len,
        next_n=next_n,
        max_model_len=max_model_len,
        top_k=top_k,
        logits_row_stride=logits_row_stride,
        device=device,
        context_mode=context_mode,
    )
    workspace = torch.empty((WORKSPACE_BYTES,), dtype=torch.uint8, device=device)
    return _DsaPersistentTopkDecodeNativeOperands(
        logits_backing=logits_backing,
        logits=logits,
        lengths=lengths,
        flat_lengths=flat_lengths,
        out=out,
        workspace=workspace,
    )


def _torch_composite(operands: _DsaPersistentTopkDecodeOperands) -> Any:
    """Write all K slots through a vectorized, loop-free Torch composite."""
    operands.out.copy_(operands.natural_output)
    if operands.long_row_indices.numel() == 0:
        return operands.out

    long_logits = operands.logits.index_select(0, operands.long_row_indices)
    long_mask = operands.valid_mask.index_select(0, operands.long_row_indices)
    scores = long_logits.masked_fill(~long_mask, float("-inf"))
    selected = scores.topk(
        operands.out.shape[1],
        dim=1,
        largest=True,
        sorted=True,
    ).indices.to(dtype=operands.out.dtype)
    operands.out.index_copy_(0, operands.long_row_indices, selected)
    return operands.out


def _validate_semantics(
    torch: Any,
    operands: _DsaPersistentTopkDecodeOperands,
    *,
    top_k: int,
    max_seq_len: int,
) -> None:
    """Compare the constructed CUDA operands with the committed reference."""
    from profiling.runners.attention.dsa_persistent_topk_decode_reference import (
        dsa_persistent_topk_decode_reference,
    )

    logits_before = operands.logits_backing.clone()
    lengths_before = operands.lengths.clone()
    expected = torch.empty_like(operands.out)
    out_storage = operands.out.untyped_storage().data_ptr()
    actual = _torch_composite(operands)
    dsa_persistent_topk_decode_reference(
        operands.logits,
        operands.lengths,
        expected,
        top_k=top_k,
        max_seq_len=max_seq_len,
    )

    short_rows = torch.nonzero(
        operands.flat_lengths <= top_k,
        as_tuple=False,
    ).flatten()
    if short_rows.numel() and not torch.equal(
        actual.index_select(0, short_rows),
        expected.index_select(0, short_rows),
    ):
        raise RuntimeError("Torch composite disagrees with natural/-1 reference rows")

    if operands.long_row_indices.numel():
        actual_long = actual.index_select(0, operands.long_row_indices).to(torch.int64)
        expected_long = expected.index_select(0, operands.long_row_indices).to(torch.int64)
        actual_sets = actual_long.sort(dim=1).values
        expected_sets = expected_long.sort(dim=1).values
        if not torch.equal(actual_sets, expected_sets):
            raise RuntimeError("Torch composite disagrees with long-row reference selections")
        actual_values = operands.logits.index_select(0, operands.long_row_indices).gather(
            1, actual_long
        )
        expected_values = operands.logits.index_select(0, operands.long_row_indices).gather(
            1, expected_long
        )
        if not torch.equal(
            actual_values.sort(dim=1).values,
            expected_values.sort(dim=1).values,
        ):
            raise RuntimeError("Torch composite disagrees with long-row reference values")

    if actual is not operands.out or operands.out.untyped_storage().data_ptr() != out_storage:
        raise RuntimeError("Torch composite did not preserve caller-owned output storage")
    if not torch.equal(operands.logits_backing, logits_before):
        raise RuntimeError("Torch composite mutated logits")
    if not torch.equal(operands.lengths, lengths_before):
        raise RuntimeError("Torch composite mutated lengths")
    for tensor in (operands.logits, operands.lengths):
        if torch._C._overlaps(operands.out, tensor):
            raise RuntimeError("Torch composite output aliases an input")


def native_call(
    op: Any,
    operands: _DsaPersistentTopkDecodeNativeOperands,
    *,
    top_k: int,
    max_seq_len: int,
) -> None:
    """Call a persistent or cooperative top-k op on the shared operands: the
    image vLLM's ``persistent_topk`` or its
    ``cooperative_topk`` (same signature)."""
    return op(
        operands.logits,
        operands.lengths,
        operands.out,
        operands.workspace,
        top_k,
        max_seq_len,
    )


def validate_native_semantics(
    torch: Any,
    op: Any,
    operands: _DsaPersistentTopkDecodeNativeOperands,
    *,
    top_k: int,
    max_seq_len: int,
) -> None:
    """Compare native output with the committed semantic reference."""
    from profiling.runners.attention.dsa_persistent_topk_decode_reference import (
        dsa_persistent_topk_decode_reference,
    )

    logits_before = operands.logits_backing.clone()
    lengths_before = operands.lengths.clone()
    expected = torch.empty_like(operands.out)
    out_storage = operands.out.untyped_storage().data_ptr()
    workspace_storage = operands.workspace.untyped_storage().data_ptr()
    returned = native_call(
        op,
        operands,
        top_k=top_k,
        max_seq_len=max_seq_len,
    )
    dsa_persistent_topk_decode_reference(
        operands.logits,
        operands.lengths,
        expected,
        top_k=top_k,
        max_seq_len=max_seq_len,
    )

    short_rows = torch.nonzero(
        operands.flat_lengths <= top_k,
        as_tuple=False,
    ).flatten()
    if short_rows.numel() and not torch.equal(
        operands.out.index_select(0, short_rows),
        expected.index_select(0, short_rows),
    ):
        raise RuntimeError("pinned CUDA disagrees with natural/-1 reference rows")

    long_rows = torch.nonzero(operands.flat_lengths > top_k, as_tuple=False).flatten()
    if long_rows.numel():
        actual_long = operands.out.index_select(0, long_rows).to(torch.int64)
        expected_long = expected.index_select(0, long_rows).to(torch.int64)
        if bool((actual_long < 0).any()) or bool(
            (actual_long >= operands.flat_lengths.index_select(0, long_rows).unsqueeze(1)).any()
        ):
            raise RuntimeError("persistent CUDA returned an out-of-range long-row index")
        if bool((actual_long.sort(dim=1).values.diff(dim=1) == 0).any()):
            raise RuntimeError("persistent CUDA returned duplicate long-row indices")
        long_logits = operands.logits.index_select(0, long_rows)
        actual_values = long_logits.gather(1, actual_long)
        expected_values = long_logits.gather(1, expected_long)
        # A selection that differs from the reference only among scores equal to
        # the k-th is still a top_k: ties have no defined winner, and drawn
        # scores tie in FP32 (the op itself breaks ties differently from call
        # to call). Only a different value multiset fails.
        value_rows = (actual_values.sort(1).values != expected_values.sort(1).values).any(1)
        if bool(value_rows.any()):
            raise RuntimeError("persistent CUDA disagrees with long-row reference values")

    if returned is not None:
        raise RuntimeError("pinned persistent_topk must return None")
    if operands.out.untyped_storage().data_ptr() != out_storage:
        raise RuntimeError("pinned CUDA did not preserve caller-owned output storage")
    if operands.workspace.untyped_storage().data_ptr() != workspace_storage:
        raise RuntimeError("pinned CUDA did not preserve caller-owned workspace storage")
    if not torch.equal(operands.logits_backing, logits_before):
        raise RuntimeError("pinned CUDA mutated logits")
    if not torch.equal(operands.lengths, lengths_before):
        raise RuntimeError("pinned CUDA mutated lengths")
    for tensor in (operands.logits, operands.lengths, operands.workspace):
        if torch._C._overlaps(operands.out, tensor):
            raise RuntimeError("pinned CUDA output aliases another operand")


def native_time_and_energy(
    torch: Any,
    op: Any,
    operands: _DsaPersistentTopkDecodeNativeOperands,
    *,
    context_len: int,
    top_k: int,
    max_seq_len: int,
) -> tuple[float, float]:
    """Mean kernel time (ms) and energy (J) of the op over ``SCORE_SETS`` score sets.

    Each set is ``operands`` with scores drawn from its own seed, and all are launched
    equally often. As many sets as fit ``_SCORE_SET_BYTES`` are filled at a time.
    """
    rows, stride = operands.logits_backing.shape
    at_once = max(1, min(SCORE_SETS, _SCORE_SET_BYTES // (4 * rows * stride)))
    # Only the first context_len scores of a row are valid; a read past them
    # would select an infinite score.
    backing = torch.full(
        (at_once * rows, stride), float("inf"), dtype=torch.float32, device=operands.logits.device
    )
    width = operands.logits.shape[1]
    total_ms = energy_j = 0.0
    for first in range(0, SCORE_SETS, at_once):
        seeds = range(first, min(first + at_once, SCORE_SETS))
        sets = []
        for slot, seed in enumerate(seeds):
            block = backing[slot * rows : (slot + 1) * rows]
            _fill_scores(torch, block[:, :context_len], device=block.device, seed=seed)
            sets.append(replace(operands, logits_backing=block, logits=block[:, :width]))
        turn = itertools.cycle(sets)

        def next_set(turn: Any = turn) -> None:
            return native_call(op, next(turn), top_k=top_k, max_seq_len=max_seq_len)

        torch.cuda.synchronize()
        # The op fills its workspace first, with a memset of its own.
        mean_ms = Timer.cupti(next_set, warmup=5, cycle=len(sets), copies=COUNT_COPIES)
        total_ms += mean_ms * len(sets)
        if first == 0:
            energy_j = Energy.perf(next_set, warmup=5, per_iter_time_ms=mean_ms)
    return total_ms / SCORE_SETS, energy_j


def logical_bytes(
    *,
    batch_size: int,
    context_len: int,
    next_n: int,
    top_k: int,
    context_mode: str = _CONTEXT_MODE,
) -> int:
    """Return valid-logit, length-metadata, and output logical traffic."""
    if batch_size <= 0:
        raise ValueError("batch_size must be > 0")
    if next_n <= 0:
        raise ValueError("next_n must be > 0")
    if context_len < next_n - 1:
        raise ValueError("context_len must be >= next_n - 1")
    if top_k <= 0:
        raise ValueError("top_k must be > 0")
    num_rows = batch_size * next_n
    valid_logits = sum(
        next_n * (2 * length - next_n + 1) // 2
        for length in request_context_lens(batch_size, context_len, next_n, context_mode)
    )
    return 4 * valid_logits + 4 * num_rows + 4 * num_rows * top_k


def profile_dsa_persistent_topk_decode_torch(
    batch_size: int,
    context_len: int,
    next_n: int,
    max_model_len: int,
    top_k: int,
    logits_row_stride: int,
    logits_dtype: DType | str,
    index_dtype: str,
    context_mode: str,
) -> ComputeMetrics:
    """Profile the complete Torch persistent decode top-k semantic composite."""
    (
        batch_size,
        context_len,
        next_n,
        max_model_len,
        top_k,
        logits_row_stride,
        _logits_dtype,
        _index_dtype,
        context_mode,
    ) = validate_args(
        batch_size,
        context_len,
        next_n,
        max_model_len,
        top_k,
        logits_row_stride,
        logits_dtype,
        index_dtype,
        context_mode,
    )
    try:
        import torch
    except ImportError as exc:
        raise ProfilerNotImplemented(
            "torch is required for the torch dsa_persistent_topk_decode backend"
        ) from exc

    try:
        operands = _build_operands(
            torch,
            batch_size=batch_size,
            context_len=context_len,
            next_n=next_n,
            max_model_len=max_model_len,
            top_k=top_k,
            logits_row_stride=logits_row_stride,
            device="cuda",
            context_mode=context_mode,
        )
        _validate_semantics(
            torch,
            operands,
            top_k=top_k,
            max_seq_len=context_len,
        )

        def kernel() -> Any:
            return _torch_composite(operands)

        # Rows no longer than top_k are only copied.
        time_ms = Timer.cupti(kernel, warmup=5, copies=COUNT_COPIES)
        energy_j = Energy.perf(kernel, warmup=5, per_iter_time_ms=time_ms)
        # Logical traffic counts valid FP32 logits, one int32 length per row,
        # and all int32 output slots. It excludes padded columns, persistent
        # scratch workspace, Torch intermediates, and physical transactions.
        num_bytes = logical_bytes(
            batch_size=batch_size,
            context_len=context_len,
            next_n=next_n,
            top_k=top_k,
            context_mode=context_mode,
        )
        bandwidth_gbps = num_bytes / (time_ms / 1000.0) / 1e9 if time_ms > 0 else 0.0
        return ComputeMetrics(
            time_ms=float(time_ms),
            tflops=0.0,
            memory_bandwidth_gbps=float(bandwidth_gbps),
            energy_j=float(energy_j),
        )
    except RuntimeError as exc:
        raise KernelLaunchFailed(str(exc)) from exc


def _load_native_op(torch: Any) -> Any:
    try:
        from vllm import _custom_ops  # noqa: F401
    except ImportError as exc:
        raise ProfilerNotImplemented("persistent_topk requires the vLLM environment") from exc
    return torch.ops._C.persistent_topk


def profile_dsa_persistent_topk_decode_vllm_cuda(
    batch_size: int,
    context_len: int,
    next_n: int,
    max_model_len: int,
    top_k: int,
    logits_row_stride: int,
    logits_dtype: DType | str,
    index_dtype: str,
    context_mode: str,
) -> ComputeMetrics:
    """Profile the persistent callable of the image vLLM.

    For an indexer over key pools (``top_k`` 512), ``context_len`` is the row's pool
    count and ``max_model_len`` the token-wide logits width. The call passes
    ``max_seq_len = context_len``; production passes the batch's token maximum,
    which only gates the <=32-row cooperative radix setup (``> 32768``).
    """
    return _profile_vllm_cuda(
        batch_size,
        context_len,
        next_n,
        max_model_len,
        top_k,
        logits_row_stride,
        logits_dtype,
        index_dtype,
        context_mode,
        graph_max_seq_len=False,
    )


def profile_dsa_persistent_topk_decode_vllm_cuda_graph(
    batch_size: int,
    context_len: int,
    next_n: int,
    max_model_len: int,
    top_k: int,
    logits_row_stride: int,
    logits_dtype: DType | str,
    index_dtype: str,
    context_mode: str,
) -> ComputeMetrics:
    """Profile the persistent callable as a captured CUDA graph replays it.

    A decode step under a full CUDA graph runs the call recorded at capture,
    whose host ``max_seq_len`` is the capture-time bound, ``max_model_len``
    (vLLM ``v1/worker/gpu/model_states/mamba_hybrid.py`` ``for_capture``), not
    the batch's longest row. ``persistent_topk`` picks its path from that host
    value, and from 98304 up it runs ``sampled_topk_kernel`` whatever the rows
    hold. This backend passes ``max_seq_len = max_model_len``; the rows are the
    same as ``vllm_cuda``'s.
    """
    return _profile_vllm_cuda(
        batch_size,
        context_len,
        next_n,
        max_model_len,
        top_k,
        logits_row_stride,
        logits_dtype,
        index_dtype,
        context_mode,
        graph_max_seq_len=True,
    )


def _profile_vllm_cuda(
    batch_size: int,
    context_len: int,
    next_n: int,
    max_model_len: int,
    top_k: int,
    logits_row_stride: int,
    logits_dtype: DType | str,
    index_dtype: str,
    context_mode: str,
    *,
    graph_max_seq_len: bool,
) -> ComputeMetrics:
    (
        batch_size,
        context_len,
        next_n,
        max_model_len,
        top_k,
        logits_row_stride,
        _logits_dtype,
        _index_dtype,
        context_mode,
    ) = validate_args(
        batch_size,
        context_len,
        next_n,
        max_model_len,
        top_k,
        logits_row_stride,
        logits_dtype,
        index_dtype,
        context_mode,
    )
    # The host bound the call is launched with: the row length eagerly, the
    # capture-time max_model_len under a CUDA graph.
    max_seq_len = max_model_len if graph_max_seq_len else context_len
    try:
        import torch
    except ImportError as exc:
        raise ProfilerNotImplemented(
            "torch is required for the vllm_cuda dsa_persistent_topk_decode backend"
        ) from exc

    op = _load_native_op(torch)

    try:
        operands = build_native_operands(
            torch,
            batch_size=batch_size,
            context_len=context_len,
            next_n=next_n,
            max_model_len=max_model_len,
            top_k=top_k,
            logits_row_stride=logits_row_stride,
            device="cuda",
            context_mode=context_mode,
        )
        validate_native_semantics(
            torch,
            op,
            operands,
            top_k=top_k,
            max_seq_len=max_seq_len,
        )

        # Correctness above is the exact-shape first launch. CUPTI, not CUDA
        # events: these kernels take 2-22 us and an event pair also counts the
        # launch gap (1.03x to 3.80x over 80 specs, median 1.24x).
        time_ms, energy_j = native_time_and_energy(
            torch,
            op,
            operands,
            context_len=context_len,
            top_k=top_k,
            max_seq_len=max_seq_len,
        )
        # Logical traffic counts valid FP32 logits, one int32 length per row,
        # and all int32 output slots. It excludes the 1 MiB scratch workspace,
        # padded logits, intermediates, and physical memory transactions.
        num_bytes = logical_bytes(
            batch_size=batch_size,
            context_len=context_len,
            next_n=next_n,
            top_k=top_k,
            context_mode=context_mode,
        )
        bandwidth_gbps = num_bytes / (time_ms / 1000.0) / 1e9 if time_ms > 0 else 0.0
        return ComputeMetrics(
            time_ms=float(time_ms),
            tflops=0.0,
            memory_bandwidth_gbps=float(bandwidth_gbps),
            energy_j=float(energy_j),
        )
    except RuntimeError as exc:
        raise KernelLaunchFailed(str(exc)) from exc
