"""Profilers for persistent decode top-k: the DSA indexer (GLM-5.x) and the QSA
indexer (Qwen4Exp) alike.

Logits come in these context modes: ``uniform`` (every row holds the same
increasing sequence), ``uniform_random`` (same lengths, seeded normal scores)
``uniform_measured`` (same lengths, seeded draws from a measured live-indexer
score distribution) and ``ragged_measured_*`` (the same scores, requests of
different lengths, ``_ragged_contexts``); the fork backend's ``max_ragged`` lives in
``dsa_persistent_topk_decode_fork``. The helpers here (operands, reference check, logical bytes,
the call) are shared with ``dsa_persistent_topk_decode_cooperative``, which
times vLLM's ``cooperative_topk`` on the same operands.

The Torch backend times the complete vectorized semantic composite. The
production backend packages a corrected vLLM v0.23-derived
``persistent_topk``: lengths through ``top_k`` retain the pinned natural-index
writer, while every longer row uses the bundled cooperative radix path. Its
workspace memset and one persistent kernel write all ``top_k`` slots. The
indexer's separate outer global index-buffer fill remains excluded. The
corrected extension is compiled for ``sm_90`` only, so every other device calls
the image vLLM's own ``persistent_topk`` (the alignment fork, upstream base
04730e8). The previous image's build (3f667d7eb) had a tie-overflow bug in its
buffered selection paths (``_overflow_buffer``), which the correctness check
still allows for.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from profiling.db.args import DType
from profiling.profilers.energy import Energy
from profiling.profilers.timer import Timer
from profiling.runners.attention._ragged_contexts import RAGGED_SHAPE, ragged_context_lens
from profiling.runners.exceptions import KernelLaunchFailed, ProfilerNotImplemented
from profiling.runners.metrics import ComputeMetrics

_MIN_BATCH_SIZE = 1
_LOGITS_DTYPE = DType.FP32
_INDEX_DTYPE = "int32"
_CONTEXT_MODE = "uniform"
# Uniform lengths over seeded normal logits. The radix select's work follows
# the score distribution: on B200, 1024 rows of 8192 cost 42.2 µs on the
# increasing template padded to 65536 columns, 30.6 µs on the same template
# spanning only the valid columns, and 35.1 µs on normal scores, which is what
# a live indexer's continuous scores look like.
_RANDOM_CONTEXT_MODE = "uniform_random"
# Uniform lengths over i.i.d. scores drawn from a measured live-indexer score
# distribution: the inverse CDF below, piecewise linear in probability. It is
# the mean quantile function of 48 decode rows (37,500 and 75,000 valid pools,
# 4-token pools) dumped from a real DSA kpool-indexer decode on long text.
# Replaying those real rows on B200 against this template agrees within -5..+1%
# (median, 128-640 rows); standard-normal scores read +10..+21% and the
# increasing template +50..+59%.
_MEASURED_CONTEXT_MODE = "uniform_measured"
_CONTEXT_MODES = (_CONTEXT_MODE, _RANDOM_CONTEXT_MODE, _MEASURED_CONTEXT_MODE)
# The measured scores over requests of different lengths.
_RAGGED_CONTEXT_MODE = re.compile(rf"ragged_measured_({RAGGED_SHAPE})")
# fmt: off
_MEASURED_SCORE_PROBABILITIES = (
    0, 0.01875, 0.0375, 0.05625, 0.075, 0.09375, 0.1125, 0.13125,
    0.15, 0.16875, 0.1875, 0.20625, 0.225, 0.24375, 0.2625, 0.28125,
    0.3, 0.31875, 0.3375, 0.35625, 0.375, 0.39375, 0.4125, 0.43125,
    0.45, 0.46875, 0.4875, 0.50625, 0.525, 0.54375, 0.5625, 0.58125,
    0.6, 0.61875, 0.6375, 0.65625, 0.675, 0.69375, 0.7125, 0.73125,
    0.75, 0.76875, 0.7875, 0.80625, 0.825, 0.84375, 0.8625, 0.88125,
    0.9, 0.90225, 0.9045, 0.90675, 0.909, 0.91125, 0.9135, 0.91575,
    0.918, 0.92025, 0.9225, 0.92475, 0.927, 0.92925, 0.9315, 0.93375,
    0.936, 0.93825, 0.9405, 0.94275, 0.945, 0.94725, 0.9495, 0.95175,
    0.954, 0.95625, 0.9585, 0.96075, 0.963, 0.96525, 0.9675, 0.96975,
    0.972, 0.97425, 0.9765, 0.97875, 0.981, 0.98325, 0.9855, 0.98775,
    0.99, 0.99025, 0.9905, 0.99075, 0.991, 0.99125, 0.9915, 0.99175,
    0.992, 0.99225, 0.9925, 0.99275, 0.993, 0.99325, 0.9935, 0.99375,
    0.994, 0.99425, 0.9945, 0.99475, 0.995, 0.99525, 0.9955, 0.99575,
    0.996, 0.99625, 0.9965, 0.99675, 0.997, 0.99725, 0.9975, 0.99775,
    0.998, 0.99825, 0.9985, 0.99875, 0.999, 0.99925, 0.9995, 0.99975,
    1,
)
_MEASURED_SCORE_QUANTILES = (
    -208.313, -160.212, -149.989, -142.902, -137.288, -132.451, -128.181, -124.326,
    -120.803, -117.546, -114.506, -111.644, -108.958, -106.425, -104.002, -101.695,
    -99.487, -97.338, -95.271, -93.246, -91.263, -89.324, -87.425, -85.565,
    -83.731, -81.896, -80.096, -78.294, -76.505, -74.708, -72.915, -71.114,
    -69.304, -67.451, -65.584, -63.687, -61.763, -59.782, -57.754, -55.671,
    -53.516, -51.27, -48.944, -46.47, -43.866, -41.063, -38.021, -34.689,
    -30.988, -30.511, -30.031, -29.534, -29.027, -28.506, -27.979, -27.443,
    -26.903, -26.341, -25.775, -25.181, -24.597, -23.989, -23.358, -22.726,
    -22.067, -21.392, -20.687, -19.982, -19.257, -18.493, -17.712, -16.894,
    -16.043, -15.156, -14.246, -13.283, -12.267, -11.188, -10.06, -8.86,
    -7.616, -6.227, -4.734, -3.093, -1.339, 0.633, 2.887, 5.548,
    8.644, 9.019, 9.416, 9.813, 10.21, 10.613, 11.053, 11.493,
    11.933, 12.388, 12.888, 13.388, 13.888, 14.411, 14.976, 15.541,
    16.106, 16.714, 17.378, 18.041, 18.704, 19.422, 20.189, 20.956,
    21.723, 22.628, 23.615, 24.603, 25.59, 26.908, 28.354, 29.801,
    31.248, 33.424, 35.768, 38.112, 40.456, 60.701, 82.797, 104.894,
    126.991,
)
# fmt: on
# Rows filled per draw, so the inverse-CDF temporaries stay a fraction of the
# logits allocation.
_MEASURED_FILL_ROWS = 64
# The callable's K instantiations (vLLM csrc/libtorch_stable/topk.cu dispatch);
# an indexer over 4-token key pools selects 2048 / 4. Every backend, the fork's and
# the Torch reference's included, shares this bound and the workspace below.
VLLM_TOP_K = frozenset({512, 1024, 2048})
# The corrected extension builds SASS for sm_90 only
# (dsa_persistent_topk_native/loader.py `_CUDA_CFLAGS`).
_NATIVE_EXTENSION_CAPABILITY = (9, 0)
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
    if context_mode not in _CONTEXT_MODES and not _RAGGED_CONTEXT_MODE.fullmatch(context_mode):
        raise ValueError(
            "dsa_persistent_topk_decode requires context_mode in "
            f"{_CONTEXT_MODES} or ragged_measured_{{power,exp,one_long}}_fill<1-99>, "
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


def _uses_native_extension(torch: Any) -> bool:
    """True when the device can run the corrected sm_90 extension."""
    capability = tuple(torch.cuda.get_device_capability(torch.cuda.current_device()))
    return capability == _NATIVE_EXTENSION_CAPABILITY


def _fill_measured_scores(torch: Any, logits_backing: Any, *, device: str) -> None:
    """Fill rows in place with seeded i.i.d. draws from the measured score inverse CDF."""
    probabilities = torch.tensor(_MEASURED_SCORE_PROBABILITIES, dtype=torch.float32, device=device)
    quantiles = torch.tensor(_MEASURED_SCORE_QUANTILES, dtype=torch.float32, device=device)
    generator = torch.Generator(device=device).manual_seed(0)
    last = len(_MEASURED_SCORE_PROBABILITIES) - 2
    for start in range(0, logits_backing.shape[0], _MEASURED_FILL_ROWS):
        rows = logits_backing[start : start + _MEASURED_FILL_ROWS]
        u = torch.rand(rows.shape, generator=generator, dtype=torch.float32, device=device)
        index = (torch.searchsorted(probabilities, u, right=True) - 1).clamp_(0, last)
        lo, hi = probabilities[index], probabilities[index + 1]
        fraction = (u - lo) / (hi - lo)
        rows.copy_(torch.lerp(quantiles[index], quantiles[index + 1], fraction))
        del u, index, lo, hi, fraction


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
    if context_mode == _RANDOM_CONTEXT_MODE:
        # Filled in place: no second [B*next_n, row_stride] source.
        generator = torch.Generator(device=device).manual_seed(0)
        logits_backing.normal_(generator=generator)
    elif context_mode == _MEASURED_CONTEXT_MODE or _RAGGED_CONTEXT_MODE.fullmatch(context_mode):
        _fill_measured_scores(torch, logits_backing, device=device)
    else:
        # One row-sized template broadcasts into the exact padded production
        # allocation. Never materialize a second [B*next_n, row_stride] source.
        column_template = torch.linspace(
            -1.0,
            1.0,
            logits_row_stride,
            dtype=torch.float32,
            device=device,
        )
        logits_backing.copy_(column_template)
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
    corrected extension, the image vLLM's ``persistent_topk`` or its
    ``cooperative_topk`` (same signature)."""
    return op(
        operands.logits,
        operands.lengths,
        operands.out,
        operands.workspace,
        top_k,
        max_seq_len,
    )


def _fp16_key_bin(torch: Any, values: Any, shift: int) -> Any:
    """The kernel's fp16 sign-magnitude key, keeping its top ``16 - shift`` bits."""
    bits = values.to(torch.float16).view(torch.int16).to(torch.int32) & 0xFFFF
    key = torch.where((bits & 0x8000) != 0, (~bits) & 0xFFFF, bits | 0x8000)
    return key >> shift


def _overflow_buffer(num_rows: int, length: int, top_k: int) -> tuple[int, int] | None:
    """``(bin shift, buffered items)`` of the image vLLM kernel path a row takes, if it buffers.

    Each buffered path keeps at most that many threshold-bin candidates and
    silently drops the rest, so its top-k is wrong when the bin overflows
    (captures 20260925_0 and _4). The timing is still the production kernel's.
    """
    if num_rows > 32:
        # FilteredTopK: >32K rows bin by 8 bits into FILTERED_TOPK_SMEM_INPUT_SIZE;
        # the <=32K short path bins by 12 bits and keeps top_k ties.
        return (8, 16384) if length > 32768 else (4, top_k)
    if length <= 8192:
        return 5, 3708  # decode path: 11-bit bins, DBUF items
    if length <= 32768:
        return 8, 4096  # medium histogram_256_topk: MAX_BUFFERED_ITEMS
    return None  # cooperative radix path buffers nothing


def _medium_overflow_explains(
    torch: Any,
    row_logits: Any,
    actual_indices: Any,
    expected_values: Any,
    num_rows: int = 1,
) -> bool:
    """Return whether a threshold-bin buffer overflow accounts for one bad row.

    The row must take a buffering path, its threshold bin (the bin of the
    reference k-th value) must hold more candidates than that path buffers, and
    the kernel must still have selected every element strictly above that bin
    and nothing below it -- only the threshold-bin tie-break may differ.
    """
    path = _overflow_buffer(num_rows, int(row_logits.numel()), int(actual_indices.numel()))
    if path is None:
        return False
    shift, buffered_items = path
    bins = _fp16_key_bin(torch, row_logits, shift)
    threshold = int(_fp16_key_bin(torch, expected_values.min().reshape(1), shift)[0])
    if int((bins == threshold).sum()) <= buffered_items:
        return False
    selected_bins = bins.index_select(0, actual_indices)
    if bool((selected_bins < threshold).any()):
        return False
    return int((selected_bins > threshold).sum()) == int((bins > threshold).sum())


def validate_native_semantics(
    torch: Any,
    op: Any,
    operands: _DsaPersistentTopkDecodeNativeOperands,
    *,
    top_k: int,
    max_seq_len: int,
    overflow_allowed: bool = False,
) -> None:
    """Compare native output with the committed semantic reference.

    ``overflow_allowed`` accepts a mismatching long row only when a buffer
    overflow fully explains it (``_medium_overflow_explains``).
    """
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
        # scores tie in FP32 (uniform_measured rows; the op itself breaks ties
        # differently from call to call). Only a different value multiset fails.
        value_rows = (actual_values.sort(1).values != expected_values.sort(1).values).any(1)
        for position in torch.nonzero(value_rows).flatten().tolist():
            length = int(operands.flat_lengths[long_rows[position]])
            if not (
                overflow_allowed
                and _medium_overflow_explains(
                    torch,
                    long_logits[position, :length],
                    actual_long[position],
                    expected_values[position],
                    num_rows=int(operands.flat_lengths.numel()),
                )
            ):
                raise RuntimeError("pinned CUDA disagrees with long-row reference values")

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

        time_ms = Timer.cuda_event(kernel, warmup=5)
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
    if not _uses_native_extension(torch):
        try:
            from vllm import _custom_ops  # noqa: F401
        except ImportError as exc:
            raise ProfilerNotImplemented(
                "the image vLLM extension is required for persistent top-k on devices "
                "other than sm_90, where the corrected extension is not built"
            ) from exc
        return torch.ops._C.persistent_topk

    from profiling.runners.attention.dsa_persistent_topk_native import (
        NativeExtensionBuildError,
        NativeExtensionLoadError,
        NativeExtensionUnsupported,
        load_persistent_topk_op,
    )

    try:
        return load_persistent_topk_op(torch)
    except NativeExtensionUnsupported as exc:
        raise ProfilerNotImplemented(str(exc)) from exc
    except (NativeExtensionBuildError, NativeExtensionLoadError) as exc:
        raise KernelLaunchFailed(str(exc)) from exc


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
    """Profile the persistent callable (corrected v0.23 on sm_90, image vLLM elsewhere).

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

    # The image vLLM op carries the known buffered-path overflow bug; the
    # corrected sm_90 extension does not, so only the former is tolerated.
    overflow_allowed = not _uses_native_extension(torch)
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
            overflow_allowed=overflow_allowed,
        )

        def kernel() -> None:
            return native_call(
                op,
                operands,
                top_k=top_k,
                max_seq_len=max_seq_len,
            )

        # Correctness above is the exact-shape first launch. Synchronize before
        # formal timing so source verification, build/load, and setup are absent.
        torch.cuda.synchronize()
        # CUPTI, not CUDA events. This was the only production backend in the
        # table still on `Timer.cuda_event`; the other 97 runner call sites all
        # price kernel-only time, and summing a launch-inclusive row into a cost
        # tree with kernel-only rows charges this kernel's dispatch twice.
        #
        # Measured over 80 stride-sampled specs (job 613): the event timer reads
        # 1.03x to 3.80x the CUPTI time, median 1.24x, and never less. These
        # kernels are 2-22 us, so a ~5 us launch gap is most of the difference,
        # and the ratio is largest on the smallest shapes. Taking the
        # measurement also cost 1.5 s/spec under events (a flat
        # 3 x DEFAULT_MIN_DURATION_MS, no drift probe) against 0.120 s/spec
        # under CUPTI's adaptive budget -- 670 s of a full fill's 3151 GPU-s.
        time_ms = Timer.cupti(kernel, warmup=5)
        energy_j = Energy.perf(kernel, warmup=5, per_iter_time_ms=time_ms)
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
