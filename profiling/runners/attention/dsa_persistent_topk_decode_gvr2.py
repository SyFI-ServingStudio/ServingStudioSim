"""Profile FlashInfer's gvr_2 varlen top-k, the QSA indexer's SM100 selection.

vLLM's Qwen4Exp QSA indexer selects with ``gvr2_topk_host.run_varlen`` when the
platform is SM100, ``k`` is 512, 1024 or 2048 and the logits width is a multiple
of four (``models/qwen4_exp/nvidia/ops/qsa_indexer.py`` ``_gvr2_topk``); the
cooperative and persistent kernels are then only the fallback. Every row is its
own request (``next_n=1``, ``compress_ratio=1``) with its visible block count as
its length, and ``max_seq_len`` is the logits width, so the call reads nothing on
the host.

Two backends, because the two calls run different engines:

- ``flashinfer_gvr2``: the decode call, the hint-free in-kernel varlen engine.
- ``flashinfer_gvr2_prefill``: the prefill call, which passes zero ``row_starts``
  and runs the windowed prefill engines (a register rung when the width fits
  one, else one CTA per row). vLLM's prefill logits row is the batch's longest
  visible group count rounded up to 64 columns, so the profiled row is
  ``context_len`` rounded up to 64.

Operands and the exactness check are the persistent runner's: rows of a
request see consecutive lengths ``context_len - next_n + 1 .. context_len``.
"""

from __future__ import annotations

from functools import partial
from typing import Any

from profiling.db.args import DType
from profiling.profilers.energy import Energy
from profiling.profilers.timer import Timer
from profiling.runners.attention.dsa_persistent_topk_decode import (
    build_native_operands,
    logical_bytes,
    native_call,
    validate_args,
    validate_native_semantics,
)
from profiling.runners.exceptions import KernelLaunchFailed, ProfilerNotImplemented
from profiling.runners.metrics import ComputeMetrics

_TOP_KS = (512, 1024, 2048)
_PREFILL_ROW_ALIGN = 64


def _gvr2_op(run_varlen: Any, row_starts: Any) -> Any:
    """A callable with the persistent op's signature."""

    def op(logits: Any, lengths: Any, out: Any, _workspace: Any, top_k: int, _max: int) -> None:
        run_varlen(
            logits,
            None,
            lengths.view(-1),
            out,
            next_n=1,
            compress_ratio=1,
            max_seq_len=logits.shape[1],
            top_k=top_k,
            row_starts=row_starts,
        )

    return op


def _profile(
    prefill: bool,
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
    backend = "dsa_persistent_topk_decode:flashinfer_gvr2" + ("_prefill" if prefill else "")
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
    if top_k not in _TOP_KS:
        raise ProfilerNotImplemented(f"{backend} needs k in {_TOP_KS}, got {top_k}")
    if prefill:
        if next_n != 1:
            raise ProfilerNotImplemented(f"{backend} selects one row per request")
        # The call's logits are exactly as wide as the rounded longest row.
        width = min(
            max(_PREFILL_ROW_ALIGN, -(-context_len // _PREFILL_ROW_ALIGN) * _PREFILL_ROW_ALIGN),
            max_model_len,
        )
        max_model_len = logits_row_stride = width
    if max_model_len != logits_row_stride or logits_row_stride % 4:
        raise ProfilerNotImplemented(
            f"{backend} reads contiguous logits whose width is a multiple of 4"
        )
    try:
        import torch
        from flashinfer.topk_varlen.kernels.gvr2_topk_host import run_varlen
    except ImportError as exc:
        raise ProfilerNotImplemented(f"{backend} requires FlashInfer gvr_2") from exc
    if torch.cuda.get_device_capability()[0] != 10:
        raise ProfilerNotImplemented(f"{backend} runs on the SM100 family only")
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
        num_rows = batch_size * next_n
        row_starts = torch.zeros(num_rows, dtype=torch.int32, device="cuda") if prefill else None
        op = _gvr2_op(run_varlen, row_starts)
        validate_native_semantics(torch, op, operands, top_k=top_k, max_seq_len=context_len)
        kernel = partial(native_call, op, operands, top_k=top_k, max_seq_len=context_len)

        torch.cuda.synchronize()
        time_ms = Timer.cupti(kernel, warmup=5)
        energy_j = Energy.perf(kernel, warmup=5, per_iter_time_ms=time_ms)
        num_bytes = logical_bytes(
            batch_size=batch_size, context_len=context_len, next_n=next_n, top_k=top_k
        )
        return ComputeMetrics(
            time_ms=float(time_ms),
            tflops=0.0,
            memory_bandwidth_gbps=float(num_bytes / (time_ms / 1000.0) / 1e9),
            energy_j=float(energy_j),
        )
    except RuntimeError as exc:
        raise KernelLaunchFailed(str(exc)) from exc


def profile_dsa_persistent_topk_decode_flashinfer_gvr2(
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
    return _profile(
        False,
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


def profile_dsa_persistent_topk_decode_flashinfer_gvr2_prefill(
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
    return _profile(
        True,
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


__all__ = [
    "profile_dsa_persistent_topk_decode_flashinfer_gvr2",
    "profile_dsa_persistent_topk_decode_flashinfer_gvr2_prefill",
]
