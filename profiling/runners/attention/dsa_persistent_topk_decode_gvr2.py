"""Profile FlashInfer's ``gvr2`` top-k over decode indexer logits.

An indexer that asks for it calls ``run_varlen`` with one valid length per row
and the logits width as ``max_seq_len`` (vLLM v0.36.0
``models/qwen4_exp/nvidia/ops/qsa_indexer.py`` ``_gvr2_topk``). The kernel is
compiled for that width, so ``max_model_len`` must be the deployment's own logits
width. The operands and the reference check are the persistent runner's.
"""

from __future__ import annotations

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

_BACKEND = "dsa_persistent_topk_decode:flashinfer_gvr2"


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
    if max_model_len % 4:
        raise ProfilerNotImplemented(f"{_BACKEND} needs a logits width divisible by 4")
    try:
        import torch
        from flashinfer.topk_varlen.kernels.gvr2_topk_host import run_varlen
    except ImportError as exc:
        raise ProfilerNotImplemented(f"{_BACKEND} requires FlashInfer's gvr2 top-k") from exc

    def op(logits: Any, lengths: Any, out: Any, _workspace: Any, k: int, width: int) -> None:
        # One request per row: the lengths already count each row's own keys.
        run_varlen(
            logits,
            None,
            lengths.view(-1),
            out,
            next_n=1,
            compress_ratio=1,
            max_seq_len=width,
            top_k=k,
            row_starts=None,
        )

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
        validate_native_semantics(torch, op, operands, top_k=top_k, max_seq_len=max_model_len)

        def kernel() -> None:
            return native_call(op, operands, top_k=top_k, max_seq_len=max_model_len)

        torch.cuda.synchronize()
        time_ms = Timer.cupti(kernel, warmup=5)
        energy_j = Energy.perf(kernel, warmup=5, per_iter_time_ms=time_ms)
        num_bytes = logical_bytes(
            batch_size=batch_size,
            context_len=context_len,
            next_n=next_n,
            top_k=top_k,
            context_mode=context_mode,
        )
        return ComputeMetrics(
            time_ms=float(time_ms),
            tflops=0.0,
            memory_bandwidth_gbps=float(num_bytes / (time_ms / 1000.0) / 1e9),
            energy_j=float(energy_j),
        )
    except RuntimeError as exc:
        raise KernelLaunchFailed(str(exc)) from exc


__all__ = ["profile_dsa_persistent_topk_decode_flashinfer_gvr2"]
