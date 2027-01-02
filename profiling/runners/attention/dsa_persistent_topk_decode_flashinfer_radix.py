"""Profile FlashInfer's filtered radix top-k over decode indexer logits.

``radix_topk_ragged_transform`` with zero offsets, as SGLang's pooled-key indexer calls it
in a CUDA graph (``FlashIndexPool._select``, ``srt/models/hunyuan_v4_flash.py``): each row
has its own valid length and the output is the selected positions, in any order. The
operands and the reference check are the persistent runner's.
"""

from __future__ import annotations

from typing import Any

from profiling.db.args import DType
from profiling.runners.attention.dsa_persistent_topk_decode import (
    build_native_operands,
    logical_bytes,
    native_call,
    validate_args,
    validate_native_semantics,
)
from profiling.runners.exceptions import ProfilerNotImplemented
from profiling.runners.metrics import ComputeMetrics
from profiling.runners.sglang_call import profile_call

_BACKEND = "dsa_persistent_topk_decode:flashinfer_radix"
# FILTERED_TOPK_MAX_K in FlashInfer's topk.cuh.
_MAX_TOP_K = 2048


def profile_dsa_persistent_topk_decode_flashinfer_radix(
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
    if not 1 <= top_k <= _MAX_TOP_K:
        raise ProfilerNotImplemented(f"{_BACKEND} selects up to {_MAX_TOP_K} keys, not {top_k}")
    validate_args(
        batch_size,
        context_len,
        next_n,
        max_model_len,
        top_k,
        logits_row_stride,
        logits_dtype,
        index_dtype,
        context_mode,
        vllm_top_k=False,
    )

    def prepare(torch: Any) -> tuple[Any, float]:
        import flashinfer.topk as topk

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
        offsets = torch.zeros_like(operands.flat_lengths)

        def select(logits: Any, lengths: Any, out: Any, states: Any, k: int, _width: int) -> None:
            topk.get_topk_module().radix_topk_ragged_transform(
                logits,
                out,
                offsets,
                lengths.view(-1),
                states,
                k,
                False,
                topk.TopKTieBreak.NONE,
                True,
                row_starts=None,
            )

        validate_native_semantics(torch, select, operands, top_k=top_k, max_seq_len=max_model_len)

        def call() -> None:
            native_call(select, operands, top_k=top_k, max_seq_len=max_model_len)

        return call, logical_bytes(
            batch_size=batch_size,
            context_len=context_len,
            next_n=next_n,
            top_k=top_k,
            context_mode=context_mode,
        )

    return profile_call(_BACKEND, prepare)


__all__ = ["profile_dsa_persistent_topk_decode_flashinfer_radix"]
