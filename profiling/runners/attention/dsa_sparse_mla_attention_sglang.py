"""SGLang's sparse MLA over a BF16 cache (``dsa_sparse_mla_attention:sglang_flashmla_bf16``).

``DSABackend._forward_flashmla_sparse`` (``srt/layers/attention/dsa_backend.py``), the same in
prefill, decode and speculative verify. FlashMLA takes 64 or 128 query heads, so a rank with fewer
passes a zero-padded query:

- up to 32 heads: padded to 64 for ``flash_mla_sparse_fwd_small_heads``, which computes only the
  first 8 or 32 of them and returns only the output;
- otherwise: padded to 128 for ``flash_mla_sparse_fwd``.

Both get one learnable sink logit per head, which joins each softmax without a value, and each
row's valid slot count, so the slots past it are not scanned.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

from profiling.db.args import DType
from profiling.runners.attention.distinct_rows import distinct_rows
from profiling.runners.attention.dsa_sparse_mla_attention import (
    _SCORE_DIM,
    _VALUE_DIM,
    _logical_bytes,
    _logical_flops,
    _selected_rows,
    _validate_args,
)
from profiling.runners.attention.dsa_sparse_mla_attention_reference import (
    dsa_sparse_mla_attention_reference,
)
from profiling.runners.metrics import ComputeMetrics
from profiling.runners.sglang_call import expect_close, generator, profile_call

_BACKEND = "dsa_sparse_mla_attention:sglang_flashmla_bf16"
_SMALL_HEADS = 32
_CHECKED_ROWS = 16


def padded_heads(num_heads: int) -> int:
    """Query heads SGLang passes to FlashMLA for a rank of ``num_heads``."""
    return 64 if num_heads <= _SMALL_HEADS else 128


def profile_dsa_sparse_mla_attention_sglang_flashmla_bf16(
    *,
    num_queries: int,
    num_cache_tokens: int,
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
    valid_counts: str,
    index_distribution: str,
    cache_layout: str,
) -> ComputeMetrics:
    small = num_heads <= _SMALL_HEADS
    validated = _validate_args(
        num_queries=num_queries,
        num_cache_tokens=num_cache_tokens,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        selected_k=selected_k,
        latent_dim=latent_dim,
        rope_dim=rope_dim,
        value_dim=value_dim,
        softmax_scale=softmax_scale,
        q_dtype=q_dtype,
        cache_dtype=cache_dtype,
        index_dtype=index_dtype,
        output_dtype=output_dtype,
        valid_counts=valid_counts,
        index_distribution=index_distribution,
        cache_layout=cache_layout,
        allowed_num_heads=frozenset({*range(1, _SMALL_HEADS + 1), 64, 128}),
        # The small-heads dispatch asks for at least 128 slots in steps of 64.
        selected_k_multiple=64 if small and selected_k >= 128 else 128,
    )
    counts = validated.valid_counts

    def prepare(torch: Any) -> tuple[Any, float]:
        from sglang.kernels.ops.attention.flash_mla_interface import (
            flash_mla_sparse_fwd,
            flash_mla_sparse_fwd_small_heads,
        )

        g = generator(torch)
        heads = padded_heads(num_heads)
        q = torch.zeros(num_queries, heads, _SCORE_DIM, dtype=torch.bfloat16, device="cuda")
        q[:, :num_heads].normal_(generator=g)
        cache = torch.empty(num_cache_tokens, 1, _SCORE_DIM, dtype=torch.bfloat16, device="cuda")
        cache.normal_(generator=g)
        selected = _selected_rows(
            torch,
            valid_counts=counts,
            num_cache_tokens=num_cache_tokens,
            selected_k=selected_k,
            distribution=index_distribution,
            device="cuda",
        )
        indices = selected.unsqueeze(1)
        topk_length = torch.tensor(counts, dtype=torch.int32, device="cuda")
        # Near the log of the slot count, so that a dropped sink would fail the check.
        sink = torch.zeros(heads, device="cuda")
        sink[:num_heads] = torch.randn(num_heads, device="cuda", generator=g)
        sink[:num_heads] += math.log(max(1, *counts))

        def call() -> Any:
            if small:
                return flash_mla_sparse_fwd_small_heads(
                    q,
                    cache,
                    indices,
                    softmax_scale,
                    8 if num_heads <= 8 else _SMALL_HEADS,
                    sink,
                    topk_length,
                )
            return flash_mla_sparse_fwd(
                q, cache, indices, softmax_scale, _VALUE_DIM, sink, topk_length
            )

        out = call()[0][:, :num_heads]
        sample = torch.linspace(0, num_queries - 1, min(num_queries, _CHECKED_ROWS), device="cuda")
        sample = sample.long()
        want = dsa_sparse_mla_attention_reference(
            q[sample, :num_heads],
            cache,
            indices[sample],
            softmax_scale=float(softmax_scale),
            attn_sink=sink[:num_heads],
        )
        expect_close(_BACKEND, "the output", out[sample], want)
        return call, _logical_bytes(
            valid_counts=counts,
            num_heads=num_heads,
            selected_k=selected_k,
            cache_rows=distinct_rows(torch, selected),
        )

    metrics = profile_call(_BACKEND, prepare)
    flops = _logical_flops(num_heads=num_heads, valid_counts=counts)
    return replace(metrics, tflops=flops / (metrics.time_ms * 1e9))


__all__ = ["padded_heads", "profile_dsa_sparse_mla_attention_sglang_flashmla_bf16"]
