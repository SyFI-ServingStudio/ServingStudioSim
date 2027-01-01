"""SGLang's compiled steps between the MLA projections and sparse attention.

- ``q_kv_rms_norm:sglang_jit``: ``fused_mla_qka_rmsnorm``, the norms of both latents in one launch.
- ``mla_rope_cache_write_query_concat:sglang_jit``: ``fused_mla_rope64_kv512_qpad``, one launch for
  RoPE on queries and keys, the cache write and the query's two parts joined. Decode and
  speculative verify use it (``DSABackend.try_fused_mla_rope_kv_qpad``).
- ``mla_cache_append:sglang_jit``: ``set_mla_kv_buffer_triton``, which despite its name runs the
  compiled scatter where a row is a multiple of 16 bytes. Prefill uses it, after RoPE.

The operands have the strides the engine leaves: latents and keys are parts of one projection's
rows, and absorbed queries come out of a batched multiply, heads first.
"""

from __future__ import annotations

from typing import Any

from profiling.db.args import DType
from profiling.runners.attention.dsa_sparse_mla_attention_sglang import padded_heads
from profiling.runners.exceptions import ProfilerNotImplemented
from profiling.runners.metrics import ComputeMetrics
from profiling.runners.sglang_call import (
    expect_close,
    expect_equal,
    generator,
    positive_ints,
    profile_call,
    rms_normalize,
    rope_table,
    rotate_tail,
)

_NORM = "q_kv_rms_norm:sglang_jit"
_ROPE_WRITE = "mla_rope_cache_write_query_concat:sglang_jit"
_APPEND = "mla_cache_append:sglang_jit"
_LATENT_DIM = 512
_ROPE_DIM = 64
#: The unrotated part of a query head before it is absorbed into the latent.
_QK_NOPE_DIM = 192
_MIN_SLOTS = 16_384


def _require(backend: str, **pairs: tuple[Any, Any]) -> None:
    for name, (value, wanted) in pairs.items():
        if value != wanted:
            raise ProfilerNotImplemented(f"{backend} takes {name} {wanted}, got {value}")


def _slots(torch: Any, rows: int, slots: int, g: Any) -> Any:
    """Distinct random cache slots. Slot 0 is the engine's padding row, which no kernel writes."""
    return 1 + torch.randperm(slots - 1, device="cuda", generator=g)[:rows]


def profile_q_kv_rms_norm_sglang_jit(
    num_tokens: int, q_dim: int, kv_dim: int, rms_eps: float, dtype: DType | str
) -> ComputeMetrics:
    positive_ints(_NORM, num_tokens=num_tokens)
    _require(
        _NORM,
        q_dim=(q_dim, 1024),
        kv_dim=(kv_dim, 512),
        dtype=(DType.from_value(dtype), DType.BF16),
    )

    def prepare(torch: Any) -> tuple[Any, float]:
        from sglang.kernels.ops.attention.mla_fused_prep import fused_mla_qka_rmsnorm

        g = generator(torch)
        latents = torch.randn(num_tokens, q_dim + kv_dim + _ROPE_DIM, device="cuda", generator=g)
        q, kv, _ = latents.bfloat16().split([q_dim, kv_dim, _ROPE_DIM], dim=-1)
        q_weight, kv_weight = (
            (torch.rand(dim, device="cuda", generator=g) + 0.5).bfloat16()
            for dim in (q_dim, kv_dim)
        )

        def call() -> Any:
            return fused_mla_qka_rmsnorm(q, kv, q_weight, kv_weight, rms_eps, rms_eps)

        q_out, kv_out = call()
        expect_close(_NORM, "the query", q_out, rms_normalize(torch, q, q_weight, rms_eps))
        expect_close(_NORM, "the KV latent", kv_out, rms_normalize(torch, kv, kv_weight, rms_eps))
        return call, 2 * (2 * num_tokens * (q_dim + kv_dim) + q_dim + kv_dim)

    return profile_call(_NORM, prepare)


def profile_mla_rope_cache_write_query_concat_sglang_jit(
    num_tokens: int, num_heads: int, latent_dim: int, rope_dim: int, dtype: DType | str
) -> ComputeMetrics:
    positive_ints(_ROPE_WRITE, num_tokens=num_tokens, num_heads=num_heads)
    _require(
        _ROPE_WRITE,
        latent_dim=(latent_dim, _LATENT_DIM),
        rope_dim=(rope_dim, _ROPE_DIM),
        dtype=(DType.from_value(dtype), DType.BF16),
    )

    def prepare(torch: Any) -> tuple[Any, float]:
        from sglang.kernels.ops.attention.mla_fused_prep import fused_mla_rope64_kv512_qpad

        g = generator(torch)
        row_dim = latent_dim + rope_dim

        def bf16(*shape: int) -> Any:
            return torch.randn(*shape, device="cuda", generator=g).bfloat16()

        q_latent = bf16(num_heads, num_tokens, latent_dim).transpose(0, 1)
        q_rope = bf16(num_tokens, num_heads, _QK_NOPE_DIM + rope_dim)[..., _QK_NOPE_DIM:]
        k_latent = bf16(num_tokens, 1, latent_dim)
        k_rope = bf16(num_tokens, 1, row_dim)[..., latent_dim:]
        q = torch.cat([q_latent, q_rope], dim=-1)
        k = torch.cat([k_latent, k_rope], dim=-1)

        slots = max(_MIN_SLOTS, 2 * num_tokens)
        positions = torch.randint(slots, (num_tokens,), device="cuda", generator=g)
        freqs = rope_table(torch, slots, rope_dim)
        cos_sin = torch.cat([freqs.real, freqs.imag], dim=-1)
        where = _slots(torch, num_tokens, slots, g)
        cache = torch.zeros(slots, 1, row_dim, dtype=torch.bfloat16, device="cuda")
        q_out = torch.zeros(
            num_tokens, padded_heads(num_heads), row_dim, dtype=torch.bfloat16, device="cuda"
        )

        def call() -> None:
            fused_mla_rope64_kv512_qpad(
                q_latent,
                q_rope,
                k_latent,
                k_rope,
                cos_sin,
                positions,
                where,
                q_out[:, :num_heads],
                cache,
                reserved_skip_index=0,
            )

        call()  # rotates q_rope and k_rope in place too, so only this first output is checked
        turns = freqs[positions]
        sample = torch.linspace(0, num_tokens - 1, min(num_tokens, 1024), device="cuda").long()
        for what, got, source in (
            ("the query", q_out[sample, :num_heads], q),
            ("the cache", cache[where[sample]], k),
        ):
            expect_close(_ROPE_WRITE, what, got, rotate_tail(torch, source[sample], turns[sample]))
        logical = num_tokens * (4 * (num_heads + 1) * row_dim + 4 * rope_dim + 16)
        return call, logical

    return profile_call(_ROPE_WRITE, prepare)


def profile_mla_cache_append_sglang_jit(
    num_tokens: int,
    kv_lora_rank: int,
    rope_dim: int,
    block_size: int,
    input_dtype: DType | str,
    kv_dtype: DType | str,
    cache_format: str,
) -> ComputeMetrics:
    positive_ints(
        _APPEND,
        num_tokens=num_tokens,
        kv_lora_rank=kv_lora_rank,
        rope_dim=rope_dim,
        block_size=block_size,
    )
    _require(
        _APPEND,
        input_dtype=(DType.from_value(input_dtype), DType.BF16),
        kv_dtype=(DType.from_value(kv_dtype), DType.BF16),
        cache_format=(cache_format, "plain"),
    )

    def prepare(torch: Any) -> tuple[Any, float]:
        from sglang.kernels.ops.kvcache.mla_buffer import set_mla_kv_buffer_triton

        g = generator(torch)
        row_dim = kv_lora_rank + rope_dim
        latent = torch.randn(num_tokens, 1, kv_lora_rank, device="cuda", generator=g).bfloat16()
        rope = torch.randn(num_tokens, 1, row_dim, device="cuda", generator=g).bfloat16()
        rope = rope[..., kv_lora_rank:]
        slots = -(-max(_MIN_SLOTS, 2 * num_tokens) // block_size) * block_size
        where = _slots(torch, num_tokens, slots, g)
        cache = torch.zeros(slots, 1, row_dim, dtype=torch.bfloat16, device="cuda")

        def call() -> None:
            set_mla_kv_buffer_triton(cache, where, latent, rope)

        call()
        expect_equal(_APPEND, "the cache", cache[where], torch.cat([latent, rope], dim=-1))
        return call, num_tokens * (4 * row_dim + 8)

    return profile_call(_APPEND, prepare)


__all__ = [
    "profile_mla_cache_append_sglang_jit",
    "profile_mla_rope_cache_write_query_concat_sglang_jit",
    "profile_q_kv_rms_norm_sglang_jit",
]
