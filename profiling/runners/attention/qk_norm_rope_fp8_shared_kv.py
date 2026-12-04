"""Partial-RoPE, shared-K/V form of ``qk_norm_rope_fp8_kv_write`` (``triton_shared_kv`` backend).

The variant the kind's optional args select (``rope_dim < head_dim`` and/or
``shared_kv``): an MQA layer whose every token caches **one** vector per KV
head that serves both as the key (its leading ``rope_dim`` elements rotated)
and as the value source (MiniMax-M4 MSA2, report §2.1 eq. 1: ``c = [c^R; c^N]``,
``k = [R c^R; c^N]``, ``v = c^N``). One launch takes the packed projection
output ``[T, (Hq + Hkv) * D]`` (queries, then the shared vectors), and per
row and head:

- RMS-normalizes the head over ``D`` with its own (q or k) weight;
- applies NeoX RoPE to the leading ``rope_dim`` elements only;
- writes queries as FP8 E4M3 with a static per-tensor scale;
- writes the normalized, rotated shared vector as FP8 E4M3 (static scale, no
  block scales) into a paged cache ``[pages, Hkv, page, D]`` at the row's slot.

No value plane is written: the attention kernel reads ``v`` as the trailing
``D - rope_dim`` elements of the same cache row. The full-RoPE, separate-K/V
form stays the vendored DFlash2 kernel (``runners/dflash2/draft_chain_vendor``).

Check: query codes and cache bytes against an unfused torch reference
(RMSNorm, NeoX RoPE on the leading dims, FP8 cast, slot scatter); at least 90%
of FP8 codes equal (bf16 rounding order differs) and query error below 2%.
"""

from __future__ import annotations

from typing import Any

from profiling.runners.exceptions import KernelLaunchFailed, ProfilerNotImplemented

_EPS = 1e-6
_ROPE_POSITIONS = 65536
_FP8_MAX = 448.0

try:  # Triton is only needed inside the profiling worker.
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - host without triton
    triton = None
    tl = None


if triton is not None:

    @triton.jit
    def _qk_norm_partial_rope_fp8_kernel(
        QKV, QW, KW, POS, ROPE, OQ, CACHE, SLOTS, QS, KS, M,
        QKV_STRIDE: tl.constexpr, CACHE_BLOCK_STRIDE: tl.constexpr,
        CACHE_HEAD_STRIDE: tl.constexpr, CACHE_TOKEN_STRIDE: tl.constexpr,
        PAGE_SIZE: tl.constexpr, TOKENS: tl.constexpr, Q_HEADS: tl.constexpr,
        DIM: tl.constexpr, ROPE_DIM: tl.constexpr, EPS: tl.constexpr, FP8_MAX: tl.constexpr,
    ):
        token = tl.program_id(0).to(tl.int64) * TOKENS + tl.arange(0, TOKENS)
        head = tl.program_id(1)
        c = tl.arange(0, DIM)
        rows = token < M
        mask = rows[:, None] & (c[None, :] < DIM)
        is_q = head < Q_HEADS
        x = tl.load(QKV + token[:, None] * QKV_STRIDE + head * DIM + c[None, :], mask, 0).to(tl.float32)
        y = x * tl.rsqrt(tl.sum(x * x, 1) / DIM + EPS)[:, None]
        w = tl.where(is_q, tl.load(QW + c).to(tl.float32), tl.load(KW + c).to(tl.float32))
        y = y.to(QKV.dtype.element_ty).to(tl.float32) * w[None, :]
        y = y.to(QKV.dtype.element_ty).to(tl.float32)
        # NeoX RoPE on the leading ROPE_DIM elements; the rest pass through.
        half: tl.constexpr = ROPE_DIM // 2
        in_rope = c < ROPE_DIM
        partner = tl.where(c < half, c + half, tl.where(in_rope, c - half, c))
        other = tl.gather(y, tl.broadcast_to(partner[None, :], (TOKENS, DIM)), axis=1)
        offset = tl.where(in_rope, c % half, 0)
        pos = tl.load(POS + token, rows, 0).to(tl.int64)
        rmask = mask & in_rope[None, :]
        cos = tl.load(ROPE + pos[:, None] * ROPE_DIM + offset[None, :], rmask, 1.0).to(tl.float32)
        sin = tl.load(ROPE + pos[:, None] * ROPE_DIM + half + offset[None, :], rmask, 0.0).to(tl.float32)
        rot = tl.where((c >= half)[None, :], other * sin + y * cos, y * cos - other * sin)
        y = tl.where(in_rope[None, :], rot.to(QKV.dtype.element_ty).to(tl.float32), y)
        if is_q:
            qv = tl.minimum(tl.maximum(y / tl.load(QS), -FP8_MAX), FP8_MAX)
            tl.store(OQ + (token[:, None] * Q_HEADS + head) * DIM + c[None, :], qv.to(OQ.dtype.element_ty), mask)
        else:
            h = head - Q_HEADS
            slot = tl.load(SLOTS + token, rows, -1).to(tl.int64)
            cmask = mask & (slot[:, None] >= 0)
            address = (slot[:, None] // PAGE_SIZE * CACHE_BLOCK_STRIDE
                       + slot[:, None] % PAGE_SIZE * CACHE_TOKEN_STRIDE
                       + h * CACHE_HEAD_STRIDE + c[None, :])
            kv = tl.minimum(tl.maximum(y / tl.load(KS), -FP8_MAX), FP8_MAX)
            tl.store(CACHE + address, kv.to(CACHE.dtype.element_ty), cmask)


def qk_norm_partial_rope_fp8_shared_kv(
    qkv, q_weight, k_weight, eps, positions, cos_sin, cache_fp8, slots, q_scale, k_scale,
    q_heads, kv_heads, head_dim, rope_dim, out_q=None, tokens=4, warps=4,
):
    """q -> fp8 [M, q_heads, D]; shared vector (normed, partially roped) -> fp8 cache [pages, kv_heads, page, D]."""
    import torch

    m = qkv.shape[0]
    if out_q is None:
        out_q = torch.empty(m, q_heads, head_dim, dtype=torch.float8_e4m3fn, device=qkv.device)
    _qk_norm_partial_rope_fp8_kernel[(triton.cdiv(m, tokens), q_heads + kv_heads)](
        qkv, q_weight, k_weight, positions, cos_sin, out_q, cache_fp8, slots, q_scale, k_scale, m,
        qkv.stride(0), cache_fp8.stride(0), cache_fp8.stride(1), cache_fp8.stride(2),
        cache_fp8.shape[2], tokens, q_heads, head_dim, rope_dim, eps, _FP8_MAX,
        num_warps=warps, enable_fp_fusion=False,
    )
    return out_q


def validate(
    num_qo_heads: int, num_kv_heads: int, head_dim: int, page_size: int, rope_dim: int
) -> None:
    if head_dim & (head_dim - 1) or head_dim < 32:
        raise ValueError(f"head_dim must be a power of two >= 32, got {head_dim}")
    if rope_dim < 2 or rope_dim % 2 or rope_dim > head_dim or rope_dim & (rope_dim - 1):
        raise ValueError(f"rope_dim must be an even power of two <= head_dim, got {rope_dim}")
    if min(num_qo_heads, num_kv_heads, page_size) < 1:
        raise ValueError("heads and page_size must be positive")


def nbytes(num_tokens: int, num_qo_heads: int, num_kv_heads: int, head_dim: int) -> int:
    """bf16 input read, fp8 query and one fp8 cache vector per KV head written."""
    heads = num_qo_heads + num_kv_heads
    return num_tokens * heads * head_dim * 3


def profile_qk_norm_rope_fp8_kv_write_triton_shared_kv(
    num_tokens: int,
    num_qo_heads: int,
    num_kv_heads: int,
    head_dim: int,
    page_size: int,
    input_dtype: Any,
    kv_dtype: Any,
    rope_dim: int | None = None,
    shared_kv: bool | None = None,
) -> Any:
    """Time the partial-RoPE shared-K/V launch (see the module doc)."""
    from profiling.runners.dflash2.draft_chain import _check_codes, _guard, _measure, _positive

    _positive(
        num_tokens=num_tokens,
        num_qo_heads=num_qo_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        page_size=page_size,
    )
    if (str(input_dtype), str(kv_dtype)) != ("bf16", "fp8_e4m3"):
        raise ProfilerNotImplemented("triton_shared_kv takes bf16 qkv and an fp8 cache")
    if not shared_kv:
        raise ProfilerNotImplemented(
            "triton_shared_kv writes one vector per KV head: needs shared_kv=true"
        )
    rope_dim = head_dim if rope_dim is None else rope_dim
    validate(num_qo_heads, num_kv_heads, head_dim, page_size, rope_dim)
    if triton is None:
        raise ProfilerNotImplemented("triton is unavailable")

    def body(torch):
        dev = torch.device("cuda", torch.cuda.current_device())
        gen = torch.Generator(device=dev).manual_seed(0x4D)
        hq, hkv, d, r, m = num_qo_heads, num_kv_heads, head_dim, rope_dim, num_tokens
        qkv = torch.randn(m, (hq + hkv) * d, device=dev, generator=gen).to(torch.bfloat16)
        qw = (1.0 + 0.1 * torch.randn(d, device=dev, generator=gen)).to(torch.bfloat16)
        kw = (1.0 + 0.1 * torch.randn(d, device=dev, generator=gen)).to(torch.bfloat16)
        pos = torch.randint(0, _ROPE_POSITIONS, (m,), device=dev, generator=gen)
        inv = 1.0 / (10000 ** (torch.arange(0, r, 2, device=dev, dtype=torch.float32) / r))
        freqs = torch.outer(torch.arange(_ROPE_POSITIONS, device=dev, dtype=torch.float32), inv)
        cos_sin = torch.cat([freqs.cos(), freqs.sin()], -1).to(torch.bfloat16).contiguous()
        pages = -(-m // page_size) + 2
        cache_a = torch.zeros(pages, hkv, page_size, d, dtype=torch.uint8, device=dev)
        cache_b = cache_a.clone()
        slots = (
            torch.randperm((pages - 1) * page_size, device=dev, generator=gen)[:m] + page_size
        ).to(torch.int64)
        one = torch.ones(1, device=dev)
        fp8 = torch.float8_e4m3fn
        out_q = torch.empty(m, hq, d, dtype=fp8, device=dev)

        def reference():
            x = qkv.view(m, hq + hkv, d).float()
            y = (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + _EPS)).to(torch.bfloat16)
            w = torch.cat([qw.expand(hq, d), kw.expand(hkv, d)], 0)
            y = (y * w).float()
            cos, sin = cos_sin.index_select(0, pos).float().chunk(2, -1)
            x1, x2 = y[..., : r // 2], y[..., r // 2 : r]
            c, s = cos[:, None, :], sin[:, None, :]
            rot = torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], -1).to(torch.bfloat16).float()
            y = torch.cat([rot, y[..., r:]], -1)
            q = y[:, :hq].clamp(-_FP8_MAX, _FP8_MAX).to(fp8)
            k = y[:, hq:].clamp(-_FP8_MAX, _FP8_MAX).to(fp8)
            # [pages, page, heads, d] token-major copy, scatter by slot, back.
            flat = cache_b.view(fp8).permute(0, 2, 1, 3).contiguous()
            flat.view(-1, hkv, d)[slots] = k
            cache_b.copy_(flat.permute(0, 2, 1, 3).contiguous().view(torch.uint8))
            return q

        def run():
            return qk_norm_partial_rope_fp8_shared_kv(
                qkv, qw, kw, _EPS, pos, cos_sin, cache_a.view(fp8), slots, one, one,
                hq, hkv, d, r, out_q=out_q,
            )

        run()
        want_q = reference()
        torch.cuda.synchronize(dev)
        q_eq = _check_codes(torch, out_q.view(torch.uint8), want_q.view(torch.uint8), 0.90, "query fp8")
        c_eq = _check_codes(torch, cache_a, cache_b, 0.90, "shared kv cache fp8")
        rel = float((out_q.float() - want_q.float()).norm() / want_q.float().norm())
        if rel > 0.02:
            raise KernelLaunchFailed(f"query fp8 relative error {rel}")
        print(
            f"[qk_norm_rope_fp8_kv_write shared_kv] m={m} hq={hq} d={d} rope={r} "
            f"q codes equal {q_eq:.4f} cache bytes equal {c_eq:.4f} rel {rel:.2e}"
        )
        flops = m * (hq + hkv) * d * 8.0
        return _measure(run, flops=flops, nbytes=nbytes(m, hq, hkv, d))

    return _guard("qk_norm_rope_fp8_kv_write", "triton", body)


__all__ = ["profile_qk_norm_rope_fp8_kv_write_triton_shared_kv", "qk_norm_partial_rope_fp8_shared_kv", "validate", "nbytes"]
