"""Profile the per-token launches around vLLM's sparse MLA on an FP8 query.

The callables are vLLM's nightly (c314ea5e): ``uv_quant``, ``fused_q`` and
``norm_rope_quant``. Each runner checks one output against Torch.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from profiling.db.args import DType
from profiling.profilers.copies import Copies
from profiling.profilers.energy import Energy
from profiling.profilers.timer import Timer
from profiling.runners.attention.dsa_sparse_mla_prefill_nvfp4 import _ROW_BYTES
from profiling.runners.exceptions import KernelLaunchFailed, OOMError, ProfilerNotImplemented
from profiling.runners.metrics import ComputeMetrics

_BLOCK_SIZE = 64
# Widths that only set the strides of the engine's operands: the unrotated part of a
# query head, and the query latent beside the key-value latent in one projected row.
_QK_NOPE_DIM = 192
_Q_LATENT_DIM = 2048


def measure(
    name: str,
    build: Callable[[Any], Callable[[], Any]],
    num_bytes: int,
    *,
    flops: int = 0,
    copies: Copies | None = None,
) -> ComputeMetrics:
    """Time the launch ``build(torch)`` returns; ``build`` also checks it."""
    try:
        import torch
        import vllm  # noqa: F401
    except ImportError as exc:
        raise ProfilerNotImplemented(f"{name} requires vllm_nightly_env") from exc
    try:
        launch = build(torch)
        time_ms = Timer.cupti(launch, copies=copies)
        energy_j = Energy.perf(launch, warmup=5, per_iter_time_ms=time_ms)
    except ProfilerNotImplemented:
        raise
    except torch.OutOfMemoryError as exc:
        raise OOMError(f"{name} ran out of GPU memory") from exc
    except Exception as exc:
        raise KernelLaunchFailed(f"{name} failed: {exc}") from exc
    return ComputeMetrics(
        time_ms=float(time_ms),
        energy_j=float(energy_j),
        tflops=flops / time_ms / 1e9,
        memory_bandwidth_gbps=num_bytes / time_ms / 1e6,
    )


def bf16_rows(torch: Any, seed: int, *shape: int) -> Any:
    gen = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn(shape, device="cuda", generator=gen, dtype=torch.bfloat16)


def _positive(name: str, *sizes: int) -> None:
    if min(sizes) < 1:
        raise ProfilerNotImplemented(f"{name} needs positive sizes")


def _angles(torch: Any, dim: int, positions: int = 4096) -> Any:
    """vLLM's cos/sin table: ``[positions, dim]``, cosines then sines."""
    inv = 10000.0 ** (-torch.arange(0, dim, 2, device="cuda").float() / dim)
    theta = torch.arange(positions, device="cuda").float()[:, None] * inv
    return torch.cat((theta.cos(), theta.sin()), dim=-1)


def _scales(words: Any, tokens: int, groups: int) -> Any:
    """UE8M0 bytes of DeepGEMM's packed words ``[tokens, groups / 4]`` as floats."""
    import torch

    shifts = torch.arange(4, device=words.device, dtype=torch.int32) * 8
    exponent = (words.contiguous()[..., None] >> shifts) & 0xFF
    return torch.exp2(exponent.view(tokens, groups).float() - 127)


def _check_groups(torch: Any, codes: Any, words: Any, want: Any, tolerance: float) -> None:
    tokens, width = want.shape
    got = codes.float().view(tokens, width // 128, 128)
    got = (got * _scales(words, tokens, width // 128)[..., None]).view(tokens, width)
    error = float((got - want).norm() / want.norm())
    if not error <= tolerance:
        raise KernelLaunchFailed(f"quantized output is off by {error}")


def profile_batched_gemm_group_fp8_quant(
    num_batches: int, m: int, n: int, k: int, dtype: DType | str
) -> ComputeMetrics:
    name = "batched_gemm_group_fp8_quant:vllm_cutedsl"
    _positive(name, num_batches, m)
    if (n, k) != (256, 512) or num_batches % 2 or DType.from_value(dtype) is not DType.BF16:
        raise ProfilerNotImplemented(f"{name} takes bf16 at n 256, k 512 and an even head count")

    def build(torch: Any) -> Callable[[], Any]:
        from vllm.models.glm_loop.nvidia.ops.uv_quant import uv_quant

        x, w = bf16_rows(torch, 0, m, num_batches, k), bf16_rows(torch, 1, num_batches, k, n)
        codes, words = uv_quant(x, w)
        want = torch.einsum("thk,hkn->thn", x.float(), w.float()).reshape(m, -1)
        _check_groups(torch, codes, words, want, 0.05)
        return lambda: uv_quant(x, w)

    num_bytes = num_batches * (2 * m * k + 2 * k * n + m * n) + m * num_batches * n // 128
    return measure(name, build, num_bytes)


def profile_mla_query_rope_fp8_quant(
    num_tokens: int,
    num_heads: int,
    latent_dim: int,
    rope_dim: int,
    num_index_heads: int,
    index_head_dim: int,
) -> ComputeMetrics:
    name = "mla_query_rope_fp8_quant:vllm_cutedsl"
    _positive(name, num_tokens, num_heads, latent_dim, rope_dim)
    if min(num_index_heads, index_head_dim) < 0 or (num_index_heads > 0) != (index_head_dim > 0):
        raise ProfilerNotImplemented(f"{name} needs both index sizes or neither")

    def build(torch: Any) -> Callable[[], Any]:
        from vllm.models.deepseek_v32.common.kernels import fused_q

        # The engine's layouts: the latent half is a per-head bmm's output, stored head
        # first, and the RoPE half is the tail of a [head, _QK_NOPE_DIM + rope_dim] row.
        latent = bf16_rows(torch, 0, num_heads, num_tokens, latent_dim).transpose(0, 1)
        rope = bf16_rows(torch, 1, num_tokens, num_heads, _QK_NOPE_DIM + rope_dim)
        rope = rope[..., _QK_NOPE_DIM:]
        positions = torch.arange(num_tokens, device="cuda") % 4096
        table = _angles(torch, rope_dim)
        has_index = num_index_heads > 0
        index = weights = index_table = None
        if has_index:
            index = bf16_rows(torch, 2, num_tokens, num_index_heads, index_head_dim)
            weights = bf16_rows(torch, 3, num_tokens, num_index_heads).float()
            index_table = table
        scale = torch.ones(1, device="cuda")

        def launch() -> Any:
            return fused_q(
                positions,
                rope,
                table,
                index,
                index_table,
                latent,
                scale,
                weights,
                index_head_dim**-0.5 if has_index else 0.0,
                num_index_heads**-0.5 if has_index else 0.0,
                has_indexer=has_index,
                quantize_mqa=True,
            )

        query = launch()[2]
        if tuple(query.shape) != (num_tokens, num_heads, latent_dim + rope_dim):
            raise KernelLaunchFailed(f"{name} returned {tuple(query.shape)}")
        want = latent.to(torch.float8_e4m3fn).float()
        if not torch.equal(query[..., :latent_dim].float(), want):
            raise KernelLaunchFailed(f"{name} packed another latent half")
        # A rotation keeps each head's norm.
        torch.testing.assert_close(
            query[..., latent_dim:].float().norm(dim=-1),
            rope.float().norm(dim=-1),
            atol=0.0,
            rtol=0.05,
        )
        return launch

    index_bytes = 3 * num_index_heads * index_head_dim + 8 * num_index_heads
    num_bytes = num_tokens * (3 * num_heads * (latent_dim + rope_dim) + index_bytes)
    return measure(name, build, num_bytes)


def profile_mla_norm_rope_cache_write(
    num_tokens: int, q_dim: int, latent_dim: int, rope_dim: int, cache_dtype: DType | str
) -> ComputeMetrics:
    name = "mla_norm_rope_cache_write:vllm_triton"
    _positive(name, num_tokens)
    query_half = q_dim > 0
    if (latent_dim, rope_dim) != ((0, 0) if query_half else (512, 64)) or q_dim % 512:
        raise ProfilerNotImplemented(
            f"{name} takes q_dim in multiples of 512 alone, or latent_dim 512 with rope_dim 64"
        )
    if DType.from_value(cache_dtype) is not DType.NVFP4_E2M1:
        raise ProfilerNotImplemented(f"{name} writes an nvfp4_e2m1 cache")

    def build(torch: Any) -> Callable[[], Any]:
        from vllm.models.glm_loop.common.ops.kernels import norm_rope_quant

        q_width = q_dim or _Q_LATENT_DIM
        # The engine slices all three from one down-projection row.
        row = bf16_rows(torch, 0, num_tokens, q_width + 512 + 64)
        q, kv, key = row.split((q_width, 512, 64), dim=-1)
        q_weight = torch.ones(q_width, dtype=torch.bfloat16, device="cuda")
        kv_weight = torch.ones(512, dtype=torch.bfloat16, device="cuda")
        blocks = -(-num_tokens // _BLOCK_SIZE)
        cache = torch.zeros((blocks, _BLOCK_SIZE, _ROW_BYTES), dtype=torch.uint8, device="cuda")
        slots = torch.arange(num_tokens, device="cuda")
        positions = slots % 4096
        table = _angles(torch, 64)
        topk = torch.empty((num_tokens, 2048), dtype=torch.int32, device="cuda")
        kv_out, key_out = torch.empty_like(kv.contiguous()), torch.empty_like(key.contiguous())

        def launch() -> Any:
            return norm_rope_quant(
                positions,
                q,
                q_weight,
                1e-5,
                kv,
                kv_weight,
                1e-5,
                key,
                table,
                topk,
                kv_out,
                key_out,
                cache,
                slots,
                mla_kv_cache_dtype="nvfp4_ds_mla",
                part="q" if query_half else "kv",
            )

        codes, words = launch()
        source = q if query_half else kv
        normed = source.float() * source.float().pow(2).mean(-1, keepdim=True).add(1e-5).rsqrt()
        if query_half:
            _check_groups(torch, codes, words, normed, 0.05)
        else:
            torch.testing.assert_close(kv_out.float(), normed, atol=1e-2, rtol=1e-2)
            if not bool(cache.view(-1, _ROW_BYTES)[:num_tokens].any(dim=-1).all()):
                raise KernelLaunchFailed(f"{name} left cache rows unwritten")
        return launch

    row_bytes = 3 * q_dim + q_dim // 128 if query_half else 4 * (512 + 64) + _ROW_BYTES
    return measure(name, build, num_tokens * row_bytes)
