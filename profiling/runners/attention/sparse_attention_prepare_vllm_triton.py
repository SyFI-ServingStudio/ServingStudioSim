"""Profile vLLM's fused sparse-attention prepare kernel.

Calls ``qsa_prepare`` (vLLM v0.36.0 ``models/qwen4_exp/nvidia/ops/qsa_prepare.py``)
as ``QSAIndexer.forward`` does for text positions: the attention's Q, gate, K and
V and the indexer's Q and raw K are disjoint column views of one projection
output, both rotate with one cos/sin table (``index_head_dim / 2`` wide), and the
K work list is the one the metadata builder writes (one item per completed group,
at least one per request, ``-1`` padded to
``(tokens + (ratio - 1)·requests) // ratio``).
"""

from __future__ import annotations

from typing import Any

from profiling.db.args import DType
from profiling.profilers.energy import Energy
from profiling.profilers.timer import Timer
from profiling.runners.exceptions import KernelLaunchFailed, OOMError, ProfilerNotImplemented
from profiling.runners.metrics import ComputeMetrics

_BACKEND = "sparse_attention_prepare:vllm_triton"
_PAGE_SIZE = 512
_EPS = 1e-6


def _reference(torch: Any, x: Any, weight: Any, cos_sin: Any, positions: Any) -> Any:
    """Gemma RMSNorm of ``[rows, heads, dim]``, then NeoX RoPE on the first dims,
    as many as the shared cos/sin table is wide."""
    rotary = cos_sin.shape[-1]
    half = rotary // 2
    x = x.float()
    y = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + _EPS) * (weight.float() + 1.0)
    y = y.to(cos_sin.dtype).float()
    cos = cos_sin[positions, :half].float()[:, None, :]
    sin = cos_sin[positions, half:].float()[:, None, :]
    r0, r1 = y[..., :half], y[..., half:rotary]
    return torch.cat((r0 * cos - r1 * sin, r1 * cos + r0 * sin, y[..., rotary:]), dim=-1)


def _power_of_two(value: int) -> bool:
    return value & (value - 1) == 0


def profile_sparse_attention_prepare_vllm_triton(
    num_tokens: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    index_heads: int,
    index_head_dim: int,
    compress_ratio: int,
    ring_size: int,
    input_dtype: Any,
    kv_dtype: Any,
    index_dtype: Any,
) -> ComputeMetrics:
    for name, value in (
        ("num_tokens", num_tokens),
        ("num_q_heads", num_q_heads),
        ("num_kv_heads", num_kv_heads),
        ("head_dim", head_dim),
        ("index_heads", index_heads),
        ("index_head_dim", index_head_dim),
        ("compress_ratio", compress_ratio),
        ("ring_size", ring_size),
    ):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive int, got {value!r}")
    if ring_size < compress_ratio:
        raise ValueError("ring_size must hold at least one group")
    if index_head_dim % 4 or not _power_of_two(index_head_dim) or not _power_of_two(head_dim):
        raise ProfilerNotImplemented(f"{_BACKEND} needs power-of-two head widths")
    if head_dim < index_head_dim // 2:
        raise ProfilerNotImplemented(f"{_BACKEND} rotates index_head_dim / 2 of every head")
    input_dtype = DType.from_value(input_dtype)
    kv_dtype, index_dtype = DType.from_value(kv_dtype), DType.from_value(index_dtype)
    caches = (DType.BF16, DType.FP8_E4M3)
    if input_dtype is not DType.BF16 or kv_dtype not in caches or index_dtype not in caches:
        raise ProfilerNotImplemented(f"{_BACKEND} needs bf16 inputs and bf16 or fp8 caches")
    try:
        import torch
        from vllm.models.qwen4_exp.nvidia.ops.qsa_prepare import qsa_prepare
    except ImportError as exc:
        raise ProfilerNotImplemented(f"{_BACKEND} requires vLLM") from exc

    try:
        device = torch.device("cuda", torch.cuda.current_device())
        generator = torch.Generator(device=device).manual_seed(0)
        torch_dtype = {DType.BF16: torch.bfloat16, DType.FP8_E4M3: torch.float8_e4m3fn}

        def randn(*shape: int) -> Any:
            return torch.randn(shape, dtype=torch.bfloat16, device=device, generator=generator)

        def scattered_cache(tokens: int, *row: int, dtype: DType) -> tuple[Any, Any]:
            """A cache of ``[pages, page, *row]`` and ``tokens`` slots on random pages of it."""
            num_pages = max(1, -(-tokens // _PAGE_SIZE))
            pool = num_pages + 64
            cache = torch.zeros((pool, _PAGE_SIZE, *row), dtype=torch_dtype[dtype], device=device)
            pages = torch.randperm(pool, device=device, generator=generator)[:num_pages]
            token = torch.arange(tokens, device=device)
            return cache, pages[token // _PAGE_SIZE] * _PAGE_SIZE + token % _PAGE_SIZE

        main_width = 2 * (num_q_heads + num_kv_heads) * head_dim
        index_width = index_heads * index_head_dim
        projected = randn(num_tokens, main_width + index_width + index_head_dim)
        main_qkv, q_in, k_in = projected.split((main_width, index_width, index_head_dim), dim=-1)
        positions = torch.arange(num_tokens, device=device)
        cos_sin = randn(num_tokens + 1, index_head_dim // 2)
        q_weight, k_weight = 0.1 * randn(index_head_dim), 0.1 * randn(index_head_dim)
        main_q_weight, main_k_weight = 0.1 * randn(head_dim), 0.1 * randn(head_dim)
        q_out = torch.empty(
            (num_tokens, index_heads, index_head_dim), dtype=torch_dtype[index_dtype], device=device
        )
        kv_cache, kv_slots = scattered_cache(num_tokens, num_kv_heads, 2 * head_dim, dtype=kv_dtype)
        # One sequence starting at position 0: one ring block.
        state = torch.zeros((2, ring_size, 1, index_head_dim), dtype=torch.bfloat16, device=device)
        state_slots = positions % ring_size
        state_table = torch.zeros((1, 1), dtype=torch.int32, device=device)
        query_start_loc = torch.tensor([0, num_tokens], dtype=torch.int32, device=device)
        groups = num_tokens // compress_ratio
        compressed, group_slots = scattered_cache(
            max(groups, 1), 1, index_head_dim, dtype=index_dtype
        )
        compressed_slots = torch.full((num_tokens,), -1, dtype=torch.int64, device=device)
        compressed_slots[compress_ratio - 1 :: compress_ratio] = group_slots[:groups]
        max_work = (num_tokens + compress_ratio - 1) // compress_ratio
        work = torch.full((max_work, 2), -1, dtype=torch.int32, device=device)
        active = max(groups, 1)
        work[:active, 0] = 0
        work[:active, 1] = torch.arange(active, dtype=torch.int32, device=device)

        def launch() -> Any:
            return qsa_prepare(
                q_in,
                k_in,
                positions,
                cos_sin,
                q_weight,
                k_weight,
                _EPS,
                q_out,
                state,
                state_slots,
                state_table,
                query_start_loc,
                positions,
                compressed,
                compressed_slots,
                work,
                compress_ratio=compress_ratio,
                mrope_section=None,
                rope_pos_offset=None,
                main_qkv=main_qkv,
                main_q_norm_weight=main_q_weight,
                main_k_norm_weight=main_k_weight,
                main_eps=_EPS,
                main_kv_cache=kv_cache,
                main_slot_mapping=kv_slots,
                main_k_scale=1.0,
                main_v_scale=1.0,
            )

        main_q, gate = launch()
        torch.cuda.synchronize()
        rows = sorted({0, num_tokens // 2, num_tokens - 1})
        close = {"rtol": 8e-2, "atol": 3e-2}

        def expect(got: Any, x: Any, weight: Any, at: Any) -> None:
            torch.testing.assert_close(
                got.float(), _reference(torch, x, weight, cos_sin, at), **close
            )

        at = positions[rows]
        expect(q_out[rows], q_in[rows].view(len(rows), index_heads, -1), q_weight, at)
        # Q and its gate alternate by head; K and V follow, each all heads.
        q_and_gate, k_and_v = main_qkv[rows].split(
            (2 * num_q_heads * head_dim, 2 * num_kv_heads * head_dim), dim=-1
        )
        q_and_gate = q_and_gate.view(len(rows), num_q_heads, 2, head_dim)
        k_and_v = k_and_v.view(len(rows), 2, num_kv_heads, head_dim)
        expect(main_q[rows], q_and_gate[:, :, 0], main_q_weight, at)
        if not torch.equal(gate[rows], q_and_gate[:, :, 1]):
            raise RuntimeError("the gate is not a copy of its projection columns")
        slots = kv_slots[rows]
        cached = kv_cache[slots // _PAGE_SIZE, slots % _PAGE_SIZE]
        expect(cached[..., :head_dim], k_and_v[:, 0], main_k_weight, at)
        torch.testing.assert_close(cached[..., head_dim:].float(), k_and_v[:, 1].float(), **close)
        if groups:
            pooled = k_in[:compress_ratio].float().mean(0).to(torch.bfloat16).view(1, 1, -1)
            first = group_slots[:1]
            expect(
                compressed[first // _PAGE_SIZE, first % _PAGE_SIZE], pooled, k_weight, positions[:1]
            )

        time_ms = Timer.cupti(launch, warmup=3, kernel_name=None)
        energy_j = Energy.perf(launch, warmup=3, per_iter_time_ms=time_ms)
    except torch.OutOfMemoryError as exc:
        raise OOMError(f"{_BACKEND} ran out of CUDA memory") from exc
    except (ProfilerNotImplemented, ValueError):
        raise
    except Exception as exc:
        raise KernelLaunchFailed(f"{_BACKEND} failed: {exc}") from exc

    width = {DType.BF16: 2, DType.FP8_E4M3: 1}
    traffic = num_tokens * (
        2 * projected.shape[1]
        + num_q_heads * head_dim * (width[kv_dtype] + 2)
        + 2 * num_kv_heads * head_dim * width[kv_dtype]
        + index_width * width[index_dtype]
    )
    return ComputeMetrics(
        time_ms=float(time_ms),
        tflops=0.0,
        memory_bandwidth_gbps=float(traffic / (time_ms / 1000.0) / 1e9),
        energy_j=float(energy_j),
    )


__all__ = ["profile_sparse_attention_prepare_vllm_triton"]
