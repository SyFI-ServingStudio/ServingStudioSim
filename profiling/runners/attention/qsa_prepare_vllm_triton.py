"""Profile vLLM's fused QSA prepare kernel (``qsa_prepare``).

Calls ``models/qwen4_exp/nvidia/ops/qsa_prepare.py`` ``qsa_prepare`` as
``QSAIndexer.forward`` does under ``use_fused_qsa_prepare``:

- Indexer half: Q and raw K are disjoint column views of one projection output;
  the K work list is the metadata builder's (one item per completed group, ``-1``
  padded to ``(tokens + (ratio - 1)·requests) // ratio``).
- Main half: ``main_qkv`` rows are ``[q₀ gate₀ … q_H gate_H | k | v]``, the main
  cache is vLLM's ``[blocks, kv_heads, page, 2·dim]`` storage viewed as
  ``[blocks, page, kv_heads, 2·dim]`` (an FP8 cache is uint8 storage viewed as
  e4m3), and RoPE covers the first ``head_dim / 2`` dims, the width of the
  shared cos/sin table.

The step is one sequence of ``num_tokens`` tokens from position 0, its main K/V
slots consecutive from a random page.
"""

from __future__ import annotations

from typing import Any

from profiling.db.args import DType
from profiling.profilers.energy import Energy
from profiling.profilers.timer import Timer
from profiling.runners.exceptions import KernelLaunchFailed, OOMError, ProfilerNotImplemented
from profiling.runners.metrics import ComputeMetrics

_BACKEND = "qsa_prepare:vllm_triton"
_PAGE_SIZE = 512
_MAIN_PAGE_SIZE = 1024
_EPS = 1e-6


def _reference(torch: Any, x: Any, weight: Any, cos_sin: Any, positions: Any) -> Any:
    """Gemma RMSNorm, then NeoX RoPE over the first ``cos_sin.shape[-1]`` dims,
    each rotated half rounded to BF16 as the kernel does."""
    x = x.float()
    rot = cos_sin.shape[-1] // 2
    y = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + _EPS) * (weight.float() + 1.0)
    cos = cos_sin[positions, :rot].float()[:, None, :]
    sin = cos_sin[positions, rot : 2 * rot].float()[:, None, :]
    r0 = y[..., :rot].to(torch.bfloat16).float()
    r1 = y[..., rot : 2 * rot].to(torch.bfloat16).float()
    return torch.cat((r0 * cos - r1 * sin, r1 * cos + r0 * sin, y[..., 2 * rot :]), dim=-1)


def profile_qsa_prepare_vllm_triton(
    num_tokens: int,
    num_heads: int,
    head_dim: int,
    compress_ratio: int,
    ring_size: int,
    main_q_heads: int,
    main_kv_heads: int,
    main_head_dim: int,
    input_dtype: Any,
    cache_dtype: Any,
    kv_dtype: Any,
) -> ComputeMetrics:
    for name, value in (
        ("num_tokens", num_tokens),
        ("num_heads", num_heads),
        ("head_dim", head_dim),
        ("compress_ratio", compress_ratio),
        ("ring_size", ring_size),
        ("main_q_heads", main_q_heads),
        ("main_kv_heads", main_kv_heads),
        ("main_head_dim", main_head_dim),
    ):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive int, got {value!r}")
    if ring_size < compress_ratio:
        raise ValueError("ring_size must hold at least one group")
    for dim in (head_dim, main_head_dim):
        if dim % 4 or dim & (dim - 1):
            raise ProfilerNotImplemented(f"{_BACKEND} needs power-of-two head dims")
    if main_head_dim < head_dim // 2:
        raise ProfilerNotImplemented(f"{_BACKEND} rotates head_dim/2 main dims")
    input_dtype = DType.from_value(input_dtype)
    cache_dtype, kv_dtype = DType.from_value(cache_dtype), DType.from_value(kv_dtype)
    if (
        input_dtype is not DType.BF16
        or cache_dtype not in (DType.BF16, DType.FP8_E4M3)
        or kv_dtype not in (DType.BF16, DType.FP8_E4M3)
    ):
        raise ProfilerNotImplemented(f"{_BACKEND} needs bf16 inputs and bf16 or fp8 caches")
    try:
        import torch
        from vllm.models.qwen4_exp.nvidia.ops.qsa_prepare import qsa_prepare
    except ImportError as exc:
        raise ProfilerNotImplemented(f"{_BACKEND} requires vLLM with qsa_prepare") from exc

    try:
        device = torch.device("cuda", torch.cuda.current_device())
        generator = torch.Generator(device=device).manual_seed(0)
        fp8 = torch.float8_e4m3fn

        def randn(*shape: int) -> Any:
            return torch.randn(shape, dtype=torch.bfloat16, device=device, generator=generator)

        # Indexer half.
        index_cache_dtype = fp8 if cache_dtype is DType.FP8_E4M3 else torch.bfloat16
        projected = randn(num_tokens, (num_heads + 1) * head_dim)
        q_in, k_in = projected.split((num_heads * head_dim, head_dim), dim=-1)
        positions = torch.arange(num_tokens, device=device)
        cos_sin = randn(num_tokens + 1, head_dim // 2)
        q_weight, k_weight = 0.1 * randn(head_dim), 0.1 * randn(head_dim)
        q_out = torch.empty(
            (num_tokens, num_heads, head_dim), dtype=index_cache_dtype, device=device
        )
        state = torch.zeros((2, ring_size, 1, head_dim), dtype=torch.bfloat16, device=device)
        state_table = torch.zeros((1, 1), dtype=torch.int32, device=device)
        state_slots = positions % ring_size
        query_start_loc = torch.tensor([0, num_tokens], dtype=torch.int32, device=device)
        groups = num_tokens // compress_ratio
        num_pages = max(1, -(-groups // _PAGE_SIZE))
        pool = num_pages + 64
        compressed = torch.zeros(
            (pool, _PAGE_SIZE, 1, head_dim), dtype=index_cache_dtype, device=device
        )
        pages = torch.randperm(pool, device=device, generator=generator)[:num_pages]
        group_of = positions // compress_ratio
        slots = pages[group_of // _PAGE_SIZE] * _PAGE_SIZE + group_of % _PAGE_SIZE
        compressed_slots = torch.where((positions + 1) % compress_ratio == 0, slots, -1)
        max_work = (num_tokens + compress_ratio - 1) // compress_ratio
        work = torch.full((max_work, 2), -1, dtype=torch.int32, device=device)
        active = max(groups, 1)
        work[:active, 0] = 0
        work[:active, 1] = torch.arange(active, dtype=torch.int32, device=device)

        # Main half.
        main_is_fp8 = kv_dtype is DType.FP8_E4M3
        main_qkv = randn(num_tokens, 2 * (main_q_heads + main_kv_heads) * main_head_dim)
        main_q_weight, main_k_weight = 0.1 * randn(main_head_dim), 0.1 * randn(main_head_dim)
        main_pages = -(-num_tokens // _MAIN_PAGE_SIZE)
        main_pool = main_pages + 16
        storage = torch.zeros(
            (main_pool, main_kv_heads, _MAIN_PAGE_SIZE, 2 * main_head_dim),
            dtype=torch.uint8 if main_is_fp8 else torch.bfloat16,
            device=device,
        )
        main_cache = storage.transpose(1, 2)
        if main_is_fp8:
            main_cache = main_cache.view(fp8)
        base = int(
            torch.randint(0, main_pool - main_pages + 1, (1,), device=device, generator=generator)
        )
        main_slots = base * _MAIN_PAGE_SIZE + positions

        outputs: list[Any] = []

        def launch() -> None:
            outputs[:] = qsa_prepare(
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
                main_kv_cache=main_cache,
                main_slot_mapping=main_slots,
                main_k_scale=1.0,
                main_v_scale=1.0,
            )

        launch()
        torch.cuda.synchronize()
        rows = sorted({0, num_tokens // 2, num_tokens - 1})
        tight = {"rtol": 8e-2, "atol": 3e-2}
        # One e4m3 step is 12.5% relative.
        loose = {"rtol": 0.13, "atol": 5e-2}

        def check(got: Any, want: Any, quantized: bool) -> None:
            if quantized:
                want = want.to(fp8).float()
            torch.testing.assert_close(got.float(), want, **(loose if quantized else tight))

        index_q = _reference(
            torch,
            q_in[rows].view(len(rows), num_heads, head_dim),
            q_weight,
            cos_sin,
            positions[rows],
        )
        check(q_out[rows], index_q, cache_dtype is DType.FP8_E4M3)
        main_q, main_gate = outputs
        if main_q.dtype != (fp8 if main_is_fp8 else torch.bfloat16):
            raise RuntimeError(f"main Q came out {main_q.dtype}")
        heads = main_qkv[rows].view(len(rows), -1, main_head_dim)
        want_q = _reference(
            torch, heads[:, 0 : 2 * main_q_heads : 2], main_q_weight, cos_sin, positions[rows]
        )
        check(main_q[rows], want_q, main_is_fp8)
        torch.testing.assert_close(main_gate[rows], heads[:, 1 : 2 * main_q_heads : 2])
        k_heads = heads[:, 2 * main_q_heads : 2 * main_q_heads + main_kv_heads]
        v_heads = heads[:, 2 * main_q_heads + main_kv_heads :]
        written = main_cache.reshape(-1, main_kv_heads, 2 * main_head_dim)[main_slots[rows]]
        want_k = _reference(torch, k_heads, main_k_weight, cos_sin, positions[rows])
        check(written[..., :main_head_dim], want_k, main_is_fp8)
        check(written[..., main_head_dim:], v_heads.float(), main_is_fp8)

        time_ms = Timer.cupti(launch, warmup=3, kernel_name=None)
        energy_j = Energy.perf(launch, warmup=3, per_iter_time_ms=time_ms)
    except torch.OutOfMemoryError as exc:
        raise OOMError(f"{_BACKEND} ran out of CUDA memory") from exc
    except (ProfilerNotImplemented, ValueError):
        raise
    except Exception as exc:
        raise KernelLaunchFailed(f"{_BACKEND} failed: {exc}") from exc

    index_out = 1 if cache_dtype is DType.FP8_E4M3 else 2
    kv_bytes = 1 if main_is_fp8 else 2
    traffic = num_tokens * (
        (num_heads + 1) * head_dim * 2
        + num_heads * head_dim * index_out
        + 2 * (main_q_heads + main_kv_heads) * main_head_dim * 2
        + main_q_heads * main_head_dim * (kv_bytes + 2)
        + 2 * main_kv_heads * main_head_dim * kv_bytes
    )
    return ComputeMetrics(
        time_ms=float(time_ms),
        tflops=0.0,
        memory_bandwidth_gbps=float(traffic / (time_ms / 1000.0) / 1e9),
        energy_j=float(energy_j),
    )


__all__ = ["profile_qsa_prepare_vllm_triton"]
