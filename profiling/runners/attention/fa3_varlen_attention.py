"""Profile FA3 varlen attention: vLLM's ``flash_attn_varlen_func(fa_version=3)``.

Builds one varlen batch from ``query_context_pairs`` and makes the call
``FlashAttentionImpl.forward`` makes (``vllm/v1/attention/backends/flash_attn.py``)
over an fp8 cache: fp8 queries, K and V as the two halves of one ``[pages,
page_size, kv_heads, 2 * head_dim]`` tensor (vLLM's default ``LBNHC`` layout, which
no FlashAttention backend overrides), one fp32 descale per (request, KV head), causal,
and the tile schedule from ``get_scheduler_metadata``, which vLLM builds once per
step and passes to every layer. ``num_splits`` goes to both calls, as in vLLM.

The descales are 1, so the fp8 values are the ones the reference reads. Pages are
shuffled across a pool sized to the batch.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from profiling.db.args import DType
from profiling.profilers.energy import Energy
from profiling.profilers.timer import Timer
from profiling.runners.attention.kv_cache_append import packed_kv_views
from profiling.runners.exceptions import KernelLaunchFailed, OOMError, ProfilerNotImplemented
from profiling.runners.metrics import ComputeMetrics

KIND = "fa3_varlen_attention"
BACKEND = "vllm_fa3"
_MAX_REQUESTS = 1024
_MAX_TOKENS = 32768
_MAX_SPLITS = 128
# Fp8 queries, keys and values against the float32 reference on the same values.
_REL_L2_TOL = 0.06
_CHECK_MAX_REQUESTS = 8
_CHECK_ROWS = 4
_FILL_BYTES = 256 << 20


@dataclass(frozen=True)
class _Shape:
    num_qo_heads: int
    num_kv_heads: int
    head_dim: int
    page_size: int
    num_splits: int
    pairs: tuple[tuple[int, int], ...]

    @property
    def num_tokens(self) -> int:
        return sum(query for query, _ in self.pairs)

    @property
    def max_seqlen_q(self) -> int:
        return max(query for query, _ in self.pairs)

    @property
    def max_seqlen_k(self) -> int:
        return max(context for _, context in self.pairs)


def _cdiv(a: int, b: int) -> int:
    return -(-a // b)


def _validate_args(
    num_qo_heads: int,
    num_kv_heads: int,
    head_dim: int,
    page_size: int,
    q_dtype: object,
    kv_dtype: object,
    num_splits: int,
    query_context_pairs: tuple[tuple[int, int], ...],
) -> _Shape:
    for name, value in (
        ("num_qo_heads", num_qo_heads),
        ("num_kv_heads", num_kv_heads),
        ("head_dim", head_dim),
        ("page_size", page_size),
    ):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer, got {value!r}")
    if num_qo_heads % num_kv_heads:
        raise ValueError("num_qo_heads must be a multiple of num_kv_heads")
    if type(num_splits) is not int or not 0 <= num_splits <= _MAX_SPLITS:
        raise ValueError(f"num_splits must be an integer in 0..{_MAX_SPLITS}, got {num_splits!r}")
    fp8 = DType.FP8_E4M3
    if (DType.from_value(q_dtype), DType.from_value(kv_dtype)) != (fp8, fp8):
        raise ProfilerNotImplemented(f"{KIND} supports fp8 queries and an fp8 KV cache")
    if not 1 <= len(query_context_pairs) <= _MAX_REQUESTS:
        raise ProfilerNotImplemented(f"{KIND} supports 1..{_MAX_REQUESTS} requests")
    for pair in query_context_pairs:
        if not isinstance(pair, tuple) or len(pair) != 2 or any(type(v) is not int for v in pair):
            raise TypeError("query_context_pairs must contain integer (query, context) pairs")
        query, context = pair
        if query <= 0 or context < query:
            raise ValueError("each pair must satisfy 0 < query <= context")
    shape = _Shape(
        num_qo_heads, num_kv_heads, head_dim, page_size, num_splits, tuple(query_context_pairs)
    )
    if shape.num_tokens > _MAX_TOKENS:
        raise ProfilerNotImplemented(f"{KIND} supports at most {_MAX_TOKENS} query tokens")
    return shape


@dataclass
class _Workload:
    q: Any  # [T, H, D] fp8
    key_cache: Any  # [pages, page_size, Hkv, D] fp8 view
    value_cache: Any  # [pages, page_size, Hkv, D] fp8 view
    block_table: Any  # [B, most pages of a request] int32
    seqused_k: Any  # [B] int32
    cu_seqlens_q: Any  # [B + 1] int32
    out: Any  # [T, H, D] bf16


def _build_workload(torch: Any, shape: _Shape, device: Any) -> _Workload:
    order = torch.Generator().manual_seed(0)
    values = torch.Generator(device=device).manual_seed(1)
    pages = [_cdiv(context, shape.page_size) for _, context in shape.pairs]
    # Page 0 stands for vLLM's null page: no request holds it.
    physical = (torch.randperm(sum(pages), generator=order) + 1).to(torch.int32)
    block_table = torch.zeros((len(pages), max(pages)), dtype=torch.int32)
    cursor = 0
    for request, count in enumerate(pages):
        block_table[request, :count] = physical[cursor : cursor + count]
        cursor += count

    def fill(dims: tuple[int, ...]) -> Any:
        """Fp8 N(0, 0.25) values, drawn a few rows at a time: a cache of 32 GiB has no
        room beside a bf16 copy of itself."""
        out = torch.empty(dims, dtype=torch.float8_e4m3fn, device=device)
        step = max(1, _FILL_BYTES // out[0].numel())
        for start in range(0, dims[0], step):
            part = out[start : start + step]
            noise = torch.randn(part.shape, generator=values, device=device, dtype=torch.bfloat16)
            part.copy_(noise * 0.5)
        return out

    cache = fill((sum(pages) + 1, shape.page_size, shape.num_kv_heads, 2 * shape.head_dim))
    key_cache, value_cache = packed_kv_views(cache, shape.head_dim)
    queries = (shape.num_tokens, shape.num_qo_heads, shape.head_dim)
    cu = torch.zeros(len(pages) + 1, dtype=torch.int32)
    cu[1:] = torch.cumsum(torch.tensor([query for query, _ in shape.pairs]), 0)
    return _Workload(
        q=fill(queries),
        key_cache=key_cache,
        value_cache=value_cache,
        block_table=block_table.to(device),
        seqused_k=torch.tensor([c for _, c in shape.pairs], dtype=torch.int32, device=device),
        cu_seqlens_q=cu.to(device),
        out=torch.empty(queries, dtype=torch.bfloat16, device=device),
    )


def build_vllm_fa3(torch: Any, shape: _Shape, device: Any) -> tuple[_Workload, Any]:
    """Workload plus a closure making the backend's flash_attn_varlen_func call."""
    try:
        from vllm.vllm_flash_attn import flash_attn_varlen_func, get_scheduler_metadata
    except ImportError as exc:
        raise ProfilerNotImplemented(
            f"{KIND}:{BACKEND} requires vLLM's vllm_flash_attn (vllm_env)"
        ) from exc

    work = _build_workload(torch, shape, device)
    descale = torch.ones((len(shape.pairs), shape.num_kv_heads), device=device)
    # Once per step in vLLM, before the layers: outside the timed call.
    schedule = get_scheduler_metadata(
        batch_size=len(shape.pairs),
        max_seqlen_q=shape.max_seqlen_q,
        max_seqlen_k=shape.max_seqlen_k,
        num_heads_q=shape.num_qo_heads,
        num_heads_kv=shape.num_kv_heads,
        headdim=shape.head_dim,
        cache_seqlens=work.seqused_k,
        qkv_dtype=torch.float8_e4m3fn,
        cu_seqlens_q=work.cu_seqlens_q,
        page_size=shape.page_size,
        causal=True,
        window_size=(-1, -1),
        num_splits=shape.num_splits,
    )

    def run() -> Any:
        return flash_attn_varlen_func(
            q=work.q,
            k=work.key_cache,
            v=work.value_cache,
            out=work.out,
            cu_seqlens_q=work.cu_seqlens_q,
            max_seqlen_q=shape.max_seqlen_q,
            seqused_k=work.seqused_k,
            max_seqlen_k=shape.max_seqlen_k,
            softmax_scale=shape.head_dim**-0.5,
            causal=True,
            window_size=[-1, -1],
            block_table=work.block_table,
            softcap=0.0,
            scheduler_metadata=schedule,
            fa_version=3,
            q_descale=descale,
            k_descale=descale,
            v_descale=descale,
            num_splits=shape.num_splits,
        )

    return work, run


def _spread(torch: Any, count: int, keep: int) -> list[int]:
    return sorted(set(torch.linspace(0, count - 1, min(count, keep)).round().long().tolist()))


def check_against_reference(torch: Any, shape: _Shape, work: _Workload) -> float:
    """Largest relative L2 error of the sampled output rows."""
    from profiling.runners.attention.fa4_varlen_attention_reference import (
        gather_request_kv,
        varlen_attention_reference,
    )

    starts = work.cu_seqlens_q.tolist()
    worst = 0.0
    for request in _spread(torch, len(shape.pairs), _CHECK_MAX_REQUESTS):
        query, context = shape.pairs[request]
        keys, values = gather_request_kv(
            work.key_cache, work.value_cache, work.block_table[request], context
        )
        # One row at a time: the reference repeats K and V for every query head.
        for row in _spread(torch, query, _CHECK_ROWS):
            position = context - query + row
            expected = varlen_attention_reference(
                work.q[starts[request] + row][None].float(),
                torch.tensor([position], device=work.q.device),
                keys,
                values,
                softmax_scale=shape.head_dim**-0.5,
                window=0,
            )
            got = work.out[starts[request] + row][None].float()
            error = (got - expected).norm() / expected.norm().clamp_min(1e-6)
            worst = max(worst, float(error.item()))
            if not worst <= _REL_L2_TOL:  # also a NaN
                raise KernelLaunchFailed(
                    f"{KIND}:{BACKEND} output mismatch: relative L2 {float(error):.3e} "
                    f"> {_REL_L2_TOL} (request {request}, row {row})"
                )
    return worst


def visible_keys(shape: _Shape) -> int:
    """Sum over query tokens of the keys each one attends to."""
    return sum(q * (c - q) + q * (q + 1) // 2 for q, c in shape.pairs)


def logical_bytes(shape: _Shape) -> int:
    """Fp8 Q, bf16 O and each request's fp8 K and V once."""
    qo_bytes = shape.num_tokens * shape.num_qo_heads * shape.head_dim * (1 + 2)
    contexts = sum(context for _, context in shape.pairs)
    return qo_bytes + contexts * shape.num_kv_heads * shape.head_dim * 2


def _metrics(shape: _Shape, time_ms: float, energy_j: float) -> ComputeMetrics:
    seconds = time_ms / 1000.0
    flops = 4.0 * shape.num_qo_heads * shape.head_dim * visible_keys(shape)
    return ComputeMetrics(
        time_ms=float(time_ms),
        tflops=float(flops / seconds / 1e12),
        memory_bandwidth_gbps=float(logical_bytes(shape) / seconds / 1e9),
        energy_j=float(energy_j),
    )


def profile_fa3_varlen_attention_vllm_fa3(**kwargs: Any) -> ComputeMetrics:
    """Time vLLM's FA3 flash_attn_varlen_func over one varlen batch."""
    shape = _validate_args(**kwargs)
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ProfilerNotImplemented("PyTorch is unavailable") from exc
    try:
        device = torch.device("cuda", torch.cuda.current_device())
        work, run = build_vllm_fa3(torch, shape, device)
        run()
        torch.cuda.synchronize(device)
        check_against_reference(torch, shape, work)
        time_ms = Timer.cupti(run, kernel_name=None, interval_union=True)
        energy_j = Energy.perf(run, per_iter_time_ms=time_ms)
        return _metrics(shape, time_ms, energy_j)
    except torch.OutOfMemoryError as exc:
        raise OOMError(f"{KIND}:{BACKEND} ran out of CUDA memory") from exc
    except (KernelLaunchFailed, ProfilerNotImplemented, TypeError, ValueError):
        raise
    except Exception as exc:
        raise KernelLaunchFailed(f"{KIND}:{BACKEND} failed: {exc}") from exc


__all__ = ["profile_fa3_varlen_attention_vllm_fa3"]
