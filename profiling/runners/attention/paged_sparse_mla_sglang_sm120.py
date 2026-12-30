"""SGLang's sparse MLA on SM12x -- ``paged_sparse_mla/sglang_flashinfer_sm120``.

``DeepseekV4AttnBackend.forward`` (``srt/layers/attention/deepseek_v4_backend.py``) sends
every attention layer, in every phase, to ``flash_mla_with_kvcache_sm120``
(``kernels/ops/attention/flash_mla_sm120.py``) when the platform is SM120. That function
is the timed call. With its default FlashInfer backend it launches:

- a fill, ``_page_mark_kernel`` and ``_page_split_kernel``, which copy the touched
  256-token sliding-window pages into 64-token pages. The split has one block per 64
  tokens of the whole pool, so the pool size is an argument;
- up to 64 rows, FlashInfer's split-key decode kernel and its merge;
- above 64 rows, FlashInfer's paged prefill kernel.

FlashInfer can also pick these kernels from a measured profile. SGLang's calls never have
one: its pages are padded to 576 bytes and FlashInfer profiles only 16-byte pages
(``_calibration.canonical_profile_layout``). The one other input is a set of fitted
constants that only an explicit calibration writes, and the runner refuses to run with it.

The caches are written with SGLang's ``fused_store_cache``, so their bytes are the
engine's.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from profiling.db.args import DType
from profiling.profilers.copies import COUNT_COPIES
from profiling.profilers.energy import Energy
from profiling.profilers.timer import Timer
from profiling.runners.attention import paged_sparse_mla_reference as reference
from profiling.runners.exceptions import KernelLaunchFailed, OOMError, ProfilerNotImplemented
from profiling.runners.metrics import ComputeMetrics

HEAD_DIM = 512
INDEX_ALIGN = 64
# The pad that SGLang gives a query whose head count the decode kernel lacks.
PADDED_HEADS = 64
# Rounding of BF16 partial sums is all that separates the kernel from the reference;
# leaving out one FP8 rounding step costs at least 1.6%.
REL_FROBENIUS_TOL = 1e-2
_CHECKED_ROWS = 8


@dataclass(frozen=True)
class CallShape:
    num_requests: int
    rows_per_request: int
    context_before: int
    num_heads: int
    query_heads: int
    swa_window: int
    swa_index_capacity: int
    swa_visibility: str
    swa_pool_tokens: int
    compress_ratio: int
    extra_index_capacity: int
    page_size: int

    def __post_init__(self) -> None:
        for name in ("num_requests", "rows_per_request", "num_heads", "swa_window"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive, got {getattr(self, name)}")
        if self.context_before < 0:
            raise ValueError("context_before must be >= 0")
        if self.swa_visibility not in ("causal", "block"):
            raise ValueError(f"unknown swa_visibility {self.swa_visibility!r}")
        if self.query_heads not in (self.num_heads, PADDED_HEADS) or (
            self.query_heads < self.num_heads
        ):
            raise ValueError(
                f"query_heads must be num_heads or the {PADDED_HEADS}-head pad, "
                f"got {self.query_heads}"
            )
        for name in ("swa_index_capacity", "extra_index_capacity"):
            if getattr(self, name) % INDEX_ALIGN:
                raise ValueError(f"{name} must be a multiple of {INDEX_ALIGN}")
        most_keys = self.swa_window + (
            self.rows_per_request if self.swa_visibility == "block" else 0
        )
        if self.swa_index_capacity < most_keys:
            raise ValueError(f"swa_index_capacity must cover the {most_keys} visible keys")
        # The engine asserts 256-token pages; the kernel reads 64-token ones.
        if self.page_size != 256:
            raise ValueError(f"the sliding-window cache has 256-token pages, got {self.page_size}")
        if self.compress_ratio not in (0, 1, 2, 4, 128):
            raise ValueError(f"no cache has compress_ratio {self.compress_ratio}")
        if (self.compress_ratio == 0) != (self.extra_index_capacity == 0):
            raise ValueError("compress_ratio and extra_index_capacity are zero together")
        if self.num_requests * self.window_pages > self.swa_pool_tokens // self.page_size:
            raise ValueError(
                f"{self.num_requests} requests of {self.window_pages} pages do not fit a "
                f"{self.swa_pool_tokens}-token pool"
            )

    @property
    def rows(self) -> int:
        return self.num_requests * self.rows_per_request

    @property
    def extra_page_size(self) -> int:
        return self.page_size // self.compress_ratio

    @property
    def first_window_position(self) -> int:
        """The oldest position any row of a request reads."""
        own = 1 if self.swa_visibility == "causal" else 0
        return max(0, self.context_before + own - self.swa_window)

    @property
    def window_pages(self) -> int:
        """Sliding-window pages one request touches."""
        last = self.context_before + self.rows_per_request - 1
        return last // self.page_size - self.first_window_position // self.page_size + 1


def window_indices(torch: Any, shape: CallShape, device: str) -> tuple[Any, Any]:
    """``([rows, capacity] cache slots or -1, [rows] valid counts)``, in the engine's order:
    newest first for a causal window, oldest first for a block window."""

    s = shape
    k = torch.arange(s.swa_index_capacity, device=device).view(1, -1)
    row = torch.arange(s.rows_per_request, device=device).view(-1, 1)
    if s.swa_visibility == "causal":
        position = s.context_before + row
        count = (position + 1).clamp(max=s.swa_window)
        keys = position - k
    else:
        cached = min(s.context_before, s.swa_window)
        count = torch.full_like(row, cached + s.rows_per_request)
        keys = (s.context_before - cached + k).expand(s.rows_per_request, -1)
    # A request's pages follow one another; the token's offset in its page is its position's.
    first_page = s.first_window_position // s.page_size
    base = torch.arange(s.num_requests, device=device).view(-1, 1, 1) * s.window_pages
    slots = keys.unsqueeze(0) + (base - first_page) * s.page_size
    slots = slots.masked_fill((k >= count).unsqueeze(0), -1)
    return (
        slots.reshape(s.rows, -1).to(torch.int32),
        count.view(-1).repeat(s.num_requests).to(torch.int32),
    )


def compressed_indices(torch: Any, shape: CallShape, device: str) -> tuple[Any, Any, int]:
    """``(slots or -1, valid counts, cache pages)`` of the compressed keys, spread evenly
    over the ones each row can see."""

    s = shape
    k = torch.arange(s.extra_index_capacity, device=device).view(1, -1)
    row = torch.arange(s.rows_per_request, device=device).view(-1, 1)
    visible = (s.context_before + row + 1) // s.compress_ratio
    count = visible.clamp(max=s.extra_index_capacity)
    keys = (k * visible) // count.clamp(min=1)
    total = (s.context_before + s.rows_per_request) // s.compress_ratio
    pages = max(1, -(-total // s.extra_page_size))
    base = torch.arange(s.num_requests, device=device).view(-1, 1, 1) * pages * s.extra_page_size
    slots = (keys.unsqueeze(0) + base).masked_fill((k >= count).unsqueeze(0), -1)
    return (
        slots.reshape(s.rows, -1).to(torch.int32),
        count.view(-1).repeat(s.num_requests).to(torch.int32),
        s.num_requests * pages + 1,
    )


def _load_engine() -> Any:
    from types import SimpleNamespace

    try:
        import torch
        from flashinfer.mla._sparse_mla_sm120 import _calibration
        from sglang.kernels.ops.attention import flash_mla_sm120
        from sglang.kernels.ops.attention.dsv4.attn import fused_store_cache
        from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
        from sglang.srt.mem_cache.deepseek_v4_memory_pool import _num_dsv4_physical_kv_pages
    except ImportError as exc:
        raise ProfilerNotImplemented(
            "sglang_flashinfer_sm120 needs SGLang with FlashInfer's SM120 sparse MLA"
        ) from exc
    if torch.cuda.get_device_capability() != (12, 0):
        raise ProfilerNotImplemented(
            "SGLang calls this kernel on compute capability 12.0 only, this device has "
            f"{torch.cuda.get_device_capability()}"
        )
    if flash_mla_sm120._sm120_default_backend != "flashinfer":
        raise ProfilerNotImplemented("SGLANG_SM120_FLASHMLA_BACKEND is not flashinfer")
    if _calibration.get_constants(torch.device("cuda:0"), "dsv4") is not None:
        raise ProfilerNotImplemented(
            f"{_calibration.default_cache_path()} holds calibrated constants, which SGLang "
            "never writes; they change the decode kernel's key split"
        )
    return SimpleNamespace(
        torch=torch,
        attention=flash_mla_sm120.flash_mla_with_kvcache_sm120,
        decode_max_rows=flash_mla_sm120.SM120_DECODE_MAX_TOKENS,
        store=fused_store_cache,
        layout=KVLayout.V4,
        physical_pages=_num_dsv4_physical_kv_pages,
    )


def _filled_cache(engine: Any, slots: Any, page_size: int, pages: int, generator: Any) -> Any:
    """``[pages, page_bytes]`` uint8 with random rows at the used ``slots``."""

    torch = engine.torch
    cache = torch.zeros(
        pages, engine.layout.page_bytes(page_size), dtype=torch.uint8, device="cuda"
    )
    used = slots[slots >= 0].unique().to(torch.int64)
    for part in used.split(1 << 18):
        rows = torch.randn(
            part.numel(), HEAD_DIM, device="cuda", dtype=torch.bfloat16, generator=generator
        )
        engine.store(
            input=rows,
            cache=cache,
            indices=part,
            page_size=page_size,
            type="flashmla",
            layout=engine.layout,
        )
    return cache


def _view(cache: Any, page_size: int) -> Any:
    """The view of a cache that the engine passes: whole rows, without the page's pad."""

    row = reference.ROW_BYTES
    return cache[:, : page_size * row].view(cache.shape[0], page_size, 1, row)


def _check(engine: Any, shape: CallShape, out: Any, q: Any, sink: Any, caches: list) -> None:
    """Compare sampled rows with the reference. ``caches`` holds ``(cache, page_size,
    slots, counts)`` per cache."""

    torch = engine.torch
    sample = torch.linspace(0, shape.rows - 1, min(shape.rows, _CHECKED_ROWS), device="cuda")
    sample = sample.round().long().unique()
    parts = []
    for cache, page_size, slots, _ in caches:
        picked = slots[sample]
        rows = reference.read_cache_rows(torch, cache, picked.clamp(min=0), page_size)
        parts.append((*rows, picked >= 0))
    codes, scales, rope, valid = (torch.cat(column, dim=1) for column in zip(*parts, strict=True))
    want = reference.attention(
        torch,
        q[sample, 0, : shape.num_heads],
        codes,
        scales,
        rope,
        valid,
        sink[: shape.num_heads],
        HEAD_DIM**-0.5,
        fp8_query=shape.rows <= engine.decode_max_rows,
    ).float()
    got = out[sample, 0, : shape.num_heads].float()
    error = ((got - want).norm() / want.norm()).item()
    if not error <= REL_FROBENIUS_TOL:
        raise KernelLaunchFailed(
            f"sglang_flashinfer_sm120: relative error {error:.3e} against the reference "
            f"exceeds {REL_FROBENIUS_TOL:.0e}"
        )


def _measure(engine: Any, shape: CallShape) -> tuple[float, float, int]:
    torch = engine.torch
    if shape.rows > engine.decode_max_rows and shape.query_heads != shape.num_heads:
        raise ValueError(f"above {engine.decode_max_rows} rows the engine drops the padded heads")
    generator = torch.Generator(device="cuda").manual_seed(0)
    slots, counts = window_indices(torch, shape, "cuda")
    pages = engine.physical_pages(shape.swa_pool_tokens, shape.page_size, shape.page_size)
    cache = _filled_cache(engine, slots, shape.page_size, pages, generator)
    caches = [(cache, shape.page_size, slots, counts)]
    extra: dict[str, Any] = {}
    if shape.compress_ratio:
        e_slots, e_counts, e_pages = compressed_indices(torch, shape, "cuda")
        e_cache = _filled_cache(engine, e_slots, shape.extra_page_size, e_pages, generator)
        caches.append((e_cache, shape.extra_page_size, e_slots, e_counts))
        extra = {
            "extra_k_cache": _view(e_cache, shape.extra_page_size),
            "extra_indices_in_kvcache": e_slots.unsqueeze(1),
            "extra_topk_length": e_counts,
        }
    keys = sum(int(counts.sum()) for *_, counts in caches)

    q = torch.zeros(shape.rows, 1, shape.query_heads, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    q[:, :, : shape.num_heads].normal_(generator=generator)
    sink = torch.zeros(shape.query_heads, device="cuda")
    sink[: shape.num_heads].normal_(generator=generator)

    def call() -> Any:
        return engine.attention(
            q=q,
            k_cache=_view(cache, shape.page_size),
            head_dim_v=HEAD_DIM,
            softmax_scale=HEAD_DIM**-0.5,
            indices=slots.unsqueeze(1),
            topk_length=counts,
            attn_sink=sink,
            **extra,
        )[0]

    _check(engine, shape, call(), q, sink, caches)
    time_ms = Timer.cupti(call, warmup=3, copies=COUNT_COPIES)
    return time_ms, Energy.perf(call, per_iter_time_ms=time_ms), keys


def profile_paged_sparse_mla_sglang_sm120(
    num_requests: int,
    rows_per_request: int,
    context_before: int,
    num_heads: int,
    query_heads: int,
    head_dim: int,
    value_dim: int,
    swa_window: int,
    swa_index_capacity: int,
    swa_visibility: str,
    swa_pool_tokens: int,
    compress_ratio: int,
    extra_index_capacity: int,
    page_size: int,
    q_dtype: DType | str,
    cache_dtype: DType | str,
) -> ComputeMetrics:
    if (head_dim, value_dim) != (HEAD_DIM, HEAD_DIM):
        raise ValueError(f"the cache row holds {HEAD_DIM} elements, got {head_dim}/{value_dim}")
    if (DType.from_value(q_dtype), DType.from_value(cache_dtype)) != (DType.BF16, DType.FP8_E4M3):
        raise ValueError("the call takes a bf16 query and an fp8_e4m3 cache")
    shape = CallShape(
        num_requests,
        rows_per_request,
        context_before,
        num_heads,
        query_heads,
        swa_window,
        swa_index_capacity,
        swa_visibility,
        swa_pool_tokens,
        compress_ratio,
        extra_index_capacity,
        page_size,
    )
    engine = _load_engine()
    try:
        time_ms, energy_j, keys = _measure(engine, shape)
    except (KernelLaunchFailed, ProfilerNotImplemented, ValueError):
        raise
    except engine.torch.cuda.OutOfMemoryError as exc:
        raise OOMError("sglang_flashinfer_sm120 ran out of memory") from exc
    except Exception as exc:
        raise KernelLaunchFailed(f"sglang_flashinfer_sm120 failed: {exc}") from exc
    seconds = time_ms / 1000.0
    dims = HEAD_DIM + HEAD_DIM
    moved = 2 * shape.rows * num_heads * dims + reference.ROW_BYTES * keys
    return ComputeMetrics(
        time_ms=time_ms,
        tflops=2 * num_heads * dims * keys / seconds / 1e12,
        memory_bandwidth_gbps=moved / seconds / 1e9,
        energy_j=energy_j,
    )


__all__ = ["profile_paged_sparse_mla_sglang_sm120"]
