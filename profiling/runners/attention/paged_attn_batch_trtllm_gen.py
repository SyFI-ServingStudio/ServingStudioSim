"""Profile FlashInfer's trtllm-gen paged attention for vLLM and SGLang.

Two calls, one per kind, made with the arguments ``FlashInferImpl.forward``
passes on a TRTLLM-attention deployment (``vllm/v1/attention/backends/
flashinfer.py``): ``trtllm_batch_decode_with_kv_cache`` for a step's decode
requests (``paged_attn_batch_decode``) and ``trtllm_batch_context_with_kv_cache``
for its prefill requests (``paged_attn_batch_prefill``). Each is timed with
CUPTI as the busy union of every launch it makes.

Cache layout. vLLM's FlashInfer cache is ``[pages, kv_heads, page_size,
2 * head_dim]`` per layer under HND and the backend passes the two halves of the
last dimension as the K and V views. The runner allocates the same raw pages,
shuffles them across a pool sized to the batch and keeps physical page 0 as the
null page that empty rows point at. Pages hold ``_PAGE_SIZE`` tokens: the
kernel time measured the same for 16, 32 and 64.

SGLang (trtllm_mha_backend.py, forward_extend) uses separate NHD K and V
buffers viewed as HND. Its Ergo profile uses 64-token pages and a 1M context
limit. Its cumulative KV lengths count tokens. These measurements use a
distinct backend and the SGLang image.

Scales. vLLM folds the query and key scales into ``bmm1_scale = scale * q_scale
* k_scale`` and passes ``bmm2_scale = v_scale``; the runner's scales are 1, so
the FP8 values are the dequantized values the reference reads.

Decode bound. ``max_seq_len`` only sizes the split of each request's KV range
(at most ``ceil(max_seq_len / 512)`` CTAs, bounded by the SMs). vLLM's FULL CUDA
graph for a decode-only step was captured with ``max_seq_len = max_model_len``;
the runner passes ``max(max_kv_len, 512 * SMs)``, which saturates the split the
same way for any ``max_model_len`` that does.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Any

from profiling.db.args import DType
from profiling.profilers.energy import Energy
from profiling.profilers.timer import Timer
from profiling.runners.exceptions import KernelLaunchFailed, OOMError, ProfilerNotImplemented
from profiling.runners.metrics import ComputeMetrics

BACKEND = "FlashInfer TRTLLM-gen"
_DECODE = "paged_attn_batch_decode"
_PREFILL = "paged_attn_batch_prefill"
_DECODE_DTYPES = frozenset(
    {
        ("fp8_e4m3", "fp8_e4m3", "bf16"),
        ("bf16", "fp8_e4m3", "bf16"),
        ("bf16", "bf16", "bf16"),
    }
)
# TRTLLM-gen context attention does not accept BF16 Q over FP8 KV directly;
# vLLM dequantizes FP8 KV to BF16 before calling trtllm_batch_context_with_kv_cache.
_PREFILL_DTYPES = frozenset(
    {
        ("fp8_e4m3", "fp8_e4m3", "bf16"),
        ("bf16", "bf16", "bf16"),
    }
)
_PAGE_SIZE = 32
_SGLANG_PAGE_SIZE = 64
_SGLANG_WORKSPACE_BYTES = 512 << 20
_SGLANG_CONTEXT = 1 << 20
_NULL_PAGE = 0
# vLLM's VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE default.
_WORKSPACE_BYTES = 394 * 1024 * 1024
# Tokens of KV range one decode CTA covers at the most (2 * mStepKv).
_SPLIT_TOKENS = 512
_MAX_KV_BYTES = 32 << 30
_MAX_REQUESTS = 1024
_MAX_QUERY_TOKENS = 65536
# Correctness check: requests and query rows per request compared against the
# float32 reference. The kernel rounds the softmax probabilities to FP8 before
# the PV product, which leaves a few percent relative error.
_CHECK_MAX_REQUESTS = 16
_CHECK_ROWS_PER_REQUEST = 8
_ABS_TOL = 0.05
_REL_L2_TOL = 0.06


@dataclass(frozen=True)
class _Geometry:
    num_qo_heads: int
    num_kv_heads: int
    head_dim: int
    q_dtype: DType
    kv_dtype: DType
    o_dtype: DType

    @property
    def kv_bytes_per_token(self) -> int:
        return int(2 * self.num_kv_heads * self.head_dim * self.kv_dtype.size_bytes())

    @property
    def q_bytes_per_element(self) -> int:
        return int(self.q_dtype.size_bytes())

    @property
    def o_bytes_per_element(self) -> int:
        return int(self.o_dtype.size_bytes())


def _positive(name: str, value: object) -> None:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")


def _validate_sliding_window(sliding_window: object) -> int:
    if sliding_window is None:
        return 0
    if type(sliding_window) is not int or sliding_window < 0:
        raise ValueError(
            f"sliding_window must be a non-negative integer or None, got {sliding_window!r}"
        )
    return sliding_window


def _validate_q_len(q_len: object) -> int:
    if q_len is None:
        return 1
    _positive("q_len", q_len)
    assert isinstance(q_len, int)
    return q_len


def _validate_geometry(
    kind: str,
    num_qo_heads: int,
    num_kv_heads: int,
    head_dim: int,
    q_dtype: object,
    kv_dtype: object,
    o_dtype: object,
) -> _Geometry:
    for name, value in (
        ("num_qo_heads", num_qo_heads),
        ("num_kv_heads", num_kv_heads),
        ("head_dim", head_dim),
    ):
        _positive(name, value)
    if num_qo_heads % num_kv_heads:
        raise ValueError("num_qo_heads must be a multiple of num_kv_heads")
    triple = (str(q_dtype), str(kv_dtype), str(o_dtype))
    allowed = _DECODE_DTYPES if kind == _DECODE else _PREFILL_DTYPES
    if triple not in allowed:
        supported = ", ".join(f"{q}/{kv}->{o}" for q, kv, o in sorted(allowed))
        raise ProfilerNotImplemented(
            f"{kind}:{BACKEND} supports ({supported}), got {triple[0]}/{triple[1]}->{triple[2]}"
        )
    return _Geometry(
        num_qo_heads,
        num_kv_heads,
        head_dim,
        DType(triple[0]),
        DType(triple[1]),
        DType(triple[2]),
    )


def _windowed_causal_interactions(prefix: int, append: int, sliding_window: int) -> int:
    """Exact count of attended (query, key) pairs for one request with causal + SWA."""
    if sliding_window <= 0:
        return append * prefix + append * (append + 1) // 2
    # Query i (0 <= i < append) sits at position p_i = prefix + i and attends to
    # min(prefix + i + 1, sliding_window) keys.
    first = prefix + 1
    if first >= sliding_window:
        return append * sliding_window
    ramp = min(append, sliding_window - first)
    ramp_sum = ramp * first + ramp * (ramp - 1) // 2
    flat = append - ramp
    return ramp_sum + flat * sliding_window


@dataclass(frozen=True)
class _DecodeShape:
    geometry: _Geometry
    batch_size: int
    max_kv_len: int
    total_kv_len: int
    sliding_window: int = 0
    q_len: int = 1

    @property
    def window_left(self) -> int:
        return self.sliding_window - 1 if self.sliding_window > 0 else -1

    @property
    def query_tokens(self) -> int:
        return self.batch_size * self.q_len

    @property
    def lengths(self) -> list[int]:
        """Canonical batch: one request at max_kv_len, the rest sharing the remainder.

        Each decode request holds at least its own q_len query tokens, so every share is >= q_len.
        """
        tails = self.batch_size - 1
        if not tails:
            return [self.max_kv_len]
        rest = self.total_kv_len - self.max_kv_len
        base, extra = divmod(rest, tails)
        return [self.max_kv_len] + [base + (1 if i < extra else 0) for i in range(tails)]

    @property
    def interactions(self) -> int:
        """Total attended (query, key) pairs across all requests and q_len query positions."""
        return sum(
            _windowed_causal_interactions(length - self.q_len, self.q_len, self.sliding_window)
            for length in self.lengths
        )

    @property
    def effective_kv_lengths(self) -> list[int]:
        """Distinct KV positions read per request (capped by sliding_window + q_len - 1)."""
        if self.sliding_window <= 0:
            return self.lengths
        cap = self.sliding_window + self.q_len - 1
        return [min(length, cap) for length in self.lengths]


def validate_decode_args(
    num_qo_heads: int,
    num_kv_heads: int,
    head_dim: int,
    q_dtype: object,
    kv_dtype: object,
    o_dtype: object,
    batch_size: int,
    max_kv_len: int,
    total_kv_len: int,
    sliding_window: int | None = None,
    q_len: int | None = None,
) -> _DecodeShape:
    geometry = _validate_geometry(
        _DECODE, num_qo_heads, num_kv_heads, head_dim, q_dtype, kv_dtype, o_dtype
    )
    for name, value in (
        ("batch_size", batch_size),
        ("max_kv_len", max_kv_len),
        ("total_kv_len", total_kv_len),
    ):
        _positive(name, value)
    sw = _validate_sliding_window(sliding_window)
    ql = _validate_q_len(q_len)
    if max_kv_len < ql:
        raise ValueError(f"max_kv_len ({max_kv_len}) must be >= q_len ({ql})")
    min_total = max_kv_len + (batch_size - 1) * ql
    max_total = batch_size * max_kv_len
    if not min_total <= total_kv_len <= max_total:
        raise ValueError(
            f"total_kv_len must lie in [{min_total}, {max_total}] "
            f"(max_kv_len + (batch_size - 1) * q_len .. batch_size * max_kv_len)"
        )
    if batch_size > _MAX_REQUESTS:
        raise ProfilerNotImplemented(f"{_DECODE} supports batch_size <= {_MAX_REQUESTS}")
    if batch_size * ql > _MAX_QUERY_TOKENS:
        raise ProfilerNotImplemented(
            f"{_DECODE} supports batch_size * q_len <= {_MAX_QUERY_TOKENS}"
        )
    if total_kv_len * geometry.kv_bytes_per_token > _MAX_KV_BYTES:
        raise ProfilerNotImplemented(f"{_DECODE} caps the batch's KV at {_MAX_KV_BYTES} bytes")
    return _DecodeShape(geometry, batch_size, max_kv_len, total_kv_len, sw, ql)


@dataclass(frozen=True)
class _PrefillShape:
    geometry: _Geometry
    requests: tuple[tuple[int, int], ...]  # (cached prefix, new tokens)
    sliding_window: int = 0

    @property
    def window_left(self) -> int:
        return self.sliding_window - 1 if self.sliding_window > 0 else -1

    @property
    def num_seqs(self) -> int:
        return len(self.requests)

    @property
    def appends(self) -> list[int]:
        return [new for _, new in self.requests]

    @property
    def prefixes(self) -> list[int]:
        return [prefix for prefix, _ in self.requests]

    @property
    def query_tokens(self) -> int:
        return sum(self.appends)

    @property
    def lengths(self) -> list[int]:
        return [prefix + new for prefix, new in self.requests]

    @property
    def interactions(self) -> int:
        """Σ over query tokens of the keys each one attends to."""
        return sum(
            _windowed_causal_interactions(p, a, self.sliding_window) for p, a in self.requests
        )

    @property
    def effective_kv_lengths(self) -> list[int]:
        """Distinct KV positions read per request under sliding window."""
        if self.sliding_window <= 0:
            return self.lengths
        return [
            min(p + a, a + self.sliding_window - 1) for p, a in self.requests
        ]


def validate_prefill_args(
    num_qo_heads: int,
    num_kv_heads: int,
    head_dim: int,
    q_dtype: object,
    kv_dtype: object,
    o_dtype: object,
    requests: tuple[tuple[int, int], ...],
    sliding_window: int | None = None,
) -> _PrefillShape:
    geometry = _validate_geometry(
        _PREFILL, num_qo_heads, num_kv_heads, head_dim, q_dtype, kv_dtype, o_dtype
    )
    sw = _validate_sliding_window(sliding_window)
    if not requests:
        raise ValueError("requests must hold at least one (prefix, new tokens) pair")
    for pair in requests:
        if not isinstance(pair, tuple) or len(pair) != 2 or any(type(v) is not int for v in pair):
            raise TypeError("requests must contain integer (prefix, new tokens) pairs")
        prefix, new = pair
        if prefix < 0 or new <= 0:
            raise ValueError("each request needs a non-negative prefix and new tokens")
    shape = _PrefillShape(geometry, tuple(requests), sw)
    if shape.num_seqs > _MAX_REQUESTS or shape.query_tokens > _MAX_QUERY_TOKENS:
        raise ProfilerNotImplemented(
            f"{_PREFILL} supports up to {_MAX_REQUESTS} requests and {_MAX_QUERY_TOKENS} new tokens"
        )
    if sum(shape.lengths) * geometry.kv_bytes_per_token > _MAX_KV_BYTES:
        raise ProfilerNotImplemented(f"{_PREFILL} caps the batch's KV at {_MAX_KV_BYTES} bytes")
    return shape


def _cdiv(a: int, b: int) -> int:
    return -(-a // b)


@dataclass
class _Workload:
    q: Any  # [tokens, Hq, D] fp8
    raw_cache: Any  # vLLM: packed [pages, Hkv, page, 2D]. SGLang: None.
    kv_cache: tuple  # K and V views [pages, Hkv, page, D]
    block_table: Any  # [requests, max pages] int32
    seq_lens: Any  # [requests] int32
    page_counts: list[int]
    out: Any  # [tokens, Hq, D] bf16


_WORKSPACE: dict[Any, Any] = {}


def _workspace(torch: Any, device: Any, size: int = _WORKSPACE_BYTES) -> Any:
    """Each engine keeps a zeroed FlashInfer workspace across calls."""
    key = (device, size)
    if key not in _WORKSPACE:
        _WORKSPACE[key] = torch.zeros(size, dtype=torch.uint8, device=device)
    return _WORKSPACE[key]


def _torch_dtype(torch: Any, dtype: DType) -> Any:
    if dtype == DType.FP8_E4M3:
        return torch.float8_e4m3fn
    if dtype == DType.BF16:
        return torch.bfloat16
    raise ProfilerNotImplemented(f"unsupported dtype {dtype}")


def _build_workload(
    torch: Any,
    geometry: _Geometry,
    lengths: list[int],
    tokens: int,
    device: Any,
    *,
    sglang: bool = False,
) -> _Workload:
    generator = torch.Generator().manual_seed(0x7A77)
    page_size = _SGLANG_PAGE_SIZE if sglang else _PAGE_SIZE
    page_counts = [_cdiv(length, page_size) for length in lengths]
    num_pages = sum(page_counts) + 1
    physical = (torch.randperm(num_pages - 1, generator=generator) + 1).to(torch.int32)
    # SGLang allocates its contiguous page table for the model context cap.
    width = max(max(page_counts), _SGLANG_CONTEXT // page_size if sglang else 1)
    block_table = torch.full((len(lengths), width), _NULL_PAGE, dtype=torch.int32)
    cursor = 0
    for request, count in enumerate(page_counts):
        block_table[request, :count] = physical[cursor : cursor + count]
        cursor += count

    hkv, hq, dim = geometry.num_kv_heads, geometry.num_qo_heads, geometry.head_dim
    kv_torch_dtype = _torch_dtype(torch, geometry.kv_dtype)
    q_torch_dtype = _torch_dtype(torch, geometry.q_dtype)
    o_torch_dtype = _torch_dtype(torch, geometry.o_dtype)
    if sglang:
        data_rng = torch.Generator(device=device).manual_seed(0x7A77)

        def kv_pool() -> Any:
            nhd = torch.empty((num_pages, page_size, hkv, dim), dtype=torch.bfloat16, device=device)
            return nhd.normal_(std=0.5, generator=data_rng).to(kv_torch_dtype).transpose(1, 2)

        raw_cache = None
        kv_cache = (kv_pool(), kv_pool())
    else:
        raw_cache = torch.empty(
            (num_pages, hkv, _PAGE_SIZE, 2 * dim), dtype=torch.bfloat16, device=device
        )
        raw_cache = raw_cache.normal_(std=0.5)
        if kv_torch_dtype != torch.bfloat16:
            raw_cache = raw_cache.to(kv_torch_dtype)
        kv_cache = (raw_cache[..., :dim], raw_cache[..., dim:])
    q = (torch.randn((tokens, hq, dim), generator=generator) * 0.5).to(
        device=device, dtype=q_torch_dtype
    )
    return _Workload(
        q=q,
        raw_cache=raw_cache,
        kv_cache=kv_cache,
        block_table=block_table.to(device),
        seq_lens=torch.tensor(lengths, dtype=torch.int32, device=device),
        page_counts=page_counts,
        out=torch.empty((tokens, hq, dim), dtype=o_torch_dtype, device=device),
    )


def _check_rows(
    torch: Any,
    kind: str,
    geometry: _Geometry,
    work: _Workload,
    picks: list[tuple],
    window: int = 0,
) -> dict:
    """Compare output rows with the float32 reference.

    ``picks`` holds ``(request, output rows, positions)``: a request's query
    rows to check and the absolute position of each in its request.
    """
    from profiling.runners.attention.fa4_varlen_attention_reference import (
        gather_request_kv,
        varlen_attention_reference,
    )

    # The reference reads [pages, page, heads, dim] views.
    key_cache, value_cache = (half.transpose(1, 2) for half in work.kv_cache)
    max_abs, max_rel, rows_checked = 0.0, 0.0, 0
    lengths = work.seq_lens.tolist()
    for request, rows, positions in picks:
        keys, values = gather_request_kv(
            key_cache, value_cache, work.block_table[request], lengths[request]
        )
        rows, positions = rows.to(work.q.device), positions.to(work.q.device)
        expected = varlen_attention_reference(
            work.q[rows].float(),
            positions,
            keys,
            values,
            softmax_scale=geometry.head_dim**-0.5,
            window=window,
        )
        got = work.out[rows].float()
        if not torch.isfinite(got).all():
            raise KernelLaunchFailed(f"{kind}:{BACKEND} produced non-finite output")
        max_abs = max(max_abs, float((got - expected).abs().max().item()))
        rel = (got - expected).norm(dim=-1) / expected.norm(dim=-1).clamp(min=1e-6)
        max_rel = max(max_rel, float(rel.max().item()))
        rows_checked += int(rows.numel())
    report = {"rows_checked": rows_checked, "max_abs": max_abs, "max_rel_l2": max_rel}
    if max_abs > _ABS_TOL or max_rel > _REL_L2_TOL:
        raise KernelLaunchFailed(f"{kind}:{BACKEND} mismatches the PyTorch reference: {report}")
    return report


def _spread(torch: Any, count: int, keep: int) -> list[int]:
    if count <= keep:
        return list(range(count))
    return sorted(set(torch.linspace(0, count - 1, keep).round().long().tolist()))


def _import_flashinfer(kind: str) -> Any:
    try:
        import flashinfer.decode as decode
        import flashinfer.prefill as prefill
    except ImportError as exc:
        raise ProfilerNotImplemented(f"{kind}:{BACKEND} requires FlashInfer") from exc
    return decode, prefill


def build_decode(torch: Any, shape: _DecodeShape, device: Any) -> tuple[_Workload, Any]:
    """Workload plus a closure making vLLM's trtllm_batch_decode_with_kv_cache call."""
    decode, _ = _import_flashinfer(_DECODE)
    geometry = shape.geometry
    work = _build_workload(torch, geometry, shape.lengths, shape.query_tokens, device)
    workspace = _workspace(torch, device)
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    max_seq_len = max(shape.max_kv_len, _SPLIT_TOKENS * sms)
    bmm1_scale = geometry.head_dim**-0.5
    window_left = shape.window_left
    q_len = shape.q_len

    def run() -> Any:
        # FlashInferImpl.forward's decode call (flashinfer.py): uniform q_len_per_req
        # (1 for standard decode, K+1 for speculative verify), optional sliding window.
        return decode.trtllm_batch_decode_with_kv_cache(
            query=work.q,
            kv_cache=work.kv_cache,
            workspace_buffer=workspace,
            block_tables=work.block_table,
            seq_lens=work.seq_lens,
            max_seq_len=max_seq_len,
            bmm1_scale=bmm1_scale,
            bmm2_scale=1.0,
            window_left=window_left,
            sinks=None,
            o_sf_scale=None,
            out=work.out,
            kv_layout="HND",
            backend="trtllm-gen",
            q_len_per_req=q_len,
            max_q_len=None,
            cum_seq_lens_q=None,
            kv_cache_sf=None,
            lse=None,
            return_lse=False,
        )

    return work, run


def _sglang_decode_sm_count(
    shape: _DecodeShape, sms: int, workspace_bytes: int, counter_bytes: int
) -> int:
    """SGLang 9d547e19, trtllm_mha_backend._full_attn_kv_split_scope.

    Only full attention requests 32 splits. Leave a larger native split
    unchanged. Partial accumulators may use half the workspace, and counters
    hold one int32 semaphore per CTA, in groups of eight.
    """
    if shape.sliding_window:
        return sms
    scratch = 128 * (8 + 4 * shape.geometry.head_dim)
    max_ctas = min(workspace_bytes // 2 // scratch, counter_bytes // 32 * 8)
    base = shape.batch_size * shape.geometry.num_kv_heads
    splits = min(32, max_ctas // base)
    return sms if splits < 2 else max(sms, base * splits)


def build_sglang_decode(
    torch: Any, shape: _DecodeShape, device: Any, *, raise_kv_splits: bool = True
) -> tuple[_Workload, Any]:
    """SGLang Ergo decode and fixed-width target verify, separate P64 K/V.

    ``raise_kv_splits`` asks for 32 KV splits on full attention
    (SGLANG_TRTLLM_MHA_FULL_ATTN_KV_SPLITS=32, minimum batch 1). Without it the
    call keeps FlashInfer's own count, ``max(1, SMs // (batch * kv_heads))``:
    SGLang 9d547e19 leaves the variable at 0.
    """
    from flashinfer.utils import get_trtllm_gen_multi_ctas_kv_counter_bytes

    decode, _ = _import_flashinfer(_DECODE)
    geometry = shape.geometry
    work = _build_workload(
        torch, geometry, shape.lengths, shape.query_tokens, device, sglang=True
    )
    workspace = _workspace(torch, device, _SGLANG_WORKSPACE_BYTES)
    native_sms = decode.get_device_sm_count(device)
    # make_persistent_multi_ctas_kv_counter_buffer reserves at least 8192
    # rows and uses the model's (unsharded) 64 heads on Ergo.
    size = get_trtllm_gen_multi_ctas_kv_counter_bytes(
        max(8192, shape.query_tokens), max(64, geometry.num_qo_heads), native_sms
    )
    counters = torch.zeros(size, dtype=torch.uint8, device=device)
    sms = (
        _sglang_decode_sm_count(shape, native_sms, workspace.numel(), size)
        if raise_kv_splits
        else native_sms
    )
    kwargs = {"q_len_per_req": shape.q_len} if shape.q_len > 1 else {}

    def run() -> Any:
        # Match SGLang's scoped override in the isolated profiling worker.
        original = decode.get_device_sm_count
        if sms != native_sms:
            decode.get_device_sm_count = lambda device: sms
        try:
            return decode.trtllm_batch_decode_with_kv_cache(
                query=work.q,
                kv_cache=work.kv_cache,
                workspace_buffer=workspace,
                block_tables=work.block_table,
                seq_lens=work.seq_lens,
                max_seq_len=max(_SGLANG_CONTEXT, shape.max_kv_len),
                bmm1_scale=geometry.head_dim**-0.5,
                bmm2_scale=1.0,
                window_left=shape.window_left,
                sinks=None,
                out=work.out,
                multi_ctas_kv_counter_buffer=counters,
                **kwargs,
            )
        finally:
            if sms != native_sms:
                decode.get_device_sm_count = original

    return work, run


def build_prefill(
    torch: Any, shape: _PrefillShape, device: Any, *, sglang: bool = False
) -> tuple[_Workload, Any]:
    """Build the paged context call outside timing."""
    _, prefill = _import_flashinfer(_PREFILL)
    geometry = shape.geometry
    work = _build_workload(
        torch, geometry, shape.lengths, shape.query_tokens, device, sglang=sglang
    )
    workspace = _workspace(torch, device, _SGLANG_WORKSPACE_BYTES if sglang else _WORKSPACE_BYTES)
    appends = shape.appends
    cum_q = torch.zeros(shape.num_seqs + 1, dtype=torch.int32)
    cum_q[1:] = torch.cumsum(torch.tensor(appends), 0)
    # vLLM's cum_seq_lens_kv counts pages, not tokens (flashinfer.py build()).
    cum_kv = torch.zeros(shape.num_seqs + 1, dtype=torch.int32)
    cum_kv[1:] = torch.cumsum(torch.tensor(shape.lengths if sglang else work.page_counts), 0)
    cum_q, cum_kv = cum_q.to(device), cum_kv.to(device)
    max_q_len, max_kv_len = max(appends), max(shape.lengths)
    if sglang:
        max_kv_len = max(_SGLANG_CONTEXT, max_kv_len)
    bmm1_scale = geometry.head_dim**-0.5
    window_left = shape.window_left

    def run() -> Any:
        # Both engines use full causal or sliding-window attention without sinks.
        return prefill.trtllm_batch_context_with_kv_cache(
            query=work.q,
            kv_cache=work.kv_cache,
            workspace_buffer=workspace,
            block_tables=work.block_table,
            seq_lens=work.seq_lens,
            max_q_len=max_q_len,
            max_kv_len=max_kv_len,
            bmm1_scale=bmm1_scale,
            bmm2_scale=1.0,
            batch_size=shape.num_seqs,
            cum_seq_lens_q=cum_q,
            cum_seq_lens_kv=cum_kv,
            window_left=window_left,
            sinks=None,
            o_sf_scale=None,
            out=work.out,
            kv_cache_sf=None,
        )

    return work, run


def check_decode(torch: Any, shape: _DecodeShape, work: _Workload) -> dict:
    lengths = shape.lengths
    q_len = shape.q_len
    nonempty = [r for r, length in enumerate(lengths) if length]
    picks = []
    for r in (nonempty[i] for i in _spread(torch, len(nonempty), _CHECK_MAX_REQUESTS)):
        local = torch.tensor(_spread(torch, q_len, _CHECK_ROWS_PER_REQUEST))
        rows = r * q_len + local
        positions = (lengths[r] - q_len) + local
        picks.append((r, rows, positions))
    return _check_rows(torch, _DECODE, shape.geometry, work, picks, window=shape.sliding_window)


def check_prefill(torch: Any, shape: _PrefillShape, work: _Workload) -> dict:
    appends, starts = shape.appends, [0]
    for append in appends:
        starts.append(starts[-1] + append)
    picks = []
    for r in _spread(torch, shape.num_seqs, _CHECK_MAX_REQUESTS):
        local = torch.tensor(_spread(torch, appends[r], _CHECK_ROWS_PER_REQUEST))
        picks.append((r, starts[r] + local, shape.prefixes[r] + local))
    return _check_rows(torch, _PREFILL, shape.geometry, work, picks, window=shape.sliding_window)


def _kv_bytes(geometry: _Geometry, lengths: list[int]) -> int:
    return sum(lengths) * geometry.kv_bytes_per_token


def _metrics(
    geometry: _Geometry,
    interactions: int,
    tokens: int,
    kv_bytes: int,
    time_ms: float,
    energy_j: float,
) -> ComputeMetrics:
    seconds = time_ms / 1000.0
    flops = 4.0 * geometry.num_qo_heads * geometry.head_dim * interactions
    # Query in, output out, every request's effective K and V once.
    q_o_bytes = geometry.q_bytes_per_element + geometry.o_bytes_per_element
    io_bytes = tokens * geometry.num_qo_heads * geometry.head_dim * q_o_bytes + kv_bytes
    return ComputeMetrics(
        time_ms=float(time_ms),
        tflops=float(flops / seconds / 1e12),
        memory_bandwidth_gbps=float(io_bytes / seconds / 1e9),
        energy_j=float(energy_j),
    )


def call_launches(run: Any) -> list[str]:
    """Kernel names one call launches, in order (an untimed CUPTI capture)."""
    from profiling.profilers.cupti_kernel_profiler import profile_kernel

    summary = profile_kernel(
        run, num_warmup=0, num_iter=1, clear_l2_before_run=False, clear_l2_between_launches=False
    )
    return list(summary.matched_kernel_names)


def _time(torch: Any, kind: str, build: Any, check: Any, shape: Any) -> tuple[float, float]:
    try:
        device = torch.device("cuda", torch.cuda.current_device())
        work, run = build(torch, shape, device)
        run()  # cubin load + first launch, outside timing
        torch.cuda.synchronize(device)
        check(torch, shape, work)
        time_ms = Timer.cupti(run, kernel_name=None, interval_union=True)
        energy_j = Energy.perf(run, per_iter_time_ms=time_ms)
        return time_ms, energy_j
    except torch.OutOfMemoryError as exc:
        raise OOMError(f"{kind}:{BACKEND} ran out of CUDA memory") from exc
    except (KernelLaunchFailed, ProfilerNotImplemented, TypeError, ValueError):
        raise
    except Exception as exc:
        raise KernelLaunchFailed(f"{kind}:{BACKEND} failed: {exc}") from exc


def _torch(kind: str) -> Any:
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ProfilerNotImplemented(f"{kind}: PyTorch is unavailable") from exc
    return torch


def profile_paged_attn_batch_decode(**kwargs: Any) -> ComputeMetrics:
    """Time trtllm_batch_decode_with_kv_cache over the canonical decode batch."""
    return _profile_decode(build_decode, validate_decode_args(**kwargs))


def profile_sglang_paged_attn_batch_decode(**kwargs: Any) -> ComputeMetrics:
    """SGLang FP8 decode or fixed-width target verification with 32 full KV splits."""
    return _profile_decode(build_sglang_decode, _sglang_decode_shape(kwargs))


def profile_sglang_paged_attn_batch_decode_auto_kv_splits(**kwargs: Any) -> ComputeMetrics:
    """The same call with FlashInfer choosing the KV splits."""
    build = partial(build_sglang_decode, raise_kv_splits=False)
    return _profile_decode(build, _sglang_decode_shape(kwargs))


def _sglang_decode_shape(kwargs: dict[str, Any]) -> _DecodeShape:
    shape = validate_decode_args(**kwargs)
    if shape.geometry.q_dtype != DType.FP8_E4M3:
        raise ProfilerNotImplemented("SGLang trtllm_mha decode requires FP8 Q and KV")
    return shape


def _profile_decode(build: Any, shape: _DecodeShape) -> ComputeMetrics:
    torch = _torch(_DECODE)
    time_ms, energy_j = _time(torch, _DECODE, build, check_decode, shape)
    geometry = shape.geometry
    return _metrics(
        geometry,
        shape.interactions,
        shape.query_tokens,
        _kv_bytes(geometry, shape.effective_kv_lengths),
        time_ms,
        energy_j,
    )


def profile_paged_attn_batch_prefill(**kwargs: Any) -> ComputeMetrics:
    """Time trtllm_batch_context_with_kv_cache over the canonical prefill batch."""
    return _profile_prefill(build_prefill, validate_prefill_args(**kwargs))


def profile_sglang_paged_attn_batch_prefill(**kwargs: Any) -> ComputeMetrics:
    """SGLang's trtllm_mha paged FP8 context call, with a BF16 output."""
    shape = validate_prefill_args(**kwargs)
    if shape.geometry.q_dtype != DType.FP8_E4M3:
        raise ProfilerNotImplemented("sglang_trtllm_gen prefill requires FP8 Q and KV")
    return _profile_prefill(partial(build_prefill, sglang=True), shape)


def _profile_prefill(build: Any, shape: _PrefillShape) -> ComputeMetrics:
    torch = _torch(_PREFILL)
    time_ms, energy_j = _time(torch, _PREFILL, build, check_prefill, shape)
    geometry = shape.geometry
    return _metrics(
        geometry,
        shape.interactions,
        shape.query_tokens,
        _kv_bytes(geometry, shape.effective_kv_lengths),
        time_ms,
        energy_j,
    )
