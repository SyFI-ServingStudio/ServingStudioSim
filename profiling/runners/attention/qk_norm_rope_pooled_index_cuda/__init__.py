"""``qk_norm_rope_fp8_kv_write_pooled_index`` backend ``cuda_one_launch``: the attention prologue in one launch.

The in-repo CUDA kernel (``fused.cu`` + ``idx_compress.cuh``, built per device as ``compute_{cc}a`` with torch's
``cpp_extension``) takes the packed projection output of every row of the step and writes, in one grid:

- main blocks: the shared-K/V form of ``qk_norm_rope_fp8_kv_write`` (per-head RMSNorm, NeoX RoPE on the leading
  64 of 256 dims, fp8 queries, the fp8 shared vector into the paged cache);
- index blocks (first in the grid): the index key of every row (RMSNorm with a Gemma weight, NeoX RoPE on the
  leading 64 of 128 dims), the 4 pooled keys of every 16-token block the launch completes (softmax over each 4 rows
  of ``<k, u> / sqrt(128)``) as NVFP4 codes and E4M3 scales in the paged index cache, and the open block's rows in
  the request's 32-row bf16 ring.

Operands: ``num_tokens`` rows split over ``num_requests`` requests as evenly as possible; request ``i`` has
``1024 + (5 i + 3) mod 16`` tokens of context before the launch (every offset within a block occurs, so pieces
start mid-window and mid-block), its ring holds random rows, and its index pages are a seeded permutation. The
index-block map (request, block lane per index block) is built on the host once, as the serving step builds its
metadata, and is not timed.

Check, before timing: the query codes and cache bytes match the ``triton_shared_kv`` backend's on the same inputs
and device (at most 1e-5 of codes one fp8 step apart: the two kernels sum each RMSNorm row in a different order,
see ``_check_main``); the ring's open-block rows, the NVFP4 codes and the scale bytes of every completed block are
compared with a vectorized torch reference written from the format (ring rows: max relative error below 1%; codes and
scales: at least 98% equal, ties at code midpoints may flip on summation order); index slots no block maps to stay
untouched.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from profiling.runners.exceptions import KernelLaunchFailed, ProfilerNotImplemented

_DIR = Path(__file__).resolve().parent
_EPS = 1e-6
_FP8_MAX = 448.0
# Geometry the kernel is written for (compile-time constants of fused.cu / idx_compress.cuh).
_HEAD_DIM, _ROPE_DIM = 256, 64
_INDEX_DIM, _INDEX_ROPE_DIM, _POOL, _BLOCK = 128, 64, 4, 16
_RING_ROWS = 32
# Index query columns between the shared vector and the index key: not read here, they set the row pitch.
_INDEX_Q_HEADS = 16
_PAST_TOKENS = 1024
# Index blocks per request (idx_compress.cuh): 4 for up to 16 rows, else one head/tail block plus one per 4 windows.
_BLOCKS_PER_SHORT_REQUEST, _WINDOWS_PER_BLOCK, _SHORT_REQUEST_MAX_ROWS = 4, 4, 16

_ext: dict[str, Any] = {}


def _extension(torch: Any) -> Any:
    major, minor = torch.cuda.get_device_capability()
    arch = f"{major}{minor}a"
    if arch not in _ext:
        from torch.utils.cpp_extension import load

        _ext[arch] = load(
            name=f"qk_norm_rope_pooled_index_{arch}",
            sources=[str(_DIR / "fused.cu")],
            extra_include_paths=[str(_DIR)],
            extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}", "-std=c++17"],
            verbose=False,
        )
    return _ext[arch]


def index_block_count(rows: int, past: int) -> int:
    """Index blocks one request takes: 4 for up to 16 rows, else 1 (head + tail windows) + body windows / 4."""
    if rows <= _SHORT_REQUEST_MAX_ROWS:
        return _BLOCKS_PER_SHORT_REQUEST
    end = past + rows
    body = (end // _BLOCK) * (_BLOCK // _POOL) - (past + _POOL - 1) // _POOL
    return 1 + max(0, -(-body // _WINDOWS_PER_BLOCK))


def build_index_map(rows: list[int], pasts: list[int]) -> tuple[list[tuple[int, int]], list[int]]:
    """``(imap, ioff)``: ``imap[b] = (request, block lane)``, ``ioff[r]`` = first index block of request ``r``."""
    imap: list[tuple[int, int]] = []
    ioff = [0]
    for r, (n, p) in enumerate(zip(rows, pasts)):
        k = index_block_count(n, p)
        imap.extend((r, b) for b in range(k))
        ioff.append(ioff[-1] + k)
    return imap, ioff


def split_rows(num_tokens: int, num_requests: int) -> list[int]:
    """Rows per request, as even as possible."""
    q, extra = divmod(num_tokens, num_requests)
    return [q + (i < extra) for i in range(num_requests)]


def request_pasts(num_requests: int) -> list[int]:
    """Context before the launch: every offset within a 16-token block occurs."""
    return [_PAST_TOKENS + (5 * i + 3) % _BLOCK for i in range(num_requests)]


def completion_placements(rows: list[int]) -> tuple[float, list[int], list[int]] | None:
    """For requests shorter than a block: whether the launch completes an index block depends on where each past
    sits in its block, and costs about a microsecond more when it does. Under uniform pasts a request of ``n`` rows
    completes a block with probability ``n / 16`` and the launch's cost follows whether any request does, so the
    expected cost is ``w * t(completing) + (1 - w) * t(none completing)`` with ``w = 1 - prod(1 - n_i / 16)``.
    Returns ``(w, completing pasts, non-completing pasts)``, or None when a request has 16 rows or more (it always
    completes a block; the spread ``request_pasts`` are then representative). In the completing placement the
    expected number of requests (``sum n_i / 16``, at least one) complete a block, mid-way through their rows."""
    if any(n >= _BLOCK for n in rows):
        return None
    w = 1.0
    for n in rows:
        w *= 1.0 - n / _BLOCK
    w = 1.0 - w
    done = max(1, round(sum(rows) / _BLOCK))
    completing = [
        _PAST_TOKENS + (_BLOCK - (n + 1) // 2 if i < done else (_BLOCK - n) // 2) for i, n in enumerate(rows)
    ]
    none = [_PAST_TOKENS + (_BLOCK - n) // 2 for n in rows]
    return w, completing, none


def e2m1_codes(torch: Any, v: Any, s: Any) -> Any:
    """NVFP4 E2M1 codes of ``v / s`` by midpoint compares (a tie goes to the even code), sign in bit 3."""
    a = v.abs()
    code = sum(
        ((a > k * s) if strict else (a >= k * s)).to(torch.int32)
        for k, strict in ((0.25, True), (0.75, False), (1.25, True), (1.75, False), (2.5, True), (3.5, False), (5.0, True))
    )
    code = torch.where(s > 0, code, torch.zeros_like(code))
    return code | ((v < 0).to(torch.int32) << 3)


def reference_index(
    torch: Any, qkv: Any, col: int, gamma: Any, u: Any, irope: Any, rows: list[int], pasts: list[int],
    rid: Any, ptab: Any, ring: Any, ki: Any, kis: Any, blocks_per_page: int,
) -> tuple[Any, Any, Any, Any]:
    """Index outputs from the format: ``(ring rows of open blocks, their ring index, ki, kis)``."""
    dev = qkv.device
    m = qkv.shape[0]
    half = _INDEX_ROPE_DIM // 2
    x = qkv[:, col : col + _INDEX_DIM].float()
    y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + _EPS) * (1 + gamma.float())
    pos = torch.cat([torch.arange(p, p + n, device=dev) for p, n in zip(pasts, rows)])
    cs, sn = irope[pos, :half], irope[pos, half:_INDEX_ROPE_DIM]
    y1, y2 = y[:, :half], y[:, half:_INDEX_ROPE_DIM]
    y = torch.cat([y1 * cs - y2 * sn, y2 * cs + y1 * sn, y[:, _INDEX_ROPE_DIM:]], -1).to(torch.bfloat16)
    # One table: this launch's rows, then every ring row (rows from before the launch).
    table = torch.cat([y, ring.reshape(-1, _INDEX_DIM)])
    first = [0]
    for n in rows:
        first.append(first[-1] + n)
    rid_l = [int(v) for v in rid.tolist()]
    src, blk_req, blk_id = [], [], []
    live_src, live_slot = [], []
    for r, (n, p) in enumerate(zip(rows, pasts)):
        end = p + n
        at = lambda P: first[r] + P - p if P >= p else m + rid_l[r] * _RING_ROWS + P % _RING_ROWS  # noqa: E731
        for blk in range(p // _BLOCK, end // _BLOCK):
            src.extend(at(blk * _BLOCK + j) for j in range(_BLOCK))
            blk_req.append(r)
            blk_id.append(blk)
        for P in range((end // _BLOCK) * _BLOCK, end):
            live_src.append(at(P))
            live_slot.append(rid_l[r] * _RING_ROWS + P % _RING_ROWS)
    ki, kis = ki.clone(), kis.clone()
    if blk_id:
        nb = len(blk_id)
        k = table[torch.tensor(src, device=dev)].float().view(nb, _BLOCK // _POOL, _POOL, _INDEX_DIM)
        w = torch.softmax((k * u.float()).sum(-1) * _INDEX_DIM**-0.5, -1)
        c = (k * w[..., None]).sum(2).to(torch.bfloat16).float().view(nb, _BLOCK // _POOL, _INDEX_DIM // 16, 16)
        sf8 = (c.abs().amax(-1) / 6.0).to(torch.float8_e4m3fn)
        code = e2m1_codes(torch, c, sf8.float()[..., None]).view(nb, _BLOCK // _POOL, _INDEX_DIM // 2, 2)
        packed = (code[..., 0] | (code[..., 1] << 4)).to(torch.uint8)
        req_t = torch.tensor(blk_req, device=dev)
        blk_t = torch.tensor(blk_id, device=dev)
        slot = ptab[req_t, blk_t // blocks_per_page].long() * blocks_per_page + blk_t % blocks_per_page
        ki[slot] = packed
        kis[slot] = sf8.view(torch.uint8)
    live_rows = table[torch.tensor(live_src, device=dev, dtype=torch.long)]
    return live_rows, torch.tensor(live_slot, device=dev, dtype=torch.long), ki, kis


def validate(
    head_dim: int, rope_dim: int, page_size: int, index_head_dim: int, index_rope_dim: int,
    index_pool_tokens: int, index_block_tokens: int, index_page_tokens: int,
) -> None:
    if (head_dim, rope_dim) != (_HEAD_DIM, _ROPE_DIM):
        raise ProfilerNotImplemented(f"cuda_one_launch is written for head_dim 256 / rope_dim 64, got {head_dim}/{rope_dim}")
    if (index_head_dim, index_rope_dim, index_pool_tokens, index_block_tokens) != (
        _INDEX_DIM, _INDEX_ROPE_DIM, _POOL, _BLOCK,
    ):
        raise ProfilerNotImplemented(
            "cuda_one_launch is written for a 128-wide index key (RoPE 64) pooled every 4 rows in 16-token blocks"
        )
    if page_size < 1 or page_size & (page_size - 1):
        raise ValueError(f"page_size must be a power of two, got {page_size}")
    if index_page_tokens < index_block_tokens or index_page_tokens % index_block_tokens:
        raise ValueError(f"index_page_tokens must be a multiple of {index_block_tokens}, got {index_page_tokens}")


def nbytes(num_tokens: int, num_qo_heads: int, head_dim: int, index_head_dim: int) -> int:
    """bf16 rows read, fp8 queries and the shared vector written, the index key read and its ring row written."""
    return num_tokens * ((num_qo_heads + 1) * head_dim * 3 + index_head_dim * 2 * 2)


def measure_launch(
    torch: Any, rows: list[int], pasts: list[int], num_qo_heads: int, page_size: int, blocks_per_page: int,
) -> Any:
    """Check, then time, one launch over requests of ``rows`` rows with ``pasts`` tokens of context each."""
    from profiling.runners.attention.qk_norm_rope_fp8_shared_kv import qk_norm_partial_rope_fp8_shared_kv
    from profiling.runners.dflash2.draft_chain import _check_codes, _measure

    dev = torch.device("cuda", torch.cuda.current_device())
    gen = torch.Generator(device=dev).manual_seed(0x50)
    hq, hkv, d, r = num_qo_heads, 1, _HEAD_DIM, _ROPE_DIM
    m, nreq = sum(rows), len(rows)
    col = (hq + hkv) * d + _INDEX_Q_HEADS * _INDEX_DIM
    qkv = torch.randn(m, col + _INDEX_DIM, device=dev, generator=gen).to(torch.bfloat16)
    qw = (1.0 + 0.1 * torch.randn(d, device=dev, generator=gen)).to(torch.bfloat16)
    kw = (1.0 + 0.1 * torch.randn(d, device=dev, generator=gen)).to(torch.bfloat16)
    pos = torch.cat([torch.arange(p, p + n, device=dev) for p, n in zip(pasts, rows)]).to(torch.int64)
    npos = max(p + n for p, n in zip(pasts, rows)) + _BLOCK
    inv = 1.0 / (10000 ** (torch.arange(0, r, 2, device=dev, dtype=torch.float32) / r))
    freqs = torch.outer(torch.arange(npos, device=dev, dtype=torch.float32), inv)
    cos_sin = torch.cat([freqs.cos(), freqs.sin()], -1).to(torch.bfloat16).contiguous()
    irope = torch.cat([freqs.cos(), freqs.sin()], -1).contiguous()  # fp32 [cos 32 | sin 32]
    pages = -(-m // page_size) + 2
    cache = torch.zeros(pages, hkv, page_size, d, dtype=torch.uint8, device=dev)
    slots = (torch.randperm((pages - 1) * page_size, device=dev, generator=gen)[:m] + page_size).to(torch.int64)
    gamma = (0.1 * torch.randn(_INDEX_DIM, device=dev, generator=gen)).to(torch.bfloat16)
    u = torch.randn(_INDEX_DIM, device=dev, generator=gen).to(torch.bfloat16)
    nring = nreq + 3
    rid = torch.randperm(nring, device=dev, generator=gen)[:nreq].to(torch.int32)
    ring = torch.randn(nring, _RING_ROWS, _INDEX_DIM, device=dev, generator=gen).to(torch.bfloat16)
    pitch = (npos // _BLOCK) // blocks_per_page + 2
    ptab = torch.randperm(nreq * pitch, device=dev, generator=gen).view(nreq, pitch).to(torch.int32)
    nslots = nreq * pitch * blocks_per_page
    ki = torch.full((nslots, _BLOCK // _POOL, _INDEX_DIM // 2), 0xEE, dtype=torch.uint8, device=dev)
    kis = torch.full((nslots, _BLOCK // _POOL, _INDEX_DIM // 16), 0xEE, dtype=torch.uint8, device=dev)
    cu = torch.tensor([0] + [sum(rows[: i + 1]) for i in range(nreq)], dtype=torch.int32, device=dev)
    past_t = torch.tensor(pasts, dtype=torch.int32, device=dev)
    imap_l, ioff_l = build_index_map(rows, pasts)
    imap = torch.tensor(imap_l, dtype=torch.int32, device=dev).view(-1, 2)
    ioff = torch.tensor(ioff_l, dtype=torch.int32, device=dev)
    one = torch.ones(1, device=dev)
    fp8 = torch.float8_e4m3fn
    out_q = torch.empty(m, hq, d, dtype=fp8, device=dev)
    ext = _extension(torch)
    ring0 = ring.clone()

    def run():
        ext.prologue(
            qkv, qw, kw, pos, cos_sin, out_q, cache.view(fp8), slots, one, one, hq, hkv, _EPS,
            col, gamma, u, irope, cu, past_t, rid, ptab, ring, ki, kis, blocks_per_page, _EPS, imap, ioff,
            True, True,
        )

    run()
    inc_cache = torch.zeros_like(cache)
    inc_q = qk_norm_partial_rope_fp8_shared_kv(
        qkv, qw, kw, _EPS, pos, cos_sin, inc_cache.view(fp8), slots, one, one, hq, hkv, d, r,
    )
    live_rows, live_slot, want_ki, want_kis = reference_index(
        torch, qkv, col, gamma, u, irope, rows, pasts, rid, ptab, ring0,
        torch.full_like(ki, 0xEE), torch.full_like(kis, 0xEE), blocks_per_page,
    )
    torch.cuda.synchronize(dev)
    q_diff, q_multi = _check_main(torch, out_q, inc_q, "query fp8")
    c_diff, c_multi = _check_main(torch, cache.view(fp8), inc_cache.view(fp8), "shared kv cache fp8")
    _check_launch(q_multi + c_multi, out_q.numel() + m * d)
    ring_rel = 0.0
    if live_slot.numel():
        got = ring.view(-1, _INDEX_DIM)[live_slot].float()
        want = live_rows.float()
        ring_rel = float((got - want).abs().max() / want.abs().max())
        if ring_rel > 0.01:
            raise KernelLaunchFailed(f"index ring rows: max relative error {ring_rel}")
    touched = (want_ki != 0xEE).flatten(1).any(-1)
    blocks = int(touched.sum())
    ki_eq = _check_codes(torch, ki[touched], want_ki[touched], 0.98, "index NVFP4 codes") if blocks else 1.0
    kis_eq = _check_codes(torch, kis[touched], want_kis[touched], 0.98, "index E4M3 scales") if blocks else 1.0
    if not (bool((ki[~touched] == 0xEE).all()) and bool((kis[~touched] == 0xEE).all())):
        raise KernelLaunchFailed("index slots outside the completed blocks were written")
    print(
        f"[qk_norm_rope_fp8_kv_write_pooled_index cuda_one_launch] m={m} requests={nreq} hq={hq} "
        f"index blocks={len(imap_l)} completed blocks={blocks} main codes differing from triton_shared_kv "
        f"q {q_diff} cache {c_diff} (multi-step {q_multi + c_multi}) ring rel {ring_rel:.1e} codes equal {ki_eq:.4f} scales equal {kis_eq:.4f}"
    )
    flops = m * (hq + hkv) * d * 8.0 + m * _INDEX_DIM * 12.0
    return _measure(run, flops=flops, nbytes=nbytes(m, hq, d, _INDEX_DIM))


def _check_main(torch: Any, got: Any, want: Any, what: str) -> tuple[int, int]:
    """One main-branch fp8 output vs triton_shared_kv: ``(codes differing, of them more than one fp8 step)``.

    The two sum each RMSNorm row in a different order, so the bf16 normalized value can land one bf16 step apart. A
    code near a rounding midpoint then moves one fp8 step (about 1 in 4 million codes on B300); in the RoPE dims,
    where ``x1 * cos - x2 * sin`` cancels to a small output, the same bf16 step can move the code several fp8 steps
    (about 1 in 100-200 million codes, at most 0.0195 apart in the B300 grid). triton_shared_kv differs from the
    torch reference at the same rates. Per output: at most 1e-5 of codes differ, each by one fp8 step (two below the
    normal range); in the leading RoPE dims a code may differ by more steps if it is at most 2^-5 away, and such
    codes are at most max(1, 1e-7 of the output's codes). The launch-wide bound is ``_check_launch``'s."""
    diff = got.view(torch.uint8) != want.view(torch.uint8)
    n = int(diff.sum())
    if n == 0:
        return 0, 0
    if n > max(1, int(1e-5 * diff.numel())):
        raise KernelLaunchFailed(f"{what}: {n} of {diff.numel()} codes differ from triton_shared_kv")
    g, w = got.float()[diff], want.float()[diff]
    step = torch.clamp(w.abs() * 0.125, min=2.0**-8)  # e4m3: 3 mantissa bits; 2 subnormal steps = 2^-8
    gap = (g - w).abs()
    multi = gap > step
    rope = diff.nonzero()[:, -1] < _ROPE_DIM
    if bool((multi & ~(rope & (gap <= 2.0**-5))).any()):
        raise KernelLaunchFailed(f"{what}: a code differs from triton_shared_kv by more than the allowed fp8 steps")
    m = int(multi.sum())
    if m > max(1.0, 1e-7 * diff.numel()):
        raise KernelLaunchFailed(f"{what}: {m} RoPE-dim codes of {diff.numel()} differ by more than one fp8 step")
    return n, m


def _check_launch(multi_step: int, codes: int) -> None:
    """The launch's multi-step RoPE-dim codes (query and cache together) are at most max(1, 1e-7 of its codes)."""
    if multi_step > max(1.0, 1e-7 * codes):
        raise KernelLaunchFailed(
            f"{multi_step} RoPE-dim codes of the launch's {codes} differ from triton_shared_kv by more than one fp8 step"
        )


def profile_qk_norm_rope_fp8_kv_write_pooled_index_cuda_one_launch(
    num_tokens: int,
    num_requests: int,
    num_qo_heads: int,
    head_dim: int,
    rope_dim: int,
    page_size: int,
    input_dtype: Any,
    kv_dtype: Any,
    index_head_dim: int,
    index_rope_dim: int,
    index_pool_tokens: int,
    index_block_tokens: int,
    index_page_tokens: int,
    index_dtype: Any,
) -> Any:
    """Time the one-launch prologue (see the module doc)."""
    from profiling.runners.dflash2.draft_chain import _guard, _positive

    _positive(num_tokens=num_tokens, num_requests=num_requests, num_qo_heads=num_qo_heads, page_size=page_size)
    if num_requests > num_tokens:
        raise ValueError(f"num_requests ({num_requests}) exceeds num_tokens ({num_tokens})")
    if (str(input_dtype), str(kv_dtype), str(index_dtype)) != ("bf16", "fp8_e4m3", "nvfp4_e2m1"):
        raise ProfilerNotImplemented("cuda_one_launch takes bf16 rows, an fp8 KV cache and an NVFP4 index cache")
    validate(head_dim, rope_dim, page_size, index_head_dim, index_rope_dim, index_pool_tokens, index_block_tokens,
             index_page_tokens)
    rows = split_rows(num_tokens, num_requests)
    bpp = index_page_tokens // index_block_tokens
    placements = completion_placements(rows)
    if placements is None:
        return _guard(
            "qk_norm_rope_fp8_kv_write_pooled_index",
            "cuda_one_launch",
            lambda torch: measure_launch(torch, rows, request_pasts(num_requests), num_qo_heads, page_size, bpp),
        )
    w, completing, none = placements
    done = _guard(
        "qk_norm_rope_fp8_kv_write_pooled_index",
        "cuda_one_launch",
        lambda torch: measure_launch(torch, rows, completing, num_qo_heads, page_size, bpp),
    )
    idle = _guard(
        "qk_norm_rope_fp8_kv_write_pooled_index",
        "cuda_one_launch",
        lambda torch: measure_launch(torch, rows, none, num_qo_heads, page_size, bpp),
    )
    return expected_metrics(done, idle, w)


def expected_metrics(done: Any, idle: Any, w: float) -> Any:
    """``w`` of ``done`` plus ``1 - w`` of ``idle``: time and energy weighted, rates at the weighted time."""
    from dataclasses import replace

    t = w * done.time_ms + (1.0 - w) * idle.time_ms
    return replace(
        done,
        time_ms=t,
        tflops=done.tflops * done.time_ms / t,
        memory_bandwidth_gbps=done.memory_bandwidth_gbps * done.time_ms / t,
        energy_j=w * done.energy_j + (1.0 - w) * idle.energy_j,
    )


__all__ = [
    "build_index_map",
    "completion_placements",
    "expected_metrics",
    "measure_launch",
    "index_block_count",
    "profile_qk_norm_rope_fp8_kv_write_pooled_index_cuda_one_launch",
    "reference_index",
    "request_pasts",
    "split_rows",
    "validate",
]
