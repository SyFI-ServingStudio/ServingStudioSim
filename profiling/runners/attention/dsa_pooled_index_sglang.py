"""SGLang's pooled-key indexer, the kernels of ``kernels/ops/attention/dsa/hy4_flash_indexpool.py``.

One FP8 key stands for four consecutive tokens of a request. It lies in the index cache at
the slot of the group's first token; a cache page is 64 token slots of 128 bytes, then
their 64 FP32 scales, and a request's pages are scattered. Each runner calls the module's
public function with the operands ``FlashIndexPool`` (``srt/models/hunyuan_v4_flash.py``)
passes when it serves text alone (``--language-model-only``: one position per token, where
a vision server passes three), and checks what it wrote against
``dsa_pooled_index_sglang_reference``.
"""

from __future__ import annotations

from typing import Any

from profiling.db.args import DType
from profiling.runners.attention.dsa_pooled_index_sglang_reference import (
    dequantized_keys,
    pool_keys,
    pooled_logits,
    rms_normalize,
    rotate_and_quantize,
)
from profiling.runners.exceptions import ProfilerNotImplemented
from profiling.runners.metrics import ComputeMetrics
from profiling.runners.sglang_call import (
    expect_close,
    expect_equal,
    generator,
    positive_ints,
    profile_call,
)

# The module's compile-time sizes: INDEX_DIM, ROPE_DIM, TOKENS_PER_PAGE and the 4-token group.
_DIM = 128
_ROPE_DIM = 64
_PAGE = 64
_RATIO = 4
_EPS = 1e-6
_ROPE_THETA = 10_000_000.0
# FlashIndexPool._LOGITS_BUDGET: bytes of scores one prefill launch may write.
_LOGITS_BUDGET = 512 << 20
# A verify graph's page tables and score rows span the longest context it serves. The time
# does not follow that width, so it is no argument; this is 1M tokens and a verify step.
_GRAPH_TOKENS = (1 << 20) + 512
# sin and cos take a slow path past 105,615 rad: every position stays below it.
_FIRST_POSITION = 1 << 14
_CHECKED_ROWS = 64


def _require(backend: str, **fixed: tuple[Any, Any]) -> None:
    for name, (got, want) in fixed.items():
        if got != want:
            raise ProfilerNotImplemented(f"{backend} runs {name}={want}, not {got}")


def _bf16(torch: Any, g: Any, *shape: int) -> Any:
    return torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=g)


def _finite_fp8(torch: Any, g: Any, *shape: int) -> Any:
    """Random bytes that hold no FP8 NaN."""
    raw = torch.empty(shape, dtype=torch.uint8, device="cuda").random_(0, 256, generator=g)
    return raw.bitwise_and_(0xF7)


def _index_cache(torch: Any, g: Any, pages: int) -> Any:
    cache = _finite_fp8(torch, g, pages, _PAGE * (_DIM + 4))
    cache[:, _PAGE * _DIM :].view(torch.float32).uniform_(0.5, 1.5, generator=g)
    return cache


def _page_table(torch: Any, g: Any, requests: int, tokens: int) -> Any:
    """``[requests, pages]`` int32 scattered pages, and how many pages there are."""
    width = -(-tokens // _PAGE)
    pages = torch.randperm(requests * width, device="cuda", generator=g)
    return pages.view(requests, width).to(torch.int32)


def _inverse_frequencies(torch: Any) -> Any:
    steps = torch.arange(0, _ROPE_DIM, 2, device="cuda", dtype=torch.float32)
    return _ROPE_THETA ** (-steps / _ROPE_DIM)


def _check_logits(
    torch: Any, backend: str, out: Any, q: Any, w: Any, cache: Any, pages: Any, positions: Any
) -> None:
    """``out [rows, width]`` against the reference on a few rows; ``pages [rows, NP]``."""
    for row in sorted({0, len(out) // 2, len(out) - 1}):
        keys = int(positions[row]) // _RATIO
        if keys:
            want = pooled_logits(torch, q[row], w[row], cache, pages[row], keys)
            expect_close(backend, f"the scores of row {row}", out[row, :keys], want)


def profile_dsa_pooled_logits_decode_sglang_triton(
    batch_size: int,
    prefix_len: int,
    next_n: int,
    num_heads: int,
    head_dim: int,
    pool_size: int,
    dtype: DType | str,
) -> ComputeMetrics:
    backend = "dsa_pooled_logits_decode:sglang_triton"
    positive_ints(backend, batch_size=batch_size, prefix_len=prefix_len, next_n=next_n)
    positive_ints(backend, num_heads=num_heads)
    _require(backend, head_dim=(head_dim, _DIM), pool_size=(pool_size, _RATIO))
    _require(backend, dtype=(DType.from_value(dtype), DType.FP8_E4M3))
    rows = batch_size * next_n

    def prepare(torch: Any) -> tuple[Any, float]:
        from sglang.kernels.ops.attention.dsa.hy4_flash_indexpool import indexpool_logits

        g = generator(torch)
        table = _page_table(torch, g, batch_size, prefix_len + next_n)
        cache = _index_cache(torch, g, table.numel())
        # Serving repeats a request's table row for each of its query rows, all of which
        # read the first.
        pages = torch.zeros((rows, _GRAPH_TOKENS // _PAGE), dtype=torch.int32, device="cuda")
        pages[:, : table.shape[1]] = table.repeat_interleave(next_n, dim=0)
        owner = torch.arange(rows, device="cuda") // next_n * next_n
        positions = prefix_len + torch.arange(rows, device="cuda") % next_n
        q = _finite_fp8(torch, g, rows, num_heads, _DIM).view(torch.float8_e4m3fn)
        w = torch.rand((rows, num_heads), device="cuda", generator=g)
        lengths = torch.empty((rows,), dtype=torch.int32, device="cuda")

        def call() -> Any:
            return indexpool_logits(
                q,
                w,
                pages,
                owner,
                positions,
                cache,
                _PAGE,
                _GRAPH_TOKENS // _RATIO,
                lengths=lengths,
            )

        out = call()
        expect_equal(backend, "the score counts", lengths.long(), positions // _RATIO)
        _check_logits(torch, backend, out, q, w, cache, pages, positions)
        keys = prefix_len // _RATIO
        read = batch_size * keys * (_DIM + 4) + rows * num_heads * (_DIM + 4)
        return call, read + 4 * rows * keys

    return profile_call(backend, prepare)


def profile_dsa_pooled_logits_prefill_sglang_triton(
    num_queries: int,
    prefix_len: int,
    num_heads: int,
    head_dim: int,
    pool_size: int,
    dtype: DType | str,
) -> ComputeMetrics:
    backend = "dsa_pooled_logits_prefill:sglang_triton"
    positive_ints(backend, num_queries=num_queries, num_heads=num_heads)
    if type(prefix_len) is not int or prefix_len < 0:
        raise ValueError(f"{backend}: prefix_len must be an integer >= 0, got {prefix_len!r}")
    _require(backend, head_dim=(head_dim, _DIM), pool_size=(pool_size, _RATIO))
    _require(backend, dtype=(DType.from_value(dtype), DType.FP8_E4M3))

    def prepare(torch: Any) -> tuple[Any, float]:
        from sglang.kernels.ops.attention.dsa.hy4_flash_indexpool import indexpool_logits

        g = generator(torch)
        pages = _page_table(torch, g, 1, prefix_len + num_queries)
        cache = _index_cache(torch, g, pages.numel())
        owner = torch.zeros((num_queries,), dtype=torch.int64, device="cuda")
        positions = prefix_len + torch.arange(num_queries, device="cuda")
        q = _finite_fp8(torch, g, num_queries, num_heads, _DIM).view(torch.float8_e4m3fn)
        w = torch.rand((num_queries, num_heads), device="cuda", generator=g)
        # FlashIndexPool._select: a width of whole 128 groups, and rows by the budget.
        groups = -(-max((prefix_len + num_queries - 1) // _RATIO, 1) // 128) * 128
        piece = max(1, _LOGITS_BUDGET // (4 * groups))

        def score(begin: int) -> Any:
            part = slice(begin, begin + piece)
            return indexpool_logits(
                q[part], w[part], pages, owner[part], positions[part], cache, _PAGE, groups
            )

        def call() -> None:
            for begin in range(0, num_queries, piece):
                score(begin)

        begin = (num_queries - 1) // piece * piece
        part = slice(begin, None)
        out = score(begin)
        beyond = torch.arange(groups, device="cuda") >= (positions[part] // _RATIO)[:, None]
        expect_equal(backend, "the columns past a row's keys", out == -torch.inf, beyond)
        _check_logits(
            torch,
            backend,
            out,
            q[part],
            w[part],
            cache,
            pages.expand(len(out), -1),
            positions[part],
        )
        del out, beyond
        keys = groups * (_DIM + 4) + num_queries * num_heads * (_DIM + 4)
        return call, keys + 4 * num_queries * groups

    return profile_call(backend, prepare)


def _pooling_weights(torch: Any, g: Any) -> dict[str, Any]:
    """The learned tensors of the pooling, under the names of the module's parameters."""
    return {
        "wv_t": torch.randn((_DIM, _DIM), device="cuda", generator=g) * _DIM**-0.5,
        "wg_t": torch.randn((_DIM, _DIM), device="cuda", generator=g) * _DIM**-0.5,
        "ape": torch.randn((_RATIO, _DIM), device="cuda", generator=g),
        "key_norm": torch.rand((_DIM,), device="cuda", generator=g) + 0.5,
        "inv_freq": _inverse_frequencies(torch),
    }


def _check_pooled(
    torch: Any, backend: str, cache: Any, slots: Any, raw: Any, first: Any, weights: dict[str, Any]
) -> None:
    """The keys at cache ``slots [G]`` against the pooling of ``raw [G, 4, 128]``."""
    got = dequantized_keys(torch, cache, slots)
    want = pool_keys(torch, raw, first, eps=_EPS, **weights)
    expect_close(backend, "the pooled keys", got, want)


def profile_dsa_pooled_index_cache_update_sglang_triton(
    num_requests: int,
    next_n: int,
    pool_size: int,
    tail_ring: int,
    index_dim: int,
    block_size: int,
    input_dtype: DType | str,
    cache_dtype: DType | str,
) -> ComputeMetrics:
    backend = "dsa_pooled_index_cache_update:sglang_triton"
    positive_ints(backend, num_requests=num_requests, next_n=next_n, tail_ring=tail_ring)
    _require(backend, pool_size=(pool_size, _RATIO), index_dim=(index_dim, _DIM))
    _require(backend, block_size=(block_size, _PAGE // _RATIO))
    _require(backend, input_dtype=(DType.from_value(input_dtype), DType.BF16))
    _require(backend, cache_dtype=(DType.from_value(cache_dtype), DType.FP8_E4M3))
    if tail_ring < next_n + _RATIO:
        raise ValueError(f"{backend}: a ring of {tail_ring} cannot hold {next_n} new tokens")
    rows = num_requests * next_n

    def prepare(torch: Any) -> tuple[Any, float]:
        from sglang.kernels.ops.attention.dsa.hy4_flash_indexpool import indexpool_verify_update

        g = generator(torch)
        # Requests start at every phase of a group.
        starts = _FIRST_POSITION + torch.arange(num_requests, device="cuda") % _RATIO
        tokens = _FIRST_POSITION + 2 * _RATIO + next_n
        table = _page_table(torch, g, num_requests, tokens)
        pages = table.repeat_interleave(next_n, dim=0)
        cache = _index_cache(torch, g, table.numel())
        positions = (starts[:, None] + torch.arange(next_n, device="cuda")).view(-1)
        slot = pages.gather(1, (positions // _PAGE)[:, None])[:, 0].long() * _PAGE
        out_loc = (slot + positions % _PAGE).clamp_min(1)
        # The raw keys are the first columns of the joint key and head-weight projection.
        keys = _bf16(torch, g, rows, _DIM + 16)[:, :_DIM]
        weight = (torch.rand(_DIM, device="cuda", generator=g) + 0.5).bfloat16()
        ring = _bf16(torch, g, num_requests + 2, tail_ring, _DIM)
        requests = torch.randperm(num_requests, device="cuda", generator=g)
        ring_rows = positions.view(num_requests, next_n) % tail_ring
        weights = _pooling_weights(torch, g)

        def call() -> None:
            indexpool_verify_update(
                keys,
                weight,
                _EPS,
                out_loc,
                starts,
                pages,
                ring,
                weights["wv_t"],
                weights["wg_t"],
                weights["ape"],
                weights["key_norm"],
                _EPS,
                weights["inv_freq"],
                cache,
                _PAGE,
                req_pool_indices=requests,
                ring_size=tail_ring,
            )

        call()
        normalized = rms_normalize(torch, keys, weight, _EPS).view(num_requests, next_n, _DIM)
        expect_close(backend, "the ring", ring[requests[:, None], ring_rows], normalized.bfloat16())
        last = starts + next_n
        group = (starts // _RATIO)[:, None] + torch.arange(next_n // _RATIO + 1, device="cuda")
        request, which = ((group + 1) * _RATIO <= last[:, None]).nonzero(as_tuple=True)
        first = group[request, which] * _RATIO
        members = (first[:, None] + torch.arange(_RATIO, device="cuda")) % tail_ring
        raw = ring[requests[request][:, None], members]
        slots = table[request, first // _PAGE].long() * _PAGE + first % _PAGE
        _check_pooled(torch, backend, cache, slots, raw, first, weights)
        pools = len(first)
        return call, rows * 4 * _DIM + pools * (_RATIO * 2 * _DIM + _DIM + 4)

    return profile_call(backend, prepare)


def profile_dsa_pooled_index_cache_write_sglang_triton(
    num_pools: int,
    pool_size: int,
    index_dim: int,
    block_size: int,
    input_dtype: DType | str,
    cache_dtype: DType | str,
) -> ComputeMetrics:
    backend = "dsa_pooled_index_cache_write:sglang_triton"
    positive_ints(backend, num_pools=num_pools)
    _require(backend, pool_size=(pool_size, _RATIO), index_dim=(index_dim, _DIM))
    _require(backend, block_size=(block_size, _PAGE // _RATIO))
    _require(backend, input_dtype=(DType.from_value(input_dtype), DType.BF16))
    _require(backend, cache_dtype=(DType.from_value(cache_dtype), DType.FP8_E4M3))

    def prepare(torch: Any) -> tuple[Any, float]:
        from sglang.kernels.ops.attention.dsa.hy4_flash_indexpool import indexpool_pool_write

        g = generator(torch)
        keys = _bf16(torch, g, num_pools * _RATIO, _DIM)
        members = torch.arange(num_pools * _RATIO, device="cuda").view(-1, _RATIO)
        first = members[:, 0]
        table = _page_table(torch, g, 1, num_pools * _RATIO)[0]
        cache = _index_cache(torch, g, table.numel())
        slots = table[first // _PAGE].long() * _PAGE + first % _PAGE
        weights = _pooling_weights(torch, g)

        def call() -> None:
            indexpool_pool_write(
                keys,
                members,
                first,
                slots,
                weights["wv_t"],
                weights["wg_t"],
                weights["ape"],
                weights["key_norm"],
                _EPS,
                weights["inv_freq"],
                cache,
                _PAGE,
            )

        call()
        _check_pooled(torch, backend, cache, slots, keys.view(-1, _RATIO, _DIM), first, weights)
        return call, num_pools * (_RATIO * 2 * _DIM + _DIM + 4)

    return profile_call(backend, prepare)


def profile_dsa_indexer_q_rope_quant_sglang_triton(
    num_tokens: int,
    num_heads: int,
    head_dim: int,
    rope_dim: int,
    rope_layout: str,
    hadamard: bool,
    input_dtype: DType | str,
    q_output_dtype: DType | str,
    weight_output_dtype: DType | str,
) -> ComputeMetrics:
    backend = "dsa_indexer_q_rope_quant:sglang_triton"
    positive_ints(backend, num_tokens=num_tokens, num_heads=num_heads)
    _require(backend, head_dim=(head_dim, _DIM), rope_dim=(rope_dim, _ROPE_DIM))
    _require(backend, rope_layout=(rope_layout, "rope_last"), hadamard=(hadamard, True))
    _require(backend, input_dtype=(DType.from_value(input_dtype), DType.BF16))
    _require(backend, q_output_dtype=(DType.from_value(q_output_dtype), DType.FP8_E4M3))
    _require(backend, weight_output_dtype=(DType.from_value(weight_output_dtype), DType.FP32))

    def prepare(torch: Any) -> tuple[Any, float]:
        from sglang.kernels.ops.attention.dsa.hy4_flash_indexpool import indexpool_query

        g = generator(torch)
        query = _bf16(torch, g, num_tokens, num_heads * _DIM)
        # The head weights are the last columns of the joint key and head-weight projection.
        heads = _bf16(torch, g, num_tokens, _DIM + num_heads)[:, _DIM:]
        positions = _FIRST_POSITION + torch.arange(num_tokens, device="cuda") % _FIRST_POSITION
        inv_freq = _inverse_frequencies(torch)

        def call() -> Any:
            return indexpool_query(query, positions, heads, inv_freq, num_heads)

        q, w = call()
        rows = torch.linspace(0, num_tokens - 1, min(num_tokens, _CHECKED_ROWS), device="cuda")
        rows = rows.long()
        flat = query[rows].view(-1, _DIM).float()
        want, scale = rotate_and_quantize(
            torch, flat, positions[rows].repeat_interleave(num_heads), inv_freq
        )
        expect_close(backend, "the queries", q[rows].float().view(-1, _DIM), want)
        folded = heads[rows].float() * (num_heads * _DIM) ** -0.5 * scale.view(-1, num_heads)
        expect_close(backend, "the head weights", w[rows], folded)
        return call, num_tokens * (num_heads * (3 * _DIM + 2 + 4) + 8)

    return profile_call(backend, prepare)


def profile_dsa_pooled_topk_page_table_sglang_triton(
    batch_size: int,
    context_len: int,
    next_n: int,
    max_model_len: int,
    top_k: int,
    kpool: int,
    page_table_width: int,
    block_size: int,
    index_dtype: str,
) -> ComputeMetrics:
    backend = "dsa_pooled_topk_page_table:sglang_triton"
    positive_ints(backend, batch_size=batch_size, context_len=context_len, next_n=next_n)
    positive_ints(backend, top_k=top_k, max_model_len=max_model_len)
    _require(backend, kpool=(kpool, _RATIO), block_size=(block_size, _PAGE))
    _require(backend, index_dtype=(index_dtype, "int32"))
    if (top_k + 1) * _RATIO > page_table_width:
        raise ValueError(f"{backend}: {top_k} pools and the tail exceed {page_table_width} slots")
    rows = batch_size * next_n
    last = min(_RATIO * context_len + _RATIO, max_model_len) - 1
    if last - next_n + 1 < 0 or _RATIO * context_len > max_model_len:
        raise ValueError(f"{backend}: context_len {context_len} leaves rows outside the context")

    def prepare(torch: Any) -> tuple[Any, float]:
        from sglang.kernels.ops.attention.dsa.hy4_flash_indexpool import indexpool_expand

        g = generator(torch)
        table = _page_table(torch, g, batch_size, max_model_len)
        pages = table.repeat_interleave(next_n, dim=0)
        owner = torch.arange(rows, device="cuda") // next_n * next_n
        positions = last - next_n + 1 + torch.arange(rows, device="cuda") % next_n
        keys = positions // _RATIO
        # A sorted random subset of a row's pools, -1 past a row that has fewer than top_k.
        steps = torch.rand((rows, top_k), device="cuda", generator=g)
        spread = ((torch.arange(top_k, device="cuda") + steps) * (keys[:, None] / top_k)).long()
        column = torch.arange(top_k, device="cuda").expand(rows, -1)
        picked = torch.where(keys[:, None] > top_k, spread, column)
        picked = torch.where(picked < keys[:, None], picked, -1).to(torch.int32)

        def call() -> Any:
            return indexpool_expand(picked, None, positions, pages, owner, None, page_table_width)

        out = call()
        for row in sorted({0, rows // 2, rows - 1}):
            groups = picked[row][picked[row] >= 0].long()
            tokens = (groups[:, None] * _RATIO + torch.arange(_RATIO, device="cuda")).view(-1)
            tail = torch.arange(int(keys[row]) * _RATIO, int(positions[row]) + 1, device="cuda")
            tokens = torch.cat([tokens, tail])
            want = torch.full((page_table_width,), -1, dtype=torch.int32, device="cuda")
            slots = pages[row, tokens // _PAGE] * _PAGE + (tokens % _PAGE).to(torch.int32)
            want[: len(tokens)] = slots
            expect_equal(backend, f"the slots of row {row}", out[row], want)
        return call, rows * (4 * top_k + 8 + 4 * (top_k + 3) + 4 * page_table_width)

    return profile_call(backend, prepare)


__all__ = [
    "profile_dsa_indexer_q_rope_quant_sglang_triton",
    "profile_dsa_pooled_index_cache_update_sglang_triton",
    "profile_dsa_pooled_index_cache_write_sglang_triton",
    "profile_dsa_pooled_logits_decode_sglang_triton",
    "profile_dsa_pooled_logits_prefill_sglang_triton",
    "profile_dsa_pooled_topk_page_table_sglang_triton",
]
