"""Recompute numerically sensitive MSA2 prefill rows from their original FP8 input."""

from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language._layouts import BlockedLayout, SliceLayout


@gluon.jit
def _precise_row(
    query,
    cache,
    selected,
    tables,
    requests,
    positions,
    output,
    table_width,
    HEADS: gl.constexpr,
    SLOTS: gl.constexpr,
    PAGE: gl.constexpr,
    q_row_offset,
):
    # FP8 products are exact in FP64. Center the scores in FP64 before
    # converting to FP32 so a large common offset cannot hide differences.
    row = gl.program_id(0)
    score_layout: gl.constexpr = BlockedLayout([1, 1], [4, 8], [4, 1], [1, 0])
    value_layout: gl.constexpr = BlockedLayout([1, 4], [4, 8], [4, 1], [1, 0])
    tokens = gl.arange(0, PAGE, layout=gl.constexpr(SliceLayout(0, score_layout)))
    channels = gl.arange(0, 256, layout=gl.constexpr(SliceLayout(0, value_layout)))
    output_heads = gl.arange(0, HEADS, layout=gl.constexpr(SliceLayout(1, value_layout)))
    request = gl.load(requests + row)
    position = gl.load(positions + row)
    max_score = gl.full(
        (HEADS,), -1e30, gl.float64, layout=gl.constexpr(SliceLayout(1, score_layout))
    )
    denominator = gl.full(
        (HEADS,), 0.0, gl.float32, layout=gl.constexpr(SliceLayout(1, score_layout))
    )
    numerator = gl.full((HEADS, 256), 0.0, gl.float32, layout=gl.constexpr(value_layout))
    for slot in range(SLOTS):
        logical_page = gl.load(selected + row * SLOTS + slot)
        if (logical_page >= 0) & (logical_page * PAGE <= position):
            physical_page = gl.load(tables + request * table_width + logical_page).to(gl.int64)
            scores = gl.full((HEADS, PAGE), 0.0, gl.float64, layout=gl.constexpr(score_layout))
            dot_layout: gl.constexpr = BlockedLayout([1, 1, 1], [1, 2, 16], [4, 1, 1], [2, 1, 0])
            q_layout: gl.constexpr = SliceLayout(1, dot_layout)
            k_layout: gl.constexpr = SliceLayout(0, dot_layout)
            dot_heads = gl.arange(0, HEADS, layout=gl.constexpr(SliceLayout(1, q_layout)))
            dot_tokens = gl.arange(0, PAGE, layout=gl.constexpr(SliceLayout(1, k_layout)))
            q_channels = gl.arange(0, 16, layout=gl.constexpr(SliceLayout(0, q_layout)))
            k_channels = gl.arange(0, 16, layout=gl.constexpr(SliceLayout(0, k_layout)))
            for base in range(16):
                q_values = (
                    gl.load(
                        query
                        + ((row + q_row_offset) * HEADS + dot_heads[:, None]) * 256
                        + base * 16
                        + q_channels[None, :]
                    )
                    .to(gl.float32)
                    .to(gl.float64)
                )
                k_values = (
                    gl.load(
                        cache
                        + (physical_page * PAGE + dot_tokens[:, None]) * 256
                        + base * 16
                        + k_channels[None, :]
                    )
                    .to(gl.float32)
                    .to(gl.float64)
                )
                partial = gl.sum(q_values[:, None, :] * k_values[None, :, :], 2)
                scores += gl.convert_layout(partial, gl.constexpr(score_layout))
            scores = gl.where(
                logical_page * PAGE + tokens[None, :] <= position, scores, -float("inf")
            )
            next_max = gl.maximum(max_score, gl.max(scores, 1))
            alpha = gl.exp2((max_score - next_max).to(gl.float32) * (1.4426950408889634 / 16.0))
            weights = gl.exp2(
                (scores - next_max[:, None]).to(gl.float32) * (1.4426950408889634 / 16.0)
            )
            max_score = next_max
            denominator = denominator * alpha + gl.sum(weights, 1)
            numerator = (
                numerator
                * gl.convert_layout(alpha, gl.constexpr(SliceLayout(1, value_layout)))[:, None]
            )
            for index in range(PAGE):
                weight = gl.sum(gl.where(tokens[None, :] == index, weights, 0.0), 1)
                value = gl.load(
                    cache + (physical_page * PAGE + index) * 256 + 64 + channels,
                    channels < 192,
                    other=0.0,
                ).to(gl.float32)
                numerator = gl.fma(
                    gl.convert_layout(weight, gl.constexpr(SliceLayout(1, value_layout)))[:, None],
                    value[None, :],
                    numerator,
                )
    inverse = gl.convert_layout(
        1.0 / gl.maximum(denominator, 1e-30), gl.constexpr(SliceLayout(1, value_layout))
    )
    gl.store(
        output + (row * HEADS + output_heads[:, None]) * 192 + channels[None, :],
        numerator * inverse[:, None],
        channels[None, :] < 192,
    )


@gluon.jit
def _selected_keys_exceed(
    cache,
    selected_blocks,
    tables,
    requests,
    positions,
    table_width,
    slots: gl.constexpr,
    page_size: gl.constexpr,
    query_l1,
):
    # The global E4M3 maximum gives a cheap first bound. On high-norm
    # queries inspect the selected physical pages in four-page groups.
    # A masked future token can only make this bound more conservative.
    row = gl.program_id(0)
    request = gl.load(requests + row)
    position = gl.load(positions + row)
    layout: gl.constexpr = BlockedLayout([1, 16], [1, 32], [4, 1], [1, 0])
    pages = gl.arange(0, 4, layout=gl.constexpr(SliceLayout(1, layout)))
    byte_offsets = gl.arange(0, page_size * 256, layout=gl.constexpr(SliceLayout(0, layout)))
    slot = 0
    needs_replay = False
    while (slot < slots) & (~needs_replay):
        selected = gl.load(
            selected_blocks + row * slots + slot + pages, slot + pages < slots, other=-1
        )
        valid = (selected >= 0) & (selected * page_size <= position)
        physical = gl.load(tables + request * table_width + selected, valid, other=0).to(gl.int64)
        keys = gl.load(
            cache + physical[:, None] * (page_size * 256) + byte_offsets[None, :],
            valid[:, None],
            other=0.0,
        )
        # Clearing the sign bit orders finite E4M3 magnitudes as bytes.
        magnitudes = keys.to(gl.uint8, bitcast=True) & 127
        largest = gl.max(gl.max(magnitudes, 1), 0).to(gl.uint8).to(gl.float8e4nv, bitcast=True)
        needs_replay = largest.to(gl.float32) * query_l1 > 131072.0
        slot += 4
    return needs_replay
