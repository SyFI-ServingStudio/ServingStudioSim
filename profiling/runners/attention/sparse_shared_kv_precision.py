"""Recompute numerically sensitive MSA2 prefill rows from their original FP8 input."""

from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language._layouts import BlockedLayout, SliceLayout


@gluon.jit
def _ordered_row(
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
    # A common logit offset cancels in softmax, but it can hide score
    # differences during tensor-core accumulation. Match the ordered FP32
    # reference on these rows and subtract the maximum before scaling.
    row = gl.program_id(0)
    score_layout: gl.constexpr = BlockedLayout([1, 1], [4, 8], [4, 1], [1, 0])
    value_layout: gl.constexpr = BlockedLayout([1, 4], [4, 8], [4, 1], [1, 0])
    heads = gl.arange(0, HEADS, layout=gl.constexpr(SliceLayout(1, score_layout)))
    tokens = gl.arange(0, PAGE, layout=gl.constexpr(SliceLayout(0, score_layout)))
    channels = gl.arange(0, 256, layout=gl.constexpr(SliceLayout(0, value_layout)))
    output_heads = gl.arange(0, HEADS, layout=gl.constexpr(SliceLayout(1, value_layout)))
    request = gl.load(requests + row)
    position = gl.load(positions + row)
    max_score = gl.full(
        (HEADS,), -1e30, gl.float32, layout=gl.constexpr(SliceLayout(1, score_layout))
    )
    denominator = gl.full(
        (HEADS,), 0.0, gl.float32, layout=gl.constexpr(SliceLayout(1, score_layout))
    )
    numerator = gl.full((HEADS, 256), 0.0, gl.float32, layout=gl.constexpr(value_layout))
    for slot in range(SLOTS):
        logical_page = gl.load(selected + row * SLOTS + slot)
        if (logical_page >= 0) & (logical_page * PAGE <= position):
            physical_page = gl.load(tables + request * table_width + logical_page)
            key_offsets = (physical_page * PAGE + tokens) * 256
            scores = gl.full((HEADS, PAGE), 0.0, gl.float32, layout=gl.constexpr(score_layout))
            for base in range(256 // 4):
                for index in gl.static_range(4):
                    channel = base * 4 + index
                    q = gl.load(query + ((row + q_row_offset) * HEADS + heads) * 256 + channel).to(
                        gl.float32
                    )
                    k = gl.load(cache + key_offsets + channel).to(gl.float32)
                    scores = gl.fma(q[:, None], k[None, :], scores)
            scores = gl.where(
                logical_page * PAGE + tokens[None, :] <= position, scores, -float("inf")
            )
            next_max = gl.maximum(max_score, gl.max(scores, 1))
            alpha = gl.exp2((max_score - next_max) * (1.4426950408889634 / 16.0))
            weights = gl.exp2((scores - next_max[:, None]) * (1.4426950408889634 / 16.0))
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
