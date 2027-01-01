"""SGLang's gated hyper-connection residual (``kernels/ops/layernorm/hy4_ihc.py``).

Each of the ``hc_mult`` residual streams has one pre gate and one post gate per token, both a
sigmoid of a dot product with the RMS-normalized streams. No matrix mixes the streams.

- ``hc_fused_post_pre_rms_norm:sglang_auto`` -- a block boundary as the decoder layer runs it:
  the finished block's output RMSNorm, its post, the next block's pre and input RMSNorm.
  ``hy4_ihc_post_pre_norm`` takes the output RMSNorm while ``ihc_fuses_out_norm`` holds (below
  64 rows); above, ``RMSNorm`` runs first. On SM10x at hidden 3072 the call is one cluster
  kernel while one wave of clusters holds the rows (40 on B200), else a Triton stage 1 and a
  CUDA stage 2. Stage 1 blocks tokens from 64 rows and uses tensor cores from 128.
- ``hc_combine:sglang_triton`` -- ``fused_hy4_ihc_post``, the post alone.
"""

from __future__ import annotations

from typing import Any

from profiling.db.args import DType
from profiling.runners.exceptions import ProfilerNotImplemented
from profiling.runners.metrics import ComputeMetrics
from profiling.runners.sglang_call import (
    expect_close,
    generator,
    positive_ints,
    profile_call,
    rms_normalize,
)

# Scalars of the served model: they do not change the launches.
_MAGNITUDE = 2.0
_EPS = 1e-6
_CHECK_ROWS = 1024


def _validate(backend: str, hidden_dtype: DType | str, **dims: int) -> None:
    positive_ints(backend, **dims)
    if DType.from_value(hidden_dtype) is not DType.BF16:
        raise ProfilerNotImplemented(f"{backend} takes bf16 streams, not {hidden_dtype}")


def _post(output: Any, residual: Any, gates: Any) -> Any:
    return (gates[:, :, None] * output.float()[:, None] + residual.float()).bfloat16()


def _pre_norm(torch: Any, streams: Any, fn: Any, scale: Any, base: Any, weight: Any) -> Any:
    """The next block's input and its post gates."""
    flat = streams.float().flatten(1)
    mixes = (flat @ fn.T) * torch.rsqrt(flat.square().mean(-1, keepdim=True) + _EPS)
    pre_mix, post_mix = mixes.chunk(2, dim=-1)
    pre_base, post_base = base.chunk(2)
    pre = torch.sigmoid(pre_mix * scale[0] + pre_base) + _EPS
    post = _MAGNITUDE * torch.sigmoid(post_mix * scale[1] + post_base) + _EPS
    mixed = (pre[:, :, None] * streams.float()).sum(1).bfloat16()
    return rms_normalize(torch, mixed, weight, _EPS), post


def profile_hc_fused_post_pre_rms_norm_sglang_auto(
    num_tokens: int, hidden_size: int, hc_mult: int, fused_post: bool, hidden_dtype: DType | str
) -> ComputeMetrics:
    backend = "hc_fused_post_pre_rms_norm:sglang_auto"
    _validate(
        backend, hidden_dtype, num_tokens=num_tokens, hidden_size=hidden_size, hc_mult=hc_mult
    )

    def prepare(torch: Any) -> tuple[Any, float]:
        from sglang.kernels.ops.layernorm.hy4_ihc import hy4_ihc_post_pre_norm, ihc_fuses_out_norm
        from sglang.kernels.ops.layernorm.norm import rmsnorm

        g = generator(torch)
        width = hc_mult * hidden_size

        def norm_weight() -> Any:
            return (torch.rand(hidden_size, device="cuda", generator=g) + 0.5).bfloat16()

        residual = torch.randn(
            num_tokens, hc_mult, hidden_size, device="cuda", dtype=torch.bfloat16, generator=g
        )
        fn = torch.randn(2 * hc_mult, width, device="cuda", generator=g) * width**-0.5
        scale = torch.rand(2, device="cuda", generator=g) + 0.5
        base = torch.randn(2 * hc_mult, device="cuda", generator=g)
        weight = norm_weight()
        output = gates = output_weight = None
        if fused_post:
            output = torch.randn(
                num_tokens, hidden_size, device="cuda", dtype=torch.bfloat16, generator=g
            )
            gates = torch.rand(num_tokens, hc_mult, device="cuda", generator=g) * _MAGNITUDE
            output_weight = norm_weight()
        norm_inside = fused_post and ihc_fuses_out_norm(num_tokens)

        def call() -> Any:
            block = output
            if fused_post and not norm_inside:
                block = torch.empty_like(output)
                rmsnorm(output, output_weight, block, _EPS)
            return hy4_ihc_post_pre_norm(
                block,
                residual,
                gates,
                fn,
                scale,
                base,
                _MAGNITUDE,
                _EPS,
                _EPS,
                weight,
                _EPS,
                output_weight if norm_inside else None,
                _EPS,
            )

        rows = torch.linspace(0, num_tokens - 1, min(num_tokens, _CHECK_ROWS), device="cuda").long()
        streams, block_input, next_gates = (out[rows] for out in call())
        want = residual[rows]
        if fused_post:
            normed = rms_normalize(torch, output[rows], output_weight, _EPS).bfloat16()
            want = _post(normed, want, gates[rows])
        expect_close(backend, "the streams", streams, want)
        want_input, want_gates = _pre_norm(torch, want, fn, scale, base, weight)
        expect_close(backend, "the next input", block_input, want_input)
        expect_close(backend, "the next gates", next_gates, want_gates)

        row_bytes = 2 * (width + hidden_size) + 4 * hc_mult
        if fused_post:
            row_bytes += 2 * (width + hidden_size) + 4 * hc_mult
        return call, num_tokens * row_bytes + 4 * fn.numel()

    return profile_call(backend, prepare)


def profile_hc_combine_sglang_triton(
    num_tokens: int, hidden_size: int, hc_mult: int, gated_addend: bool, hidden_dtype: DType | str
) -> ComputeMetrics:
    backend = "hc_combine:sglang_triton"
    _validate(
        backend, hidden_dtype, num_tokens=num_tokens, hidden_size=hidden_size, hc_mult=hc_mult
    )
    if gated_addend:
        raise ProfilerNotImplemented(f"{backend} adds one block output, without a gated second one")

    def prepare(torch: Any) -> tuple[Any, float]:
        from sglang.kernels.ops.layernorm.hy4_ihc import fused_hy4_ihc_post

        g = generator(torch)
        residual = torch.randn(
            num_tokens, hc_mult, hidden_size, device="cuda", dtype=torch.bfloat16, generator=g
        )
        output = torch.randn(
            num_tokens, hidden_size, device="cuda", dtype=torch.bfloat16, generator=g
        )
        gates = torch.rand(num_tokens, hc_mult, device="cuda", generator=g) * _MAGNITUDE

        def call() -> Any:
            return fused_hy4_ihc_post(output, residual, gates)

        rows = torch.linspace(0, num_tokens - 1, min(num_tokens, _CHECK_ROWS), device="cuda").long()
        expect_close(
            backend, "the streams", call()[rows], _post(output[rows], residual[rows], gates[rows])
        )
        return call, num_tokens * (2 * hidden_size * (2 * hc_mult + 1) + 4 * hc_mult)

    return profile_call(backend, prepare)


__all__ = [
    "profile_hc_combine_sglang_triton",
    "profile_hc_fused_post_pre_rms_norm_sglang_auto",
]
