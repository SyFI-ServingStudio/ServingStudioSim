"""SGLang's mHC kernels: the mixes, the combine with RMSNorm, the post, and the seam between.

- ``mhc_mix_stats_sinkhorn:sglang_triton`` -- ``hc_mix_stats_sinkhorn``
  (``kernels/ops/layernorm/mhc.py``): ``_hc_mix_stats_partial_kernel``, then
  ``_hc_mix_reduce_sinkhorn_kernel``.
- ``mhc_combine_rms_norm:sglang_triton`` -- ``hc_combine_norm``
  (``kernels/ops/layernorm/hc_combine_norm.py``): ``_hc_combine_norm``, or
  ``_hc_combine_norm_prefill`` from 4,096 rows.
- ``mhc_combine_rms_norm:sglang_combine_then_rmsnorm`` -- ``mhc_combine``, then the ``RMSNorm``
  module, as the target and the draft model end (``srt/models/deepseek_v4.py``,
  ``deepseek_v4_dspark.py``).
- ``mhc_post:sglang_auto`` -- ``post`` (``srt/models/deepseek_v4_mhc.py``) for a model that
  carries the pre mix from the previous sub-layer: ``_mhc_post_split_h_kernel`` up to 384
  rows on Blackwell, else ``mhc_post_tilelang``.
- ``mhc_post_combine_rms_norm:sglang_auto`` -- ``_post_fusion`` with the next sub-layer's norm,
  then ``combine`` (same file): ``mhc_post_combine_norm_decode`` up to 1,024 rows on Blackwell,
  ``mhc_post_combine_norm_prefill`` from 4,096, and the two calls above between them.

The operands have the shapes and dtypes the model passes: bf16 streams, fp32 mixes, fp32
``fn``, scale and base. Every output is checked against an fp32 reference before timing, and
every launch of the call counts.
"""

from __future__ import annotations

from typing import Any

from profiling.profilers.energy import Energy
from profiling.profilers.timer import Timer
from profiling.runners.exceptions import KernelLaunchFailed, OOMError, ProfilerNotImplemented
from profiling.runners.metrics import ComputeMetrics
from profiling.runners.mhc._common import SINKHORN_ITERATIONS, validate_args

# The served model's epsilons. Scalars: they do not change the launches or the time.
_RMS_EPS = 1e-20
_HC_EPS = 1e-6
_CHECK_ROWS = 256


def _torch() -> Any:
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - sglang_env always has torch
        raise ProfilerNotImplemented("torch is required") from exc
    return torch


def _publish_default_config() -> None:
    """The posts read the process config: attention DP and prefill context parallelism.

    A server process publishes it at startup; the defaults have neither.
    """
    from sglang.srt.runtime_context import publish
    from sglang.srt.server_args import ServerArgs

    publish(ServerArgs(model_path="dummy"), role="scheduler")


def _hc_config(hc_mult: int, hidden_size: int) -> Any:
    """A layer whose pre mix comes from the previous sub-layer, without prefill CP."""
    from sglang.srt.models.deepseek_v4_mhc import HcConfig

    return HcConfig(
        mult=hc_mult,
        sinkhorn_iters=SINKHORN_ITERATIONS,
        eps=_HC_EPS,
        rms_eps=_RMS_EPS,
        hidden=hidden_size,
        pre_from_prev=True,
        cp_prefill=False,
    )


def _reference_post(x: Any, residual: Any, post_mix: Any, comb: Any) -> Any:
    return post_mix.unsqueeze(-1) * x.float().unsqueeze(1) + (
        comb.unsqueeze(-1) * residual.float().unsqueeze(2)
    ).sum(dim=1)


def _reference_combine_norm(torch: Any, streams: Any, pre: Any, weight: Any) -> Any:
    value = (streams.float() * pre.unsqueeze(-1)).sum(1).to(torch.bfloat16).float()
    return value * torch.rsqrt(value.square().mean(-1, keepdim=True) + _RMS_EPS) * weight.float()


def _rel_err(torch: Any, got: Any, ref: Any) -> float:
    return ((got.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-30)).item()


def _metrics(time_ms: float, energy_j: float, logical_bytes: float) -> ComputeMetrics:
    elapsed_s = time_ms / 1000.0
    return ComputeMetrics(
        time_ms=float(time_ms),
        tflops=0.0,
        memory_bandwidth_gbps=float(logical_bytes / elapsed_s / 1e9) if elapsed_s else 0.0,
        energy_j=float(energy_j),
    )


def _time(call: Any) -> tuple[float, float]:
    time_ms = Timer.cupti(call, warmup=3)
    energy_j = Energy.perf(call, per_iter_time_ms=time_ms)
    return time_ms, energy_j


def _guard(backend: str, fn: Any) -> Any:
    try:
        return fn()
    except (ProfilerNotImplemented, KernelLaunchFailed, ValueError):
        raise
    except Exception as exc:
        if exc.__class__.__name__ == "OutOfMemoryError":
            raise OOMError(f"{backend} ran out of memory") from exc
        raise KernelLaunchFailed(f"{backend} failed: {exc}") from exc


def profile_mhc_mix_stats_sinkhorn_sglang_triton(
    num_tokens: int, hidden_size: int, hc_mult: int, sinkhorn_iters: int, hidden_dtype: Any
) -> ComputeMetrics:
    backend = "mhc_mix_stats_sinkhorn:sglang_triton"
    validate_args(backend, num_tokens, hidden_size, hc_mult, hidden_dtype)
    if type(sinkhorn_iters) is not int or sinkhorn_iters < 1:
        raise ValueError(f"{backend}: sinkhorn_iters must be a positive integer")
    torch = _torch()
    try:
        from sglang.kernels.ops.layernorm.mhc import (
            _hc_split_sinkhorn_triton,
            hc_mix_stats_sinkhorn,
        )
    except ImportError as exc:
        raise ProfilerNotImplemented(
            f"{backend} requires the SGLang environment (sglang_env)"
        ) from exc

    def run() -> ComputeMetrics:
        g = torch.Generator(device="cuda").manual_seed(0)
        m, k, mix = num_tokens, hc_mult * hidden_size, (2 + hc_mult) * hc_mult
        x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16, generator=g)
        fn = torch.randn(mix, k, device="cuda", generator=g) * (k**-0.5)
        scale = torch.rand(3, device="cuda", generator=g) + 0.5
        base = torch.randn(mix, device="cuda", generator=g) * 0.1

        def call() -> Any:
            return hc_mix_stats_sinkhorn(
                x, fn, scale, base, hc_mult, sinkhorn_iters, _RMS_EPS, _HC_EPS
            )

        pre, post, comb = call()
        torch.cuda.synchronize()
        rows = torch.linspace(0, m - 1, min(m, _CHECK_ROWS), device="cuda").round().long().unique()
        xs = x[rows].float()
        mixes = torch.nn.functional.linear(xs, fn) * torch.rsqrt(
            xs.square().mean(-1, keepdim=True) + _RMS_EPS
        )
        r_pre, r_post, r_comb = _hc_split_sinkhorn_triton(
            mixes.unsqueeze(1), scale, base, hc_mult, sinkhorn_iters, _HC_EPS
        )
        errs = (
            _rel_err(torch, pre[rows], r_pre.squeeze(1)),
            _rel_err(torch, post[rows], r_post.squeeze(1)),
            _rel_err(torch, comb[rows], r_comb.squeeze(1)),
        )
        # The fused path's split-K mix GEMM uses tl.dot (tf32) against an fp32 reference.
        if not max(errs) <= 2e-2:
            raise KernelLaunchFailed(f"{backend} pre/post/comb mismatch: relative errors {errs}")
        time_ms, energy_j = _time(call)
        return _metrics(time_ms, energy_j, 2 * m * k + 4 * mix * k)

    return _guard(backend, run)


def _combine_rms_norm(
    backend: str, num_tokens: int, hidden_size: int, hc_mult: int, make_call: Any
) -> ComputeMetrics:
    """``make_call(streams [m, hc * hidden], pre [m, hc], weight)`` returns the call to time."""
    torch = _torch()

    def run() -> ComputeMetrics:
        g = torch.Generator(device="cuda").manual_seed(0)
        m = num_tokens
        x = torch.randn(m, hc_mult * hidden_size, device="cuda", dtype=torch.bfloat16, generator=g)
        pre = torch.rand(m, hc_mult, device="cuda", generator=g)
        weight = (torch.rand(hidden_size, device="cuda", generator=g) + 0.5).to(torch.bfloat16)
        call = make_call(x, pre, weight)
        y = call()
        torch.cuda.synchronize()
        rows = torch.linspace(0, m - 1, min(m, _CHECK_ROWS), device="cuda").round().long().unique()
        streams = x[rows].view(-1, hc_mult, hidden_size)
        ref = _reference_combine_norm(torch, streams, pre[rows], weight)
        err = _rel_err(torch, y[rows], ref)
        if not err <= 1e-2:
            raise KernelLaunchFailed(
                f"{backend} output mismatch: relative Frobenius error {err:.3e}"
            )
        time_ms, energy_j = _time(call)
        return _metrics(time_ms, energy_j, 2 * m * (hc_mult + 1) * hidden_size)

    return _guard(backend, run)


def profile_mhc_combine_rms_norm_sglang_triton(
    num_tokens: int, hidden_size: int, hc_mult: int, hidden_dtype: Any
) -> ComputeMetrics:
    backend = "mhc_combine_rms_norm:sglang_triton"
    validate_args(backend, num_tokens, hidden_size, hc_mult, hidden_dtype)
    if (hc_mult, hidden_size) != (4, 5120):
        # Elsewhere SGLang runs norm(mhc_combine(...)), two launches.
        raise ProfilerNotImplemented(
            f"{backend}: SGLang's hc_combine_norm exists for hc_mult 4, hidden 5120 only"
        )
    try:
        from sglang.kernels.ops.layernorm.hc_combine_norm import hc_combine_norm
    except ImportError as exc:
        raise ProfilerNotImplemented(
            f"{backend} requires the SGLang environment (sglang_env)"
        ) from exc

    def make_call(x: Any, pre: Any, weight: Any) -> Any:
        return lambda: hc_combine_norm(x, pre, weight, _RMS_EPS)

    return _combine_rms_norm(backend, num_tokens, hidden_size, hc_mult, make_call)


def profile_mhc_combine_rms_norm_sglang_combine_then_rmsnorm(
    num_tokens: int, hidden_size: int, hc_mult: int, hidden_dtype: Any
) -> ComputeMetrics:
    backend = "mhc_combine_rms_norm:sglang_combine_then_rmsnorm"
    validate_args(backend, num_tokens, hidden_size, hc_mult, hidden_dtype)
    torch = _torch()
    try:
        from sglang.kernels.ops.layernorm.mhc import mhc_combine
        from sglang.srt.layers.layernorm import RMSNorm
    except ImportError as exc:
        raise ProfilerNotImplemented(
            f"{backend} requires the SGLang environment (sglang_env)"
        ) from exc

    def make_call(x: Any, pre: Any, weight: Any) -> Any:
        norm = RMSNorm(hidden_size, eps=_RMS_EPS, weight_dtype=torch.bfloat16).cuda()
        norm.weight.data.copy_(weight)
        return lambda: norm(mhc_combine(x, pre, hc_mult, torch.bfloat16))

    return _combine_rms_norm(backend, num_tokens, hidden_size, hc_mult, make_call)


def profile_mhc_post_sglang_auto(
    num_tokens: int, hidden_size: int, hc_mult: int, hidden_dtype: Any
) -> ComputeMetrics:
    backend = "mhc_post:sglang_auto"
    validate_args(backend, num_tokens, hidden_size, hc_mult, hidden_dtype)
    torch = _torch()
    try:
        from sglang.srt.models.deepseek_v4_mhc import post
    except ImportError as exc:
        raise ProfilerNotImplemented(
            f"{backend} requires the SGLang environment (sglang_env)"
        ) from exc

    def run() -> ComputeMetrics:
        _publish_default_config()
        g = torch.Generator(device="cuda").manual_seed(0)
        m, h = num_tokens, hidden_size
        cfg = _hc_config(hc_mult, h)
        x = torch.randn(m, h, device="cuda", dtype=torch.bfloat16, generator=g)
        residual = torch.randn(m, hc_mult, h, device="cuda", dtype=torch.bfloat16, generator=g)
        post_mix = torch.rand(m, hc_mult, device="cuda", generator=g)
        comb = torch.rand(m, hc_mult, hc_mult, device="cuda", generator=g)

        def call() -> Any:
            return post(cfg, x, residual, post_mix, comb)

        out = call()
        torch.cuda.synchronize()
        rows = torch.linspace(0, m - 1, min(m, _CHECK_ROWS), device="cuda").round().long().unique()
        ref = _reference_post(x[rows], residual[rows], post_mix[rows], comb[rows])
        err = _rel_err(torch, out[rows], ref)
        if not err <= 1e-2:
            raise KernelLaunchFailed(
                f"{backend} output mismatch: relative Frobenius error {err:.3e}"
            )
        time_ms, energy_j = _time(call)
        return _metrics(time_ms, energy_j, 2 * m * (2 * hc_mult + 1) * h)

    return _guard(backend, run)


def profile_mhc_post_combine_rms_norm_sglang_auto(
    num_tokens: int, hidden_size: int, hc_mult: int, hidden_dtype: Any
) -> ComputeMetrics:
    backend = "mhc_post_combine_rms_norm:sglang_auto"
    validate_args(backend, num_tokens, hidden_size, hc_mult, hidden_dtype)
    torch = _torch()
    try:
        from sglang.srt.layers.layernorm import RMSNorm
        from sglang.srt.models.deepseek_v4_mhc import (
            HcSubLayer,
            _post_fusion,
            combine,
            make_boundary,
        )
    except ImportError as exc:
        raise ProfilerNotImplemented(
            f"{backend} requires the SGLang environment (sglang_env)"
        ) from exc

    def run() -> ComputeMetrics:
        _publish_default_config()
        g = torch.Generator(device="cuda").manual_seed(0)
        m, h = num_tokens, hidden_size
        norm = RMSNorm(h, eps=_RMS_EPS, weight_dtype=torch.bfloat16).cuda()
        with torch.no_grad():
            norm.weight.copy_(torch.rand(h, device="cuda", generator=g) + 0.5)
        # The seam reads the config and the next norm; the mixing weights belong to the next call.
        layer = HcSubLayer(_hc_config(hc_mult, h), fn=None, scale=None, base=None, norm=norm)
        boundary = make_boundary(norm, accepts_mxfp8=False, hc=layer)
        x = torch.randn(m, h, device="cuda", dtype=torch.bfloat16, generator=g)
        residual = torch.randn(m, hc_mult, h, device="cuda", dtype=torch.bfloat16, generator=g)
        pre = torch.rand(m, hc_mult, device="cuda", generator=g)
        post_mix = torch.rand(m, hc_mult, device="cuda", generator=g)
        comb = torch.rand(m, hc_mult, hc_mult, device="cuda", generator=g)

        def call() -> Any:
            state = _post_fusion(layer, x, residual, (pre, post_mix, comb), boundary)
            return state.residual, combine(layer, state)

        with torch.inference_mode():
            streams, normed = call()
            torch.cuda.synchronize()
            rows = torch.linspace(0, m - 1, min(m, _CHECK_ROWS), device="cuda")
            rows = rows.round().long().unique()
            ref = _reference_post(x[rows], residual[rows], post_mix[rows], comb[rows])
            ref_normed = _reference_combine_norm(torch, ref, pre[rows], norm.weight)
            errs = (
                _rel_err(torch, streams[rows], ref),
                _rel_err(torch, normed[rows], ref_normed),
            )
            if not max(errs) <= 1e-2:
                raise KernelLaunchFailed(
                    f"{backend} streams/input mismatch: relative errors {errs}"
                )
            time_ms, energy_j = _time(call)
        return _metrics(time_ms, energy_j, 2 * m * (2 * hc_mult + 2) * h)

    return _guard(backend, run)


__all__ = [
    "profile_mhc_combine_rms_norm_sglang_combine_then_rmsnorm",
    "profile_mhc_combine_rms_norm_sglang_triton",
    "profile_mhc_mix_stats_sinkhorn_sglang_triton",
    "profile_mhc_post_combine_rms_norm_sglang_auto",
    "profile_mhc_post_sglang_auto",
]
