"""Profile the BF16 GEMMs that SGLang's model code picks by row count.

- ``gemm_fp32_output:sglang_linear_bf16_fp32``: ``linear_bf16_fp32(x, weight)`` at every row
  count, as the model code calls it outside the MoE router.
- ``gemm_fp32_output:sglang_router_auto``: the router's own dispatch
  (python/sglang/srt/models/deepseek_v2.py, MoEGate.forward), ``tiny_gemm_bf16`` up to
  ``tiny_router_gemm_max_tokens(...)`` rows, else the same function.
- ``single_gemm:sglang_tiny_or_linear``: the sparse indexer's BF16 projections
  (python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py, DeepseekV41Indexer.forward_wk and
  head_weights_raw), ``tiny_gemm_bf16`` up to ``_tiny_gemm_max_m(n, k)`` rows, else ``F.linear``.
- ``single_gemm:sglang_bf16_dispatch``: a BF16 linear layer as a CUDA graph captures it
  (python/sglang/srt/layers/quantization/unquant.py, ``_bf16_gemm_dispatch_impl``): FlashInfer's
  ``mm_bf16`` tuned per row bucket up to 16 rows, then SGLang's CuTe DSL kernel where its table
  takes the shape, else ``F.linear``.
- ``single_gemm:sglang_fused_a_dispatch``: MLA's fused query and KV down projection
  (``linear_with_fused_a_gemm``), ``dsv3_fused_a_gemm`` up to 16 rows, else the same layer.

Every threshold comes from SGLang, so the runner cannot disagree with the pinned checkout.

SGLang tunes ``mm_bf16`` once per deployment, at startup, and every later start reads the stored
choices. The runner does the same with ``autotune_cached``: the first spec of a weight shape tunes
all its buckets on 16 rows, as SGLang's startup does, and later processes read the file.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import cache, partial
from typing import Any

from profiling.db.args import DType
from profiling.profilers.copies import COUNT_COPIES
from profiling.profilers.energy import Energy
from profiling.profilers.timer import Timer
from profiling.runners import tactic_labels
from profiling.runners.autotune_cache import autotune_cached
from profiling.runners.exceptions import KernelLaunchFailed, OOMError, ProfilerNotImplemented
from profiling.runners.metrics import ComputeMetrics

_ROUTER = "gemm_fp32_output:sglang_router_auto"
_LINEAR = "gemm_fp32_output:sglang_linear_bf16_fp32"
_TINY_OR_LINEAR = "single_gemm:sglang_tiny_or_linear"
_DISPATCH = "single_gemm:sglang_bf16_dispatch"
_FUSED_A = "single_gemm:sglang_fused_a_dispatch"
_CHECK_ROWS = 256
# How far a BF16 output may be from the FP32 product, as shares of the product's RMS: all values
# together, and any one of them. On SM120 the error of F.linear at k=5120 is like that of a sum
# taken in blocks and rounded to BF16 after each, with a block size that depends on the shape (for
# m=20480, n=32, blocks of 1280 give 99.9 % of the same values). Values near zero then miss any
# relative tolerance. Measured there over 13 shapes: at most 0.3 % and 2.7 %; rounding once gives
# 0.17 %.
_BF16_RMS_ERROR = 0.005
_BF16_MAX_ERROR = 0.05


def _linear_call(hidden: Any, weight: Any) -> Callable[[], Any]:
    from sglang.kernels.ops.gemm.bf16_fp32 import linear_bf16_fp32

    return partial(linear_bf16_fp32, hidden, weight)


def _router_call(hidden: Any, weight: Any) -> Callable[[], Any]:
    import torch
    from sglang.kernels.ops.gemm.tiny_gemm import tiny_gemm_bf16
    from sglang.srt.models.deepseek_common.utils import tiny_router_gemm_max_tokens

    n, k = weight.shape
    if hidden.shape[0] <= tiny_router_gemm_max_tokens(
        num_experts=n, hidden_size=k, weight_dtype=weight.dtype
    ):
        return partial(tiny_gemm_bf16, hidden, weight, out_dtype=torch.float32)
    return _linear_call(hidden, weight)


def _tiny_or_linear_call(hidden: Any, weight: Any) -> Callable[[], Any]:
    import torch.nn.functional as functional
    from sglang.kernels.ops.gemm.tiny_gemm import tiny_gemm_bf16
    from sglang.srt.layers.attention.dsv4.dsv41_sparse import _tiny_gemm_max_m

    if hidden.shape[0] <= _tiny_gemm_max_m(*weight.shape):
        return partial(tiny_gemm_bf16, hidden, weight)
    return partial(functional.linear, hidden, weight)


@cache
def _configure_sglang() -> None:
    """What a server does before it builds the model: its defaults, and the BF16 backend."""
    from sglang.srt.layers.quantization.unquant import initialize_bf16_gemm_config
    from sglang.srt.runtime_context import get_context

    get_context().override_server_args().install()
    initialize_bf16_gemm_config()


def _linear_layer(weight: Any) -> Any:
    import torch
    from sglang.srt.layers.linear import ReplicatedLinear

    _configure_sglang()
    n, k = weight.shape
    with torch.device("meta"):
        layer = ReplicatedLinear(k, n, bias=False, params_dtype=weight.dtype)
    layer.weight = torch.nn.Parameter(weight, requires_grad=False)
    return layer


def _as_captured(call: Callable[[], Any]) -> Any:
    """SGLang takes the tuned kernels only while it captures a graph. The timer runs eagerly."""
    from sglang.srt.model_executor.runner_utils.capture_mode import model_capture_mode

    with model_capture_mode():
        return call()


def _dispatch_call(hidden: Any, weight: Any) -> Callable[[], Any]:
    import torch
    from flashinfer.autotuner import autotune
    from sglang.srt.layers.quantization.unquant import _BF16_LOW_M_AUTOTUNE_MAX_M

    layer = _linear_layer(weight)
    if hidden.shape[0] <= _BF16_LOW_M_AUTOTUNE_MAX_M:
        rows = torch.randn(
            (_BF16_LOW_M_AUTOTUNE_MAX_M, weight.shape[1]), dtype=hidden.dtype, device=hidden.device
        )
        with autotune_cached(autotune, tactic_labels.sglang_bf16_dispatch()):
            layer(rows)
    return partial(_as_captured, lambda: layer(hidden)[0])


def _fused_a_call(hidden: Any, weight: Any) -> Callable[[], Any]:
    from sglang.kernels.ops.gemm.fused_a_gemm import linear_with_fused_a_gemm

    layer = _linear_layer(weight)
    return partial(_as_captured, lambda: linear_with_fused_a_gemm(layer, hidden))


def _check_output(actual: Any, dtype: Any, hidden: Any, weight: Any) -> None:
    import torch

    if actual.dtype is not dtype:
        raise AssertionError(f"expected {dtype} output, got {actual.dtype}")
    m = hidden.shape[0]
    rows = torch.linspace(0, m - 1, min(m, _CHECK_ROWS), device=hidden.device)
    rows = rows.round().long().unique()
    expected = hidden[rows].float() @ weight.float().T
    if dtype is not torch.bfloat16:
        torch.testing.assert_close(actual[rows].float(), expected, atol=0.002, rtol=0.01)
        return
    size = expected.square().mean().sqrt()
    if not (size.isfinite() and size > 0):
        raise AssertionError(
            f"the RMS of the FP32 product is {float(size)}, so nothing can be checked"
        )
    error = (actual[rows].float() - expected) / size
    rms, largest = float(error.square().mean().sqrt()), float(error.abs().max())
    if not (rms <= _BF16_RMS_ERROR and largest <= _BF16_MAX_ERROR):  # NaN is refused too
        raise AssertionError(
            f"the BF16 output is {rms:.2%} from the FP32 product and {largest:.2%} at its worst "
            f"value; {_BF16_RMS_ERROR:.1%} and {_BF16_MAX_ERROR:.0%} are allowed"
        )


def _profile(
    backend: str,
    pick_call: Callable[[Any, Any], Callable[[], Any]],
    m: int,
    n: int,
    k: int,
    input_dtype: DType | str,
    output_dtype: DType,
) -> ComputeMetrics:
    for name, value in (("m", m), ("n", n), ("k", k)):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if DType.from_value(input_dtype) is not DType.BF16:
        raise ProfilerNotImplemented(f"{backend} requires BF16 operands")

    try:
        import torch
    except ImportError as exc:
        raise ProfilerNotImplemented(f"{backend} requires the SGLang environment") from exc

    try:
        device = torch.device("cuda", torch.cuda.current_device())
        generator = torch.Generator(device=device).manual_seed(31)
        hidden = torch.randn((m, k), dtype=torch.bfloat16, device=device, generator=generator)
        weight = torch.randn((n, k), dtype=torch.bfloat16, device=device, generator=generator)
        launch = pick_call(hidden, weight)
        _check_output(launch(), output_dtype.torch(), hidden, weight)
        # At some shapes cuBLASLt fills a workspace first.
        time_ms = Timer.cupti(launch, interval_union=True, copies=COUNT_COPIES)
        energy_j = Energy.perf(launch, warmup=5, per_iter_time_ms=time_ms)
    except torch.OutOfMemoryError as exc:
        raise OOMError(f"{backend} ran out of CUDA memory") from exc
    except ImportError as exc:
        raise ProfilerNotImplemented(f"{backend} requires the SGLang environment") from exc
    except ProfilerNotImplemented:
        raise
    except Exception as exc:
        raise KernelLaunchFailed(f"{backend} failed: {exc}") from exc

    elapsed_s = time_ms / 1000.0
    flops = 2 * m * n * k
    logical_bytes = 2 * m * k + 2 * n * k + output_dtype.size_bytes() * m * n
    return ComputeMetrics(
        time_ms=float(time_ms),
        tflops=float(flops / elapsed_s / 1e12 if elapsed_s else 0.0),
        memory_bandwidth_gbps=float(logical_bytes / elapsed_s / 1e9 if elapsed_s else 0.0),
        energy_j=float(energy_j),
    )


def profile_gemm_fp32_output_sglang_router(
    m: int, n: int, k: int, input_dtype: DType | str
) -> ComputeMetrics:
    return _profile(_ROUTER, _router_call, m, n, k, input_dtype, DType.FP32)


def profile_gemm_fp32_output_sglang_linear(
    m: int, n: int, k: int, input_dtype: DType | str
) -> ComputeMetrics:
    return _profile(_LINEAR, _linear_call, m, n, k, input_dtype, DType.FP32)


def profile_single_gemm_sglang_tiny_or_linear(
    m: int, n: int, k: int, dtype: DType | str
) -> ComputeMetrics:
    return _profile(_TINY_OR_LINEAR, _tiny_or_linear_call, m, n, k, dtype, DType.BF16)


def profile_single_gemm_sglang_bf16_dispatch(
    m: int, n: int, k: int, dtype: DType | str
) -> ComputeMetrics:
    return _profile(_DISPATCH, _dispatch_call, m, n, k, dtype, DType.BF16)


def profile_single_gemm_sglang_fused_a_dispatch(
    m: int, n: int, k: int, dtype: DType | str
) -> ComputeMetrics:
    return _profile(_FUSED_A, _fused_a_call, m, n, k, dtype, DType.BF16)


__all__ = [
    "profile_gemm_fp32_output_sglang_linear",
    "profile_gemm_fp32_output_sglang_router",
    "profile_single_gemm_sglang_bf16_dispatch",
    "profile_single_gemm_sglang_fused_a_dispatch",
    "profile_single_gemm_sglang_tiny_or_linear",
]
