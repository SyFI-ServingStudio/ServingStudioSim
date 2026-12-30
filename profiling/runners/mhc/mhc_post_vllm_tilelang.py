"""Profile vLLM's standalone mHC post, and its variant that also adds the shared expert's output.

- ``mhc_post:vllm_tilelang``: ``mhc_post_tilelang(x, residual, post, comb)``, the call vLLM makes
  where no pre follows (``models/glm5next/common/model.py`` ``hc_post`` after the last layer,
  ``models/deepseek_v41/nvidia/model.py`` ``_collapse`` and the Engram layers,
  ``models/deepseek_v41/nvidia/ops/mhc.py`` when the next mixes run on a second stream). One launch
  at every token count.
- ``mhc_sum_post:vllm_tilelang_post_addend``: the vendored ``mhc_post2_tilelang``, one launch.
"""

from typing import Any

from profiling.db.args import DType
from profiling.profilers.energy import Energy
from profiling.profilers.timer import Timer
from profiling.runners.exceptions import KernelLaunchFailed, OOMError, ProfilerNotImplemented
from profiling.runners.metrics import ComputeMetrics
from profiling.runners.mhc._common import (
    Shape,
    assert_outputs_close,
    bandwidth_gbps,
    hidden_bytes,
    mix_bytes,
    prepare_common,
    reference_pre,
    residual_bytes,
    validate_args,
)

_POST = "mhc_post:vllm_tilelang"
_SUM_POST = "mhc_sum_post:vllm_tilelang_post_addend"


def call_bytes(shape: Shape, addends: int) -> int:
    """The addends, the streams and the mixes read once, the streams written once."""
    return addends * hidden_bytes(shape) + 2 * residual_bytes(shape) + mix_bytes(shape)


def _operands(torch: Any, shape: Shape, addends: int) -> tuple[list[Any], Any, Any, Any]:
    """(block outputs, residual streams, post mix, comb mix), the mixes from vLLM's Torch pre."""
    inputs = prepare_common(torch, shape)
    outputs = [
        torch.randn((shape.num_tokens, shape.hidden_size), dtype=torch.bfloat16).cuda()
        for _ in range(addends)
    ]
    post_mix, comb_mix, _ = reference_pre(torch, inputs)
    return outputs, inputs.residual, post_mix, comb_mix


def _measure(name: str, shape: Shape, addends: int, build: Any) -> ComputeMetrics:
    """``build(torch)`` checks the output and returns the launch to time."""
    import torch

    try:
        run_once = build(torch)
        torch.cuda.synchronize()
        time_ms = Timer.cupti(run_once, warmup=3, kernel_name=None)
        energy_j = Energy.perf(run_once, warmup=3, per_iter_time_ms=time_ms)
    except torch.OutOfMemoryError as exc:
        raise OOMError(f"{name} ran out of CUDA memory") from exc
    except ProfilerNotImplemented:
        raise
    except Exception as exc:
        raise KernelLaunchFailed(f"{name} failed: {exc}") from exc
    return ComputeMetrics(
        time_ms=float(time_ms),
        tflops=0.0,
        memory_bandwidth_gbps=bandwidth_gbps(call_bytes(shape, addends), time_ms),
        energy_j=float(energy_j),
    )


def profile_mhc_post_vllm_tilelang(
    num_tokens: int,
    hidden_size: int,
    hc_mult: int,
    hidden_dtype: DType | str,
) -> ComputeMetrics:
    shape = validate_args(_POST, num_tokens, hidden_size, hc_mult, hidden_dtype)
    try:
        from vllm.model_executor.kernels.mhc.tilelang import mhc_post_tilelang
        from vllm.model_executor.kernels.mhc.torch import mhc_post_torch
    except ImportError as exc:
        raise ProfilerNotImplemented(f"{_POST} requires pinned vLLM and TileLang") from exc

    def build(torch: Any) -> Any:
        (x,), residual, post_mix, comb_mix = _operands(torch, shape, 1)
        operands = (x, residual, post_mix, comb_mix)
        assert_outputs_close(torch, (mhc_post_tilelang(*operands),), (mhc_post_torch(*operands),))
        return lambda: mhc_post_tilelang(*operands)

    return _measure(_POST, shape, 1, build)


def profile_mhc_sum_post_vllm_tilelang_post_addend(
    num_tokens: int,
    hidden_size: int,
    hc_mult: int,
    hidden_dtype: DType | str,
    num_partials: int,
    shared_addend: bool,
) -> ComputeMetrics:
    shape = validate_args(_SUM_POST, num_tokens, hidden_size, hc_mult, hidden_dtype)
    if num_partials != 1 or not shared_addend:
        raise ProfilerNotImplemented(
            f"{_SUM_POST}: one reduced routed output plus the shared expert's output only"
        )
    try:
        from vllm.model_executor.kernels.mhc.tilelang import mhc_post_tilelang

        from profiling.runners.mhc.post_addend_vendor import mhc_post2_tilelang
    except ImportError as exc:
        raise ProfilerNotImplemented(f"{_SUM_POST} requires pinned vLLM and TileLang") from exc

    def build(torch: Any) -> Any:
        (routed, shared), residual, post_mix, comb_mix = _operands(torch, shape, 2)

        def run_once() -> Any:
            out = torch.empty_like(residual)
            mhc_post2_tilelang(
                comb_mix,
                residual,
                post_mix.squeeze(-1),
                shared,
                routed,
                out,
                hc_mult,
                hidden_size,
            )
            return out

        expected = mhc_post_tilelang(shared + routed, residual, post_mix, comb_mix)
        if not torch.equal(run_once().view(torch.int16), expected.view(torch.int16)):
            raise AssertionError(f"{_SUM_POST} differs from the add and vLLM's post")
        return run_once

    return _measure(_SUM_POST, shape, 2, build)


__all__ = [
    "call_bytes",
    "profile_mhc_post_vllm_tilelang",
    "profile_mhc_sum_post_vllm_tilelang_post_addend",
]
