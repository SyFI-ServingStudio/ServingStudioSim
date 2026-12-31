"""ROCm runner for the GLM-5.3-Flash KDA recurrent decode.

vLLM's ``glm5next/common/kda.py`` takes ``fused_recurrent_kda`` from the module of
the platform it runs on, and this runner takes it from there. The operands, the call,
the correctness check and the logical counts are those of the CUDA runner
(``kda_recurrent_decode_vllm_triton``). The ROCm function is one launch without
autotuning, so nothing is pinned here. Energy is not measured.
"""

from __future__ import annotations

import importlib
from typing import Any

from profiling.db.args import DType
from profiling.profilers import rocm
from profiling.runners.attention import kda_recurrent_decode_vllm_triton as shared
from profiling.runners.attention._gdn_common import load_required_callable
from profiling.runners.exceptions import (
    KernelLaunchFailed,
    OOMError,
    ProfilerNotImplemented,
)
from profiling.runners.metrics import ComputeMetrics

_BACKEND = "kda_recurrent_decode:vllm_rocm_triton"
_MODULE = "vllm.models.glm5next.common.kda"


def profile_kda_recurrent_decode_vllm_rocm_triton(
    batch_size: int,
    num_heads: int,
    head_dim: int,
    dtype: DType | str,
    num_tokens: int | None = None,
    state_dtype: DType | str | None = None,
) -> ComputeMetrics:
    """Profile one GLM-5.3-Flash KDA recurrent-decode (or verify) call on an AMD GPU."""
    shape = shared.validate_args(batch_size, num_heads, head_dim, dtype, num_tokens, state_dtype)
    try:
        import torch
    except ImportError as exc:
        raise ProfilerNotImplemented(f"PyTorch is required for {_BACKEND}") from exc
    try:
        callable_ = load_required_callable(
            importlib.import_module,
            backend=_BACKEND,
            module_name=_MODULE,
            callable_name="fused_recurrent_kda",
            environment_label="vllm_rocm_env",
        )
        device = torch.device("cuda", torch.cuda.current_device())
        operands = shared.build_operands(torch, shape, device=device)
        shared.check_correctness(torch, callable_, operands, shape)

        def kernel() -> Any:
            return shared.invoke(callable_, operands)

        time_ms = rocm.kernel_time_ms(kernel, warmup=5)
    except torch.OutOfMemoryError as exc:
        raise OOMError(f"{_BACKEND} ran out of GPU memory") from exc
    except ProfilerNotImplemented:
        raise
    except Exception as exc:
        raise KernelLaunchFailed(f"{_BACKEND} failed: {exc}") from exc
    return shared.metrics(shape, time_ms, energy_j=0.0)


__all__ = ["profile_kda_recurrent_decode_vllm_rocm_triton"]
