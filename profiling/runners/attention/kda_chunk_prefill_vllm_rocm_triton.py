"""ROCm runner for the GLM-5.3-Flash KDA chunked prefill.

vLLM's ``glm5next/common/kda.py`` takes ``chunk_kda_with_fused_gate`` from the module
of the platform it runs on, and this runner takes it from there. The operands, the
call, the correctness check, the autotune anchor and the logical counts are those of
the CUDA runner (``kda_chunk_prefill_vllm_triton``). Energy is not measured.
"""

from __future__ import annotations

import importlib
from typing import Any

from profiling.db.args import DType
from profiling.profilers import rocm
from profiling.runners.attention import kda_chunk_prefill_vllm_triton as shared
from profiling.runners.attention._gdn_common import load_required_callable
from profiling.runners.exceptions import (
    KernelLaunchFailed,
    OOMError,
    ProfilerNotImplemented,
)
from profiling.runners.metrics import ComputeMetrics
from profiling.runners.triton_autotune_pin import AutotunePin

_BACKEND = "kda_chunk_prefill:vllm_rocm_triton"
_MODULE = "vllm.models.glm5next.common.kda"
_PIN = AutotunePin(
    ("vllm.models.glm5next.amd.ops.third_party.kda", "vllm.third_party.flash_linear_attention")
)


def profile_kda_chunk_prefill_vllm_rocm_triton(
    num_tokens: int,
    max_sequence_length: int,
    num_decode_sequences: int,
    num_heads: int,
    head_dim: int,
    dtype: DType | str,
    strided_qkv: bool | None = None,
) -> ComputeMetrics:
    """Profile one GLM-5.3-Flash KDA chunked-prefill call on an AMD GPU."""
    shared.reject_strided_qkv(_BACKEND, strided_qkv)
    shape = shared.validate_args(
        num_tokens, max_sequence_length, num_decode_sequences, num_heads, head_dim, dtype
    )
    try:
        import torch
    except ImportError as exc:
        raise ProfilerNotImplemented(f"PyTorch is required for {_BACKEND}") from exc
    try:
        callable_ = load_required_callable(
            importlib.import_module,
            backend=_BACKEND,
            module_name=_MODULE,
            callable_name="chunk_kda_with_fused_gate",
            environment_label="vllm_rocm_env",
        )
        device = torch.device("cuda", torch.cuda.current_device())
        shared.pin_autotune(torch, callable_, shape, device=device, pin=_PIN)
        guard = shared.guard_shape(shape)
        operands = shared.build_operands(torch, guard, device=device)
        shared.check_correctness(torch, callable_, operands, guard)
        operands = shared.build_operands(torch, shape, device=device)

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


def row_provenance(num_heads: int, head_dim: int, dtype: DType | str, **_: Any) -> str | None:
    """The autotune note for a row this worker just measured (registry hook)."""
    return _PIN.note((num_heads, head_dim, DType.from_value(dtype).value))


__all__ = ["profile_kda_chunk_prefill_vllm_rocm_triton", "row_provenance"]
