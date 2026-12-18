"""Profile vLLM's ``fused_pre_fc_norms_split`` (Qwen4Exp MTP, upstream d38892d99d).

One Triton launch (``_fused_pre_fc_norms_split_kernel``) normalizes the token
embedding and the multi-stream backbone hidden, as ``Qwen4ExpMultiTokenPredictor.forward``
calls it. Checked against the Gemma RMSNorm reference before timing.
"""

from __future__ import annotations

from typing import Any

from profiling.db.args import DType
from profiling.profilers.energy import Energy
from profiling.profilers.timer import Timer
from profiling.runners.exceptions import KernelLaunchFailed, OOMError, ProfilerNotImplemented
from profiling.runners.metrics import ComputeMetrics
from profiling.runners.norm.gemma_rms_norm_reference import gemma_rms_norm_reference

_EPS = 1e-6
_BF16 = 2
_TOL = {"rtol": 2e-2, "atol": 2e-2}


def profile_fused_pre_fc_norms_vllm_triton(
    num_tokens: int, embedding_size: int, hidden_size: int, hidden_dtype: DType | str
) -> ComputeMetrics:
    backend = "fused_pre_fc_norms:vllm_triton"
    for name, value in (
        ("num_tokens", num_tokens),
        ("embedding_size", embedding_size),
        ("hidden_size", hidden_size),
    ):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer, got {value!r}")
    if DType.from_value(hidden_dtype) is not DType.BF16:
        raise ProfilerNotImplemented(f"{backend} requires hidden_dtype=bf16, got {hidden_dtype}")
    try:
        import torch
        from vllm.kernels.triton.fused_pre_fc_norms import fused_pre_fc_norms_split
    except ImportError as exc:
        raise ProfilerNotImplemented(f"{backend} requires the pinned vLLM environment") from exc
    try:
        device = torch.device("cuda", torch.cuda.current_device())
        generator = torch.Generator(device=device).manual_seed(0)

        def randn(*shape: int, scale: float = 1.0) -> Any:
            values = torch.randn(shape, dtype=torch.float32, device=device, generator=generator)
            return (scale * values).to(torch.bfloat16)

        embeds, hidden = randn(num_tokens, embedding_size), randn(num_tokens, hidden_size)
        emb_w, hid_w = randn(embedding_size, scale=0.1), randn(hidden_size, scale=0.1)
        actual = fused_pre_fc_norms_split(embeds, hidden, emb_w, hid_w, _EPS)
        torch.testing.assert_close(
            actual[0], gemma_rms_norm_reference(torch, embeds, emb_w, _EPS), **_TOL
        )
        torch.testing.assert_close(
            actual[1], gemma_rms_norm_reference(torch, hidden, hid_w, _EPS), **_TOL
        )

        def launch() -> Any:
            return fused_pre_fc_norms_split(embeds, hidden, emb_w, hid_w, _EPS)

        time_ms = Timer.cupti(launch, warmup=3, kernel_name=None)
        energy_j = Energy.perf(launch, warmup=3, per_iter_time_ms=time_ms)
    except torch.OutOfMemoryError as exc:
        raise OOMError(f"{backend} ran out of CUDA memory") from exc
    except (ProfilerNotImplemented, AssertionError):
        raise
    except Exception as exc:
        raise KernelLaunchFailed(f"{backend} failed: {exc}") from exc
    seconds = time_ms / 1000.0
    logical_bytes = _BF16 * (
        2 * num_tokens * (embedding_size + hidden_size) + embedding_size + hidden_size
    )
    return ComputeMetrics(
        time_ms=float(time_ms),
        tflops=0.0,
        memory_bandwidth_gbps=float(logical_bytes / seconds / 1e9) if seconds > 0 else 0.0,
        energy_j=float(energy_j),
    )


__all__ = ["profile_fused_pre_fc_norms_vllm_triton"]
