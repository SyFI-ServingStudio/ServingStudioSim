"""Profile vLLM's ``rejection_sample`` on greedy requests whose drafts are all accepted."""

from __future__ import annotations

from profiling.db.args import DType
from profiling.profilers.energy import Energy
from profiling.profilers.timer import Timer
from profiling.runners.exceptions import KernelLaunchFailed, OOMError, ProfilerNotImplemented
from profiling.runners.metrics import ComputeMetrics

_BACKEND = "speculative_rejection_sample:vllm_triton"
_BF16 = 2


def profile_speculative_rejection_sample_vllm_triton(
    num_requests: int, logits_per_request: int, vocab_size: int, logits_dtype: DType | str
) -> ComputeMetrics:
    shape = (num_requests, logits_per_request, vocab_size)
    if any(type(value) is not int or value <= 0 for value in shape):
        raise ValueError(f"{_BACKEND} needs positive integers, got {shape}")
    if DType.from_value(logits_dtype) is not DType.BF16:
        raise ProfilerNotImplemented(f"{_BACKEND} requires logits_dtype=bf16, got {logits_dtype}")
    try:
        import torch
        from vllm.v1.worker.gpu.buffer_utils import UvaBackedTensor
        from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import rejection_sample
    except ImportError as exc:
        raise ProfilerNotImplemented(f"{_BACKEND} requires vLLM v0.36.0 or later") from exc

    num_logits = num_requests * logits_per_request
    try:
        generator = torch.Generator(device="cuda").manual_seed(0)
        logits = torch.empty(num_logits, vocab_size, dtype=torch.bfloat16, device="cuda")
        logits.normal_(generator=generator)
        # bf16 draws repeat, so each row gets one maximum.
        expected = torch.randint(vocab_size, (num_logits,), device="cuda", generator=generator)
        logits[torch.arange(num_logits, device="cuda"), expected] = 100.0

        def int32(values: torch.Tensor) -> torch.Tensor:
            return values.to(device="cuda", dtype=torch.int32)

        # vLLM's SamplingStates keeps these in host memory and the kernels read them there.
        temperature = UvaBackedTensor(num_requests, dtype=torch.float32)
        seed = UvaBackedTensor(num_requests, dtype=torch.int64)
        requests = torch.arange(num_requests, device="cuda")
        local = int32(torch.arange(logits_per_request).repeat(num_requests))
        # Row i of a request holds the token drafted at position i - 1; row 0, the last sampled one.
        drafts = expected.roll(1)
        inputs = {
            "target_logits": logits,
            "draft_logits_cache": None,
            "draft_sampled": drafts,
            "cu_num_logits": int32(torch.arange(num_requests + 1) * logits_per_request),
            "pos": local.to(torch.int64),
            "idx_mapping": requests,
            "expanded_idx_mapping": requests.repeat_interleave(logits_per_request),
            "expanded_local_pos": local,
            "temperature": temperature.gpu,
            "seed": seed.gpu,
            "num_speculative_steps": logits_per_request - 1,
        }

        def launch() -> tuple[torch.Tensor, torch.Tensor]:
            return rejection_sample(**inputs)

        sampled, num_sampled = launch()
        if not (num_sampled == logits_per_request).all():
            raise AssertionError(f"{_BACKEND}: a request rejected a draft equal to the argmax")
        torch.testing.assert_close(sampled, expected.view(num_requests, -1), rtol=0, atol=0)
        time_ms = Timer.cupti(launch, warmup=3)
        energy_j = Energy.perf(launch, warmup=3, per_iter_time_ms=time_ms)
    except torch.OutOfMemoryError as exc:
        raise OOMError(f"{_BACKEND} ran out of CUDA memory") from exc
    except AssertionError:
        raise
    except Exception as exc:
        raise KernelLaunchFailed(f"{_BACKEND} failed: {exc}") from exc
    seconds = time_ms / 1000.0
    logical_bytes = _BF16 * num_logits * vocab_size
    return ComputeMetrics(
        time_ms=float(time_ms),
        tflops=0.0,
        memory_bandwidth_gbps=float(logical_bytes / seconds / 1e9) if seconds > 0 else 0.0,
        energy_j=float(energy_j),
    )


__all__ = ["profile_speculative_rejection_sample_vllm_triton"]
