"""Profile vLLM's ``precopy_mamba_align_fused_kernel``.

Every state tensor holds two blocks per copied request, source and destination; the other
requests stay in one block and share a spare one.
"""

from __future__ import annotations

from profiling.profilers.energy import Energy
from profiling.profilers.timer import Timer
from profiling.runners.exceptions import KernelLaunchFailed, OOMError, ProfilerNotImplemented
from profiling.runners.metrics import ComputeMetrics

_BACKEND = "recurrent_state_copy:vllm_triton"


def profile_recurrent_state_copy_vllm_triton(
    num_requests: int,
    num_copied_requests: int,
    num_layers: int,
    window_state_bytes: int,
    matrix_state_bytes: int,
    extra_window_layers: int,
    extra_window_state_bytes: int,
) -> ComputeMetrics:
    copied = num_copied_requests
    if not 0 <= copied <= num_requests or num_requests < 1:
        raise ValueError(f"{_BACKEND} cannot copy {copied} of {num_requests} requests")
    # Bytes of each state, and whether it is a window.
    states = [(window_state_bytes, True), (matrix_state_bytes, False)] * num_layers
    states += [(extra_window_state_bytes, True)] * extra_window_layers
    if not states or any(size <= 0 or size % 8 for size, _ in states):
        raise ValueError(f"{_BACKEND} needs states of a positive multiple of 8 bytes")
    try:
        import torch
        from vllm.v1.worker.mamba_utils import _TEMPORAL_TILES, precopy_mamba_align_fused_kernel
    except ImportError as exc:
        raise ProfilerNotImplemented(f"{_BACKEND} requires vLLM v0.36.0 or later") from exc

    try:

        def tensor(values: list, dtype: torch.dtype) -> torch.Tensor:
            return torch.tensor(values, dtype=dtype, device="cuda")

        int32, int64 = torch.int32, torch.int64
        spare = 2 * copied
        generator = torch.Generator(device="cuda").manual_seed(0)
        pools = [
            torch.randint(
                2**62, (spare + 1, size // 8), dtype=int64, device="cuda", generator=generator
            )
            for size, _ in states
        ]
        # The first `copied` requests move from column 0 to column 1.
        moves = [int(request < copied) for request in range(num_requests)]
        blocks = [
            [2 * request, 2 * request + 1] if move else [spare, spare]
            for request, move in enumerate(moves)
        ]
        block_table = tensor(blocks, int32)
        zeros = torch.zeros(num_requests, dtype=int32, device="cuda")
        count = len(states)
        arguments = (
            tensor(moves, int32),  # destination column
            zeros,  # source column
            zeros,  # accepted-token offset
            tensor([block_table.data_ptr()], int64),
            block_table.stride(0),
            tensor([pool.data_ptr() for pool in pools], int64),
            tensor([size for size, _ in states], int64),  # block stride
            tensor([8] * count, int32),  # element bytes
            tensor([size // 8 for size, _ in states], int64),  # elements per window token or matrix
            tensor([int(window) for _, window in states], int32),  # window length in tokens
            tensor([0] * count, int32),  # block-table group
            tensor([0] * count, int32),
            tensor([0] * count, int64),
            torch.arange(num_requests, device="cuda"),
            num_requests,
        )

        def launch() -> None:
            precopy_mamba_align_fused_kernel[(num_requests, count, _TEMPORAL_TILES)](
                *arguments,
                COPY_BLOCK_SIZE=1024,
                CONV_STATE_DIM_FIRST=False,
                HAS_IDX_MAPPING=True,
                ZERO_TEMPORAL_TOKEN_BIAS=False,
                TEMPORAL_TILES=_TEMPORAL_TILES,
            )

        spares = [pool[spare].clone() for pool in pools]
        launch()
        for pool, kept in zip(pools, spares, strict=True):
            if not torch.equal(pool[0:spare:2], pool[1:spare:2]):
                raise AssertionError(f"{_BACKEND}: a copied block differs from its source")
            if not torch.equal(pool[spare], kept):
                raise AssertionError(f"{_BACKEND}: the block of an unmoved request changed")
        time_ms = Timer.cupti(launch, warmup=3)
        energy_j = Energy.perf(launch, warmup=3, per_iter_time_ms=time_ms)
    except torch.OutOfMemoryError as exc:
        raise OOMError(f"{_BACKEND} ran out of CUDA memory") from exc
    except AssertionError:
        raise
    except Exception as exc:
        raise KernelLaunchFailed(f"{_BACKEND} failed: {exc}") from exc
    seconds = time_ms / 1000.0
    moved_bytes = 2 * copied * sum(size for size, _ in states)
    return ComputeMetrics(
        time_ms=float(time_ms),
        tflops=0.0,
        memory_bandwidth_gbps=float(moved_bytes / seconds / 1e9) if seconds > 0 else 0.0,
        energy_j=float(energy_j),
    )


__all__ = ["profile_recurrent_state_copy_vllm_triton"]
