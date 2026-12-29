"""Triton element-wise runner.

This file is L1a-only: it allocates tensors, times one kernel, and returns
metrics. DB writes, JIT policy, subprocess selection, and registry routing all
live in L1b.

Mirrors ``ref/profile/elementwise/elementwise_triton.py``: a generic byte-level
fan-in elementwise/reduce (``input_size_bytes`` -> ``output_size_bytes``,
dtype-agnostic ``uint8``), timed with CUPTI kernel-only (the reference flushes
L2 each launch, so we use ``Timer.cupti`` whose default also flushes). Covers
MoE activation (2N->N), reduce (xN->N), copy (N->N), and zero-fill (0->N).

Unlike the torch/flashinfer runners, ``triton`` is imported at MODULE scope
(not lazily inside the function): a ``@triton.jit`` kernel resolves ``tl.*`` from
its module globals, so the kernels must be defined at module level. The import
is guarded so loading this module without triton degrades to
``ProfilerNotImplemented`` rather than an ImportError. This module is only ever
imported in the profiling worker subprocess (via ``RunnerRef``), never in the
main process.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from profiling.profilers.energy import Energy
from profiling.profilers.timer import Timer
from profiling.runners.exceptions import KernelLaunchFailed, ProfilerNotImplemented
from profiling.runners.metrics import ComputeMetrics

# CUPTI matches these device kernel names (substring). Keep aligned with the
# @triton.jit function names below and with ref TARGET_KERNEL_NAMES.
_FAN_KERNEL_NAME = "elementwise_fan_kernel"
_ZERO_KERNEL_NAME = "elementwise_zero_kernel"
_INT32_MAX = 2_147_483_647

try:
    import triton
    import triton.language as tl

    _TRITON_CONFIGS = [
        triton.Config({"BLOCK_SIZE": 512}, num_warps=4),
        triton.Config({"BLOCK_SIZE": 1024}, num_warps=4),
        triton.Config({"BLOCK_SIZE": 2048}, num_warps=4),
        triton.Config({"BLOCK_SIZE": 4096}, num_warps=8),
        triton.Config({"BLOCK_SIZE": 8192}, num_warps=8),
    ]

    @triton.autotune(configs=_TRITON_CONFIGS, key=["INPUT_SIZE", "OUTPUT_SIZE"])
    @triton.jit
    def _elementwise_fan_kernel(
        input_ptr,
        output_ptr,
        INPUT_SIZE: tl.constexpr,
        OUTPUT_SIZE: tl.constexpr,
        FAN_IN: tl.constexpr,
        USE_INT64: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        if USE_INT64:
            # SM address arithmetic must not wrap at signed int32 for wide
            # buffers. Only the pointer-index width changes on this path.
            pid = pid.to(tl.int64)
            block_size = tl.full((), BLOCK_SIZE, tl.int64)
            output_size = tl.full((), OUTPUT_SIZE, tl.int64)
            input_size = tl.full((), INPUT_SIZE, tl.int64)
            offsets = pid * block_size + tl.arange(0, BLOCK_SIZE).to(tl.int64)
            mask = offsets < output_size
        else:
            input_size = INPUT_SIZE
            offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            mask = offsets < OUTPUT_SIZE
        acc = tl.zeros((BLOCK_SIZE,), dtype=tl.int32)
        for fan_idx in tl.range(0, FAN_IN):
            if USE_INT64:
                fan_offset = fan_idx.to(tl.int64) * output_size
            else:
                fan_offset = fan_idx * OUTPUT_SIZE
            load_mask = mask
            if INPUT_SIZE % OUTPUT_SIZE:
                # The last chunk ends inside the output: read no byte past the input.
                load_mask = mask & (fan_offset + offsets < input_size)
            values = tl.load(
                input_ptr + fan_offset + offsets,
                mask=load_mask,
                other=0,
            ).to(tl.int32)
            acc += values
        tl.store(output_ptr + offsets, acc.to(tl.uint8), mask=mask)

    @triton.autotune(configs=_TRITON_CONFIGS, key=["OUTPUT_SIZE"])
    @triton.jit
    def _elementwise_zero_kernel(
        output_ptr,
        OUTPUT_SIZE: tl.constexpr,
        USE_INT64: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        if USE_INT64:
            # Match the fan kernel's wide-pointer contract for zero-fill.
            pid = pid.to(tl.int64)
            block_size = tl.full((), BLOCK_SIZE, tl.int64)
            output_size = tl.full((), OUTPUT_SIZE, tl.int64)
            offsets = pid * block_size + tl.arange(0, BLOCK_SIZE).to(tl.int64)
            mask = offsets < output_size
        else:
            offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            mask = offsets < OUTPUT_SIZE
        tl.store(output_ptr + offsets, tl.zeros((BLOCK_SIZE,), dtype=tl.uint8), mask=mask)

    _TRITON_IMPORT_ERROR: ImportError | None = None
except ImportError as exc:  # pragma: no cover - exercised only without triton
    _TRITON_IMPORT_ERROR = exc


def _fan_in(input_size_bytes: int, output_size_bytes: int) -> int:
    """Output-sized chunks the input spans; the last may be partial."""
    return -(-input_size_bytes // output_size_bytes)


def _requires_int64_offsets(input_size_bytes: int, output_size_bytes: int) -> bool:
    """Whether the launched buffers cross Triton's signed-int32 index range."""
    # The offsets run over whole chunks, also where the last one is masked.
    spanned = _fan_in(input_size_bytes, output_size_bytes) * output_size_bytes
    return max(spanned, output_size_bytes) > _INT32_MAX


@dataclass(frozen=True)
class ElementwiseLaunch:
    """One byte-level launch: ``input_tensor``, read as ``fan_in`` output-sized
    chunks, into ``output_tensor`` (both uint8), or a zero fill when ``fan_in``
    is 0. It reads and writes exactly the bytes asked for."""

    input_tensor: Any
    output_tensor: Any
    input_size_bytes: int
    output_size_bytes: int
    fan_in: int
    use_int64: bool

    @property
    def kernel_name(self) -> str:
        return _FAN_KERNEL_NAME if self.fan_in else _ZERO_KERNEL_NAME

    def run(self) -> None:
        output_size_bytes = self.output_size_bytes

        def grid(meta):
            return (triton.cdiv(output_size_bytes, meta["BLOCK_SIZE"]),)

        if self.fan_in == 0:
            _elementwise_zero_kernel[grid](
                self.output_tensor,
                OUTPUT_SIZE=output_size_bytes,
                USE_INT64=self.use_int64,
            )
        else:
            _elementwise_fan_kernel[grid](
                self.input_tensor,
                self.output_tensor,
                INPUT_SIZE=self.input_size_bytes,
                OUTPUT_SIZE=output_size_bytes,
                FAN_IN=self.fan_in,
                USE_INT64=self.use_int64,
            )


def prepare_elementwise(
    torch: Any, input_size_bytes: int, output_size_bytes: int
) -> ElementwiseLaunch:
    if _TRITON_IMPORT_ERROR is not None:
        raise ProfilerNotImplemented(
            "triton is required for the triton elementwise runner"
        ) from _TRITON_IMPORT_ERROR
    output_tensor = torch.empty(output_size_bytes, dtype=torch.uint8, device="cuda")
    input_tensor = torch.empty(input_size_bytes or 1, dtype=torch.uint8, device="cuda")
    return ElementwiseLaunch(
        input_tensor,
        output_tensor,
        input_size_bytes,
        output_size_bytes,
        _fan_in(input_size_bytes, output_size_bytes),
        _requires_int64_offsets(input_size_bytes, output_size_bytes),
    )


def profile_elementwise(
    input_size_bytes: int,
    output_size_bytes: int,
) -> ComputeMetrics:
    input_size_bytes = int(input_size_bytes)
    output_size_bytes = int(output_size_bytes)
    if input_size_bytes < 0:
        raise ValueError("input_size_bytes must be >= 0")
    if output_size_bytes <= 0:
        raise ValueError("output_size_bytes must be > 0")

    try:
        import torch
    except ImportError as exc:
        raise ProfilerNotImplemented("torch is required for the triton elementwise runner") from exc

    try:
        launch = prepare_elementwise(torch, input_size_bytes, output_size_bytes)
        run_once = launch.run

        # The @autotune'd Triton kernel benchmarks every config on its FIRST
        # launch for a new (INPUT_SIZE, OUTPUT_SIZE) key. Those trial launches would
        # otherwise fall inside the CUPTI capture window and be summed into the
        # measured kernel time (~17x inflation: a shape is profiled once in a
        # fresh subprocess, so every DB row was the polluted first call). Warm up
        # so autotune resolves OUTSIDE the window — mirrors ref's warmup=100
        # before its capture. Autotune caches after one launch; a few warmups are
        # cheap insurance. (Other runners skip warmup safely because flashinfer /
        # deepgemm kernels aren't Triton-autotuned.)
        time_ms = Timer.cupti(run_once, warmup=5, kernel_name=launch.kernel_name)
        energy_j = Energy.perf(
            run_once,
            warmup=5,
            per_iter_time_ms=time_ms,
        )

        # Bandwidth-bound byte mover (read input + write output). The reference
        # reports no FLOPs for elementwise, so tflops stays 0.
        bytes_accessed = input_size_bytes + output_size_bytes
        bandwidth_gbps = (bytes_accessed / (time_ms / 1000.0)) / 1e9 if time_ms > 0 else 0.0
        return ComputeMetrics(
            time_ms=float(time_ms),
            tflops=0.0,
            memory_bandwidth_gbps=float(bandwidth_gbps),
            energy_j=float(energy_j),
        )
    except RuntimeError as exc:
        raise KernelLaunchFailed(str(exc)) from exc
