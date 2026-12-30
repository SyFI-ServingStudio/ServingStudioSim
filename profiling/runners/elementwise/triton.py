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

    @triton.jit
    def _elementwise_fan_kernel(
        input_ptr,
        input_words_ptr,
        output_ptr,
        rest_words_each,
        rest_words_left,
        INPUT_SIZE: tl.constexpr,
        OUTPUT_SIZE: tl.constexpr,
        FAN_IN: tl.constexpr,
        REST_START: tl.constexpr,
        REST_BLOCK: tl.constexpr,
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
        # An input shorter than the output is read by the programs it reaches.
        load_mask = offsets < input_size if INPUT_SIZE < OUTPUT_SIZE else mask
        acc = tl.zeros((BLOCK_SIZE,), dtype=tl.int32)
        for fan_idx in tl.range(0, FAN_IN):
            if USE_INT64:
                fan_offset = fan_idx.to(tl.int64) * output_size
            else:
                fan_offset = fan_idx * OUTPUT_SIZE
            values = tl.load(
                input_ptr + fan_offset + offsets,
                mask=load_mask,
                other=0,
            ).to(tl.int32)
            acc += values
        if REST_BLOCK > 0:
            # The bytes past the last whole chunk, in equal shares and in the same pass,
            # as a kernel reads a row's scale or mask beside the row. Their sum is
            # stored nowhere (it is never the smallest int64), only kept from being
            # optimized away.
            words = tl.arange(0, REST_BLOCK)
            first = REST_START + pid * rest_words_each + tl.minimum(pid, rest_words_left)
            count = rest_words_each + (pid < rest_words_left).to(tl.int32)
            rest = tl.load(input_words_ptr + first + words, mask=words < count, other=0)
            total = tl.sum(rest.to(tl.int64))
            tl.store(output_ptr, total.to(tl.uint8), mask=total == -(2**63))
        tl.store(output_ptr + offsets, acc.to(tl.uint8), mask=mask)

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


def _tile(fan_in: int) -> tuple[int, int]:
    """Output bytes and warps of a program, by its inputs per output byte.

    No engine launches this kernel, so there is no production choice to follow,
    and autotune's own choice differs between processes: on B200, 3.25 MiB copied
    took 2.79 or 3.53 us by the tile picked. The more inputs, the more bytes a
    program reads one after another, so the smaller its share of the output; the
    size of the buffers does not matter, and a curve over sizes runs one tile.
    Of tiles of 256 to 8192 bytes, on B200, for 1 to 32 inputs and outputs of
    8 KiB to 256 MiB, this one is at most 18% slower than the fastest.
    """
    if fan_in <= 3:
        return 4096, 8
    return (1024, 4) if fan_in <= 8 else (512, 4)


def _fan_in(input_size_bytes: int, output_size_bytes: int) -> int:
    """Whole output-sized chunks of the input; an input shorter than the output is one."""
    return max(input_size_bytes // output_size_bytes, 1 if input_size_bytes else 0)


def _requires_int64_offsets(input_size_bytes: int, output_size_bytes: int) -> bool:
    """Whether the launched buffers cross Triton's signed-int32 index range."""
    return max(input_size_bytes, output_size_bytes) > _INT32_MAX


@dataclass(frozen=True)
class ElementwiseLaunch:
    """One byte-level launch: ``input_tensor``, read as ``fan_in`` output-sized
    chunks and the rest beside them, into ``output_tensor`` (both uint8), or a zero
    fill without input. It reads and writes the bytes asked for; the rest is read in
    4-byte words, at most 3 bytes more at each of its ends."""

    input_tensor: Any
    input_words: Any
    output_tensor: Any
    input_size_bytes: int
    output_size_bytes: int
    fan_in: int
    use_int64: bool

    @property
    def kernel_name(self) -> str:
        return _FAN_KERNEL_NAME if self.input_size_bytes else _ZERO_KERNEL_NAME

    def run(self) -> None:
        output_size_bytes = self.output_size_bytes

        block_size, num_warps = _tile(self.fan_in)
        grid = (triton.cdiv(output_size_bytes, block_size),)
        if self.input_size_bytes == 0:
            _elementwise_zero_kernel[grid](
                self.output_tensor,
                OUTPUT_SIZE=output_size_bytes,
                USE_INT64=self.use_int64,
                BLOCK_SIZE=block_size,
                num_warps=num_warps,
            )
        else:
            whole = self.fan_in * output_size_bytes
            first_word = whole // 4
            has_rest = whole < self.input_size_bytes
            rest = triton.cdiv(self.input_size_bytes, 4) - first_word if has_rest else 0
            each, left = divmod(rest, grid[0])
            _elementwise_fan_kernel[grid](
                self.input_tensor,
                self.input_words,
                self.output_tensor,
                each,
                left,
                INPUT_SIZE=self.input_size_bytes,
                OUTPUT_SIZE=output_size_bytes,
                FAN_IN=self.fan_in,
                REST_START=first_word,
                REST_BLOCK=triton.next_power_of_2(each + (left > 0)) if rest else 0,
                USE_INT64=self.use_int64,
                BLOCK_SIZE=block_size,
                num_warps=num_warps,
            )


def prepare_elementwise(
    torch: Any, input_size_bytes: int, output_size_bytes: int
) -> ElementwiseLaunch:
    if _TRITON_IMPORT_ERROR is not None:
        raise ProfilerNotImplemented(
            "triton is required for the triton elementwise runner"
        ) from _TRITON_IMPORT_ERROR
    output_tensor = torch.empty(output_size_bytes, dtype=torch.uint8, device="cuda")
    words = triton.cdiv(input_size_bytes or 1, 4)
    input_tensor = torch.empty(4 * words, dtype=torch.uint8, device="cuda")
    return ElementwiseLaunch(
        input_tensor,
        input_tensor.view(torch.int32),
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

        # The first launch compiles the kernel.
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
