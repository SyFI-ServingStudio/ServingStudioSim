"""One-launch vLLM Triton runner for Qwen GDN causal-convolution decode.

The timed callable is exactly vLLM's fused causal-convolution state update.
Allocation, the semantic correctness guard, and operand restoration are setup
work outside CUPTI and energy measurement. Reported FLOPs and bytes are semantic
logical counts, not physical Triton instructions or device traffic.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any

from profiling.db.args import DType
from profiling.profilers.energy import Energy
from profiling.profilers.timer import Timer
from profiling.runners.attention import _gdn_conv_verify as verify
from profiling.runners.attention._gdn_common import (
    conv_state_dim_first,
    conv_state_pool,
    load_required_callable,
    tokens_per_request,
)
from profiling.runners.attention.gdn_causal_conv_decode_torch import (
    _logical_bytes,
    _semantic_flops,
)
from profiling.runners.exceptions import (
    KernelLaunchFailed,
    OOMError,
    ProfilerNotImplemented,
)
from profiling.runners.metrics import ComputeMetrics

_BACKEND = "gdn_causal_conv_decode:vllm_triton"
_CALLABLE_MODULE = "vllm.model_executor.layers.mamba.ops.causal_conv1d"
_CALLABLE_NAME = "causal_conv1d_update"
_KERNEL_NAME = "_causal_conv1d_update_kernel"
# Kernel limit, not a measured set: `_causal_conv1d_update_kernel` has
# KERNEL_WIDTH branches for 2 through 6 only.
_SUPPORTED_KERNEL_SIZES = frozenset(range(2, 7))
_OUTPUT_ATOL = 1e-2
_OUTPUT_RTOL = 1e-2


@dataclass(frozen=True)
class _ValidatedArgs:
    batch_size: int
    channels: int
    kernel_size: int
    dtype: DType
    state_dtype: DType
    weight_dtype: DType


@dataclass(frozen=True)
class _OperandShapes:
    x: tuple[int, int]
    weight: tuple[int, int]
    state_storage: tuple[int, int, int]
    slot_indices: tuple[int]
    output: tuple[int, int]


@dataclass(frozen=True)
class _Operands:
    x: Any
    weight: Any
    state: Any
    slot_indices: Any


def _validate_args(
    batch_size: int,
    channels: int,
    kernel_size: int,
    dtype: DType | str,
    state_dtype: DType | str,
    weight_dtype: DType | str | None = None,
) -> _ValidatedArgs:
    validated = _ValidatedArgs(
        batch_size=int(batch_size),
        channels=int(channels),
        kernel_size=int(kernel_size),
        dtype=DType.from_value(dtype),
        state_dtype=DType.from_value(state_dtype),
        weight_dtype=DType.from_value(dtype if weight_dtype is None else weight_dtype),
    )
    if validated.batch_size <= 0 or validated.channels <= 0:
        raise ValueError(
            "batch_size and channels must be > 0, got "
            f"batch_size={validated.batch_size}, channels={validated.channels}"
        )
    if validated.kernel_size not in _SUPPORTED_KERNEL_SIZES:
        raise ValueError(
            "kernel_size must be supported by the production Triton kernel "
            f"({min(_SUPPORTED_KERNEL_SIZES)}..{max(_SUPPORTED_KERNEL_SIZES)}), "
            f"got {validated.kernel_size}"
        )
    # The conv state follows --mamba-cache-dtype: bf16 by default, fp32 when a
    # deployment sets --mamba-cache-dtype float32 (Kimi-K3.1's recipe).
    if validated.dtype is not DType.BF16 or validated.state_dtype not in (DType.BF16, DType.FP32):
        raise ValueError(
            "vllm_triton gdn_causal_conv_decode requires dtype=bf16 and "
            "state_dtype=bf16 or fp32, got "
            f"{validated.dtype.value} and {validated.state_dtype.value}"
        )
    if validated.weight_dtype not in (DType.BF16, DType.FP32):
        raise ValueError(
            f"{_BACKEND} requires weight_dtype=bf16 or fp32, got {validated.weight_dtype.value}"
        )
    return validated


def _operand_shapes(args: _ValidatedArgs) -> _OperandShapes:
    return _OperandShapes(
        x=(args.batch_size, args.channels),
        weight=(args.channels, args.kernel_size),
        state_storage=(
            args.batch_size + 1,
            args.channels,
            args.kernel_size - 1,
        ),
        slot_indices=(args.batch_size,),
        output=(args.batch_size, args.channels),
    )


def _valid_slot_indices(batch_size: int) -> tuple[int, ...]:
    return tuple(range(1, batch_size + 1))


def _load_fused_callable() -> Any:
    return load_required_callable(
        importlib.import_module,
        backend=_BACKEND,
        module_name=_CALLABLE_MODULE,
        callable_name=_CALLABLE_NAME,
    )


def _build_operands(
    torch: Any, args: _ValidatedArgs, *, device: Any, state_dim_first: bool = False
) -> _Operands:
    shapes = _operand_shapes(args)
    generator = torch.Generator(device=device)
    generator.manual_seed(42)
    activation_dtype = args.dtype.torch()
    x = torch.empty(shapes.x, dtype=activation_dtype, device=device).uniform_(
        -0.25, 0.25, generator=generator
    )
    weight = torch.empty(shapes.weight, dtype=args.weight_dtype.torch(), device=device).uniform_(
        -0.125, 0.125, generator=generator
    )
    state = conv_state_pool(
        torch,
        shapes.state_storage,
        dtype=args.state_dtype.torch(),
        device=device,
        dim_first=state_dim_first,
    ).uniform_(-0.25, 0.25, generator=generator)
    slot_indices = torch.tensor(
        _valid_slot_indices(args.batch_size), dtype=torch.int32, device=device
    )
    return _Operands(
        x=x.contiguous(),
        weight=weight.contiguous(),
        state=state,
        slot_indices=slot_indices,
    )


def _invoke_fused(fused_callable: Any, operands: _Operands) -> Any:
    return fused_callable(
        operands.x,
        operands.state,
        operands.weight,
        bias=None,
        activation="silu",
        conv_state_indices=operands.slot_indices,
        validate_data=False,
    )


def _shares_storage(torch: Any, left: Any, right: Any) -> bool:
    return (
        left.data_ptr() == right.data_ptr()
        and left.untyped_storage().data_ptr() == right.untyped_storage().data_ptr()
        and left.device == right.device
    )


def _check_correctness(
    torch: Any,
    fused_callable: Any,
    operands: _Operands,
    args: _ValidatedArgs,
    *,
    synchronize: Any | None = None,
) -> None:
    """Check aliasing and semantics from identical operands, then restore them."""
    from profiling.runners.attention.gdn_causal_conv_decode_reference import (
        gdn_causal_conv_decode_reference,
    )

    synchronize = torch.cuda.synchronize if synchronize is None else synchronize
    x_snapshot = operands.x.clone()
    state_snapshot = operands.state.clone()
    weight_snapshot = operands.weight.clone()
    indices_snapshot = operands.slot_indices.clone()
    reference_state = state_snapshot.clone()
    expected_output, expected_state = gdn_causal_conv_decode_reference(
        x_snapshot.clone(),
        weight_snapshot,
        reference_state,
        indices_snapshot,
    )
    try:
        returned = _invoke_fused(fused_callable, operands)
        synchronize()
        if returned is operands.x:
            raise AssertionError("fused output must be a distinct view of x")
        if not _shares_storage(torch, returned, operands.x):
            raise AssertionError("fused output must alias x storage")
        if tuple(returned.shape) != _operand_shapes(args).output:
            raise AssertionError(f"unexpected fused output shape {tuple(returned.shape)}")
        if returned.dtype is not torch.bfloat16:
            raise AssertionError(f"unexpected fused output dtype {returned.dtype}")
        torch.testing.assert_close(
            returned.float(),
            expected_output.float(),
            atol=_OUTPUT_ATOL,
            rtol=_OUTPUT_RTOL,
        )
        if not torch.equal(operands.state, expected_state):
            raise AssertionError("fused updated state must exactly match the reference")
        if torch.equal(operands.state[1:], state_snapshot[1:]):
            raise AssertionError("fused call did not mutate selected state slots")
        if not torch.equal(operands.state[0], state_snapshot[0]):
            raise AssertionError("reserved state slot zero was mutated")
        if not torch.equal(operands.weight, weight_snapshot):
            raise AssertionError("fused call mutated weight")
        if not torch.equal(operands.slot_indices, indices_snapshot):
            raise AssertionError("fused call mutated slot indices")
        if not torch.isfinite(returned).all() or not torch.isfinite(operands.state).all():
            raise AssertionError("fused output and updated state must remain finite")
    finally:
        # The fused callable overwrites x and state. Restore both outside the
        # timed region so subsequent calls begin from bounded valid operands.
        operands.x.copy_(x_snapshot)
        operands.state.copy_(state_snapshot)


def profile_gdn_causal_conv_decode_vllm_triton(
    batch_size: int,
    channels: int,
    kernel_size: int,
    dtype: DType | str,
    state_dtype: DType | str,
    num_tokens: int | None = None,
    weight_dtype: DType | str | None = None,
) -> ComputeMetrics:
    """Profile vLLM's fused causal-convolution decode (or verify, ``num_tokens``)."""
    args = _validate_args(batch_size, channels, kernel_size, dtype, state_dtype, weight_dtype)
    per_request = tokens_per_request(args.batch_size, num_tokens)
    try:
        import torch
    except ImportError as exc:
        raise ProfilerNotImplemented(f"PyTorch is required for {_BACKEND}") from exc

    try:
        fused_callable = _load_fused_callable()
        device = torch.device("cuda", torch.cuda.current_device())
        if per_request == 1:
            operands = _build_operands(
                torch, args, device=device, state_dim_first=conv_state_dim_first()
            )
            _check_correctness(torch, fused_callable, operands, args)

            def kernel() -> Any:
                return _invoke_fused(fused_callable, operands)

        else:
            verify_operands = verify.build_operands(
                torch,
                batch_size=args.batch_size,
                per_request=per_request,
                channels=args.channels,
                kernel_size=args.kernel_size,
                dtype=args.dtype.torch(),
                state_dtype=args.state_dtype.torch(),
                weight_dtype=args.weight_dtype.torch(),
                device=device,
                state_dim_first=conv_state_dim_first(),
            )
            verify.check_correctness(torch, fused_callable, verify_operands)

            def kernel() -> Any:
                return verify.invoke(fused_callable, verify_operands)

        # No reset is included in either measurement region. Every callable is
        # one fused decode: state advances in place and the prior in-place output
        # becomes the next bounded input token. Allocation and the one-time guard
        # remain outside timing and energy measurement.
        time_ms = Timer.cupti(kernel, kernel_name=_KERNEL_NAME)
        energy_j = Energy.perf(kernel, warmup=5, per_iter_time_ms=time_ms)
    except torch.OutOfMemoryError as exc:
        raise OOMError(f"{_BACKEND} ran out of CUDA memory") from exc
    except ProfilerNotImplemented:
        raise
    except Exception as exc:
        raise KernelLaunchFailed(f"{_BACKEND} failed: {exc}") from exc

    flops = _semantic_flops(
        batch_size=args.batch_size,
        channels=args.channels,
        kernel_size=args.kernel_size,
        per_request=per_request,
    )
    logical_bytes = _logical_bytes(
        batch_size=args.batch_size,
        channels=args.channels,
        kernel_size=args.kernel_size,
        dtype=args.dtype,
        state_dtype=args.state_dtype,
        weight_dtype=args.weight_dtype,
        per_request=per_request,
    )
    elapsed_s = time_ms / 1000.0
    return ComputeMetrics(
        time_ms=float(time_ms),
        energy_j=float(energy_j),
        tflops=flops / elapsed_s / 1e12 if time_ms > 0.0 else 0.0,
        memory_bandwidth_gbps=(logical_bytes / elapsed_s / 1e9 if time_ms > 0.0 else 0.0),
    )
