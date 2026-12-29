"""FlashInfer runner for the GDN prefill chunked delta rule.

This file is L1a-only: it allocates tensors, times one kernel, and returns
metrics. DB writes, JIT policy, subprocess selection, and registry routing all
live in L1b.

The measured callable is `flashinfer.gdn_prefill.chunk_gated_delta_rule`, reached
through exactly the operand preparation vLLM performs in
`fi_chunk_gated_delta_rule` (`vllm/model_executor/layers/mamba/gdn/
qwen_gdn_linear_attn.py`): contiguous 3-D q/k/v, `g` passed already exponentiated
in FP32, `beta` in FP32, and an FP32 initial state. `use_qk_l2norm_in_kernel`
stays False because vLLM applies `l2norm_fwd` outside this call — folding it in
would measure a kernel production never launches here.

`cu_seqlens` is int64 and `backend="flashinfer"`, as vLLM passes them. FlashInfer
dispatches by architecture: one CUTLASS `FlatKernel` launch on SM90, one CuTe DSL
`GatedDeltaNetChunkedKernel` persistent launch on SM100 (or several launches if
its context-parallel heuristic fires). CUPTI therefore counts every launch the
call makes; operand construction sits outside the measured window. Reported FLOPs and
bytes are semantic logical counts, not physical CUTLASS instructions or traffic.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any

from profiling.db.args import DType
from profiling.profilers.energy import Energy
from profiling.profilers.timer import Timer
from profiling.runners.attention._gdn_common import (
    exact_int as _exact_int,
)
from profiling.runners.attention._gdn_common import load_required_callable
from profiling.runners.exceptions import (
    KernelLaunchFailed,
    OOMError,
    ProfilerNotImplemented,
)
from profiling.runners.metrics import ComputeMetrics

_BACKEND = "gdn_chunk_delta_rule:flashinfer"
_CALLABLE_MODULE = "flashinfer.gdn_prefill"
_CALLABLE_NAME = "chunk_gated_delta_rule"
# FlashInfer chooses its own chunk width internally; this constant only sizes
# the semantic FLOP estimate below, never the launch.
_SEMANTIC_CHUNK = 64
# vLLM v0.36.0 `_FI_GDN_PREFILL_CP_MIN_TOKENS`.
_CP_MIN_TOKENS = 8192


@dataclass(frozen=True)
class _Args:
    num_tokens: int
    max_sequence_length: int
    num_key_heads: int
    num_heads: int
    key_head_dim: int
    value_head_dim: int
    dtype: DType


def _validate_args(
    num_tokens: int,
    max_sequence_length: int,
    num_key_heads: int,
    num_heads: int,
    key_head_dim: int,
    value_head_dim: int,
    dtype: DType | str,
) -> _Args:
    args = _Args(
        num_tokens=_exact_int("num_tokens", num_tokens),
        max_sequence_length=_exact_int("max_sequence_length", max_sequence_length),
        num_key_heads=_exact_int("num_key_heads", num_key_heads),
        num_heads=_exact_int("num_heads", num_heads),
        key_head_dim=_exact_int("key_head_dim", key_head_dim),
        value_head_dim=_exact_int("value_head_dim", value_head_dim),
        dtype=DType(dtype) if not isinstance(dtype, DType) else dtype,
    )
    if args.max_sequence_length < 1 or args.num_tokens < args.max_sequence_length:
        raise ValueError("num_tokens must be >= max_sequence_length >= 1")
    if args.num_heads % args.num_key_heads != 0:
        raise ValueError("num_heads must be a multiple of num_key_heads")
    if args.dtype is not DType.BF16:
        raise ProfilerNotImplemented(f"{_BACKEND} supports bf16 only, got {args.dtype}")
    return args


def _canonical_sequence_boundaries(
    num_tokens: int, max_sequence_length: int
) -> list[int]:
    """`num_tokens // max` full-length sequences, then the remainder.

    This is the realization chunked prefill produces, not a modelling
    convenience: vLLM fills its token budget with whole chunks and leaves one
    short tail, so a capture iteration of 8185 tokens arrives as 8163 + 22. A
    *balanced* partition of the same two numbers would halve the sequential
    inter-chunk critical path and under-measure the kernel by ~2x, which is why
    the second axis is a length rather than a sequence count.
    """
    full_count, remainder = divmod(num_tokens, max_sequence_length)
    lengths = [max_sequence_length] * full_count
    if remainder:
        lengths.append(remainder)
    boundaries = [0]
    for length in lengths:
        boundaries.append(boundaries[-1] + length)
    return boundaries


def profile_gdn_chunk_delta_rule_flashinfer(
    num_tokens: int,
    max_sequence_length: int,
    num_key_heads: int,
    num_heads: int,
    key_head_dim: int,
    value_head_dim: int,
    dtype: DType | str,
) -> ComputeMetrics:
    """The call with separate initial states and final states."""
    args = _validate_args(
        num_tokens,
        max_sequence_length,
        num_key_heads,
        num_heads,
        key_head_dim,
        value_head_dim,
        dtype,
    )
    return _profile(args, state_pool=False)


def profile_gdn_chunk_delta_rule_flashinfer_state_pool(
    num_tokens: int,
    max_sequence_length: int,
    num_key_heads: int,
    num_heads: int,
    key_head_dim: int,
    value_head_dim: int,
    dtype: DType | str,
) -> ComputeMetrics:
    """The call of vLLM v0.36.0: states are read and written in the pool by index."""
    args = _validate_args(
        num_tokens,
        max_sequence_length,
        num_key_heads,
        num_heads,
        key_head_dim,
        value_head_dim,
        dtype,
    )
    return _profile(args, state_pool=True)


def _state_pool_arguments(torch: Any, args: _Args, states: Any) -> dict[str, Any]:
    """``_forward_flashinfer_prefill``'s arguments beside the operands. ``states`` has one
    row per sequence, all continuing. The context-parallel route is only allowed from
    ``_CP_MIN_TOKENS`` tokens on, with fewer (sequence, head) tiles than SMs; it takes no
    separate write rows."""
    sms = torch.cuda.get_device_properties(states.device).multi_processor_count
    cp = args.num_tokens >= _CP_MIN_TOKENS and states.shape[0] * args.num_heads < sms
    rows = torch.arange(states.shape[0], dtype=torch.int32, device=states.device)
    output = torch.empty(
        args.num_tokens, args.num_heads, args.value_head_dim, dtype=torch.bfloat16, device=states.device
    )
    return {
        "output": output,
        "output_state": states,
        "state_indices": rows,
        "output_state_indices": None if cp else rows,
        "use_cp": "auto" if cp else False,
    }


def _profile(args: _Args, *, state_pool: bool) -> ComputeMetrics:
    try:
        import torch
    except ImportError as exc:
        raise ProfilerNotImplemented(f"PyTorch is required for {_BACKEND}") from exc

    try:
        fused_callable = load_required_callable(
            importlib.import_module,
            backend=_BACKEND,
            module_name=_CALLABLE_MODULE,
            callable_name=_CALLABLE_NAME,
            missing_message=(
                f"{_BACKEND} requires {_CALLABLE_MODULE}.{_CALLABLE_NAME}; "
                "install FlashInfer with GDN prefill support"
            ),
        )
        device = torch.device("cuda", torch.cuda.current_device())

        query = torch.randn(
            args.num_tokens, args.num_key_heads, args.key_head_dim,
            dtype=torch.bfloat16, device=device,
        )
        key = torch.randn(
            args.num_tokens, args.num_key_heads, args.key_head_dim,
            dtype=torch.bfloat16, device=device,
        )
        value = torch.randn(
            args.num_tokens, args.num_heads, args.value_head_dim,
            dtype=torch.bfloat16, device=device,
        )
        # vLLM hands FlashInfer `exp(g)` and `beta`, both already FP32; the decay
        # must be in (0, 1] or the recurrent scan diverges over a long chunk.
        decay = torch.rand(
            args.num_tokens, args.num_heads, dtype=torch.float32, device=device
        )
        beta = torch.rand(
            args.num_tokens, args.num_heads, dtype=torch.float32, device=device
        )
        boundaries = _canonical_sequence_boundaries(
            args.num_tokens, args.max_sequence_length
        )
        initial_state = torch.zeros(
            len(boundaries) - 1, args.num_heads, args.key_head_dim, args.value_head_dim,
            dtype=torch.float32, device=device,
        )
        cu_seqlens = torch.tensor(boundaries, dtype=torch.int64, device=device)

        extra = _state_pool_arguments(torch, args, initial_state) if state_pool else {}

        def kernel() -> Any:
            return fused_callable(
                q=query,
                k=key,
                v=value,
                g=decay,
                beta=beta,
                initial_state=initial_state,
                output_final_state=True,
                cu_seqlens=cu_seqlens,
                backend="flashinfer",
                **extra,
            )

        # Without a state pool `initial_state` is read-only. With one, each call starts
        # from the last call's states; the decay keeps them bounded and the time does not
        # depend on their values. Neither needs a reset between launches.
        time_ms = Timer.cupti(kernel, warmup=5, kernel_name=None)
        energy_j = Energy.perf(kernel, warmup=5, per_iter_time_ms=time_ms)
    except torch.OutOfMemoryError as exc:
        raise OOMError(f"{_BACKEND} ran out of CUDA memory") from exc
    except ProfilerNotImplemented:
        raise
    except Exception as exc:
        raise KernelLaunchFailed(f"{_BACKEND} failed: {exc}") from exc

    flops = _semantic_flops(args)
    logical_bytes = _logical_bytes(args)
    return ComputeMetrics(
        time_ms=float(time_ms),
        tflops=float(flops / (time_ms / 1000.0) / 1e12) if time_ms > 0 else 0.0,
        memory_bandwidth_gbps=(
            float(logical_bytes / (time_ms / 1000.0) / 1e9) if time_ms > 0 else 0.0
        ),
        energy_j=float(energy_j),
    )


def _semantic_flops(args: _Args) -> float:
    """Logical MACs×2 of the chunked delta rule, at the canonical chunk width.

    Per token the recurrence touches the whole `key_head_dim × value_head_dim`
    state twice (scan-in and read-out); the intra-chunk terms (K·Kᵀ, the
    triangular solve, and the attention-like output) each scale with the chunk
    width rather than the sequence, which is exactly why chunking exists.
    """
    tokens = float(args.num_tokens)
    state = 2.0 * args.key_head_dim * args.value_head_dim * args.num_heads
    intra = 2.0 * _SEMANTIC_CHUNK * (
        args.num_key_heads * args.key_head_dim + args.num_heads * args.value_head_dim
    )
    return tokens * 2.0 * (state + intra)


def _logical_bytes(args: _Args) -> float:
    """Minimum traffic the operation implies: operands in, output and state out."""
    qk = 2.0 * args.num_tokens * args.num_key_heads * args.key_head_dim * 2
    value_and_output = 2.0 * args.num_tokens * args.num_heads * args.value_head_dim * 2
    gates = 2.0 * args.num_tokens * args.num_heads * 4
    sequence_count = -(-args.num_tokens // args.max_sequence_length)
    states = (
        2.0
        * sequence_count
        * args.num_heads
        * args.key_head_dim
        * args.value_head_dim
        * 4
    )
    return qk + value_and_output + gates + states
