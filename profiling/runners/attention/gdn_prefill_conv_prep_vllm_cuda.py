"""vLLM's one-launch GDN prefill convolution with its output preparation.

``gdn_prefill_conv`` (vLLM v0.36.0) replaces ``causal_conv1d_fn`` +
``fused_post_conv_prep``. The runner calls the same wrapper with the operands of
the layer: a packed varlen batch, dim-first bf16 convolution states read and
written through slot indices, strided gate columns and the decay already
exponentiated. The call is compared with the two PyTorch references before timing.
"""

from __future__ import annotations

from typing import Any

from profiling.db.args import DType
from profiling.profilers.energy import Energy
from profiling.profilers.timer import Timer
from profiling.runners.attention._gdn_common import exact_int, load_required_callable
from profiling.runners.exceptions import KernelLaunchFailed, OOMError, ProfilerNotImplemented
from profiling.runners.metrics import ComputeMetrics

_BACKEND = "gdn_prefill_conv_prep:vllm_cuda"
_MODULE = "vllm.model_executor.layers.mamba.ops.gdn_prefill_conv"
_FILTER = 4
_HEAD_DIM = 128


def sequence_boundaries(num_tokens: int, num_sequences: int) -> list[int]:
    """Offsets of ``num_sequences`` sequences of equal length, up to one token."""
    return [num_tokens * index // num_sequences for index in range(num_sequences + 1)]


def _check_output(torch: Any, actual: tuple[Any, ...], operands: dict[str, Any], old_state: Any) -> None:
    from profiling.runners.attention.gdn_causal_conv_prefill_reference import (
        gdn_causal_conv_prefill_reference,
    )
    from profiling.runners.attention.gdn_prefill_post_conv_reference import (
        gdn_prefill_post_conv_reference,
    )

    # The states start at zero, so a sequence that continues from its state is a fresh one.
    convolved, state = [], old_state
    bounds = operands["boundaries"]
    for index, (start, end) in enumerate(zip(bounds, bounds[1:], strict=False)):
        output, state = gdn_causal_conv_prefill_reference(
            operands["x"][None, start:end],
            operands["weight"],
            state,
            operands["slots"][index : index + 1],
        )
        convolved.append(output[0])
    expected = gdn_prefill_post_conv_reference(
        torch.cat(convolved),
        operands["a"],
        operands["b"],
        operands["A_log"],
        operands["dt_bias"],
        num_qk_heads=operands["num_qk_heads"],
        num_value_heads=operands["num_value_heads"],
        key_head_dim=_HEAD_DIM,
        value_head_dim=_HEAD_DIM,
    )
    tolerances = {"q": 5e-3, "k": 5e-3, "v": 5e-3, "decay": 1e-3, "beta": 1e-3}
    expected = (*expected[:3], expected[3].exp(), expected[4])
    for (name, atol), got, want in zip(tolerances.items(), actual, expected, strict=True):
        torch.testing.assert_close(
            got.float(), want.float(), atol=atol, rtol=2e-2, msg=lambda text, name=name: f"{name}: {text}"
        )
    if not torch.equal(operands["state"], state):
        raise AssertionError(f"{_BACKEND} wrote other convolution states than the reference")


def profile_gdn_prefill_conv_prep_vllm_cuda(
    num_tokens: int,
    num_sequences: int,
    num_qk_heads: int,
    num_value_heads: int,
    head_dim: int,
    dtype: DType | str,
) -> ComputeMetrics:
    """Profile ``gdn_prefill_conv`` as the layer calls it."""
    if not 1 <= exact_int("num_sequences", num_sequences) <= exact_int("num_tokens", num_tokens):
        raise ValueError("num_tokens must be >= num_sequences >= 1")
    if head_dim != _HEAD_DIM or DType.from_value(dtype) is not DType.BF16:
        raise ProfilerNotImplemented(f"{_BACKEND} supports bf16 heads of {_HEAD_DIM} features only")
    try:
        import importlib

        import torch
    except ImportError as exc:
        raise ProfilerNotImplemented(f"PyTorch is required for {_BACKEND}") from exc
    gdn_prefill_conv = load_required_callable(
        importlib.import_module,
        backend=_BACKEND,
        module_name=_MODULE,
        callable_name="gdn_prefill_conv",
    )

    channels = (2 * num_qk_heads + num_value_heads) * head_dim
    try:
        device = torch.device("cuda", torch.cuda.current_device())
        generator = torch.Generator(device=device).manual_seed(0)

        def uniform(*shape: int, scale: float, dtype: Any = torch.bfloat16) -> Any:
            values = torch.rand(shape, device=device, generator=generator) - 0.5
            return (2.0 * scale * values).to(dtype)

        gates = uniform(num_tokens, 2 * num_value_heads, scale=0.5)
        boundaries = sequence_boundaries(num_tokens, num_sequences)
        operands = {
            "x": uniform(num_tokens, channels, scale=1.0),
            "weight": uniform(channels, _FILTER, scale=0.5),
            # Slot 0 is the engine's null slot.
            "state": torch.zeros(
                num_sequences + 1, channels, _FILTER - 1, dtype=torch.bfloat16, device=device
            ),
            "slots": torch.arange(1, num_sequences + 1, dtype=torch.int32, device=device),
            "b": gates[:, :num_value_heads],
            "a": gates[:, num_value_heads:],
            "A_log": uniform(num_value_heads, scale=0.25, dtype=torch.float32),
            "dt_bias": uniform(num_value_heads, scale=0.25, dtype=torch.float32),
            "boundaries": boundaries,
            "num_qk_heads": num_qk_heads,
            "num_value_heads": num_value_heads,
        }
        query_start_loc = torch.tensor(boundaries, dtype=torch.int32, device=device)
        has_initial_state = torch.ones(num_sequences, dtype=torch.bool, device=device)

        def kernel() -> Any:
            return gdn_prefill_conv(
                operands["x"],
                operands["weight"],
                operands["state"],
                query_start_loc,
                operands["slots"],
                has_initial_state,
                operands["a"],
                operands["b"],
                operands["A_log"],
                operands["dt_bias"],
                num_k_heads=num_qk_heads,
                head_dim=head_dim,
                output_g_exp=True,
            )

        old_state = operands["state"].clone()
        _check_output(torch, kernel(), operands, old_state)
        time_ms = Timer.cupti(kernel, warmup=5, kernel_name="gdn_prefill_conv_kernel")
        energy_j = Energy.perf(kernel, warmup=5, per_iter_time_ms=time_ms)
    except torch.OutOfMemoryError as exc:
        raise OOMError(f"{_BACKEND} ran out of CUDA memory") from exc
    except (ProfilerNotImplemented, AssertionError):
        raise
    except Exception as exc:
        raise KernelLaunchFailed(f"{_BACKEND} failed: {exc}") from exc

    logical_bytes = (
        num_tokens * (4 * channels + 12 * num_value_heads)
        + 2 * _FILTER * channels
        + 4 * (_FILTER - 1) * num_sequences * channels
    )
    seconds = time_ms / 1000.0
    return ComputeMetrics(
        time_ms=float(time_ms),
        tflops=0.0,
        memory_bandwidth_gbps=float(logical_bytes / seconds / 1e9) if seconds > 0 else 0.0,
        energy_j=float(energy_j),
    )
