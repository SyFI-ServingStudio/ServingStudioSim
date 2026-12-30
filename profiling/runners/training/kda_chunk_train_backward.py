"""Profile the KDA chunked training backward through cuDNN frontend's native KDA op.

``cudnn.linear_attention.ops.kimi_delta_attention`` is the cuDNN drop-in for FLA's
``chunk_kda`` (``cudnn.fla.kda``) and has an autograd formula running cuDNN's KDA_BWD
graph. The forward runs outside timing with the flags GLM-5.3-Flash's KDA uses
(``use_qk_l2norm_in_kernel=True``, safe gate with ``A_log`` / ``dt_bias``, lower bound -5),
a zero initial state passed in (so its gradient is produced, as under context parallelism)
and the final state returned; the timed closure is ``torch.autograd.grad`` of the output and
final state.
"""

from __future__ import annotations

from profiling.db.args import DType
from profiling.profilers.energy import Energy
from profiling.profilers.timer import Timer
from profiling.runners.exceptions import KernelLaunchFailed, OOMError, ProfilerNotImplemented
from profiling.runners.metrics import ComputeMetrics

_BACKEND = "kda_chunk_train_backward:cudnn_frost"
_DTYPES = frozenset({DType.BF16, DType.FP16})
# FLA's safe-gate lower bound, as vLLM's GLM-5.3-Flash KDA passes it.
_GATE_LOWER_BOUND = -5.0
# Leading tokens of segment 0 whose dq the CPU reference checks: dq_t depends only on the prefix.
_CHECK_TOKENS = 32
_CHECK_HEADS = 2


def validate_args(num_sequences, sequence_length, num_heads, head_dim, dtype) -> DType:
    for name, value in (
        ("num_sequences", num_sequences),
        ("sequence_length", sequence_length),
        ("num_heads", num_heads),
    ):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer, got {value!r}")
    if head_dim not in (64, 128):
        raise ProfilerNotImplemented(
            f"cuDNN's KDA engine serves head_dim 64 or 128, got {head_dim}"
        )
    element_type = DType.from_value(dtype)
    if element_type not in _DTYPES:
        raise ProfilerNotImplemented(f"{_BACKEND} supports bf16 and fp16, got {element_type.value}")
    return element_type


def reference_query_grad(torch, query, key, value, gate, beta, a_log, dt_bias, output_grad):
    """Naive fp32 KDA recurrence with autograd on the CPU: dq of one prefix (heads × tokens)."""
    query = query.float().requires_grad_(True)
    key, value = key.float(), value.float()
    scale = query.shape[-1] ** -0.5
    normalized_query = query / query.norm(dim=-1, keepdim=True).clamp_min(1e-6) * scale
    normalized_key = key / key.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    log_decay = _GATE_LOWER_BOUND * torch.sigmoid(
        a_log.float().exp()[:, None] * (gate.float() + dt_bias.float())
    )
    num_tokens, num_heads, head_dim = query.shape
    state = torch.zeros(num_heads, head_dim, value.shape[-1])
    outputs = []
    for token in range(num_tokens):
        state = state * log_decay[token].exp()[..., None]
        key_token = normalized_key[token]
        correction = value[token] - (key_token[..., None] * state).sum(-2)
        state = (
            state + (beta[token].float()[:, None] * key_token)[..., None] * correction[:, None, :]
        )
        outputs.append((normalized_query[token][..., None] * state).sum(-2))
    torch.stack(outputs).backward(output_grad.float())
    return query.grad


def profile_kda_chunk_train_backward_cudnn_frost(
    num_sequences: int, sequence_length: int, num_heads: int, head_dim: int, dtype: DType | str
) -> ComputeMetrics:
    element_type = validate_args(num_sequences, sequence_length, num_heads, head_dim, dtype)
    try:
        import torch
        from cudnn.linear_attention.ops import kimi_delta_attention
    except ImportError as exc:
        raise ProfilerNotImplemented(f"{_BACKEND} requires Torch and cuDNN frontend KDA") from exc

    total_tokens = num_sequences * sequence_length
    try:
        device = torch.device("cuda", torch.cuda.current_device())
        generator = torch.Generator(device=device).manual_seed(83)
        torch_dtype = element_type.torch()

        def leaf(shape, dtype=torch_dtype, low=None):
            if low is None:
                tensor = torch.randn(shape, dtype=dtype, device=device, generator=generator)
            else:
                tensor = low + (1 - 2 * low) * torch.rand(
                    shape, dtype=dtype, device=device, generator=generator
                )
            return tensor.requires_grad_(True)

        query = leaf((total_tokens, num_heads, head_dim))
        key = leaf((total_tokens, num_heads, head_dim))
        value = leaf((total_tokens, num_heads, head_dim))
        gate = leaf((total_tokens, num_heads, head_dim))
        beta = leaf((total_tokens, num_heads), dtype=torch.float32, low=0.05)
        a_log = torch.zeros(num_heads, dtype=torch.float32, device=device)
        dt_bias = torch.zeros((num_heads, head_dim), dtype=torch.float32, device=device)
        initial_state = torch.zeros(
            (num_sequences, num_heads, head_dim, head_dim), dtype=torch.float32, device=device
        ).requires_grad_(True)
        boundaries = torch.arange(
            0, total_tokens + 1, sequence_length, dtype=torch.int32, device=device
        )
        output, final_state = kimi_delta_attention(
            query,
            key,
            value,
            gate,
            beta,
            boundaries,
            initial_state=initial_state,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
            safe_gate=True,
            gate_lower_bound=_GATE_LOWER_BOUND,
            a_log=a_log,
            dt_bias=dt_bias,
        )
        output_grad = torch.randn(
            output.shape, dtype=output.dtype, device=device, generator=generator
        )
        final_state_grad = (
            torch.randn(
                final_state.shape, dtype=final_state.dtype, device=device, generator=generator
            )
            * 0.01
        )
        inputs = (query, key, value, gate, beta, initial_state)

        def kernel():
            return torch.autograd.grad(
                (output, final_state), inputs, (output_grad, final_state_grad), retain_graph=True
            )

        gradients = kernel()
        torch.cuda.synchronize()
        tokens = min(_CHECK_TOKENS, sequence_length)
        heads = min(_CHECK_HEADS, num_heads)
        expected = reference_query_grad(
            torch,
            *(tensor[:tokens, :heads].detach().cpu() for tensor in (query, key, value, gate, beta)),
            a_log[:heads].cpu(),
            dt_bias[:heads].cpu(),
            output_grad[:tokens, :heads].cpu(),
        )
        # dq of the prefix does not depend on later tokens, later segments or the state gradient.
        torch.testing.assert_close(
            gradients[0][:tokens, :heads].cpu().float(), expected, atol=0.03, rtol=0.05
        )
        del gradients
        time_ms = Timer.cupti(kernel, warmup=3, kernel_name=None)
        energy_j = Energy.perf(kernel, warmup=3, per_iter_time_ms=time_ms)
    except torch.OutOfMemoryError as exc:
        raise OOMError(f"{_BACKEND} ran out of CUDA memory") from exc
    except (ProfilerNotImplemented, AssertionError):
        raise
    except Exception as exc:
        raise KernelLaunchFailed(f"{_BACKEND} failed: {exc}") from exc

    return ComputeMetrics(
        time_ms=float(time_ms), tflops=0.0, memory_bandwidth_gbps=0.0, energy_j=float(energy_j)
    )


__all__ = ["profile_kda_chunk_train_backward_cudnn_frost"]
