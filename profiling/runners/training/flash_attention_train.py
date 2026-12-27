"""Profile training attention forward and backward through PyTorch's cuDNN SDPA backend.

Forward: ``scaled_dot_product_attention`` under ``sdpa_kernel(CUDNN_ATTENTION)`` on inputs
that require grad, so cuDNN also writes the fp32 logsumexp the backward reads. Backward:
``torch.autograd.grad`` of that output, which runs
``aten._scaled_dot_product_cudnn_attention_backward``. Transformer Engine's
``DotProductAttention`` on Blackwell runs the same cuDNN fused-attention graphs.
"""

from __future__ import annotations

from profiling.db.args import DType
from profiling.profilers.energy import Energy
from profiling.profilers.timer import Timer
from profiling.runners.exceptions import KernelLaunchFailed, OOMError, ProfilerNotImplemented
from profiling.runners.metrics import ComputeMetrics

_DTYPES = frozenset({DType.BF16, DType.FP16})
# Rows of sequence 0 checked against a CPU reference. Under a causal mask the first rows
# depend only on the first keys, so the truncated problem has the same answer.
_CHECK_ROWS = 128


def validate_args(
    num_sequences, sequence_length, num_qo_heads, num_kv_heads, head_dim, causal, dtype
) -> DType:
    for name, value in (
        ("num_sequences", num_sequences),
        ("sequence_length", sequence_length),
        ("num_qo_heads", num_qo_heads),
        ("num_kv_heads", num_kv_heads),
        ("head_dim", head_dim),
    ):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer, got {value!r}")
    if num_qo_heads % num_kv_heads:
        raise ValueError("num_qo_heads must be a multiple of num_kv_heads")
    if type(causal) is not bool:
        raise ValueError("causal must be a bool")
    element_type = DType.from_value(dtype)
    if element_type not in _DTYPES:
        raise ProfilerNotImplemented(f"cuDNN SDPA supports bf16 and fp16, got {element_type.value}")
    return element_type


def forward_flops(num_sequences, sequence_length, num_qo_heads, head_dim, causal) -> float:
    flops = 4.0 * num_sequences * num_qo_heads * sequence_length * sequence_length * head_dim
    return flops / 2 if causal else flops


def _prepare(
    torch, num_sequences, sequence_length, num_qo_heads, num_kv_heads, head_dim, element_type
):
    device = torch.device("cuda", torch.cuda.current_device())
    generator = torch.Generator(device=device).manual_seed(67)
    torch_dtype = element_type.torch()

    def tensor(heads):
        shape = (num_sequences, heads, sequence_length, head_dim)
        return torch.randn(
            shape, dtype=torch_dtype, device=device, generator=generator
        ).requires_grad_(True)

    return tensor(num_qo_heads), tensor(num_kv_heads), tensor(num_kv_heads)


def _attention(torch, query, key, value, causal):
    from torch.nn.attention import SDPBackend, sdpa_kernel

    grouped = query.shape[1] != key.shape[1]
    with sdpa_kernel([SDPBackend.CUDNN_ATTENTION]):
        return torch.nn.functional.scaled_dot_product_attention(
            query, key, value, is_causal=causal, enable_gqa=grouped
        )


def _reference(torch, query, key, value, output_grad, causal):
    """fp32 CPU attention on sequence 0's leading rows, with dq: the independent oracle."""
    rows = query.shape[2] if not causal else min(query.shape[2], _CHECK_ROWS)
    group = query.shape[1] // key.shape[1]
    query = query[0, :, :rows].detach().cpu().float().requires_grad_(True)
    key = key[0, :, :rows].detach().cpu().float().repeat_interleave(group, dim=0)
    value = value[0, :, :rows].detach().cpu().float().repeat_interleave(group, dim=0)
    scores = query @ key.transpose(-1, -2) / query.shape[-1] ** 0.5
    if causal:
        mask = torch.ones(rows, rows, dtype=torch.bool).triu(1)
        scores = scores.masked_fill(mask, float("-inf"))
    output = scores.softmax(dim=-1) @ value
    output.backward(output_grad[0, :, :rows].cpu().float())
    return rows, output.detach(), query.grad


def _check(torch, query, key, value, output, output_grad, query_grad, causal):
    if not causal and query.shape[2] > 4 * _CHECK_ROWS:
        return  # the full-row CPU reference would be too large; causal shapes are checked
    rows, expected_output, expected_query_grad = _reference(
        torch, query, key, value, output_grad, causal
    )
    torch.testing.assert_close(
        output[0, :, :rows].cpu().float(), expected_output, atol=0.02, rtol=0.02
    )
    if query_grad is not None:
        torch.testing.assert_close(
            query_grad[0, :, :rows].cpu().float(), expected_query_grad, atol=0.05, rtol=0.05
        )


def _metrics(time_ms, flops, energy_j) -> ComputeMetrics:
    seconds = time_ms / 1000.0
    return ComputeMetrics(
        time_ms=float(time_ms),
        tflops=float(flops / seconds / 1e12 if seconds else 0.0),
        memory_bandwidth_gbps=0.0,
        energy_j=float(energy_j),
    )


def profile_flash_attention_train_forward_torch_sdpa_cudnn(
    num_sequences, sequence_length, num_qo_heads, num_kv_heads, head_dim, causal, dtype
) -> ComputeMetrics:
    backend = "flash_attention_train_forward:torch_sdpa_cudnn"
    element_type = validate_args(
        num_sequences, sequence_length, num_qo_heads, num_kv_heads, head_dim, causal, dtype
    )
    try:
        import torch
    except ImportError as exc:
        raise ProfilerNotImplemented(f"{backend} requires Torch") from exc
    try:
        query, key, value = _prepare(
            torch,
            num_sequences,
            sequence_length,
            num_qo_heads,
            num_kv_heads,
            head_dim,
            element_type,
        )

        def kernel():
            return _attention(torch, query, key, value, causal)

        output = kernel()
        torch.cuda.synchronize()
        _check(torch, query, key, value, output, torch.zeros_like(output), None, causal)
        del output
        time_ms = Timer.cupti(kernel, warmup=3, kernel_name=None)
        energy_j = Energy.perf(kernel, warmup=3, per_iter_time_ms=time_ms)
    except torch.OutOfMemoryError as exc:
        raise OOMError(f"{backend} ran out of CUDA memory") from exc
    except (ProfilerNotImplemented, AssertionError):
        raise
    except Exception as exc:
        raise KernelLaunchFailed(f"{backend} failed: {exc}") from exc
    flops = forward_flops(num_sequences, sequence_length, num_qo_heads, head_dim, causal)
    return _metrics(time_ms, flops, energy_j)


def profile_flash_attention_train_backward_torch_sdpa_cudnn(
    num_sequences, sequence_length, num_qo_heads, num_kv_heads, head_dim, causal, dtype
) -> ComputeMetrics:
    backend = "flash_attention_train_backward:torch_sdpa_cudnn"
    element_type = validate_args(
        num_sequences, sequence_length, num_qo_heads, num_kv_heads, head_dim, causal, dtype
    )
    try:
        import torch
    except ImportError as exc:
        raise ProfilerNotImplemented(f"{backend} requires Torch") from exc
    try:
        query, key, value = _prepare(
            torch,
            num_sequences,
            sequence_length,
            num_qo_heads,
            num_kv_heads,
            head_dim,
            element_type,
        )
        output = _attention(torch, query, key, value, causal)
        generator = torch.Generator(device=query.device).manual_seed(71)
        output_grad = torch.randn(
            output.shape, dtype=output.dtype, device=output.device, generator=generator
        )

        def kernel():
            return torch.autograd.grad(output, (query, key, value), output_grad, retain_graph=True)

        query_grad, _, _ = kernel()
        torch.cuda.synchronize()
        _check(torch, query, key, value, output, output_grad, query_grad, causal)
        del query_grad
        time_ms = Timer.cupti(kernel, warmup=3, kernel_name=None)
        energy_j = Energy.perf(kernel, warmup=3, per_iter_time_ms=time_ms)
    except torch.OutOfMemoryError as exc:
        raise OOMError(f"{backend} ran out of CUDA memory") from exc
    except (ProfilerNotImplemented, AssertionError):
        raise
    except Exception as exc:
        raise KernelLaunchFailed(f"{backend} failed: {exc}") from exc
    flops = 2.5 * forward_flops(num_sequences, sequence_length, num_qo_heads, head_dim, causal)
    return _metrics(time_ms, flops, energy_j)


__all__ = [
    "profile_flash_attention_train_backward_torch_sdpa_cudnn",
    "profile_flash_attention_train_forward_torch_sdpa_cudnn",
]
