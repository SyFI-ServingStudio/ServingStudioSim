"""Profile the DSA sparse MLA backward as cuDNN frontend's native DSA training path runs it.

``cudnn.deepseek_sparse_attention.training.sparse_attention`` (Megatron-LM's cuDNN DSA
backend) saves the forward's output and natural-log logsumexp and, in backward, calls
``sparse_attention_backward_wrapper(q, kv, out, dout, lse, attn_sink, indices, softmax_scale)``.
The runner builds the forward with ``sparse_attention_forward_wrapper`` outside timing, then
times the backward wrapper (dq, dkv and the sink gradient, every launch).
"""

from __future__ import annotations

from typing import Any

from profiling.db.args import DType
from profiling.profilers.energy import Energy
from profiling.profilers.timer import Timer
from profiling.runners.exceptions import KernelLaunchFailed, OOMError, ProfilerNotImplemented
from profiling.runners.metrics import ComputeMetrics

_BACKEND = "dsa_sparse_mla_train_backward:cudnn_dsa"
_HEADS = frozenset({16, 32, 64, 128})
# cuDNN's training adapter pads the top-k to a multiple of 128 with -1 slots
# (cudnn/deepseek_sparse_attention/training.py: _pad_indices); the runner does the same.
_TOPK_MULTIPLE = 128
_CHECK_ROWS = 2


def validate_args(
    num_queries, num_cache_tokens, num_heads, latent_dim, rope_dim, value_dim, selected_k, dtype
) -> int:
    """Return d_qk after checking the shape against cuDNN's native DSA training contract."""
    for name, value in (
        ("num_queries", num_queries),
        ("num_cache_tokens", num_cache_tokens),
        ("selected_k", selected_k),
    ):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer, got {value!r}")
    if DType.from_value(dtype) is not DType.BF16:
        raise ProfilerNotImplemented(f"{_BACKEND} supports bf16")
    if latent_dim != 512 or value_dim != 512 or rope_dim not in (0, 64):
        raise ProfilerNotImplemented(
            f"{_BACKEND} needs latent 512, value 512 and rope 0 or 64, "
            f"got {latent_dim}, {value_dim}, {rope_dim}"
        )
    score_dim = latent_dim + rope_dim
    if num_heads not in _HEADS or (num_heads, score_dim) == (128, 576):
        raise ProfilerNotImplemented(
            f"{_BACKEND} supports H16/H32/H64 at d_qk 512 or 576 and H128 at 512, "
            f"got H{num_heads} d_qk {score_dim}"
        )
    if selected_k > num_cache_tokens:
        raise ValueError("selected_k distinct keys need num_cache_tokens >= selected_k")
    return score_dim


def scattered_indices(torch, num_queries, num_cache_tokens, selected_k, device) -> Any:
    """Distinct keys per row (row offset plus a stride coprime to the sequence length), padded
    with -1 to a multiple of 128 slots as cuDNN's training adapter pads them."""
    import math

    stride = num_cache_tokens // selected_k + 1
    while math.gcd(stride, num_cache_tokens) != 1:
        stride += 1
    rows = torch.arange(num_queries, dtype=torch.int64, device=device) * 7919
    slots = torch.arange(selected_k, dtype=torch.int64, device=device) * stride
    indices = ((rows[:, None] + slots[None, :]) % num_cache_tokens).to(torch.int32)
    padded_k = -(-selected_k // _TOPK_MULTIPLE) * _TOPK_MULTIPLE
    return torch.nn.functional.pad(indices, (0, padded_k - selected_k), value=-1).contiguous()


def reference_query_grad(torch, query, latent, indices, output_grad, scale):
    """fp32 CPU dq for a few rows, from the attention definition: the independent oracle."""
    keys = latent[indices.long()].float()  # [rows, K, d_qk]
    values = keys[..., :512]
    scores = torch.einsum("rhd,rkd->rhk", query.float(), keys) * scale
    probabilities = scores.softmax(dim=-1)
    output = torch.einsum("rhk,rkv->rhv", probabilities, values)
    output_dot = torch.einsum("rhk,rhv,rkv->rhk", probabilities, output_grad.float(), values)
    delta = (output_grad.float() * output).sum(dim=-1, keepdim=True)
    score_grad = output_dot - probabilities * delta
    return torch.einsum("rhk,rkd->rhd", score_grad, keys) * scale


def profile_dsa_sparse_mla_train_backward_cudnn_dsa(
    num_queries: int,
    num_cache_tokens: int,
    num_heads: int,
    latent_dim: int,
    rope_dim: int,
    value_dim: int,
    selected_k: int,
    dtype: DType | str,
) -> ComputeMetrics:
    score_dim = validate_args(
        num_queries, num_cache_tokens, num_heads, latent_dim, rope_dim, value_dim, selected_k, dtype
    )
    try:
        import torch
        from cudnn import DSA
    except ImportError as exc:
        raise ProfilerNotImplemented(f"{_BACKEND} requires Torch and cuDNN frontend DSA") from exc

    scale = score_dim**-0.5
    try:
        device = torch.device("cuda", torch.cuda.current_device())
        generator = torch.Generator(device=device).manual_seed(79)
        query = torch.randn(
            (num_queries, num_heads, score_dim),
            dtype=torch.bfloat16,
            device=device,
            generator=generator,
        )
        latent = torch.randn(
            (num_cache_tokens, score_dim), dtype=torch.bfloat16, device=device, generator=generator
        )
        indices = scattered_indices(torch, num_queries, num_cache_tokens, selected_k, device)
        sink = torch.full((num_heads,), float("-inf"), dtype=torch.float32, device=device)
        forward = DSA.sparse_attention_forward_wrapper(
            query, latent, indices, attn_sink=sink, softmax_scale=scale
        )
        output, logsumexp = forward["out"], forward["lse"]
        output_grad = torch.randn(
            output.shape, dtype=torch.bfloat16, device=device, generator=generator
        )

        def kernel():
            return DSA.sparse_attention_backward_wrapper(
                query,
                latent,
                output,
                output_grad,
                logsumexp,
                sink,
                indices,
                softmax_scale=scale,
            )

        gradients = kernel()
        torch.cuda.synchronize()
        rows = min(num_queries, _CHECK_ROWS)
        expected = reference_query_grad(
            torch,
            query[:rows].cpu(),
            latent.cpu(),
            indices[:rows, :selected_k].cpu(),
            output_grad[:rows].cpu(),
            scale,
        )
        torch.testing.assert_close(
            gradients["dq"][:rows].cpu().float(), expected, atol=0.05, rtol=0.05
        )
        if not torch.isfinite(gradients["dkv"]).all():
            raise AssertionError(f"{_BACKEND} returned a non-finite dkv")
        del gradients
        time_ms = Timer.cupti(kernel, warmup=3, kernel_name=None)
        energy_j = Energy.perf(kernel, warmup=3, per_iter_time_ms=time_ms)
    except torch.OutOfMemoryError as exc:
        raise OOMError(f"{_BACKEND} ran out of CUDA memory") from exc
    except (ProfilerNotImplemented, AssertionError):
        raise
    except Exception as exc:
        raise KernelLaunchFailed(f"{_BACKEND} failed: {exc}") from exc

    # Recompute q·kᵀ, dO·vᵀ, then dq, dk (from dP) and dv (from P): five products per slot.
    slots = num_queries * num_heads * selected_k
    flops = 2 * slots * (score_dim + value_dim + score_dim + score_dim + value_dim)
    seconds = time_ms / 1000.0
    return ComputeMetrics(
        time_ms=float(time_ms),
        tflops=float(flops / seconds / 1e12 if seconds else 0.0),
        memory_bandwidth_gbps=0.0,
        energy_j=float(energy_j),
    )


__all__ = ["profile_dsa_sparse_mla_train_backward_cudnn_dsa"]
