"""Profile the BF16 DSA indexer logits as cuDNN frontend's DSA indexer forward computes them.

Training keeps the indexer in BF16: Megatron-LM's DSA (``experimental_attention_variant/dsa.py``)
scores in BF16/FP32, and its cuDNN DSA backend calls ``cudnn.DSA.indexer_forward_wrapper`` with
``precision="bf16"``, whose kernel computes ``sm_scale · Σ_h relu(q_h · kᵀ) · w_h`` under a causal
mask in one launch (plus a copy when the key count is not a multiple of 4, which the wrapper makes
to return a contiguous tensor). ``ratio=1`` is the uncompressed DSA indexer (DeepSeek V3.2,
GLM-5.x); ``q_causal_offsets`` places the num_queries queries at the tail of the num_keys keys,
the ``single_causal_tail`` span. BF16 keys carry no quantization scale: the ``k_scale_dtype``
field stays fp32 as the model writes it, and no scale is applied.
"""

from __future__ import annotations

from typing import Any

from profiling.db.args import DType
from profiling.profilers.energy import Energy
from profiling.profilers.timer import Timer
from profiling.runners.attention._dsa_causal_tail import reject_queries_per_key
from profiling.runners.attention.dsa_mqa_logits_prefill import _scheduled_work
from profiling.runners.exceptions import KernelLaunchFailed, OOMError, ProfilerNotImplemented
from profiling.runners.metrics import ComputeMetrics

_BACKEND = "dsa_mqa_logits_prefill:cudnn_dsa"
_SPAN_MODE = "single_causal_tail"
# Query rows checked against an fp32 Torch product of the same rows.
_CHECK_ROWS = 4


def validate_args(
    num_queries,
    num_keys,
    num_sequences,
    num_heads,
    head_dim,
    q_dtype,
    k_dtype,
    k_scale_dtype,
    weight_dtype,
    output_dtype,
    span_mode,
    clean_logits,
) -> None:
    if num_queries <= 0 or num_keys <= 0 or num_queries > num_keys:
        raise ValueError(f"need 0 < num_queries <= num_keys, got {num_queries} and {num_keys}")
    if num_sequences != 1:
        raise ValueError(f"{_BACKEND} measures one sequence, got num_sequences={num_sequences}")
    if head_dim != 128:
        raise ProfilerNotImplemented(f"cuDNN's DSA indexer needs head_dim 128, got {head_dim}")
    if num_heads not in (4, 8, 16, 32, 64):
        raise ProfilerNotImplemented(f"cuDNN's DSA indexer needs 4..64 heads, got {num_heads}")
    dtypes = (DType.from_value(q_dtype), DType.from_value(k_dtype))
    if dtypes != (DType.BF16, DType.BF16):
        raise ProfilerNotImplemented(f"{_BACKEND} measures bf16 queries and keys")
    if DType.from_value(k_scale_dtype) is not DType.FP32:
        raise ValueError("k_scale_dtype must be fp32 (unused for bf16 keys)")
    if DType.from_value(weight_dtype) is not DType.FP32:
        raise ProfilerNotImplemented(f"{_BACKEND} measures fp32 head weights")
    if DType.from_value(output_dtype) is not DType.FP32:
        raise ProfilerNotImplemented(f"{_BACKEND} writes fp32 logits")
    if span_mode != _SPAN_MODE:
        raise ValueError(f"{_BACKEND} requires span_mode={_SPAN_MODE!r}, got {span_mode!r}")
    if clean_logits is not False:
        raise ValueError(f"{_BACKEND} requires clean_logits=false")


def _load_indexer_forward() -> Any:
    try:
        from cudnn import DSA
    except ImportError as exc:
        raise ProfilerNotImplemented(f"{_BACKEND} requires nvidia-cudnn-frontend with DSA") from exc
    return DSA.indexer_forward_wrapper


def _check_rows(torch, query, key, weights, scores, first_position) -> None:
    """fp32 Torch logits for the first and last query rows, against the cuDNN result."""
    num_queries = query.shape[1]
    rows = sorted({*range(min(_CHECK_ROWS, num_queries)), num_queries - 1})
    for row in rows:
        position = first_position + row
        visible_keys = key[0, : position + 1, 0].float()
        dot_products = query[0, row].float() @ visible_keys.t()
        expected = (dot_products.relu() * weights[0, row].float()[:, None]).sum(dim=0)
        actual = scores[0, row, : position + 1].float()
        torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.02)
        if position + 1 < key.shape[1] and not torch.isneginf(scores[0, row, position + 1 :]).all():
            raise AssertionError(f"{_BACKEND} did not mask keys after query {row}")


def profile_dsa_mqa_logits_prefill_cudnn_dsa(
    num_queries: int,
    num_keys: int,
    num_sequences: int,
    num_heads: int,
    head_dim: int,
    q_dtype: DType | str,
    k_dtype: DType | str,
    k_scale_dtype: DType | str,
    weight_dtype: DType | str,
    output_dtype: DType | str,
    span_mode: str,
    clean_logits: bool,
    queries_per_key: int | None = None,
) -> ComputeMetrics:
    reject_queries_per_key(_BACKEND, queries_per_key)
    validate_args(
        num_queries,
        num_keys,
        num_sequences,
        num_heads,
        head_dim,
        q_dtype,
        k_dtype,
        k_scale_dtype,
        weight_dtype,
        output_dtype,
        span_mode,
        clean_logits,
    )
    try:
        import torch
    except ImportError as exc:
        raise ProfilerNotImplemented(f"{_BACKEND} requires Torch") from exc
    indexer_forward = _load_indexer_forward()

    try:
        device = torch.device("cuda", torch.cuda.current_device())
        generator = torch.Generator(device=device).manual_seed(73)
        query = torch.randn(
            (1, num_queries, num_heads, head_dim),
            dtype=torch.bfloat16,
            device=device,
            generator=generator,
        )
        key = torch.randn(
            (1, num_keys, 1, head_dim), dtype=torch.bfloat16, device=device, generator=generator
        )
        weights = torch.rand(
            (1, num_queries, num_heads), dtype=torch.float32, device=device, generator=generator
        )
        first_position = num_keys - num_queries
        causal_offsets = torch.tensor([first_position], dtype=torch.int32, device=device)

        def kernel():
            return indexer_forward(
                query, key, weights, ratio=1, q_causal_offsets=causal_offsets, precision="bf16"
            )

        scores = kernel()["scores"]
        torch.cuda.synchronize()
        _check_rows(torch, query, key, weights, scores, first_position)
        del scores
        time_ms = Timer.cupti(kernel, warmup=5, kernel_name=None)
        energy_j = Energy.perf(kernel, warmup=5, per_iter_time_ms=time_ms)
    except torch.OutOfMemoryError as exc:
        raise OOMError(f"{_BACKEND} ran out of CUDA memory") from exc
    except (ProfilerNotImplemented, AssertionError):
        raise
    except Exception as exc:
        raise KernelLaunchFailed(f"{_BACKEND} failed: {exc}") from exc

    # The kind's FLOP and byte conventions (DeepGEMM's tile schedule), with bf16 q and k.
    _sum_w, scheduled_cells, flops = _scheduled_work(
        num_queries=num_queries, num_keys=num_keys, num_heads=num_heads, head_dim=head_dim
    )
    # bf16 queries and keys read once, fp32 weights, two span ints per query, fp32 logits.
    logical_bytes = (
        2 * (num_queries * num_heads + num_keys) * head_dim
        + 4 * num_queries * num_heads
        + 8 * num_queries
        + 4 * scheduled_cells
    )
    seconds = time_ms / 1000.0
    return ComputeMetrics(
        time_ms=float(time_ms),
        tflops=float(flops / seconds / 1e12 if seconds else 0.0),
        memory_bandwidth_gbps=float(logical_bytes / seconds / 1e9 if seconds else 0.0),
        energy_j=float(energy_j),
    )


__all__ = ["profile_dsa_mqa_logits_prefill_cudnn_dsa"]
