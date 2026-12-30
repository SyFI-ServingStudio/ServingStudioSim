"""Profile DeepGEMM paged decode MQA logits on request-contiguous, max-ragged pages.

The layout keeps each request's pages contiguous with the allocator's 576-byte
page alignment, and request b holds max(1, context_len - b) keys. Every launch
of the public call is counted.
"""

from dataclasses import dataclass
from typing import Any

from profiling.profilers.energy import Energy
from profiling.profilers.timer import Timer
from profiling.runners.attention.dsa_paged_mqa_logits_decode import (
    _HEAD_WEIGHT_STD,
    _OPERAND_SEED,
    _check_deepgemm_launch_bounds,
    _fill_random_pages,
    _key_passes,
    _random_fp8,
)
from profiling.runners.exceptions import KernelLaunchFailed, OOMError, ProfilerNotImplemented
from profiling.runners.metrics import ComputeMetrics

_BACKEND = "dsa_paged_mqa_logits_decode:deepgemm_fp8"
_STORAGE_IDENTITY = (
    "fp8_e4m3",
    "fp8_e4m3",
    "fp32",
    "fp32",
    "fp32",
    "max_ragged",
    "request_contiguous",
    "fp8_e4m3_ue8m0",
    False,
)
_PAGE_ALIGNMENT = 576


@dataclass(frozen=True)
class _Operands:
    q: Any
    cache: Any
    weights: Any
    context_lens: Any
    block_table: Any
    key_view: Any
    scale_view: Any
    page_stride_bytes: int


def _round_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def _max_ragged_context_lengths(batch_size: int, context_len: int) -> tuple[int, ...]:
    """Keep the largest possible distinct positive lengths under ``context_len``."""
    return tuple(max(1, context_len - request_index) for request_index in range(batch_size))


def _validate_args(
    batch_size: int,
    context_len: int,
    next_n: int,
    max_model_len: int,
    num_heads: int,
    head_dim: int,
    block_size: int,
    q_dtype: object,
    cache_dtype: object,
    scale_dtype: object,
    weight_dtype: object,
    output_dtype: object,
    context_mode: str,
    page_mapping: str,
    cache_format: str,
    clean_logits: bool,
) -> tuple[int, ...]:
    # Operands, reference and accounting are parametric in these; DeepGEMM's
    # per-arch launch bounds are checked against the device.
    for name, value in (
        ("next_n", next_n),
        ("num_heads", num_heads),
        ("head_dim", head_dim),
        ("block_size", block_size),
    ):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive int")
    storage_identity = (
        str(q_dtype),
        str(cache_dtype),
        str(scale_dtype),
        str(weight_dtype),
        str(output_dtype),
        context_mode,
        page_mapping,
        cache_format,
        clean_logits,
    )
    if storage_identity != _STORAGE_IDENTITY:
        raise ProfilerNotImplemented(f"{_BACKEND} supports storage identity {_STORAGE_IDENTITY}")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive int")
    if type(context_len) is not int or context_len < 1:
        raise ValueError("context_len must be a positive int")
    if type(max_model_len) is not int or max_model_len < context_len:
        raise ValueError("max_model_len must be an int >= context_len")
    return _max_ragged_context_lengths(batch_size, context_len)


def _allocate_aligned_cache(
    torch: Any,
    *,
    num_blocks: int,
    block_size: int,
    head_dim: int,
    device: Any,
) -> tuple[Any, Any, Any, int]:
    """Allocate vLLM's page-planar cache with its padded block stride.

    The public tensor keeps the conventional ``[..., head_dim + 4]`` shape,
    but DeepGEMM interprets each page as all FP8 key bytes followed by all FP32
    scale bytes.  The allocator's 576-byte alignment only adds tail padding
    between pages; it does not change that within-page layout.
    """
    page_bytes = block_size * (head_dim + 4)
    page_stride_bytes = _round_up(page_bytes, _PAGE_ALIGNMENT)
    backing = torch.empty(num_blocks * page_stride_bytes, dtype=torch.uint8, device=device)
    pages = torch.as_strided(
        backing,
        size=(num_blocks, page_stride_bytes),
        stride=(page_stride_bytes, 1),
    )
    cache = torch.as_strided(
        backing,
        size=(num_blocks, block_size, 1, head_dim + 4),
        stride=(page_stride_bytes, head_dim + 4, head_dim + 4, 1),
    )
    key_bytes = block_size * head_dim
    key_view = (
        pages[:, :key_bytes].reshape(num_blocks, block_size, 1, head_dim).view(torch.float8_e4m3fn)
    )
    scale_view = (
        pages[:, key_bytes:page_bytes]
        .reshape(num_blocks, block_size, 1, 4)
        .view(torch.float32)
        .squeeze(-1)
    )
    return cache, key_view, scale_view, page_stride_bytes


def _build_operands(
    torch: Any,
    *,
    context_lengths: tuple[int, ...],
    next_n: int,
    num_heads: int,
    head_dim: int,
    block_size: int,
    device: Any,
) -> _Operands:
    batch_size = len(context_lengths)
    pages_per_request = tuple((length + block_size - 1) // block_size for length in context_lengths)
    max_pages = max(pages_per_request)
    num_blocks = sum(pages_per_request)
    block_table = torch.full((batch_size, max_pages), -1, dtype=torch.int32, device=device)
    next_block = 0
    for request_index, page_count in enumerate(pages_per_request):
        block_table[request_index, :page_count] = torch.arange(
            next_block, next_block + page_count, dtype=torch.int32, device=device
        )
        next_block += page_count

    cache, key_view, scale_view, page_stride_bytes = _allocate_aligned_cache(
        torch,
        num_blocks=num_blocks,
        block_size=block_size,
        head_dim=head_dim,
        device=device,
    )
    # Seeded random values, as the uniform-layout runner (no repeated logits).
    generator = torch.Generator(device=device).manual_seed(_OPERAND_SEED)
    q = _random_fp8(
        torch, (batch_size, next_n, num_heads, head_dim), generator=generator, device=device
    )
    weights = _HEAD_WEIGHT_STD * torch.randn(
        (batch_size * next_n, num_heads), generator=generator, device=device
    )
    _fill_random_pages(torch, key_view, scale_view, generator=generator)
    # Every next_n row of a request sees the request's context, as in the
    # uniform-layout runner.
    context_lens = (
        torch.tensor(context_lengths, dtype=torch.int32, device=device)
        .unsqueeze(1)
        .expand(batch_size, next_n)
        .contiguous()
    )
    return _Operands(
        q=q,
        cache=cache,
        weights=weights,
        context_lens=context_lens,
        block_table=block_table,
        key_view=key_view,
        scale_view=scale_view,
        page_stride_bytes=page_stride_bytes,
    )


def _launch(public_op: Any, operands: _Operands, schedule_metadata: Any, max_model_len: int) -> Any:
    return public_op(
        (operands.q, None),
        operands.cache,
        operands.weights,
        operands.context_lens,
        operands.block_table,
        schedule_metadata,
        max_model_len,
    )


# Largest error of a sampled logit, relative to the sum of its terms' sizes.
_CHECK_TOLERANCE = 2e-4


def _expected_logits_row(torch: Any, operands: _Operands, request_index: int) -> tuple[Any, Any]:
    """Torch logits of the request's first next_n row, and the sum of their terms' sizes."""
    _batch, next_n, _heads, head_dim = operands.q.shape
    block_size = operands.key_view.shape[1]
    context_len = int(operands.context_lens[request_index, 0].item())
    page_count = (context_len + block_size - 1) // block_size
    blocks = operands.block_table[request_index, :page_count].long()
    keys = operands.key_view.index_select(0, blocks).reshape(-1, head_dim)[:context_len].float()
    scales = operands.scale_view.index_select(0, blocks).reshape(-1)[:context_len]
    per_head = operands.q[request_index, 0].float() @ keys.T
    weights = operands.weights[request_index * next_n, :, None]
    terms = per_head.relu() * weights
    return terms.sum(dim=0) * scales, terms.abs().sum(dim=0) * scales


def _check_output(torch: Any, actual: Any, operands: _Operands, max_model_len: int) -> None:
    batch_size, next_n = operands.q.shape[:2]
    if actual.dtype != torch.float32 or actual.shape != (batch_size * next_n, max_model_len):
        raise KernelLaunchFailed(f"{_BACKEND} returned the wrong output shape or dtype")
    sampled_requests = sorted({0, batch_size // 2, batch_size - 1})
    for request_index in sampled_requests:
        expected, term_sizes = _expected_logits_row(torch, operands, request_index)
        context_len = expected.numel()
        sampled_columns = sorted({0, context_len // 2, context_len - 1})
        columns = torch.tensor(sampled_columns, dtype=torch.int64, device=actual.device)
        # The head weights have both signs, so a logit can be far smaller than the
        # terms it sums; the rounding error follows the terms.
        got = actual[request_index * next_n].index_select(0, columns)
        error = (got - expected.index_select(0, columns)).abs()
        error /= term_sizes.index_select(0, columns).clamp_min(1e-30)
        if not bool((error <= _CHECK_TOLERANCE).all()):
            worst = error.max().item()
            raise KernelLaunchFailed(f"{_BACKEND} is off by {worst:.1e} of the summed terms")


def _logical_bytes(
    context_lengths: tuple[int, ...],
    context_len: int,
    next_n: int,
    num_heads: int,
    head_dim: int,
    block_size: int,
) -> int:
    """Queries, weights, whole key pages once per pass over them, the block
    table, context lengths and logits."""
    rows = len(context_lengths) * next_n
    keys = sum(_round_up(length, block_size) for length in context_lengths)
    return (
        rows * num_heads * head_dim
        + rows * num_heads * 4
        + keys * (head_dim + 4) * _key_passes(next_n, num_heads)
        + len(context_lengths) * ((context_len + block_size - 1) // block_size) * 4
        + rows * 4
        + next_n * keys * 4
    )


def moved_bytes(**args: Any) -> int:
    """The bytes a stored row's call moves, from its args alone."""
    return _logical_bytes(
        _validate_args(**args),
        args["context_len"],
        args["next_n"],
        args["num_heads"],
        args["head_dim"],
        args["block_size"],
    )


def profile_contiguous_deepgemm_fp8(
    batch_size: int,
    context_len: int,
    next_n: int,
    max_model_len: int,
    num_heads: int,
    head_dim: int,
    block_size: int,
    q_dtype: object,
    cache_dtype: object,
    scale_dtype: object,
    weight_dtype: object,
    output_dtype: object,
    context_mode: str,
    page_mapping: str,
    cache_format: str,
    clean_logits: bool,
) -> ComputeMetrics:
    context_lengths = _validate_args(
        batch_size,
        context_len,
        next_n,
        max_model_len,
        num_heads,
        head_dim,
        block_size,
        q_dtype,
        cache_dtype,
        scale_dtype,
        weight_dtype,
        output_dtype,
        context_mode,
        page_mapping,
        cache_format,
        clean_logits,
    )
    try:
        import torch
        from vllm.utils.deep_gemm import (
            fp8_fp4_paged_mqa_logits,
            get_paged_mqa_logits_metadata,
        )
    except (ImportError, OSError) as exc:
        raise ProfilerNotImplemented(f"{_BACKEND} requires pinned vLLM DeepGEMM") from exc

    try:
        num_sms = _check_deepgemm_launch_bounds(
            torch, num_heads=num_heads, head_dim=head_dim, block_size=block_size, next_n=next_n
        )
        device = torch.device("cuda", torch.cuda.current_device())
        operands = _build_operands(
            torch,
            context_lengths=context_lengths,
            next_n=next_n,
            num_heads=num_heads,
            head_dim=head_dim,
            block_size=block_size,
            device=device,
        )
        # Production builds scheduler metadata before entering the public op.
        schedule_metadata = get_paged_mqa_logits_metadata(
            operands.context_lens, block_size=block_size, num_sms=num_sms
        )

        def launch() -> Any:
            return _launch(fp8_fp4_paged_mqa_logits, operands, schedule_metadata, max_model_len)

        actual = launch()
        torch.cuda.synchronize(device)
        _check_output(torch, actual, operands, max_model_len)
        time_ms = Timer.cupti(launch, kernel_name=None)
        energy_j = Energy.perf(launch, per_iter_time_ms=time_ms)
        # DeepGEMM schedules complete cache blocks even for each ragged tail.
        # Report the same block-rounded work as the timed callable rather than
        # presenting only mathematically valid rows as the hardware workload.
        scheduled_tokens = next_n * sum(_round_up(length, block_size) for length in context_lengths)
        nominal_flops = 2 * scheduled_tokens * num_heads * head_dim
        logical_bytes = _logical_bytes(
            context_lengths, context_len, next_n, num_heads, head_dim, block_size
        )
        elapsed_seconds = time_ms / 1000.0
        return ComputeMetrics(
            time_ms=float(time_ms),
            tflops=float(nominal_flops / elapsed_seconds / 1e12),
            memory_bandwidth_gbps=float(logical_bytes / elapsed_seconds / 1e9),
            energy_j=float(energy_j),
        )
    except torch.OutOfMemoryError as exc:
        raise OOMError(f"{_BACKEND} ran out of memory") from exc
    except (KernelLaunchFailed, ProfilerNotImplemented, TypeError, ValueError):
        raise
    except Exception as exc:
        raise KernelLaunchFailed(f"{_BACKEND} failed: {exc}") from exc


__all__ = ["profile_contiguous_deepgemm_fp8"]
