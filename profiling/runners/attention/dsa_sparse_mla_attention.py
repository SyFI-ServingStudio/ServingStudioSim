"""Torch composite profiler for GLM-5.2 selected sparse MLA attention.

The composite reproduces the semantic boundary of FlashMLA's sparse attention
callable. Query concatenation, index remapping, cache conversion, and any other
setup launches remain outside this profiler kind.
"""

from __future__ import annotations

import importlib
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from profiling.db.args import DType
from profiling.profilers.energy import Energy
from profiling.profilers.timer import Timer
from profiling.runners.attention.distinct_rows import distinct_rows
from profiling.runners.exceptions import KernelLaunchFailed, OOMError, ProfilerNotImplemented
from profiling.runners.metrics import ComputeMetrics

# The MQA latent+rope layout every backend here consumes: one KV head, a
# 512-wide latent that doubles as the value, and a 64-wide RoPE tail (FlashMLA
# sparse_fwd.h checks d_qk in {576, 512} and d_v == 512; the cache_layout tag
# names this layout). rope_dim 0 is the separate TRT-LLM nope layout.
_NUM_KV_HEADS = 1
_LATENT_DIM = 512
_ROPE_DIM = 64
_SCORE_DIM = _LATENT_DIM + _ROPE_DIM
_VALUE_DIM = 512
_CACHE_LAYOUT = "token_major_mqa_bf16_latent_rope"
# GLM-5.3-Flash's rope-free MLA in BF16 (training forward): the same token-major
# MQA cache holding the 512-wide latent alone. FlashMLA's sparse_fwd.h accepts
# d_qk 512 as well as 576, with d_v 512 either way.
_NOPE_CACHE_LAYOUT = "token_major_mqa_bf16_latent"
_QUERY_CHUNK_SIZE = 8
_CACHE_TEMPLATE_ROWS = 64
_FLASHMLA_BACKEND = "dsa_sparse_mla_attention:vllm_flashmla_bf16"
# Substring of every FlashMLA sparse prefill kernel: SM90/SM100
# `sparse_attn_fwd_kernel` and SM100 `sparse_attn_fwd_for_small_topk_kernel`.
_FLASHMLA_KERNEL_NAME = "sparse_attn_fwd"
# FlashMLA 6bc4941 csrc/api/sparse_fwd.h: h_q is 64 or 128, and the kernel runs
# only on sm90a (9.0) or the sm100f family (major 10).
_FLASHMLA_NUM_HEADS = frozenset({64, 128})
# Every kernel asserts topk % B_TOPK == 0: 2*64 on SM90 (sm90 phase1.cuh), 64 for
# SM100 head64, 128 for SM100 head128 at d_qk 576 (sm100 fwd/*/config.h).
_FLASHMLA_MIN_TOPK_BLOCK = 64
_FLASHMLA_ATOL = 8e-4
_FLASHMLA_RTOL = 3.01 / 128
_FLASHMLA_COSINE_LIMIT = 7e-6
_TRTLLM_FP8_BACKEND = "dsa_sparse_mla_attention:flashinfer_trtllm_fp8"
_TRTLLM_FP8_CACHE_LAYOUT = "hnd_paged_mqa_fp8_latent_rope"
_TRTLLM_WORKSPACE_BYTES = 128 * 1024 * 1024
_TRTLLM_PAGE_SIZE = 64
_TRTLLM_FP8_SEED = 0
# GLM-5.3-Flash's rope-free MLA (rope_dim 0; FlashInfer >= 0.6.18
# `nope_mla_dimensions`, 512-byte latent-only cache rows). Its page table is
# `selected_k` wide (2048, or vLLM's kpool buffer 2176); FlashInfer only checks
# that the page table matches sparse_mla_top_k, so any positive width is valid.
_TRTLLM_FP8_NOPE_CACHE_LAYOUT = "hnd_paged_mqa_fp8_latent"

_UINT = r"(?:0|[1-9][0-9]*)"
_UNIFORM_RE = re.compile(rf"u:({_UINT})x({_UINT})\Z")
_RAMP_RE = re.compile(rf"r:({_UINT})\.\.({_UINT})\Z")
_CLIPPED_RE = re.compile(rf"c:({_UINT})\.\.({_UINT})@({_UINT})\Z")
_GROUP_RE = re.compile(rf"g:\((?P<group>{_UINT}(?:,{_UINT})*)\)x(?P<groups>{_UINT})\Z")

_INDEX_DISTRIBUTIONS = frozenset(
    {
        "recent_contiguous",
        "unique_scattered_pages",
        "clustered_pages",
        "uniform_stride",
    }
)


@dataclass(frozen=True)
class _ValidatedArgs:
    num_queries: int
    num_cache_tokens: int
    valid_counts: tuple[int, ...]
    index_distribution: str


@dataclass(frozen=True)
class _Operands:
    q: Any
    cache: Any
    selected_indices: Any
    #: Distinct cache rows the selected indices name.
    cache_rows: int


@dataclass(frozen=True)
class _TrtllmFp8Operands:
    query: Any
    cache: Any
    block_tables: Any
    seq_lens: Any
    workspace: Any
    #: Distinct cache rows the block tables select.
    cache_rows: int
    top_k_lens: Any = None


def _encode_valid_counts(counts: Sequence[int], *, selected_k: int, num_cache_tokens: int) -> str:
    """Return the unique canonical encoding for a flattened count vector."""
    values = tuple(counts)
    if not values:
        raise ValueError("valid_counts must contain at least one row")
    limit = min(selected_k, num_cache_tokens)
    if any(type(value) is not int for value in values):
        raise TypeError("valid_counts values must be integers")
    if any(value < 0 or value > limit for value in values):
        raise ValueError(f"valid_counts values must be in 0..{limit}")

    if all(value == values[0] for value in values):
        return f"u:{values[0]}x{len(values)}"

    if all(values[index] == values[0] + index for index in range(len(values))):
        return f"r:{values[0]}..{values[-1]}"

    unclipped_last = values[0] + len(values) - 1
    clipped = tuple(min(values[0] + index, selected_k) for index in range(len(values)))
    if values[0] < selected_k < unclipped_last <= num_cache_tokens and values == clipped:
        return f"c:{values[0]}..{unclipped_last}@{selected_k}"

    period = len(values)
    for candidate in range(1, len(values) + 1):
        if len(values) % candidate:
            continue
        if all(values[index] == values[index % candidate] for index in range(len(values))):
            period = candidate
            break
    group = ",".join(str(value) for value in values[:period])
    return f"g:({group})x{len(values) // period}"


def _decode_valid_counts(
    encoded: str,
    *,
    num_queries: int,
    selected_k: int,
    num_cache_tokens: int,
) -> tuple[int, ...]:
    """Parse and validate the canonical flattened count-vector syntax."""
    if not isinstance(encoded, str):
        raise TypeError("valid_counts must be a string")
    if not encoded.isascii():
        raise ValueError("valid_counts must use ASCII compact syntax")

    values: tuple[int, ...]
    if match := _UNIFORM_RE.fullmatch(encoded):
        count, rows = (int(value) for value in match.groups())
        if rows <= 0:
            raise ValueError("valid_counts uniform row count must be positive")
        if rows != num_queries:
            raise ValueError(f"valid_counts expands to {rows} rows, expected {num_queries}")
        values = (count,) * rows
    elif match := _RAMP_RE.fullmatch(encoded):
        first, last = (int(value) for value in match.groups())
        if first >= last:
            raise ValueError("valid_counts ramp must be a strict +1 ramp")
        rows = last - first + 1
        if rows != num_queries:
            raise ValueError(f"valid_counts expands to {rows} rows, expected {num_queries}")
        values = tuple(range(first, last + 1))
    elif match := _CLIPPED_RE.fullmatch(encoded):
        first, last, cap = (int(value) for value in match.groups())
        if cap != selected_k:
            raise ValueError("valid_counts clipped-ramp cap must equal selected_k")
        if not first < selected_k < last <= num_cache_tokens:
            raise ValueError(
                "valid_counts clipped ramp requires first < selected_k < last <= num_cache_tokens"
            )
        rows = last - first + 1
        if rows != num_queries:
            raise ValueError(f"valid_counts expands to {rows} rows, expected {num_queries}")
        values = tuple(min(value, selected_k) for value in range(first, last + 1))
    elif match := _GROUP_RE.fullmatch(encoded):
        group = tuple(int(value) for value in match.group("group").split(","))
        groups = int(match.group("groups"))
        if groups <= 0:
            raise ValueError("valid_counts tuple repetition must be positive")
        rows = len(group) * groups
        if rows != num_queries:
            raise ValueError(f"valid_counts expands to {rows} rows, expected {num_queries}")
        values = group * groups
    else:
        raise ValueError("valid_counts must be canonical u:, r:, c:, or g: compact syntax")

    if len(values) != num_queries:
        raise ValueError(f"valid_counts expands to {len(values)} rows, expected {num_queries}")
    limit = min(selected_k, num_cache_tokens)
    if any(value > limit for value in values):
        raise ValueError(f"valid_counts values must be in 0..{limit}")

    canonical = _encode_valid_counts(
        values, selected_k=selected_k, num_cache_tokens=num_cache_tokens
    )
    if canonical != encoded:
        raise ValueError(f"valid_counts is noncanonical; canonical encoding is {canonical!r}")
    return values


def _validate_args(
    *,
    num_queries: int,
    num_cache_tokens: int,
    num_heads: int,
    num_kv_heads: int,
    selected_k: int,
    latent_dim: int,
    rope_dim: int,
    value_dim: int,
    softmax_scale: float,
    q_dtype: DType | str,
    cache_dtype: DType | str,
    index_dtype: str,
    output_dtype: DType | str,
    valid_counts: str,
    index_distribution: str,
    cache_layout: str,
    allowed_num_heads: frozenset[int] | None = None,
    expected_q_dtype: DType = DType.BF16,
    expected_cache_dtype: DType = DType.BF16,
    expected_output_dtype: DType = DType.BF16,
    expected_cache_layout: str = _CACHE_LAYOUT,
    expected_rope_dim: int = _ROPE_DIM,
    selected_k_multiple: int = 1,
) -> _ValidatedArgs:
    integers = {
        "num_queries": num_queries,
        "num_cache_tokens": num_cache_tokens,
        "num_heads": num_heads,
        "num_kv_heads": num_kv_heads,
        "selected_k": selected_k,
        "latent_dim": latent_dim,
        "rope_dim": rope_dim,
        "value_dim": value_dim,
    }
    for name, value in integers.items():
        if type(value) is not int:
            raise TypeError(f"{name} must be an integer")

    # Positivity is the only shape law here. The former 4,096 / 131,072 ceilings
    # recorded where the accuracy test had been run, not what the kernel accepts,
    # and every context extension had to chase them. Operand size is bounded by
    # the sweep grid's `infeasible_mask` instead.
    if num_queries < 1:
        raise ProfilerNotImplemented(f"num_queries must be >= 1, got {num_queries}")
    if num_cache_tokens < 1:
        raise ProfilerNotImplemented(f"num_cache_tokens must be >= 1, got {num_cache_tokens}")
    expected = {
        "num_kv_heads": (num_kv_heads, _NUM_KV_HEADS),
        "latent_dim": (latent_dim, _LATENT_DIM),
        "rope_dim": (rope_dim, expected_rope_dim),
        "value_dim": (value_dim, _VALUE_DIM),
    }
    if selected_k < 1:
        raise ProfilerNotImplemented(f"selected_k must be >= 1, got {selected_k}")
    if selected_k % selected_k_multiple:
        raise ProfilerNotImplemented(
            f"selected_k must be a multiple of {selected_k_multiple}, got {selected_k}"
        )
    for name, (actual, required) in expected.items():
        if actual != required:
            raise ProfilerNotImplemented(f"{name} must be {required}, got {actual}")
    if num_heads < 1:
        raise ProfilerNotImplemented(f"num_heads must be >= 1, got {num_heads}")
    if allowed_num_heads is not None and num_heads not in allowed_num_heads:
        raise ProfilerNotImplemented(
            f"num_heads must be one of {sorted(allowed_num_heads)}, got {num_heads}"
        )
    if type(softmax_scale) not in {int, float} or isinstance(softmax_scale, bool):
        raise TypeError("softmax_scale must be a real number")
    # A runtime scalar of every backend (bmm1_scale / sm_scale); production
    # passes the model's 1/sqrt(qk_head_dim).
    if not math.isfinite(float(softmax_scale)) or float(softmax_scale) <= 0.0:
        raise ProfilerNotImplemented(
            f"softmax_scale must be positive and finite, got {softmax_scale}"
        )
    if DType.from_value(q_dtype) is not expected_q_dtype:
        raise ProfilerNotImplemented(f"q_dtype must be {expected_q_dtype.value}")
    if DType.from_value(cache_dtype) is not expected_cache_dtype:
        raise ProfilerNotImplemented(f"cache_dtype must be {expected_cache_dtype.value}")
    if index_dtype != "int32":
        raise ProfilerNotImplemented("index_dtype must be int32")
    if DType.from_value(output_dtype) is not expected_output_dtype:
        raise ProfilerNotImplemented(f"output_dtype must be {expected_output_dtype.value}")
    if cache_layout != expected_cache_layout:
        raise ProfilerNotImplemented(f"cache_layout must be {expected_cache_layout!r}")
    if index_distribution not in _INDEX_DISTRIBUTIONS:
        modes = ", ".join(sorted(_INDEX_DISTRIBUTIONS))
        raise ProfilerNotImplemented(f"index_distribution must be one of: {modes}")

    counts = _decode_valid_counts(
        valid_counts,
        num_queries=num_queries,
        selected_k=selected_k,
        num_cache_tokens=num_cache_tokens,
    )
    return _ValidatedArgs(
        num_queries=num_queries,
        num_cache_tokens=num_cache_tokens,
        valid_counts=counts,
        index_distribution=index_distribution,
    )


def _device_capability(torch: Any) -> tuple[int, int]:
    major, minor = torch.cuda.get_device_capability(torch.cuda.current_device())
    return int(major), int(minor)


def _flashmla_topk_block(capability: tuple[int, int], num_heads: int) -> int:
    """FlashMLA's selected-K tile for d_qk 576 on the backend's SM90 or SM10x device."""
    if capability == (9, 0):
        return 128
    return 64 if num_heads == 64 else 128


def _require_flashmla_tile(torch: Any, *, num_heads: int, selected_k: int) -> None:
    capability = _device_capability(torch)
    block = _flashmla_topk_block(capability, num_heads)
    if selected_k % block:
        raise ProfilerNotImplemented(
            f"{_FLASHMLA_BACKEND} on {capability[0]}.{capability[1]} with "
            f"{num_heads} heads needs selected_k % {block} == 0, got {selected_k}"
        )


def _load_flashmla_sparse_fwd() -> Any:
    """Load the packaged FlashMLA callable only inside a vllm_env worker."""
    try:
        module = importlib.import_module("vllm.v1.attention.ops.flashmla")
    except (ImportError, ModuleNotFoundError) as exc:
        raise ProfilerNotImplemented(
            f"{_FLASHMLA_BACKEND} requires vllm_env with packaged FlashMLA"
        ) from exc
    callable_ = getattr(module, "flash_mla_sparse_fwd", None)
    if not callable(callable_):
        raise ProfilerNotImplemented(
            f"{_FLASHMLA_BACKEND} requires vllm.v1.attention.ops.flashmla.flash_mla_sparse_fwd"
        )
    return callable_


def _coprime_stride(size: int, preferred: int) -> int:
    if size <= 1:
        return 1
    stride = preferred % size or 1
    while math.gcd(stride, size) != 1:
        stride += 1
    return stride


def _row_indices(
    torch: Any,
    *,
    row: int,
    count: int,
    num_cache_tokens: int,
    distribution: str,
    device: Any,
) -> Any:
    if count == 0:
        return torch.empty((0,), dtype=torch.int64, device=device)
    positions = torch.arange(count, dtype=torch.int64, device=device)
    if distribution == "recent_contiguous":
        return positions + (num_cache_tokens - count)
    if distribution == "uniform_stride":
        return torch.div(positions * num_cache_tokens, count, rounding_mode="floor")
    if distribution == "unique_scattered_pages":
        stride = _coprime_stride(num_cache_tokens, 4099 + 2 * row)
        return (positions * stride + 17 * row) % num_cache_tokens

    page_size = 64
    num_pages = (num_cache_tokens + page_size - 1) // page_size
    page_stride = _coprime_stride(num_pages, 17 + 2 * row)
    values: list[int] = []
    for page_offset in range(num_pages):
        page = (row * 11 + page_offset * page_stride) % num_pages
        base = page * page_size
        for offset in range(page_size):
            index = base + (offset + row * 7) % page_size
            if index < num_cache_tokens:
                values.append(index)
                if len(values) == count:
                    return torch.tensor(values, dtype=torch.int64, device=device)
    raise AssertionError("clustered index construction did not produce enough indices")


def _selected_rows(
    torch: Any,
    *,
    valid_counts: Sequence[int],
    num_cache_tokens: int,
    selected_k: int,
    distribution: str,
    device: Any,
) -> Any:
    """int32 ``[queries, selected_k]`` cache rows each query selects, -1 past its count."""
    selected = torch.full((len(valid_counts), selected_k), -1, dtype=torch.int32, device=device)
    for row, count in enumerate(valid_counts):
        selected[row, :count] = _row_indices(
            torch,
            row=row,
            count=count,
            num_cache_tokens=num_cache_tokens,
            distribution=distribution,
            device=device,
        ).to(torch.int32)
    return selected


def _build_operands(
    torch: Any,
    validated: _ValidatedArgs,
    *,
    num_heads: int,
    selected_k: int,
    device: Any,
    score_dim: int = _SCORE_DIM,
) -> _Operands:
    q = torch.empty(
        (validated.num_queries, num_heads, score_dim),
        dtype=torch.bfloat16,
        device=device,
    )
    cache = torch.empty(
        (validated.num_cache_tokens, _NUM_KV_HEADS, score_dim),
        dtype=torch.bfloat16,
        device=device,
    )
    selected = _selected_rows(
        torch,
        valid_counts=validated.valid_counts,
        num_cache_tokens=validated.num_cache_tokens,
        selected_k=selected_k,
        distribution=validated.index_distribution,
        device=device,
    )

    feature = torch.linspace(-0.875, 0.875, score_dim, device=device)
    heads = (
        torch.arange(num_heads, dtype=torch.float32, device=device) - (num_heads - 1) / 2.0
    ) / 256.0
    rows = (torch.arange(_QUERY_CHUNK_SIZE, dtype=torch.float32, device=device) - 3.5) / 128.0
    q_template = (rows[:, None, None] + heads[None, :, None] + feature).to(torch.bfloat16)
    for start in range(0, validated.num_queries, _QUERY_CHUNK_SIZE):
        stop = min(start + _QUERY_CHUNK_SIZE, validated.num_queries)
        q[start:stop].copy_(q_template[: stop - start])

    cache_rows = (
        torch.arange(_CACHE_TEMPLATE_ROWS, dtype=torch.float32, device=device) - 31.5
    ) / 192.0
    cache_template = (cache_rows[:, None] + feature[None, :]).to(torch.bfloat16)
    for start in range(0, validated.num_cache_tokens, _CACHE_TEMPLATE_ROWS):
        stop = min(start + _CACHE_TEMPLATE_ROWS, validated.num_cache_tokens)
        phase = ((start // _CACHE_TEMPLATE_ROWS) % 17 - 8) / 128.0
        cache[start:stop, 0].copy_(
            (cache_template[: stop - start].float() + phase).to(torch.bfloat16)
        )

    return _Operands(
        q=q,
        cache=cache,
        selected_indices=selected.view(validated.num_queries, _NUM_KV_HEADS, selected_k),
        cache_rows=distinct_rows(torch, selected),
    )


def _torch_composite(
    torch: Any,
    q: Any,
    cache: Any,
    selected_indices: Any,
    *,
    softmax_scale: float,
    query_chunk_size: int = _QUERY_CHUNK_SIZE,
) -> Any:
    outputs: list[Any] = []
    cache_2d = cache[:, 0, :]
    num_cache_tokens = cache.shape[0]
    selected_k = selected_indices.shape[-1]
    for start in range(0, q.shape[0], query_chunk_size):
        stop = min(start + query_chunk_size, q.shape[0])
        indices = selected_indices[start:stop, 0, :].to(torch.int64)
        valid = (indices >= 0) & (indices < num_cache_tokens)
        safe = torch.where(valid, indices, torch.zeros_like(indices))
        gathered = cache_2d.index_select(0, safe.reshape(-1)).reshape(
            stop - start, selected_k, q.shape[-1]
        )
        gathered = torch.where(valid[..., None], gathered, torch.zeros_like(gathered))

        scores = torch.einsum("qhd,qkd->qhk", q[start:stop].float(), gathered.float())
        scores.mul_(softmax_scale)
        scores.masked_fill_(~valid[:, None, :], float("-inf"))
        all_invalid = ~valid.any(dim=-1)
        if all_invalid.any():
            scores[all_invalid] = 0.0
        probabilities = torch.softmax(scores, dim=-1)
        probabilities = torch.where(
            valid[:, None, :], probabilities, torch.zeros_like(probabilities)
        )
        output = torch.einsum("qhk,qkv->qhv", probabilities, gathered[..., :_VALUE_DIM].float())
        outputs.append(output.to(torch.bfloat16))
    return torch.cat(outputs, dim=0)


def _check_correctness(
    torch: Any,
    operands: _Operands,
    *,
    softmax_scale: float,
) -> None:
    from profiling.runners.attention.dsa_sparse_mla_attention_reference import (
        dsa_sparse_mla_attention_reference,
    )

    q_before = operands.q.clone()
    cache_before = operands.cache.clone()
    indices_before = operands.selected_indices.clone()
    expected = dsa_sparse_mla_attention_reference(
        operands.q,
        operands.cache,
        operands.selected_indices,
        softmax_scale=softmax_scale,
    )
    actual = _torch_composite(
        torch,
        operands.q,
        operands.cache,
        operands.selected_indices,
        softmax_scale=softmax_scale,
    )

    if actual.shape != (operands.q.shape[0], operands.q.shape[1], _VALUE_DIM):
        raise AssertionError(f"unexpected output shape {tuple(actual.shape)}")
    if actual.dtype is not torch.bfloat16 or not torch.isfinite(actual).all():
        raise AssertionError("Torch composite output must be finite BF16")
    torch.testing.assert_close(actual.float(), expected.float(), atol=8e-4, rtol=3.01 / 128)
    numerator = 2.0 * torch.sum(actual.float() * expected.float()).item()
    denominator = (
        torch.sum(actual.float().square()).item() + torch.sum(expected.float().square()).item()
    )
    cosine_difference = 0.0 if denominator == 0.0 else 1.0 - numerator / denominator
    if abs(cosine_difference) > 7e-6:
        raise AssertionError(f"cosine difference {cosine_difference} exceeds 7e-6")

    if not torch.equal(operands.q, q_before):
        raise AssertionError("Torch composite mutated q")
    if not torch.equal(operands.cache, cache_before):
        raise AssertionError("Torch composite mutated cache")
    if not torch.equal(operands.selected_indices, indices_before):
        raise AssertionError("Torch composite mutated selected_indices")
    for source in (operands.q, operands.cache, operands.selected_indices):
        if actual.untyped_storage().data_ptr() == source.untyped_storage().data_ptr():
            raise AssertionError("Torch composite output aliases an input")


def _validate_flashmla_layouts(operands: _Operands) -> None:
    """Reject layouts that violate the SM90 TMA/cp.async address contract."""

    for name, tensor in (("q", operands.q), ("cache", operands.cache)):
        if tensor.data_ptr() % 16:
            raise KernelLaunchFailed(
                f"{_FLASHMLA_BACKEND} requires {name} base address divisible by 16"
            )
        if tensor.stride(-1) != 1:
            raise KernelLaunchFailed(f"{_FLASHMLA_BACKEND} requires {name} final stride to equal 1")
        outer_byte_strides = tuple(
            stride * tensor.element_size() for stride in tensor.stride()[:-1]
        )
        if any(stride % 16 for stride in outer_byte_strides):
            raise KernelLaunchFailed(
                f"{_FLASHMLA_BACKEND} requires every {name} outer byte stride "
                f"to be divisible by 16, got {outer_byte_strides}"
            )

    indices = operands.selected_indices
    if indices.stride(-1) != 1:
        raise KernelLaunchFailed(
            f"{_FLASHMLA_BACKEND} requires selected_indices final stride to equal 1"
        )
    if indices.data_ptr() % indices.element_size():
        raise KernelLaunchFailed(
            f"{_FLASHMLA_BACKEND} requires ordinary int32 alignment for selected_indices"
        )


def _check_flashmla_correctness(
    torch: Any,
    flash_mla_sparse_fwd: Any,
    operands: _Operands,
    *,
    softmax_scale: float,
) -> None:
    """Validate the packaged one-launch BF16 callable before formal timing."""
    from profiling.runners.attention.dsa_sparse_mla_attention_reference import (
        dsa_sparse_mla_attention_reference,
    )

    snapshots = (
        operands.q.clone(),
        operands.cache.clone(),
        operands.selected_indices.clone(),
    )
    input_pointers = {
        operands.q.untyped_storage().data_ptr(),
        operands.cache.untyped_storage().data_ptr(),
        operands.selected_indices.untyped_storage().data_ptr(),
    }

    def invoke() -> tuple[Any, Any, Any]:
        returned = flash_mla_sparse_fwd(
            operands.q,
            operands.cache,
            operands.selected_indices,
            softmax_scale,
            _VALUE_DIM,
            None,
            None,
        )
        torch.cuda.synchronize()
        if not isinstance(returned, (tuple, list)) or len(returned) != 3:
            raise AssertionError("FlashMLA sparse forward must return output, max_logits, lse")
        return returned[0], returned[1], returned[2]

    output, max_logits, lse = invoke()
    expected = dsa_sparse_mla_attention_reference(
        operands.q,
        operands.cache,
        operands.selected_indices,
        softmax_scale=softmax_scale,
    )
    expected_output_shape = (operands.q.shape[0], operands.q.shape[1], _VALUE_DIM)
    expected_diagnostic_shape = (operands.q.shape[0], operands.q.shape[1])
    if tuple(output.shape) != expected_output_shape or output.dtype is not torch.bfloat16:
        raise AssertionError(
            f"FlashMLA output must be BF16 {expected_output_shape}, "
            f"got {output.dtype} {tuple(output.shape)}"
        )
    for name, tensor in (("max_logits", max_logits), ("lse", lse)):
        if tuple(tensor.shape) != expected_diagnostic_shape or tensor.dtype is not torch.float32:
            raise AssertionError(
                f"FlashMLA {name} must be FP32 {expected_diagnostic_shape}, "
                f"got {tensor.dtype} {tuple(tensor.shape)}"
            )
    if not torch.isfinite(output).all():
        raise AssertionError("FlashMLA output must be finite for supported finite operands")
    torch.testing.assert_close(
        output.float(),
        expected.float(),
        atol=_FLASHMLA_ATOL,
        rtol=_FLASHMLA_RTOL,
    )
    numerator = 2.0 * torch.sum(output.float() * expected.float()).item()
    denominator = (
        torch.sum(output.float().square()).item() + torch.sum(expected.float().square()).item()
    )
    cosine_difference = 0.0 if denominator == 0.0 else 1.0 - numerator / denominator
    if abs(cosine_difference) > _FLASHMLA_COSINE_LIMIT:
        raise AssertionError(
            f"FlashMLA cosine difference {cosine_difference} exceeds {_FLASHMLA_COSINE_LIMIT}"
        )

    valid = (operands.selected_indices >= 0) & (operands.selected_indices < operands.cache.shape[0])
    all_invalid = ~valid.any(dim=-1).squeeze(1)
    if all_invalid.any():
        if torch.count_nonzero(output[all_invalid]).item() != 0:
            raise AssertionError("FlashMLA all-invalid rows must return exact zero output")
        if not torch.isneginf(max_logits[all_invalid]).all():
            raise AssertionError("FlashMLA all-invalid rows must return max_logits=-inf")
        if not torch.isposinf(lse[all_invalid]).all():
            raise AssertionError("FlashMLA all-invalid rows must return lse=+inf")
    nonempty = ~all_invalid
    if nonempty.any() and not (
        torch.isfinite(max_logits[nonempty]).all() and torch.isfinite(lse[nonempty]).all()
    ):
        raise AssertionError("FlashMLA diagnostics must be finite for nonempty finite rows")

    repeated = invoke()
    if not all(
        torch.equal(first, second)
        for first, second in zip((output, max_logits, lse), repeated, strict=True)
    ):
        raise AssertionError("FlashMLA repeated calls must be deterministic")
    for name, tensor, snapshot in zip(
        ("q", "cache", "selected_indices"),
        (operands.q, operands.cache, operands.selected_indices),
        snapshots,
        strict=True,
    ):
        if not torch.equal(tensor, snapshot):
            raise AssertionError(f"FlashMLA mutated {name}")
    outputs = (output, max_logits, lse, *repeated)
    output_pointers = [tensor.untyped_storage().data_ptr() for tensor in outputs]
    if input_pointers.intersection(output_pointers):
        raise AssertionError("FlashMLA output aliases an input")


def _logical_flops(
    *, num_heads: int, valid_counts: Sequence[int], score_dim: int = _SCORE_DIM
) -> int:
    """Score and value FLOPs over the valid selected slots only: a masked slot costs
    the kernel time but does no attention work, so counting all selected_k slots
    would credit a mostly-masked shape with FLOPs it never ran."""
    return 2 * num_heads * sum(valid_counts) * (score_dim + _VALUE_DIM)


def _logical_bytes(
    *,
    valid_counts: Sequence[int],
    num_heads: int,
    selected_k: int,
    cache_rows: int,
    q_bytes: int = 2,
    cache_bytes: int = 2,
    output_bytes: int = 2,
    score_dim: int = _SCORE_DIM,
) -> int:
    """HBM bytes of the call; ``cache_rows`` is the distinct cache rows it selects.

    A query that selects nothing gets a zero output without a read of its q: with q
    counted, 32,768 queries of which one in eight selects a row would move 10.3 TB/s,
    over the 8 TB/s of a B200."""
    num_queries = len(valid_counts)
    q_read = q_bytes * sum(count > 0 for count in valid_counts) * num_heads * score_dim
    index_read = 4 * num_queries * selected_k
    cache_read = cache_bytes * cache_rows * score_dim
    output_write = output_bytes * num_queries * num_heads * _VALUE_DIM
    max_lse_write = 8 * num_queries * num_heads
    return q_read + index_read + cache_read + output_write + max_lse_write


def moved_bytes(
    *,
    backend: str,
    num_queries: int,
    num_cache_tokens: int,
    num_heads: int,
    selected_k: int,
    latent_dim: int,
    rope_dim: int,
    q_dtype: DType | str,
    cache_dtype: DType | str,
    valid_counts: str,
    index_distribution: str,
    **_: Any,
) -> int:
    """The bytes a stored row's call moves, from its args alone."""
    if DType.from_value(cache_dtype) is DType.NVFP4_E2M1:
        from profiling.runners.attention import dsa_sparse_mla_attention_nvfp4 as nvfp4

        return nvfp4.moved_bytes(
            backend=backend,
            num_queries=num_queries,
            num_cache_tokens=num_cache_tokens,
            num_heads=num_heads,
            selected_k=selected_k,
            valid_counts=valid_counts,
            index_distribution=index_distribution,
        )
    return _logical_bytes(
        valid_counts=_decode_valid_counts(
            valid_counts,
            num_queries=num_queries,
            selected_k=selected_k,
            num_cache_tokens=num_cache_tokens,
        ),
        num_heads=num_heads,
        selected_k=selected_k,
        cache_rows=_cache_rows(
            num_queries, valid_counts, num_cache_tokens, selected_k, index_distribution
        ),
        q_bytes=1 if DType.from_value(q_dtype) is DType.FP8_E4M3 else 2,
        cache_bytes=1 if DType.from_value(cache_dtype) is DType.FP8_E4M3 else 2,
        score_dim=latent_dim + rope_dim,
    )


@lru_cache(maxsize=64)
def _cache_rows(
    num_queries: int, valid_counts: str, num_cache_tokens: int, selected_k: int, distribution: str
) -> int:
    """Distinct rows :func:`_selected_rows` names, which the head count does not change."""
    import torch

    selected = _selected_rows(
        torch,
        valid_counts=_decode_valid_counts(
            valid_counts,
            num_queries=num_queries,
            selected_k=selected_k,
            num_cache_tokens=num_cache_tokens,
        ),
        num_cache_tokens=num_cache_tokens,
        selected_k=selected_k,
        distribution=distribution,
        device="cpu",
    )
    return distinct_rows(torch, selected)


def profile_dsa_sparse_mla_attention_torch(
    *,
    num_queries: int,
    num_cache_tokens: int,
    num_heads: int,
    num_kv_heads: int,
    selected_k: int,
    latent_dim: int,
    rope_dim: int,
    value_dim: int,
    softmax_scale: float,
    q_dtype: DType | str,
    cache_dtype: DType | str,
    index_dtype: str,
    output_dtype: DType | str,
    valid_counts: str,
    index_distribution: str,
    cache_layout: str,
) -> ComputeMetrics:
    """Profile the complete Torch semantic composite on any CUDA device."""
    nope = rope_dim == 0
    score_dim = _LATENT_DIM if nope else _SCORE_DIM
    validated = _validate_args(
        num_queries=num_queries,
        num_cache_tokens=num_cache_tokens,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        selected_k=selected_k,
        latent_dim=latent_dim,
        rope_dim=rope_dim,
        value_dim=value_dim,
        softmax_scale=softmax_scale,
        q_dtype=q_dtype,
        cache_dtype=cache_dtype,
        index_dtype=index_dtype,
        output_dtype=output_dtype,
        valid_counts=valid_counts,
        index_distribution=index_distribution,
        cache_layout=cache_layout,
        expected_cache_layout=_NOPE_CACHE_LAYOUT if nope else _CACHE_LAYOUT,
        expected_rope_dim=0 if nope else _ROPE_DIM,
    )

    try:
        import torch
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ProfilerNotImplemented("PyTorch is unavailable") from exc

    try:
        device = torch.device("cuda", torch.cuda.current_device())
        operands = _build_operands(
            torch,
            validated,
            num_heads=num_heads,
            selected_k=selected_k,
            device=device,
            score_dim=score_dim,
        )
        _check_correctness(torch, operands, softmax_scale=float(softmax_scale))

        def kernel() -> Any:
            return _torch_composite(
                torch,
                operands.q,
                operands.cache,
                operands.selected_indices,
                softmax_scale=float(softmax_scale),
            )

        time_ms = Timer.cupti(kernel)
        energy_j = Energy.perf(kernel, warmup=5, per_iter_time_ms=time_ms)
    except ProfilerNotImplemented:
        raise
    except Exception as exc:
        raise KernelLaunchFailed("dsa_sparse_mla_attention:torch composite failed") from exc

    flops = _logical_flops(
        num_heads=num_heads, valid_counts=validated.valid_counts, score_dim=score_dim
    )
    logical_bytes = _logical_bytes(
        valid_counts=validated.valid_counts,
        num_heads=num_heads,
        selected_k=selected_k,
        cache_rows=operands.cache_rows,
        score_dim=score_dim,
    )
    seconds = time_ms / 1000.0
    return ComputeMetrics(
        time_ms=time_ms,
        energy_j=energy_j,
        tflops=flops / seconds / 1e12,
        memory_bandwidth_gbps=logical_bytes / seconds / 1e9,
    )


def _standard_normal_fp8(torch: Any, shape: tuple[int, ...], generator: Any, device: Any) -> Any:
    values = torch.randn(shape, generator=generator, dtype=torch.bfloat16, device=device)
    return values.to(torch.float8_e4m3fn)


def _build_trtllm_fp8_operands(
    torch: Any,
    validated: _ValidatedArgs,
    *,
    num_heads: int,
    rope_dim: int,
    selected_k: int,
    device: Any,
) -> _TrtllmFp8Operands:
    score_dim = _LATENT_DIM + rope_dim
    # Seeded standard-normal latents, cast to FP8 at scale 1 as vLLM's FP8 MLA
    # cache stores them (k_scale 1.0): the RMS-normed latent and the absorbed
    # query are unit-scale. Values do not change the work, but they set the
    # power draw: a linspace row broadcast to every token and head ran 14% faster
    # than this on B200.
    generator = torch.Generator(device=device).manual_seed(_TRTLLM_FP8_SEED)
    query = _standard_normal_fp8(
        torch, (validated.num_queries, 1, num_heads, score_dim), generator, device
    )
    num_pages = math.ceil(validated.num_cache_tokens / _TRTLLM_PAGE_SIZE)
    cache = _standard_normal_fp8(
        torch, (num_pages, 1, _TRTLLM_PAGE_SIZE, score_dim), generator, device
    )

    # vLLM's triton_convert_req_index_to_global_index pre-fills the page table
    # with -1 past each row's valid count. The kernel reads the whole
    # selected_k-wide tile: a 0 pad gathers slot 0 for every padded entry and
    # ran 10-11% slower on B200 (Slurm 22095: 128 queries 43.3 vs 38.9 us,
    # 256 queries 78.0 vs 71.6 us at 2048..2051 valid of 2176).
    selected = _selected_rows(
        torch,
        valid_counts=validated.valid_counts,
        num_cache_tokens=validated.num_cache_tokens,
        selected_k=selected_k,
        distribution=validated.index_distribution,
        device=device,
    )
    cache_rows = distinct_rows(torch, selected)
    seq_lens = torch.tensor(validated.valid_counts, dtype=torch.int32, device=device)
    # The kernel rejects a zero length; an empty row runs at length 1 on slot 0.
    selected[seq_lens == 0, 0] = 0
    return _TrtllmFp8Operands(
        query=query,
        cache=cache,
        block_tables=selected.view(validated.num_queries, 1, selected_k),
        seq_lens=seq_lens,
        workspace=torch.zeros(_TRTLLM_WORKSPACE_BYTES, dtype=torch.uint8, device=device),
        cache_rows=cache_rows,
        # vLLM's rope-free call passes per-row active lengths; the kernel
        # rejects zero, so empty rows get length 1 on the zero-filled slot 0.
        top_k_lens=None if rope_dim else seq_lens.clamp(min=1),
    )


def _launch_trtllm_fp8(
    callable_: Any,
    operands: _TrtllmFp8Operands,
    *,
    softmax_scale: float,
    selected_k: int,
    rope_dim: int = _ROPE_DIM,
) -> Any:
    extra = {} if rope_dim else {"sparse_mla_top_k_lens": operands.top_k_lens}
    return callable_(
        query=operands.query,
        kv_cache=operands.cache,
        workspace_buffer=operands.workspace,
        qk_nope_head_dim=_LATENT_DIM,
        kv_lora_rank=_LATENT_DIM,
        qk_rope_head_dim=rope_dim,
        block_tables=operands.block_tables,
        seq_lens=operands.seq_lens,
        max_seq_len=selected_k,
        bmm1_scale=softmax_scale,
        bmm2_scale=1.0,
        sparse_mla_top_k=selected_k,
        **extra,
    )


def profile_dsa_sparse_mla_attention_flashinfer_trtllm_fp8(
    *,
    num_queries: int,
    num_cache_tokens: int,
    num_heads: int,
    num_kv_heads: int,
    selected_k: int,
    latent_dim: int,
    rope_dim: int,
    value_dim: int,
    softmax_scale: float,
    q_dtype: DType | str,
    cache_dtype: DType | str,
    index_dtype: str,
    output_dtype: DType | str,
    valid_counts: str,
    index_distribution: str,
    cache_layout: str,
) -> ComputeMetrics:
    """Profile vLLM's one-launch SM100 FlashInfer TRTLLM-GEN sparse-MLA callable.

    rope_dim 64 is GLM-5.2's latent+rope layout; rope_dim 0 is GLM-5.3-Flash's
    rope-free layout with its own cache_layout and selected_k widths.
    """
    nope = rope_dim == 0
    validated = _validate_args(
        num_queries=num_queries,
        num_cache_tokens=num_cache_tokens,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        selected_k=selected_k,
        latent_dim=latent_dim,
        rope_dim=rope_dim,
        value_dim=value_dim,
        softmax_scale=softmax_scale,
        q_dtype=q_dtype,
        cache_dtype=cache_dtype,
        index_dtype=index_dtype,
        output_dtype=output_dtype,
        valid_counts=valid_counts,
        index_distribution=index_distribution,
        cache_layout=cache_layout,
        # num_heads is the per-rank q-head count (GLM's 64 heads over TP).
        # vLLM picks this backend for fp8 KV at any head count, and operands,
        # output check and metrics are parametric in it, as in selected_k.
        expected_q_dtype=DType.FP8_E4M3,
        expected_cache_dtype=DType.FP8_E4M3,
        expected_cache_layout=_TRTLLM_FP8_NOPE_CACHE_LAYOUT if nope else _TRTLLM_FP8_CACHE_LAYOUT,
        expected_rope_dim=0 if nope else _ROPE_DIM,
    )

    try:
        import torch
        from flashinfer.decode import trtllm_batch_decode_with_kv_cache_mla
    except (ImportError, ModuleNotFoundError) as exc:
        raise ProfilerNotImplemented(
            f"{_TRTLLM_FP8_BACKEND} requires the repository vllm_env"
        ) from exc

    try:
        device = torch.device("cuda", torch.cuda.current_device())
        operands = _build_trtllm_fp8_operands(
            torch,
            validated,
            num_heads=num_heads,
            rope_dim=rope_dim,
            selected_k=selected_k,
            device=device,
        )

        def kernel() -> Any:
            return _launch_trtllm_fp8(
                trtllm_batch_decode_with_kv_cache_mla,
                operands,
                softmax_scale=float(softmax_scale),
                rope_dim=rope_dim,
                selected_k=selected_k,
            )

        output = kernel()
        torch.cuda.synchronize(device)
        expected_shape = (num_queries, 1, num_heads, value_dim)
        if output.dtype is not torch.bfloat16 or tuple(output.shape) != expected_shape:
            raise KernelLaunchFailed(
                f"{_TRTLLM_FP8_BACKEND} returned {output.dtype} {tuple(output.shape)}, "
                f"expected BF16 {expected_shape}"
            )
        # A row with no valid slot leaves its output unspecified: in a small
        # 64-head batch the kernel writes NaN there (B200, Slurm job 5693,
        # `g:(0,1,2,3)` at 4..=64 queries). Production never submits one -- a
        # verify row always sees its own context -- so only rows with work
        # must be finite.
        nonempty = torch.tensor(validated.valid_counts, device=device) > 0
        if not torch.isfinite(output[nonempty]).all():
            raise KernelLaunchFailed(f"{_TRTLLM_FP8_BACKEND} output must be finite")

        # Every call first resets FlashInfer's tile counter, a fill kernel of about 1.6 us.
        time_ms = Timer.cupti(kernel)
        energy_j = Energy.perf(kernel, warmup=5, per_iter_time_ms=time_ms)
    except (KernelLaunchFailed, ProfilerNotImplemented):
        raise
    except torch.OutOfMemoryError as exc:
        raise OOMError(f"{_TRTLLM_FP8_BACKEND} ran out of GPU memory") from exc
    except Exception as exc:
        raise KernelLaunchFailed(f"{_TRTLLM_FP8_BACKEND} native callable failed") from exc

    flops = _logical_flops(
        num_heads=num_heads,
        valid_counts=validated.valid_counts,
        score_dim=_LATENT_DIM + rope_dim,
    )
    logical_bytes = _logical_bytes(
        valid_counts=validated.valid_counts,
        num_heads=num_heads,
        selected_k=selected_k,
        cache_rows=operands.cache_rows,
        q_bytes=1,
        cache_bytes=1,
        score_dim=_LATENT_DIM + rope_dim,
    )
    seconds = time_ms / 1000.0
    return ComputeMetrics(
        time_ms=float(time_ms),
        energy_j=float(energy_j),
        tflops=flops / seconds / 1e12,
        memory_bandwidth_gbps=logical_bytes / seconds / 1e9,
    )


def profile_dsa_sparse_mla_attention_vllm_flashmla_bf16(
    *,
    num_queries: int,
    num_cache_tokens: int,
    num_heads: int,
    num_kv_heads: int,
    selected_k: int,
    latent_dim: int,
    rope_dim: int,
    value_dim: int,
    softmax_scale: float,
    q_dtype: DType | str,
    cache_dtype: DType | str,
    index_dtype: str,
    output_dtype: DType | str,
    valid_counts: str,
    index_distribution: str,
    cache_layout: str,
) -> ComputeMetrics:
    """Profile the packaged one-launch FlashMLA BF16 sparse forward callable.

    rope_dim 64 is GLM-5.2's latent+rope layout (d_qk 576); rope_dim 0 is
    GLM-5.3-Flash's rope-free latent (d_qk 512), the BF16 training forward.
    """
    nope = rope_dim == 0
    score_dim = _LATENT_DIM if nope else _SCORE_DIM
    validated = _validate_args(
        num_queries=num_queries,
        num_cache_tokens=num_cache_tokens,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        selected_k=selected_k,
        latent_dim=latent_dim,
        rope_dim=rope_dim,
        value_dim=value_dim,
        softmax_scale=softmax_scale,
        q_dtype=q_dtype,
        cache_dtype=cache_dtype,
        index_dtype=index_dtype,
        output_dtype=output_dtype,
        valid_counts=valid_counts,
        index_distribution=index_distribution,
        cache_layout=cache_layout,
        allowed_num_heads=_FLASHMLA_NUM_HEADS,
        selected_k_multiple=_FLASHMLA_MIN_TOPK_BLOCK,
        expected_cache_layout=_NOPE_CACHE_LAYOUT if nope else _CACHE_LAYOUT,
        expected_rope_dim=0 if nope else _ROPE_DIM,
    )

    try:
        import torch
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ProfilerNotImplemented(f"{_FLASHMLA_BACKEND} requires PyTorch in vllm_env") from exc

    try:
        _require_flashmla_tile(torch, num_heads=num_heads, selected_k=selected_k)
        flash_mla_sparse_fwd = _load_flashmla_sparse_fwd()
        device = torch.device("cuda", torch.cuda.current_device())
        operands = _build_operands(
            torch,
            validated,
            num_heads=num_heads,
            selected_k=selected_k,
            device=device,
            score_dim=score_dim,
        )
        # q is consumed through TMA and cache through 16-byte cp.async;
        # the profiler constructs aligned storage and never realigns in timing.
        _validate_flashmla_layouts(operands)
        _check_flashmla_correctness(
            torch,
            flash_mla_sparse_fwd,
            operands,
            softmax_scale=float(softmax_scale),
        )

        latest_native_tuple: tuple[Any, Any, Any] | list[Any] | None = None

        def kernel() -> Any:
            nonlocal latest_native_tuple
            latest_native_tuple = flash_mla_sparse_fwd(
                operands.q,
                operands.cache,
                operands.selected_indices,
                float(softmax_scale),
                _VALUE_DIM,
                None,
                None,
            )
            return latest_native_tuple

        time_ms = Timer.cupti(kernel, kernel_name=_FLASHMLA_KERNEL_NAME)
        energy_j = Energy.perf(kernel, warmup=5, per_iter_time_ms=time_ms)
    except ProfilerNotImplemented:
        raise
    except KernelLaunchFailed:
        raise
    except torch.OutOfMemoryError as exc:
        raise OOMError(f"{_FLASHMLA_BACKEND} ran out of GPU memory") from exc
    except Exception as exc:
        raise KernelLaunchFailed(f"{_FLASHMLA_BACKEND} native callable failed") from exc

    flops = _logical_flops(
        num_heads=num_heads, valid_counts=validated.valid_counts, score_dim=score_dim
    )
    logical_bytes = _logical_bytes(
        valid_counts=validated.valid_counts,
        num_heads=num_heads,
        selected_k=selected_k,
        cache_rows=operands.cache_rows,
        score_dim=score_dim,
    )
    seconds = time_ms / 1000.0
    return ComputeMetrics(
        time_ms=time_ms,
        energy_j=energy_j,
        tflops=flops / seconds / 1e12,
        memory_bandwidth_gbps=logical_bytes / seconds / 1e9,
    )
