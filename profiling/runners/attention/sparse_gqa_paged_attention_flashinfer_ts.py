"""Profile vLLM's FlashInfer sparse GQA prefill (``qsa_sparse_paged_prefill``).

On SM100 with a BF16 or FP8 cache, vLLM sends a step's prefill rows to
FlashInfer's ``QTokenKvBlockSparsePagedTSWrapper`` instead of the Triton
split-K kernel (``models/qwen4_exp/nvidia/qsa.py`` ``Qwen4ExpQSAImpl.forward``;
``ops/qsa_flashinfer.py``). One public call is three launches: a Triton kernel
that zeroes the open group's unwritten cache slots, the TS attention kernel,
and a Triton sigmoid-gate multiply. All three are timed. The wrapper's host
``plan()``, which vLLM repeats per layer per step, is not GPU time and is not
counted.

Operands follow the Triton runner's prefill table: the rows are one request
reading consecutive pages, every row at position ``context_len - 1`` with its
own random group selection.
"""

from __future__ import annotations

import math
from typing import Any

from profiling.db.args import DType
from profiling.profilers.energy import Energy
from profiling.profilers.timer import Timer
from profiling.runners.attention.sparse_gqa_paged_attention_vllm_triton import (
    _launch_table_flag,
    _packed_tokens,
    _validate,
)
from profiling.runners.attention.sparse_selection import (
    random_group_selection,
    selected_tokens,
)
from profiling.runners.exceptions import KernelLaunchFailed, OOMError, ProfilerNotImplemented
from profiling.runners.metrics import ComputeMetrics

_BACKEND = "sparse_gqa_paged_attention:flashinfer_ts"
_PAGE_SIZE = 1024
_POOL_BYTES = 4 * 1024**3
_CHECK_ROWS = 3


def profile_sparse_gqa_paged_attention_flashinfer_ts(
    num_rows: int,
    context_len: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    token_topk: int,
    compress_ratio: int,
    q_dtype: Any,
    kv_dtype: Any,
    prefill_config: bool,
) -> ComputeMetrics:
    _, kv_dtype = _validate(
        num_rows,
        context_len,
        num_q_heads,
        num_kv_heads,
        head_dim,
        token_topk,
        compress_ratio,
        q_dtype,
        kv_dtype,
    )
    if not _launch_table_flag(prefill_config):
        raise ProfilerNotImplemented(f"{_BACKEND} runs prefill rows only")
    try:
        import torch
        from flashinfer.attention.prims_ts import make_q_token_kv_block_sparse_qo_indptr
        from vllm.models.qwen4_exp.nvidia.ops.qsa_flashinfer import (
            GROUP_SIZE,
            get_workspace_size,
            is_flashinfer_qsa_supported,
            qsa_sparse_paged_prefill,
        )
    except ImportError as exc:
        raise ProfilerNotImplemented(f"{_BACKEND} requires vLLM with FlashInfer QSA") from exc

    from profiling.runners.attention.sparse_gqa_paged_attention_reference import (
        sparse_gqa_paged_attention_reference,
    )

    is_fp8 = kv_dtype is DType.FP8_E4M3
    # An FP8 cache is uint8 storage, as vLLM allocates it.
    storage_dtype = torch.uint8 if is_fp8 else torch.bfloat16
    if not is_flashinfer_qsa_supported(
        storage_dtype,
        compress_ratio,
        token_topk // compress_ratio,
        head_dim,
        num_q_heads,
        num_kv_heads,
    ):
        raise ProfilerNotImplemented(f"{_BACKEND} does not support this geometry or device")
    try:
        device = torch.device("cuda", torch.cuda.current_device())
        generator = torch.Generator(device=device).manual_seed(0)
        kv_bytes = 1 if is_fp8 else 2
        page_bytes = num_kv_heads * _PAGE_SIZE * 2 * head_dim * kv_bytes
        pages = math.ceil(context_len / _PAGE_SIZE)
        pool = max(_POOL_BYTES // page_bytes, pages)
        shape = (pool, num_kv_heads, _PAGE_SIZE, 2 * head_dim)
        if is_fp8:
            # e4m3 bytes with magnitude below 2 and a random sign.
            cache = torch.randint(
                0, 0x40, shape, dtype=torch.uint8, device=device, generator=generator
            )
            cache |= (
                torch.randint(0, 2, shape, dtype=torch.uint8, device=device, generator=generator)
                << 7
            )
        else:
            cache = torch.randn(shape, dtype=torch.bfloat16, device=device, generator=generator)
        base = int(torch.randint(0, pool - pages + 1, (1,), device=device, generator=generator))
        block_table = torch.arange(base, base + pages, dtype=torch.int32, device=device).unsqueeze(
            0
        )
        token_to_req = torch.zeros(num_rows, dtype=torch.int32, device=device)
        seq_lens = torch.tensor([context_len], dtype=torch.int32, device=device)
        blocks, positions, _ = random_group_selection(
            torch,
            num_rows=num_rows,
            context_len=context_len,
            token_topk=token_topk,
            compress_ratio=compress_ratio,
            device=device,
        )
        q = torch.randn(
            (num_rows, num_q_heads, head_dim),
            dtype=torch.bfloat16,
            device=device,
            generator=generator,
        )
        if is_fp8:
            q = q.to(torch.float8_e4m3fn)
        gate = torch.randn(
            (num_rows, num_q_heads, head_dim),
            dtype=torch.bfloat16,
            device=device,
            generator=generator,
        )
        out = torch.empty_like(q, dtype=torch.bfloat16)
        qo_indptr = make_q_token_kv_block_sparse_qo_indptr(
            torch.tensor([0, num_rows], dtype=torch.int32),
            num_rows,
            group_size=GROUP_SIZE,
            device="cpu",
        ).to(device)
        max_seq_len_kv = pages * _PAGE_SIZE
        workspace_size = get_workspace_size(
            num_rows,
            1,
            num_q_heads,
            num_kv_heads,
            head_dim,
            _PAGE_SIZE,
            max_seq_len_kv,
            compress_ratio,
            token_topk // compress_ratio,
            storage_dtype,
            device,
        )

        def launch() -> None:
            qsa_sparse_paged_prefill(
                q,
                cache,
                block_table,
                0,
                seq_lens,
                blocks,
                token_to_req,
                positions,
                qo_indptr,
                compress_ratio,
                max_seq_len_kv,
                workspace_size,
                1.0 / math.sqrt(head_dim),
                gate,
                out,
            )

        launch()
        torch.cuda.synchronize()
        key_cache, value_cache = cache.transpose(1, 2).split(head_dim, dim=-1)
        if is_fp8:
            key_cache = key_cache.view(torch.float8_e4m3fn)
            value_cache = value_cache.view(torch.float8_e4m3fn)
        check_rows = sorted({0, num_rows // 2, num_rows - 1})[:_CHECK_ROWS]
        expected = sparse_gqa_paged_attention_reference(
            torch,
            q.view(torch.uint8)[check_rows].view(q.dtype),
            key_cache,
            value_cache,
            _packed_tokens(torch, blocks[check_rows], context_len, compress_ratio),
            block_table,
            token_to_req[check_rows],
            gate[check_rows].flatten(1),
            list(range(len(check_rows))),
        )
        # FlashInfer's FP8 path also rounds the softmax weights to e4m3 before the
        # PV product, so under 1% of outputs land up to ~0.05 off the reference;
        # a wrong selection or row mapping misses by far more.
        tol = 6e-2 if is_fp8 else 3e-2
        torch.testing.assert_close(out[check_rows], expected, rtol=tol, atol=tol)

        time_ms = Timer.cupti(launch, warmup=3, kernel_name=None)
        energy_j = Energy.perf(launch, warmup=3, per_iter_time_ms=time_ms)
    except torch.OutOfMemoryError as exc:
        raise OOMError(f"{_BACKEND} ran out of CUDA memory") from exc
    except (ProfilerNotImplemented, ValueError):
        raise
    except Exception as exc:
        raise KernelLaunchFailed(f"{_BACKEND} failed: {exc}") from exc

    attended = selected_tokens(context_len, token_topk, compress_ratio)
    seconds = time_ms / 1000.0
    flops = 4 * num_rows * num_q_heads * head_dim * attended
    kv_traffic = num_rows * attended * num_kv_heads * 2 * head_dim * (1 if is_fp8 else 2)
    return ComputeMetrics(
        time_ms=float(time_ms),
        tflops=float(flops / seconds / 1e12),
        memory_bandwidth_gbps=float(kv_traffic / seconds / 1e9),
        energy_j=float(energy_j),
    )


__all__ = ["profile_sparse_gqa_paged_attention_flashinfer_ts"]
