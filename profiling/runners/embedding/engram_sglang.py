"""SGLang's Engram kernels: the lookup in a host table shared by the TP group, and the gate.

``engram_lookup:sglang_triton`` -- ``EngramEmbedding.forward`` (``srt/layers/engram.py``) with
``--engram-config '{"placement": "cpu", "replication": "per_node"}'``: every rank maps the whole
table and gathers all hash columns of its tokens, with no TP all-reduce. The call is
``engram_gather`` (``kernels/ops/embeddings/engram_gather.py``): one Triton program per row, after
a ``torch.sort`` of the ids where the GPU does not use the host page tables
(``_sorted_host_reads``), which is every PCIe GPU. The row times both.

The table is allocated as ``_HostTable`` allocates it: a memfd mapped shared, ``madvise`` before
the first touch, ``cudaHostRegister``. Whether shmem gets huge pages is the host's
``transparent_hugepage/shmem_enabled`` setting, and it changes the time several-fold, so
``residency`` names it:

- ``host_shared_huge``: huge pages; refused where the host does not hand them out;
- ``host_shared_4k``: 4 KiB pages.

The time also depends on PCIe and the host's memory, not on the GPU alone.

``engram_gate:sglang_triton`` -- ``fused_engram_gate`` (``kernels/ops/embeddings/engram_gate.py``),
one Triton program per token and stream, out of place. A model whose config has a vision tower
passes the token ids too, for text batches as well: rows of image tokens stay ungated.
"""

from __future__ import annotations

import atexit
import gc
import mmap
import os
from typing import Any

from profiling.db.args import DType
from profiling.profilers.copies import COUNT_COPIES
from profiling.profilers.energy import Energy
from profiling.profilers.timer import Timer
from profiling.runners.embedding.engram_lookup import (
    _fill_table,
    _validate_args,
    build_id_pool,
    logical_bytes,
    reference_rows,
)
from profiling.runners.engram.engram_gate_tile_kernels import reference
from profiling.runners.exceptions import KernelLaunchFailed, OOMError, ProfilerNotImplemented
from profiling.runners.metrics import ComputeMetrics

_LOOKUP = "engram_lookup:sglang_triton"
_GATE = "engram_gate:sglang_triton"
_HEAD_DIM = 256
_QUANT_BLOCK = 32
_RESIDENCIES = ("host_shared_4k", "host_shared_huge")
_CHECK_TOKENS = 256
_TABLE: dict[str, Any] = {}


def _release_table() -> None:
    if not _TABLE:
        return
    import torch

    torch.cuda.synchronize()
    raw, mapping, fd = _TABLE["bytes"], _TABLE["mapping"], _TABLE["fd"]
    torch.cuda.cudart().cudaHostUnregister(raw.data_ptr())
    _TABLE.clear()
    # mmap refuses to close while a tensor still views it.
    del raw
    gc.collect()
    try:
        mapping.close()
    except BufferError:
        pass  # a caller still holds a view; the mapping goes with the process
    os.close(fd)


atexit.register(_release_table)


def _get_table(torch: Any, device: Any, table_rows: int, residency: str) -> dict[str, Any]:
    from sglang.srt.layers.engram import _huge_pages_backing

    key = f"{residency}:{table_rows}"
    if _TABLE.get("key") == key:
        return _TABLE
    _release_table()
    weight_bytes = table_rows * _HEAD_DIM
    nbytes = weight_bytes + table_rows * (_HEAD_DIM // _QUANT_BLOCK)
    huge = residency == "host_shared_huge"
    fd = os.memfd_create("engram_table", 0)
    os.ftruncate(fd, nbytes)
    mapping = mmap.mmap(fd, nbytes, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ | mmap.PROT_WRITE)
    mapping.madvise(mmap.MADV_HUGEPAGE if huge else mmap.MADV_NOHUGEPAGE)
    raw = torch.frombuffer(mapping, dtype=torch.uint8)
    err = int(torch.cuda.cudart().cudaHostRegister(raw.data_ptr(), nbytes, 0))
    if err:
        del raw
        mapping.close()
        os.close(fd)
        raise KernelLaunchFailed(f"{_LOOKUP}: cudaHostRegister({nbytes} bytes) failed: {err}")
    _TABLE.update(
        key=key,
        fd=fd,
        mapping=mapping,
        bytes=raw,
        weight=raw[:weight_bytes].view(table_rows, _HEAD_DIM),
        scales=raw[weight_bytes:].view(table_rows, _HEAD_DIM // _QUANT_BLOCK),
    )
    mapped_kb, huge_kb = _huge_pages_backing(raw.data_ptr())
    del raw
    share = huge_kb / mapped_kb if mapped_kb else 0.0
    if share < 0.98 if huge else share > 0.0:
        _release_table()
        raise ProfilerNotImplemented(
            f"{_LOOKUP}: {residency} got {share:.0%} huge pages (the host's "
            "transparent_hugepage/shmem_enabled decides; advise serves both residencies)"
        )
    _fill_table(torch, device, _TABLE["weight"], _TABLE["scales"])
    return _TABLE


def profile_engram_lookup_sglang_triton(
    num_tokens: int,
    local_heads: int,
    head_dim: int,
    quant_block_size: int,
    table_rows: int,
    residency: str,
    weight_dtype: object,
) -> ComputeMetrics:
    """Time one SGLang ``engram_gather`` call (sort + gather) on a shared host table."""
    _validate_args(
        num_tokens,
        local_heads,
        head_dim,
        quant_block_size,
        table_rows,
        residency,
        weight_dtype,
        backend=_LOOKUP,
        residencies=_RESIDENCIES,
    )
    try:
        import torch
        from sglang.kernels.ops.embeddings.engram_gather import engram_gather
        from sglang.srt.layers.engram import _sorted_host_reads
    except ImportError as exc:
        raise ProfilerNotImplemented(
            f"{_LOOKUP} requires the SGLang environment (sglang_env)"
        ) from exc
    try:
        device = torch.device("cuda", torch.cuda.current_device())
        table = _get_table(torch, device, table_rows, residency)
        weight, scales = table["weight"], table["scales"]
        w_ptr, s_ptr = weight.data_ptr(), scales.data_ptr()
        sort_ids = _sorted_host_reads(device.index)
        # SGLang's hash ids are int64 (EngramHasher.new_hash_ids).
        pool = build_id_pool(torch, device, num_tokens, local_heads, table_rows).long()
        out = torch.empty(
            (num_tokens * local_heads, _HEAD_DIM), dtype=torch.bfloat16, device=device
        )

        def lookup(ids: Any) -> None:
            engram_gather(
                w_ptr, s_ptr, ids.reshape(-1), out, _HEAD_DIM, _QUANT_BLOCK, sort_ids=sort_ids
            )

        # Bit-exact check on the first tokens of one pool entry (CPU index_select for a host table).
        lookup(pool[0])
        torch.cuda.synchronize()
        n_check = min(num_tokens, _CHECK_TOKENS)
        ids = pool[0][:n_check]
        ref = reference_rows(torch, weight, scales, ids.to(weight.device), _QUANT_BLOCK)
        got = out[: n_check * local_heads].view(n_check, local_heads, _HEAD_DIM).to(weight.device)
        mismatches = int((got.view(torch.int16) != ref.view(torch.int16)).sum().item())
        if mismatches:
            raise KernelLaunchFailed(
                f"{_LOOKUP} rows differ from the Torch lookup: {mismatches} values"
            )
        cursor = [0]

        def launch() -> None:
            index = cursor[0]
            cursor[0] = index + 1 if index + 1 < pool.shape[0] else 0
            lookup(pool[index])

        # The sort's kernels, copies and fills are part of the call.
        time_ms = Timer.cupti(launch, copies=COUNT_COPIES)
        energy_j = Energy.perf(launch, per_iter_time_ms=time_ms)
    except torch.OutOfMemoryError as exc:
        _release_table()
        raise OOMError(f"{_LOOKUP} ran out of memory") from exc
    except (KernelLaunchFailed, ProfilerNotImplemented, ValueError):
        raise
    except Exception as exc:
        raise KernelLaunchFailed(f"{_LOOKUP} failed: {exc}") from exc
    return ComputeMetrics(
        time_ms=float(time_ms),
        tflops=0.0,
        memory_bandwidth_gbps=float(
            logical_bytes(num_tokens, local_heads, head_dim, quant_block_size)
            / (time_ms / 1000.0)
            / 1e9
        ),
        energy_j=float(energy_j),
    )


def profile_engram_gate_sglang_triton(
    num_tokens: int, hc_mult: int, hidden_size: int, dtype: DType | str
) -> ComputeMetrics:
    """Time one SGLang ``fused_engram_gate`` launch."""
    if DType.from_value(dtype) is not DType.BF16:
        raise ValueError(f"{_GATE} requires dtype=bf16, got {dtype!r}")
    if min(num_tokens, hc_mult, hidden_size) < 1:
        raise ValueError(f"{_GATE} needs positive sizes")
    try:
        import torch
        from sglang.kernels.ops.embeddings.engram_gate import fused_engram_gate
    except ImportError as exc:
        raise ProfilerNotImplemented(
            f"{_GATE} requires the SGLang environment (sglang_env)"
        ) from exc
    # Scalars of the served model: they do not change the launch.
    eps, clamp, image_token_id = 1e-20, 1e-6, 129_264
    try:
        g = torch.Generator(device="cuda").manual_seed(0)
        t, hc, d = num_tokens, hc_mult, hidden_size
        x = torch.randn(t, hc, d, device="cuda", dtype=torch.bfloat16, generator=g)
        kv = torch.randn(t, (hc + 1) * d, device="cuda", dtype=torch.bfloat16, generator=g)
        q_w = (torch.rand(hc, d, device="cuda", generator=g) + 0.5).to(torch.bfloat16)
        k_w = (torch.rand(hc, d, device="cuda", generator=g) + 0.5).to(torch.bfloat16)

        input_ids = torch.arange(t, device="cuda")  # none is the image token

        def call() -> Any:
            return fused_engram_gate(x, kv, q_w, k_w, eps, clamp, input_ids, image_token_id)

        out = call()
        torch.cuda.synchronize()
        n = min(t, _CHECK_TOKENS)
        ref = reference(
            torch, x[:n], kv[:n].view(n, hc + 1, d), q_w.float() * k_w.float(), eps, clamp
        )
        err = ((out[:n].float() - ref).norm() / ref.norm().clamp_min(1e-30)).item()
        if not err <= 1e-2:
            raise KernelLaunchFailed(f"{_GATE} output mismatch: relative Frobenius error {err:.3e}")
        time_ms = Timer.cupti(call, warmup=3)
        energy_j = Energy.perf(call, per_iter_time_ms=time_ms)
    except (KernelLaunchFailed, ProfilerNotImplemented, ValueError):
        raise
    except Exception as exc:
        if exc.__class__.__name__ == "OutOfMemoryError":
            raise OOMError(f"{_GATE} ran out of memory") from exc
        raise KernelLaunchFailed(f"{_GATE} failed: {exc}") from exc
    # x read + kv read + out write, bf16.
    logical = 2 * (t * hc * d + t * (hc + 1) * d + t * hc * d)
    return ComputeMetrics(
        time_ms=float(time_ms),
        tflops=0.0,
        memory_bandwidth_gbps=float(logical / (time_ms / 1000.0) / 1e9),
        energy_j=float(energy_j),
    )


__all__ = ["profile_engram_gate_sglang_triton", "profile_engram_lookup_sglang_triton"]
