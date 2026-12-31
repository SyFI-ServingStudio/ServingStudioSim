"""SGLang's Engram kernels: the lookup in a host table, and the gate.

``engram_lookup:sglang_triton`` -- ``EngramEmbedding.forward`` (``srt/layers/engram.py``) with the
table in host memory (``--engram-config '{"placement": "cpu"}'``). The call is ``engram_gather``
(``kernels/ops/embeddings/engram_gather.py``): one Triton program per hashed id, after a
``torch.sort`` of the ids where the GPU does not use the host page tables
(``_sorted_host_reads``), which is every PCIe GPU. The row times both. ``residency`` names the
two deployments, which do different work and never stand in for each other:

- ``host_shared`` (``"replication": "per_node"``): one table for all ranks of the host. Every rank
  reads all its hash columns, and no all-reduce follows.
- ``host_private`` (``"replication": "none"``): each rank holds its own columns of the table. The
  call still takes the ids of all ``hash_heads`` columns and writes zeros for the ones other ranks
  own; an all-reduce over the ranks, priced by its own kernel, completes the rows.

``_HostTable`` itself allocates the table. SGLang expects lookups about ten times slower when the
host gives it no huge pages, so the runner refuses to time such a table: ``host_shared`` needs
``transparent_hugepage/shmem_enabled`` to allow them, the anonymous tables need ``enabled`` to.

The time also depends on PCIe and the host's memory, not on the GPU alone. One GPU reads here;
several that read one host's memory at once may each be slower.

``engram_lookup:sglang_triton_anonymous_table`` -- the ``host_shared`` call on a table in anonymous
memory of this process, as ``host_private`` allocates it. It approximates the lookup on a host that
gives shared memory huge pages, measured on one that gives them to anonymous memory only: the
kernel, its ids, the 2 MiB pages and the registration (``cudaHostRegister``, flags 0) are the same.
In the engine each rank fills, and so places, its own rows of a shared table, on several NUMA nodes
when the GPUs are; here one process places them all.

``engram_gate:sglang_triton`` -- ``fused_engram_gate`` (``kernels/ops/embeddings/engram_gate.py``),
one Triton program per token and stream, out of place. A model whose config has a vision tower
passes the token ids too, for text batches as well: rows of image tokens stay ungated.
"""

from __future__ import annotations

import atexit
import gc
import os
import sys
import time
from types import SimpleNamespace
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
_ANONYMOUS_LOOKUP = "engram_lookup:sglang_triton_anonymous_table"
_GATE = "engram_gate:sglang_triton"
_HEAD_DIM = 256
_QUANT_BLOCK = 32
# backend -> residency -> _HostTable's replication, which decides the mapping
_REPLICATION = {
    _LOOKUP: {"host_shared": "per_node", "host_private": "none"},
    _ANONYMOUS_LOOKUP: {"host_shared": "none"},
}
# replication -> the host setting that allows its mapping huge pages
_HUGE_PAGE_KNOB = {"per_node": "shmem_enabled", "none": "enabled"}
_HUGE_PAGE_MODES = ("always", "within_size", "advise", "madvise", "force")
_MIN_HUGE_SHARE = 0.98
_CHECK_TOKENS = 256
_TABLE: dict[str, Any] = {}


def _release_table() -> None:
    if not _TABLE:
        return
    import torch

    torch.cuda.synchronize()
    host = _TABLE.pop("host")
    _TABLE.clear()
    torch.cuda.cudart().cudaHostUnregister(host.bytes.data_ptr())
    # mmap refuses to close while a tensor still views it.
    host.bytes = None
    gc.collect()
    try:
        host.mm.close()
    except BufferError:
        pass  # a caller still holds a view; the mapping goes with the process
    if host.fd is not None:
        os.close(host.fd)


atexit.register(_release_table)


def _require_huge_pages(replication: str, mode: str, mapped_kb: int, huge_kb: int) -> None:
    """Refuse a table on base pages: its time belongs to the host's setting, not to the kernel."""
    if mode not in _HUGE_PAGE_MODES or huge_kb < mapped_kb * _MIN_HUGE_SHARE:
        raise ProfilerNotImplemented(
            f"engram_lookup: a table of replication {replication} needs huge pages; "
            f"transparent_hugepage/{_HUGE_PAGE_KNOB[replication]} is {mode!r}, "
            f"{huge_kb} of {mapped_kb} KiB are huge"
        )


def _get_table(torch: Any, device: Any, table_rows: int, replication: str) -> dict[str, Any]:
    from sglang.srt.layers.engram import _HostTable, _huge_pages_backing, _thp_mode

    # Ids stay below table_rows, so a larger table serves them from the same pages.
    if _TABLE.get("replication") == replication and len(_TABLE["weight"]) >= table_rows:
        return _TABLE
    _release_table()
    mode = _thp_mode(_HUGE_PAGE_KNOB[replication])
    _require_huge_pages(replication, mode, 0, 0)  # before tens of GiB are allocated
    weight_bytes = table_rows * _HEAD_DIM
    nbytes = weight_bytes + table_rows * (_HEAD_DIM // _QUANT_BLOCK)
    # This process is the only rank.
    group = SimpleNamespace(
        rank_in_group=0, barrier=lambda: None, broadcast_object=lambda value, src: value
    )
    began = time.perf_counter()
    host = _HostTable(replication, nbytes, "engram_table", group)
    allocated = time.perf_counter()
    raw = host.bytes
    _TABLE.update(
        replication=replication,
        host=host,
        weight=raw[:weight_bytes].view(table_rows, _HEAD_DIM),
        scales=raw[weight_bytes:].view(table_rows, _HEAD_DIM // _QUANT_BLOCK),
    )
    _fill_table(torch, device, _TABLE["weight"], _TABLE["scales"])
    host.dirty = True
    host.finish_load("engram_lookup")
    mapped_kb, huge_kb = _huge_pages_backing(raw.data_ptr())
    print(
        f"VIBESIM_DIAG engram_lookup: {nbytes / 2**30:.1f} GiB table, "
        f"{huge_kb / max(mapped_kb, 1):.1%} huge: "
        f"pages and registration {allocated - began:.1f} s, "
        f"fill and check {time.perf_counter() - allocated:.1f} s",
        file=sys.stderr,
        flush=True,
    )
    del raw
    try:
        _require_huge_pages(replication, mode, mapped_kb, huge_kb)
    except ProfilerNotImplemented:
        del host
        _release_table()
        raise
    return _TABLE


def _hash_columns(residency: str, local_heads: int, hash_heads: int | None) -> int:
    """Hash columns of the ids one call takes."""
    columns = local_heads if hash_heads is None else hash_heads
    if residency == "host_shared" and columns != local_heads:
        raise ValueError(f"{_LOOKUP}: a host_shared table holds every hash column")
    if residency == "host_private" and (columns <= local_heads or columns % local_heads):
        raise ValueError(
            f"{_LOOKUP}: host_private needs hash_heads, a multiple of local_heads={local_heads}"
        )
    return columns


def _profile_lookup(
    backend: str,
    *,
    num_tokens: int,
    local_heads: int,
    head_dim: int,
    quant_block_size: int,
    table_rows: int,
    residency: str,
    weight_dtype: object,
    hash_heads: int | None = None,
) -> ComputeMetrics:
    """Time one SGLang ``engram_gather`` call (sort + gather) on a host table."""
    replications = _REPLICATION[backend]
    _validate_args(
        num_tokens,
        local_heads,
        head_dim,
        quant_block_size,
        table_rows,
        residency,
        weight_dtype,
        backend=backend,
        residencies=tuple(replications),
    )
    columns = _hash_columns(residency, local_heads, hash_heads)
    try:
        import torch
        from sglang.kernels.ops.embeddings.engram_gather import engram_gather
        from sglang.srt.layers.engram import _sorted_host_reads
    except ImportError as exc:
        raise ProfilerNotImplemented(
            f"{backend} requires the SGLang environment (sglang_env)"
        ) from exc
    try:
        device = torch.device("cuda", torch.cuda.current_device())
        table = _get_table(torch, device, table_rows, replications[residency])
        w_ptr = table["host"].device_ptr
        s_ptr = w_ptr + table["weight"].numel()
        weight, scales = table["weight"][:table_rows], table["scales"][:table_rows]
        sort_ids = _sorted_host_reads(device.index)
        # This rank owns the first local_heads columns, whose ids fall in its rows.
        all_rows = table_rows * columns // local_heads
        # SGLang's hash ids are int64 (EngramHasher.new_hash_ids).
        pool = build_id_pool(torch, device, num_tokens, columns, all_rows).long()
        out = torch.empty((num_tokens * columns, _HEAD_DIM), dtype=torch.bfloat16, device=device)
        # Only a rank's own part of the table is given bounds (EngramEmbedding._owned_rows).
        bounds = {"row_lo": 0, "row_hi": table_rows} if residency == "host_private" else {}

        def lookup(ids: Any) -> None:
            engram_gather(
                w_ptr,
                s_ptr,
                ids.reshape(-1),
                out,
                _HEAD_DIM,
                _QUANT_BLOCK,
                sort_ids=sort_ids,
                **bounds,
            )

        # Bit-exact check on the first tokens of one pool entry (CPU index_select for a host table).
        lookup(pool[0])
        torch.cuda.synchronize()
        n_check = min(num_tokens, _CHECK_TOKENS)
        ids = pool[0][:n_check]
        ref = reference_rows(torch, weight, scales, ids.to(weight.device), _QUANT_BLOCK)
        got = out[: n_check * columns].view(n_check, columns, _HEAD_DIM).to(weight.device)
        mismatches = int((got.view(torch.int16) != ref.view(torch.int16)).sum().item())
        if mismatches:
            raise KernelLaunchFailed(
                f"{backend} rows differ from the Torch lookup: {mismatches} values"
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
        raise OOMError(f"{backend} ran out of memory") from exc
    except (KernelLaunchFailed, ProfilerNotImplemented, ValueError):
        raise
    except Exception as exc:
        raise KernelLaunchFailed(f"{backend} failed: {exc}") from exc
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


def profile_engram_lookup_sglang_triton(**args: Any) -> ComputeMetrics:
    return _profile_lookup(_LOOKUP, **args)


def profile_engram_lookup_sglang_triton_anonymous_table(**args: Any) -> ComputeMetrics:
    return _profile_lookup(_ANONYMOUS_LOOKUP, **args)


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


__all__ = [
    "profile_engram_gate_sglang_triton",
    "profile_engram_lookup_sglang_triton",
    "profile_engram_lookup_sglang_triton_anonymous_table",
]
