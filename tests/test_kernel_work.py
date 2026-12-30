"""Fused compute + communication kinds report both halves of their work."""

from __future__ import annotations

import pytest

from profiling.db.args import DType
from profiling.db.doc import kernel_doc
from profiling.db.registry import iter_kernel_profiler_specs
from profiling.db.work import (
    FusedMetrics,
    KernelWork,
    ep_exchange_bytes,
    kernel_work_fn,
    with_work,
)
from profiling.kernels.cute_gemm_rs import CuteGemmRsArgs
from profiling.kernels.fused_ag_gemm import FusedAgGemmArgs
from profiling.runners.metrics import CommMetrics, ComputeMetrics


def test_every_fused_kind_defines_its_work() -> None:
    # Catches a new fuses_communication kind whose rows lack FLOPs/HBM bytes or
    # network bytes, which leaves its optimality limit near zero.
    kinds = {spec.kernel_kind for spec in iter_kernel_profiler_specs()}
    fused = {kind for kind in kinds if (doc := kernel_doc(kind)) and doc.fuses_communication}
    assert fused
    assert {kind for kind in fused if kernel_work_fn(kind) is None} == set()


def test_fused_gemm_comm_row_gains_flops_and_hbm_rates() -> None:
    args = FusedAgGemmArgs(num_gpus=8, m=8192, n=1280, k=8192, dtype=DType.BF16, fabric="nvlink")
    work = kernel_work_fn("fused_ag_gemm")(args)
    assert work.flops == 2 * 8192 * 1280 * 8192
    assert work.hbm_bytes == (8192 * 8192 + 1280 * 8192 + 8192 * 1280) * 2
    row = CommMetrics(time_ms=2.0, algbw_gbps=60.0, busbw_gbps=50.0)
    fused = with_work(row, work)
    assert isinstance(fused, FusedMetrics)
    assert fused.busbw_gbps == 50.0
    assert fused.tflops == pytest.approx(work.flops / 2e-3 / 1e12)
    assert fused.memory_bandwidth_gbps == pytest.approx(work.hbm_bytes / 2e-3 / 1e9)


def test_reduce_scatter_gemm_writes_only_its_output_shard() -> None:
    args = CuteGemmRsArgs(num_gpus=8, m=1000, n=256, k=1024, dtype=DType.BF16, fabric="nvlink")
    work = kernel_work_fn("cute_gemm_rs")(args)
    assert work.hbm_bytes == (1000 * 1024 + 256 * 1024 + 125 * 256) * 2


def test_compute_row_keeps_its_rates_and_gains_network_bytes() -> None:
    row = ComputeMetrics(time_ms=1.0, tflops=100.0, memory_bandwidth_gbps=2000.0)
    fused = with_work(row, KernelWork(network_bytes=4e8))
    assert (fused.tflops, fused.memory_bandwidth_gbps) == (100.0, 2000.0)
    assert fused.busbw_gbps == pytest.approx(400.0)


def test_ep_exchange_counts_the_busiest_direction_of_the_busiest_gpu() -> None:
    # 4 GPUs, one slot each; GPU 0 receives 40 rows, others 0. Own rows: 10 tokens x 2.
    # GPU 0 inbound = 40·¾·1 + 20·¾·2 = 60; outbound = 20·¾·1 + 40·¾·2 = 75.
    assert ep_exchange_bytes((40, 0, 0, 0), 4, 10, 2, 1.0, 2.0) == pytest.approx(75.0)
    assert ep_exchange_bytes((40,), 1, 10, 2, 1.0, 2.0) == 0.0
