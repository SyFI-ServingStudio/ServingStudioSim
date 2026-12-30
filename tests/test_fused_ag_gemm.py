"""Unit tests for the ``fused_ag_gemm`` kernel registration and runner logic."""

from __future__ import annotations

import subprocess
import sys
from dataclasses import fields
from unittest.mock import patch

import pytest
import torch

from profiling.db.args import DType
from profiling.db.registry import MetricFamily, backend_supports, find_kernel_profiler_spec
from profiling.kernels.fused_ag_gemm import KIND, FusedAgGemmArgs
from profiling.runners.comm.fused_ag_gemm import (
    profile_fused_ag_gemm_batch,
    reference_ag_gemm,
    spec_error,
)
from profiling.runners.metrics import CommMetrics, RunnerResult


def test_registry_and_schema() -> None:
    """Catches field drift, wrong metric family, or missing vllm_env / BF16 gate."""
    assert tuple(f.name for f in fields(FusedAgGemmArgs)) == (
        "num_gpus",
        "m",
        "n",
        "k",
        "dtype",
        "fabric",
    )

    spec = find_kernel_profiler_spec(KIND, "vllm_symm_mem")
    assert spec.kernel_kind == "fused_ag_gemm"
    assert spec.table_name == "fused_ag_gemm"
    assert spec.metric_family is MetricFamily.COMM
    assert spec.subprocess_env == "vllm_env"
    assert spec.imex_channel is True
    assert spec.list_native is True
    assert backend_supports(KIND, "vllm_symm_mem", DType.BF16, gpu="NVIDIA B200")
    assert backend_supports(KIND, "vllm_symm_mem", DType.BF16, gpu="NVIDIA H100")
    assert not backend_supports(KIND, "vllm_symm_mem", DType.FP8_E4M3, gpu="NVIDIA B200")


def test_kernel_module_is_lazy() -> None:
    """Catches accidental top-level torch/vllm imports in the kernel spec module."""
    out = subprocess.check_output(
        [
            sys.executable,
            "-c",
            (
                "import sys, profiling.kernels.fused_ag_gemm; "
                "assert 'torch' not in sys.modules; "
                "assert 'vllm' not in sys.modules; "
                "print('ok')"
            ),
        ],
        text=True,
    )
    assert out.strip() == "ok"


@pytest.mark.parametrize(
    ("spec", "expected_substr"),
    [
        ({"num_gpus": 8, "m": 4096, "n": 1280, "k": 8192, "dtype": "bf16", "fabric": "nvlink"}, None),
        ({"num_gpus": 8, "m": 2048, "n": 1280, "k": 8192, "dtype": "bf16", "fabric": "nvlink"}, None),
        ({"num_gpus": 8, "m": 2112, "n": 1280, "k": 8192, "dtype": "bf16", "fabric": "nvlink"}, None),
        ({"num_gpus": 1, "m": 256, "n": 1280, "k": 8192, "dtype": "bf16", "fabric": "nvlink"}, "num_gpus"),
        ({"num_gpus": 8, "m": 250, "n": 1280, "k": 8192, "dtype": "bf16", "fabric": "nvlink"}, "m % num_gpus == 0"),
        ({"num_gpus": 8, "m": 0, "n": 1280, "k": 8192, "dtype": "bf16", "fabric": "nvlink"}, "m >= num_gpus"),
        ({"num_gpus": 8, "m": 256, "n": 0, "k": 8192, "dtype": "bf16", "fabric": "nvlink"}, "positive n and k"),
        ({"num_gpus": 8, "m": 256, "n": 1280, "k": 0, "dtype": "bf16", "fabric": "nvlink"}, "positive n and k"),
        ({"num_gpus": 8, "m": 256, "n": 1280, "k": 8192, "dtype": "fp16", "fabric": "nvlink"}, "bf16"),
        ({"num_gpus": 8, "m": 256, "n": 1280, "k": 8192, "dtype": "bf16", "fabric": "ib"}, "nvlink"),
    ],
)
def test_spec_error_validation(spec: dict, expected_substr: str | None) -> None:
    """Catches invalid geometries slipping through to GPU launch or valid ones being rejected."""
    err = spec_error(spec)
    if expected_substr is None:
        assert err is None
    else:
        assert err is not None
        assert expected_substr in err


def test_reference_ag_gemm_cpu() -> None:
    """Catches wrong all-gather concatenation or weight transpose in the reference."""
    tp = 4
    m_shard, n, k = 8, 32, 64
    gen = torch.Generator().manual_seed(11)
    x_shards = [torch.randn(m_shard, k, dtype=torch.bfloat16, generator=gen) for _ in range(tp)]
    ws = [torch.randn(n, k, dtype=torch.bfloat16, generator=gen) for _ in range(tp)]

    got_per_rank = reference_ag_gemm(torch, x_shards, ws)
    assert len(got_per_rank) == tp
    full_x = torch.cat(x_shards, dim=0).float()
    for rank, got in enumerate(got_per_rank):
        expected = full_x @ ws[rank].float().t()
        assert got.shape == (tp * m_shard, n)
        assert torch.allclose(got, expected, atol=1e-5, rtol=1e-5)


def test_profile_batch_forwards_and_formats() -> None:
    """Catches broken batch wiring between specs and run_comm_batch."""
    specs = [
        {"num_gpus": 8, "m": 2048, "n": 1280, "k": 8192, "dtype": "bf16", "fabric": "nvlink"},
        {"num_gpus": 8, "m": 2112, "n": 1280, "k": 8192, "dtype": "bf16", "fabric": "nvlink"},
    ]
    fake_results = [
        RunnerResult(metrics=CommMetrics(time_ms=0.18, algbw_gbps=120.0, busbw_gbps=105.0)),
        RunnerResult(metrics=CommMetrics(time_ms=0.25, algbw_gbps=140.0, busbw_gbps=122.5)),
    ]

    with patch("profiling.runners.comm.fused_ag_gemm.run_comm_batch", return_value=fake_results) as mock_run:
        res = profile_fused_ag_gemm_batch(specs)

    mock_run.assert_called_once()
    assert res == fake_results
