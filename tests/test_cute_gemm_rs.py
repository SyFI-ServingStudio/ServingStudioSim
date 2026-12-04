"""Unit tests for the ``cute_gemm_rs`` kernel registration and runner logic."""

from __future__ import annotations

import subprocess
import sys
from dataclasses import fields
from unittest.mock import patch

import pytest
import torch

from profiling.db.args import DType
from profiling.db.registry import MetricFamily, backend_supports, find_kernel_profiler_spec
from profiling.kernels.cute_gemm_rs import KIND, CuteGemmRsArgs
from profiling.runners.comm.cute_gemm_rs import (
    profile_cute_gemm_rs_batch,
    reference_gemm_rs,
    spec_error,
)
from profiling.runners.metrics import CommMetrics, RunnerResult


def test_registry_and_schema() -> None:
    """Catches field drift, wrong metric family, or missing vllm_env / SM100 gate."""
    assert tuple(f.name for f in fields(CuteGemmRsArgs)) == (
        "num_gpus",
        "m",
        "n",
        "k",
        "dtype",
        "fabric",
    )

    spec = find_kernel_profiler_spec(KIND, "vllm_cutedsl")
    assert spec.kernel_kind == "cute_gemm_rs"
    assert spec.table_name == "cute_gemm_rs"
    assert spec.metric_family is MetricFamily.COMM
    assert spec.subprocess_env == "vllm_env"
    assert spec.imex_channel is True
    assert spec.list_native is True
    assert backend_supports(KIND, "vllm_cutedsl", DType.BF16, gpu="NVIDIA B200")
    assert not backend_supports(KIND, "vllm_cutedsl", DType.BF16, gpu="NVIDIA H100")
    assert not backend_supports(KIND, "vllm_cutedsl", DType.FP8_E4M3, gpu="NVIDIA B200")


def test_kernel_module_is_lazy() -> None:
    """Catches accidental top-level torch/vllm imports in the kernel spec module."""
    out = subprocess.check_output(
        [
            sys.executable,
            "-c",
            (
                "import sys, profiling.kernels.cute_gemm_rs; "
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
        ({"num_gpus": 8, "m": 4096, "n": 8192, "k": 1024, "dtype": "bf16", "fabric": "nvlink"}, None),
        ({"num_gpus": 2, "m": 128, "n": 128, "k": 64, "dtype": "bf16", "fabric": "nvlink"}, None),
        ({"num_gpus": 3, "m": 4096, "n": 8192, "k": 1024, "dtype": "bf16", "fabric": "nvlink"}, "num_gpus"),
        ({"num_gpus": 8, "m": 0, "n": 8192, "k": 1024, "dtype": "bf16", "fabric": "nvlink"}, "m >= 1"),
        ({"num_gpus": 8, "m": 4096, "n": 192, "k": 1024, "dtype": "bf16", "fabric": "nvlink"}, "n % 128 == 0"),
        ({"num_gpus": 8, "m": 4096, "n": 8192, "k": 96, "dtype": "bf16", "fabric": "nvlink"}, "k % 64 == 0"),
        ({"num_gpus": 8, "m": 4096, "n": 8192, "k": 1024, "dtype": "fp16", "fabric": "nvlink"}, "bf16"),
        ({"num_gpus": 8, "m": 4096, "n": 8192, "k": 1024, "dtype": "bf16", "fabric": "ib"}, "nvlink"),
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


def test_reference_gemm_rs_cpu() -> None:
    """Catches wrong reduce-scatter slice indexing or accumulation order in the reference."""
    tp = 4
    m, n, k = 16, 128, 64
    gen = torch.Generator().manual_seed(7)
    xs = [torch.randn(m, k, dtype=torch.bfloat16, generator=gen) for _ in range(tp)]
    ws = [torch.randn(n, k, dtype=torch.bfloat16, generator=gen) for _ in range(tp)]

    got_per_rank = reference_gemm_rs(torch, xs, ws)
    assert len(got_per_rank) == tp
    full = sum(x.float() @ w.float().t() for x, w in zip(xs, ws, strict=True))
    for rank, got in enumerate(got_per_rank):
        expected = full[rank * (m // tp) : (rank + 1) * (m // tp)]
        assert got.shape == (m // tp, n)
        assert torch.allclose(got, expected, atol=1e-5, rtol=1e-5)


def test_profile_batch_forwards_and_formats() -> None:
    """Catches broken batch wiring between specs and run_comm_batch."""
    specs = [
        {"num_gpus": 8, "m": 1024, "n": 8192, "k": 1024, "dtype": "bf16", "fabric": "nvlink"},
        {"num_gpus": 8, "m": 4096, "n": 8192, "k": 1024, "dtype": "bf16", "fabric": "nvlink"},
    ]
    fake_results = [
        RunnerResult(metrics=CommMetrics(time_ms=0.12, algbw_gbps=100.0, busbw_gbps=87.5)),
        RunnerResult(metrics=CommMetrics(time_ms=0.34, algbw_gbps=200.0, busbw_gbps=175.0)),
    ]

    with patch("profiling.runners.comm.cute_gemm_rs.run_comm_batch", return_value=fake_results) as mock_run:
        res = profile_cute_gemm_rs_batch(specs)

    mock_run.assert_called_once()
    assert res == fake_results
