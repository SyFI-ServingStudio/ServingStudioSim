"""CPU contract tests for FlashInfer's shape-aware standalone all-reduce."""

from __future__ import annotations

import subprocess
import sys

import pytest

from profiling.db.args import DType
from profiling.db.registry import find_kernel_profiler_spec
from profiling.kernels.all_reduce_fusion import KIND, AllReduceFusionArgs


def test_args_field_contract_matches_runner_kwargs():
    assert list(AllReduceFusionArgs.__dataclass_fields__) == [
        "num_gpus",
        "num_tokens",
        "hidden_dim",
        "dtype",
        "fabric",
    ]


def test_registry_contract_and_capability_gate():
    spec = find_kernel_profiler_spec(KIND, "flashinfer_trtllm")
    assert spec.table_name == KIND
    assert spec.args_schema is AllReduceFusionArgs
    assert spec.subprocess_env == "flashinfer_pip_env"
    assert spec.list_native is True
    assert spec.gpu_count_fn is not None
    assert spec.gpu_count_fn({"num_gpus": 4}) == 4
    assert spec.supports.allows(DType.BF16, gpu="NVIDIA B200")
    assert not spec.supports.allows(DType.FP16, gpu="NVIDIA B200")
    assert spec.supports.allows(DType.BF16, gpu="NVIDIA H200")


def test_kernel_import_is_lazy():
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; import profiling.kernels.all_reduce_fusion; "
                "print('profiling.runners.comm.flashinfer_trtllm' in sys.modules)"
            ),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert completed.stdout.strip() == "False"


def test_mnnvl_registry_row_runs_in_production_flashinfer_env():
    # Catches the row silently falling back to the project venv's older FlashInfer.
    spec = find_kernel_profiler_spec(KIND, "flashinfer_mnnvl")
    assert spec.args_schema is AllReduceFusionArgs
    assert spec.subprocess_env == "vllm_env"
    assert spec.list_native is True
    assert spec.gpu_count_fn({"num_gpus": 4}) == 4
    assert spec.supports.allows(DType.BF16, gpu="NVIDIA B200")
    assert not spec.supports.allows(DType.FP16, gpu="NVIDIA B200")
    # The runner carries vLLM's SM100 and SM103 budgets, which vLLM keys by the
    # exact capability: measuring H200 under either would size the wrong workspace.
    assert spec.supports.allows(DType.BF16, gpu="NVIDIA B300")
    assert not spec.supports.allows(DType.BF16, gpu="NVIDIA H200")


def test_mnnvl_budget_follows_the_device_capability():
    from profiling.runners.comm.flashinfer_mnnvl import max_workspace_bytes

    # vLLM FI_ALLREDUCE_FUSION_MAX_SIZE_MB: TP8 is 1 MiB on SM100, 4 MiB on SM103.
    assert max_workspace_bytes(8, (10, 0)) == 1 << 20
    assert max_workspace_bytes(8, (10, 3)) == 4 << 20
    with pytest.raises(Exception, match="capability"):
        max_workspace_bytes(8, (9, 0))


def test_mnnvl_oneshot_rule_matches_flashinfer_threshold():
    # GLM-5.3-Flash decode (T=32) is one-shot; one more token flips to two-shot.
    from profiling.runners.comm.flashinfer_mnnvl import uses_oneshot

    assert uses_oneshot(4, 32, 4096, DType.BF16)
    assert not uses_oneshot(4, 33, 4096, DType.BF16)
    assert uses_oneshot(8, 16, 4096, DType.BF16)
    assert not uses_oneshot(8, 17, 4096, DType.BF16)
    # Hidden 5120 at TP4: one-shot through T=25, so a
    # T=48 decode runs twoshotAllreduceKernel.
    assert uses_oneshot(4, 25, 5120, DType.BF16)
    assert not uses_oneshot(4, 26, 5120, DType.BF16)


def test_mnnvl_batch_rejects_non_production_specs_and_forwards_the_rest(monkeypatch):
    # Catches measuring shapes vLLM never routes to FlashInfer (over the SM100
    # TP4 32 MiB budget, or off NVLink) and misaligned per-spec results.
    from profiling.runners.comm import flashinfer_mnnvl
    from profiling.runners.metrics import CommMetrics, RunnerResult

    def spec(num_tokens: int, fabric: str = "nvlink") -> dict:
        return {
            "num_gpus": 4,
            "num_tokens": num_tokens,
            "hidden_dim": 4096,
            "dtype": "bf16",
            "fabric": fabric,
        }

    forwarded: list[list[dict]] = []

    def fake_run_comm_batch(launcher, per_rank_fn, kwargs_list):
        forwarded.append(kwargs_list)
        return [
            RunnerResult(
                metrics=CommMetrics(time_ms=float(s["num_tokens"]), algbw_gbps=0.0, busbw_gbps=0.0)
            )
            for s in kwargs_list
        ]

    monkeypatch.setattr(flashinfer_mnnvl, "run_comm_batch", fake_run_comm_batch)
    results = flashinfer_mnnvl.profile_all_reduce_fusion_batch(
        [spec(32), spec(4097), spec(4096), spec(32, fabric="pcie")]
    )

    assert [s["num_tokens"] for s in forwarded[0]] == [32, 4096]
    assert results[0].metrics.time_ms == 32.0
    assert "budget" in results[1].error
    assert results[2].metrics.time_ms == 4096.0
    assert "NVLink" in results[3].error


def test_unbudgeted_backend_lifts_only_the_byte_budget():
    # The unbudgeted row exists to measure past vLLM's budget; it must still
    # refuse what the MNNVL kernel itself cannot run.
    from profiling.runners.comm.flashinfer_mnnvl import spec_error, unbudgeted_spec_error

    over_budget = {
        "num_gpus": 8,
        "num_tokens": 2048,
        "hidden_dim": 4096,
        "dtype": "bf16",
        "fabric": "nvlink",
    }
    assert "budget" in spec_error(over_budget)
    assert unbudgeted_spec_error(over_budget) is None
    assert "NVLink" in unbudgeted_spec_error({**over_budget, "fabric": "pcie"})
    # vLLM's SM100 table stops at TP16 (multi-node MNNVL over GB200 trays).
    assert unbudgeted_spec_error({**over_budget, "num_gpus": 16}) is None
    assert "TP" in unbudgeted_spec_error({**over_budget, "num_gpus": 32})
