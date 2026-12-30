"""An AMD backend is measured on an AMD card of this host, whichever path asks.

``amd-smi``, the worker process and the profiler's events are the seams; the kernel
itself runs only on an AMD GPU.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from profiling import perf_api, plan
from profiling.cli import main as cli_main
from profiling.container import images
from profiling.db import table as table_module
from profiling.db.registry import find_kernel_profiler_spec, iter_kernel_profiler_specs
from profiling.db.table import Table
from profiling.exec import amd_smi, local, local_worker
from profiling.exec.env import ContainerProfileEnv, ProfileEnv
from profiling.gpu_policy import NO_GPU_ENV
from profiling.profilers import rocm
from profiling.profilers.rocm import KernelSpan

KIND, BACKEND = "kda_recurrent_decode", "vllm_rocm_triton"
SPEC = {"batch_size": 1, "num_heads": 64, "head_dim": 128, "dtype": "bf16"}
NAME = "AMD Instinct MI300X"
UUIDS = ["GPU-00000000000000aa", "GPU-00000000000000bb"]


def _smi(partition: str = "SPX", used_mb: tuple[int, int] = (10, 10)):
    """An ``amd-smi`` of two cards that numbers them the other way round from HIP."""

    def run(*arguments: str):
        if arguments[0] == "list":
            return [{"gpu": gpu, "hip_id": 1 - gpu, "hip_uuid": UUIDS[1 - gpu]} for gpu in range(2)]
        facts = {
            "static": lambda gpu: {
                "asic": {"market_name": NAME},
                "partition": {"accelerator_partition": partition},
            },
            "metric": lambda gpu: {
                "mem_usage": {"used_vram": {"value": used_mb[1 - gpu], "unit": "MB"}},
                "usage": {"gfx_activity": {"value": 0, "unit": "%"}},
            },
        }[arguments[0]]
        return {"gpu_data": [{"gpu": gpu} | facts(gpu) for gpu in range(2)]}

    return run


@pytest.fixture(autouse=True)
def amd_host(monkeypatch):
    for name in ("CUDA", "HIP", "ROCR"):
        monkeypatch.delenv(f"{name}_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv(NO_GPU_ENV, raising=False)
    monkeypatch.delenv("VIBESIM_PROFILE_GPUS", raising=False)
    monkeypatch.setattr(amd_smi, "_amd_smi", _smi())
    monkeypatch.setattr(
        local, "_nvidia_smi_xml", lambda: pytest.fail("an AMD request asked nvidia-smi")
    )
    monkeypatch.setattr(
        local, "_nvidia_smi_query", lambda *_: pytest.fail("an AMD request asked nvidia-smi")
    )
    monkeypatch.setattr(table_module, "_driver_version", lambda: None)


@pytest.fixture
def worker(monkeypatch):
    """The worker process: records its environment and answers like a ROCm worker."""
    seen = {"env": [], "envs_asked": [], "gpu_name": NAME, "swap_uuid": None}

    def resolve(name):
        seen["envs_asked"].append(name)
        return ProfileEnv(name, Path(sys.executable))

    real_run = subprocess.run

    def run(cmd, **options):
        if "--worker-input" not in cmd:
            return real_run(cmd, **options)
        env = options["env"]
        seen["env"].append(env)
        specs = json.loads(Path(cmd[cmd.index("--worker-input") + 1]).read_text())["specs"]
        metrics = {
            "kind": "compute",
            "time_ms": 1.0,
            "tflops": 1.0,
            "memory_bandwidth_gbps": 1.0,
            "energy_j": 0.0,
        }
        result = {"ok": True, "metrics": metrics, "gpu_name": seen["gpu_name"]}
        output = {
            "results": [result] * len(specs),
            "gpu_uuids": seen["swap_uuid"] or env["CUDA_VISIBLE_DEVICES"].split(","),
        }
        Path(cmd[cmd.index("--worker-output") + 1]).write_text(json.dumps(output))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(local, "resolve_profile_env", resolve)
    monkeypatch.setattr(local.subprocess, "run", run)
    return seen


def _rows(db: Path) -> list[tuple]:
    if not db.exists():
        return []
    table = Table(find_kernel_profiler_spec(KIND, BACKEND), db)
    return [table.metadata().row_count]


def _query(db: Path) -> None:
    perf_api.get_kda_recurrent_decode_times([SPEC], backend=BACKEND, gpu_name="MI300X")


def _cache_build(db: Path) -> None:
    perf_api.begin_collect()
    plan.active_collector().record(KIND, BACKEND, [SPEC], gpu_name="MI300X")
    perf_api.issue_collected(1)


def _cli_fill(db: Path) -> None:
    collector = plan.WorkCollector()
    collector.record(KIND, BACKEND, [SPEC], gpu_name="MI300X")
    work = db.parent / "work.json"
    plan.write_units(collector, work)
    assert cli_main(["fill", "--work", str(work), "--db", str(db)]) == 0


@pytest.mark.parametrize("ask", [_query, _cache_build, _cli_fill])
def test_every_path_measures_the_same_row_on_an_amd_card(tmp_path, monkeypatch, worker, ask):
    monkeypatch.setattr(perf_api, "DB_PATH", tmp_path / "db")
    monkeypatch.setattr(perf_api, "_jit_enabled", True)
    ask(tmp_path / "db")
    assert worker["envs_asked"] == ["vllm_rocm_env"]
    (env,) = worker["env"]
    assert env["CUDA_VISIBLE_DEVICES"] in UUIDS
    # Stored under the name asked for; found again without a worker.
    (row,) = perf_api.get_kda_recurrent_decode_times([SPEC], backend=BACKEND, gpu_name="MI300X")
    assert row.time_ms == 1.0
    assert len(worker["env"]) == 1


@pytest.mark.parametrize(
    "wrong",
    [
        {"swap_uuid": [UUIDS[1]]},  # the other card of the same model
        {"swap_uuid": UUIDS},  # both cards
        {"gpu_name": "NVIDIA B200"},
        {"gpu_name": None},
    ],
)
def test_a_worker_that_saw_another_card_stores_no_row(tmp_path, monkeypatch, worker, wrong):
    worker.update(wrong)
    monkeypatch.setenv("VIBESIM_PROFILE_GPUS", "0")
    monkeypatch.setattr(perf_api, "DB_PATH", tmp_path / "db")
    with pytest.raises((RuntimeError, ValueError, KeyError)):
        _cache_build(tmp_path / "db")
    assert _rows(tmp_path / "db") in ([], [0])


def test_every_amd_backend_names_the_rocm_image_and_only_it():
    amd = [spec for spec in iter_kernel_profiler_specs() if spec.supports.vendor == "AMD"]
    assert amd
    for spec in amd:
        assert images.IMAGES["vllm-rocm"].envs == (spec.subprocess_env,), spec.backend


def test_a_cuda_unit_and_an_amd_unit_are_not_issued_together():
    collector = plan.WorkCollector()
    collector.record(KIND, BACKEND, [SPEC])
    collector.record(KIND, "vllm_triton", [SPEC])
    with pytest.raises(RuntimeError, match=r"\['AMD', 'NVIDIA'\]"):
        plan.gpus_to_issue_on(collector)


def test_idle_cards_go_by_hip_index_and_the_parents_mask(monkeypatch):
    assert local.find_idle_gpus("AMD") == [0, 1]
    assert local.gpu_uuids_for_indices([1, 0], "AMD") == [UUIDS[1], UUIDS[0]]
    monkeypatch.setattr(amd_smi, "_amd_smi", _smi(used_mb=(5000, 10)))
    assert local.find_idle_gpus("AMD") == [1]
    monkeypatch.setattr(amd_smi, "_amd_smi", _smi())
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", f"{UUIDS[1]},0")
    assert local.find_idle_gpus("AMD") == [1, 0]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    with pytest.raises(RuntimeError, match="set to different GPUs"):
        local.find_idle_gpus("AMD")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "")
    assert local.find_idle_gpus("AMD") == []


def test_a_partitioned_card_is_refused(monkeypatch):
    monkeypatch.setattr(amd_smi, "_amd_smi", _smi(partition="CPX"))
    with pytest.raises(RuntimeError, match="partitioned"):
        local.find_idle_gpus("AMD")


def test_a_host_without_amd_smi_has_no_amd_card(monkeypatch):
    def absent(*_):
        raise FileNotFoundError("amd-smi")

    monkeypatch.setattr(amd_smi, "_amd_smi", absent)
    assert local.find_idle_gpus("AMD") == []


def test_an_amd_worker_starts_in_no_container(monkeypatch):
    image = ContainerProfileEnv("vllm_rocm_env", "vibesim-profiler-vllm-rocm:x", "/usr/bin/python3")
    monkeypatch.setattr(local, "resolve_profile_env", lambda _name: image)
    monkeypatch.setattr(ContainerProfileEnv, "validate", lambda _self: None)
    with pytest.raises(RuntimeError, match="in-image"):
        local.LocalGpuChunk([0], "AMD").run(KIND, [SPEC | {"backend": BACKEND}])


def test_a_rocm_worker_reports_hips_uuid(monkeypatch):
    # What torch 2.14.0+rocm10.1.0 gives for the MI210 that HIP calls GPU-75472377c82109e9.
    import torch

    monkeypatch.setattr(torch.version, "hip", "7.16.26385", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _index: type("Properties", (), {"uuid": "37353437-3233-3737-6338-323130396539"}),
    )
    assert local_worker._visible_gpu_uuids() == ["GPU-75472377c82109e9"]


def test_the_rocm_image_is_the_vllm_release_the_cuda_image_pins():
    dockerfile = (images.REPO_ROOT / "profiling/container/vllm_rocm.Dockerfile").read_text()
    base = (images.REPO_ROOT / "reference_engines/vllm/BASE.yaml").read_text()
    (rocm_tag,) = re.findall(r"^# docker\.io/vllm/vllm-openai-rocm:(\S+)$", dockerfile, re.M)
    (cuda_tag,) = re.findall(r"^image: docker\.io/vllm/vllm-openai:(\S+)$", base, re.M)
    assert rocm_tag == cuda_tag


def test_a_window_reads_in_launch_order():
    # An MI210 window once came back complete, with a kernel set before its predecessor.
    events = [(2, "decode"), (1, "clear"), (3, "clear"), (4, "decode")]
    spans = [KernelSpan(launch, 1000, name) for launch, name in events]
    assert rocm.per_launch_ms(sorted(spans), ["clear"], ["decode"], 2) == [0.001, 0.001]


def _window(*names: str, us: float = 1.0) -> list[KernelSpan]:
    return [KernelSpan(index, int(us * 1000), name) for index, name in enumerate(names)]


def test_every_kernel_of_the_call_counts_and_the_clear_does_not():
    spans = _window("clear", "copy", "decode", "clear", "copy", "decode")
    assert rocm.per_launch_ms(spans, ["clear"], ["copy", "decode"], 2) == [0.002, 0.002]


@pytest.mark.parametrize(
    "names",
    [
        ("clear", "decode", "clear", "decode", "extra"),
        ("clear", "decode", "clear"),
        ("clear", "decode", "decode", "clear"),
    ],
)
def test_a_window_with_other_kernels_is_refused(names):
    with pytest.raises(RuntimeError, match="2 launches ran"):
        rocm.per_launch_ms(_window(*names), ["clear"], ["decode"], 2)


def test_a_call_that_launches_nothing_is_refused():
    with pytest.raises(RuntimeError, match="no kernel"):
        rocm.per_launch_ms(_window("clear"), ["clear"], [], 1)
