from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import subprocess
import sys
import types
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import pytest

import profiling.exec.env as exec_env
import profiling.exec.local as local_exec
from profiling import perf_api
from profiling.db import (
    SCHEMA_HASH,
    SCHEMA_VERSION,
    BatchOutlierPolicy,
    DType,
    KernelKind,
    KernelProfilerSpec,
    MetricFamily,
    ProfileRow,
    RunnerRef,
    Table,
    find_kernel_profiler_spec,
    known_backends,
    layout,
    run_profile_batch,
)
from profiling.db.metadata import get_db_metadata, get_profiler_versions
from profiling.db.registry import iter_kernel_profiler_specs
from profiling.db.table import MissingEntry
from profiling.exec import (
    ENV_REGISTRY,
    ChunkResult,
    GpuChunk,
    GpuPool,
    LocalGpuPool,
    ProfileEnv,
    register_profile_env,
    resolve_profile_env,
    set_default_pool,
)
from profiling.exec.local import LocalGpuChunk, find_idle_gpus
from profiling.kernels.single_gemm import SingleGemmArgs
from profiling.profilers.copies import COUNT_COPIES
from profiling.runners.comm._launcher import (
    MultiGpuLauncher,
    NvshmemLauncher,
    TorchMpLauncher,
    VllmLauncher,
)
from profiling.runners.metrics import CommMetrics, ComputeMetrics


class SingleResultChunk(GpuChunk):
    def gpu_names(self) -> list[str]:
        return ["NVIDIA H200"]

    def run(self, kernel_kind: KernelKind, specs: list[dict]) -> list[ChunkResult]:
        assert kernel_kind == "single_gemm"
        assert specs == [{"m": 8, "n": 8, "k": 8, "dtype": "fp16", "backend": "torch"}]
        return [
            ChunkResult(
                metrics=ComputeMetrics(
                    time_ms=2.0,
                    tflops=0.1,
                    memory_bandwidth_gbps=0.2,
                    energy_j=0.0,
                ),
                observed_gpu_name="NVIDIA H200",
            )
            for _ in specs
        ]


class SingleResultPool(GpuPool):
    def acquire_chunks(self, k: int, max_concurrent: int):
        assert k == 1
        assert max_concurrent == 1
        yield SingleResultChunk()


class ExplodingPool(GpuPool):
    def acquire_chunks(self, k: int, max_concurrent: int):
        del k, max_concurrent
        raise AssertionError("run_profile_batch should validate before acquiring GPUs")


class RecordingGpuChunk(GpuChunk):
    def __init__(self, observed_gpu_name: str):
        self.observed_gpu_name = observed_gpu_name
        self.received_spec_batches: list[list[dict]] = []

    def gpu_names(self) -> list[str]:
        return [self.observed_gpu_name]

    def run(self, kernel_kind: KernelKind, specs: list[dict]) -> list[ChunkResult]:
        assert kernel_kind == "single_gemm"
        self.received_spec_batches.append(specs)
        return [
            ChunkResult(
                metrics=ComputeMetrics(
                    time_ms=float(spec["m"]),
                    tflops=float(spec["n"]),
                    memory_bandwidth_gbps=float(spec["k"]),
                    energy_j=0.0,
                ),
                observed_gpu_name=self.observed_gpu_name,
            )
            for spec in specs
        ]


class RecordingPool(GpuPool):
    def __init__(self, chunks: list[RecordingGpuChunk]):
        self.chunks = chunks
        self.acquire_calls: list[tuple[int, int]] = []

    def acquire_chunks(self, k: int, max_concurrent: int):
        self.acquire_calls.append((k, max_concurrent))
        yield from self.chunks


def test_deepgemm_backend_registered_sharing_table_and_args():
    # The FP8 dense backend shares single_gemm's table + args schema with torch;
    # it routes to the deepgemm runner. Mirrors grouped_gemm's second register.
    spec = find_kernel_profiler_spec("single_gemm", "deepgemm")
    assert spec.kernel_kind == "single_gemm"
    assert spec.table_name == "single_gemm"  # shares the torch backend's table + schema
    assert spec.backend == "deepgemm"
    assert spec.metric_family is MetricFamily.COMPUTE
    assert spec.args_schema is SingleGemmArgs
    assert spec.subprocess_env is None  # default env (deep_gemm is a project dep)
    assert spec.runner_ref.module_name == "profiling.runners.gemm.deepgemm"
    assert spec.runner_ref.function_name == "profile_single_gemm"


def test_single_gemm_known_backends_include_framework_dispatches():
    assert set(known_backends("single_gemm")) == {
        "torch",
        "torch_linear",
        "torch_linear_vllm",
        "torch_linear_sglang",
        "sglang_tiny_or_linear",
        "sglang_bf16_auto",
        "sglang_fused_a_auto",
        "sglang_bf16_dispatch",
        "sglang_fused_a_dispatch",
        "sglang_triton_block32_fp8",
        "deepgemm",
        "flashinfer_fp8_tensor",
        "vllm_cutlass_fp8_tensor",
        "vllm_marlin_nvfp4",
        "flashinfer_cutedsl",
        "flashinfer_mxfp8",
        "flashinfer_mxfp8_prequantized",
        "flashinfer_cutedsl_bf16",
        "deepgemm_mxfp8",
    }


def test_flashinfer_cutedsl_backend_is_nvfp4_sm10x_in_vllm_env():
    # Guards the device/dtype contract the worker enforces before loading the
    # runner: a bf16 config or a Hopper card must never route to the FP4 GEMM.
    spec = find_kernel_profiler_spec("single_gemm", "flashinfer_cutedsl")
    assert spec.table_name == "single_gemm"
    assert spec.args_schema is SingleGemmArgs
    assert spec.subprocess_env == "vllm_env"
    assert spec.supports.compute == frozenset({DType.NVFP4_E2M1})
    assert spec.supports.sm_targets == frozenset({"sm_100f"})
    assert spec.runner_ref.module_name == "profiling.runners.gemm.flashinfer_fp4"


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"m": 8, "n": 64, "k": 64, "dtype": "bf16"}, "NVFP4-only"),
        ({"m": 8, "n": 64, "k": 40, "dtype": "nvfp4_e2m1"}, "divisible by 16"),
        ({"m": 0, "n": 64, "k": 64, "dtype": "nvfp4_e2m1"}, "positive"),
    ],
)
def test_flashinfer_cutedsl_runner_rejects_specs_vllm_cannot_quantize(kwargs, message):
    # Rejected before any torch/vLLM import, so a bad spec fails loudly instead
    # of being timed as some other GEMM.
    from profiling.runners.gemm.flashinfer_fp4 import profile_single_gemm

    with pytest.raises(ValueError, match=message):
        profile_single_gemm(**kwargs)


def test_torch_linear_backend_registered_sharing_table_and_args():
    spec = find_kernel_profiler_spec("single_gemm", "torch_linear")
    assert spec.table_name == "single_gemm"
    assert spec.args_schema is SingleGemmArgs
    assert spec.metric_family is MetricFamily.COMPUTE
    assert spec.runner_ref.module_name == "profiling.runners.gemm.torch"
    assert spec.runner_ref.function_name == "profile_single_gemm_linear"


def test_vllm_torch_linear_backend_registered_sharing_table_and_args():
    spec = find_kernel_profiler_spec("single_gemm", "torch_linear_vllm")
    assert spec.table_name == "single_gemm"
    assert spec.args_schema is SingleGemmArgs
    assert spec.metric_family is MetricFamily.COMPUTE
    assert spec.runner_ref.module_name == "profiling.runners.gemm.torch"
    assert spec.runner_ref.function_name == "profile_single_gemm_linear"
    assert spec.subprocess_env == "vllm_env"
    assert spec.supports.compute == frozenset({DType.BF16})


def test_sglang_torch_linear_runs_the_same_call_in_sglang_env():
    spec = find_kernel_profiler_spec("single_gemm", "torch_linear_sglang")
    vllm = find_kernel_profiler_spec("single_gemm", "torch_linear_vllm")
    assert spec.runner_ref == vllm.runner_ref
    assert spec.subprocess_env == "sglang_env"


def test_sglang_block32_fp8_runs_wherever_triton_reads_fp8():
    spec = find_kernel_profiler_spec("single_gemm", "sglang_triton_block32_fp8")
    assert spec.subprocess_env == "sglang_env"
    assert spec.supports.compute == frozenset({DType.FP8_E4M3})
    assert spec.supports.min_compute_capability == (8, 9)
    assert spec.supports.sm_targets is None


@pytest.mark.parametrize(
    ("shape", "message"),
    [((0, 512, 5120), "positive"), ((8, 512, 5000), "multiple of 32")],
)
def test_sglang_block32_fp8_refuses_shapes_it_cannot_scale(shape, message):
    from profiling.runners.gemm.sglang_block32_fp8 import _validate

    with pytest.raises(ValueError, match=message):
        _validate(*shape, "fp8_e4m3")


def test_dtype_from_value_accepts_runner_aliases():
    assert DType.from_value(DType.FP16) is DType.FP16
    assert DType.from_value("torch.float16") is DType.FP16
    assert DType.from_value("half") is DType.FP16
    assert DType.from_value("torch.bfloat16") is DType.BF16
    assert DType.from_value("torch.float32") is DType.FP32


def test_registry_does_not_import_runner_modules_eagerly():
    command = [
        sys.executable,
        "-c",
        (
            "import sys; "
            "import profiling.db.registry; "
            "print('profiling.runners.gemm.torch' in sys.modules)"
        ),
    ]
    completed = subprocess.run(command, capture_output=True, text=True, check=True)

    assert completed.stdout.strip() == "False"


def test_profile_env_errors_are_explicit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    with pytest.raises(ValueError, match="unknown profiling env 'missing_env'"):
        resolve_profile_env("missing_env")

    working_python = Path(sys.executable)
    legacy_env = ProfileEnv("legacy_env", working_python)
    assert legacy_env.additional_python_paths == ()
    assert legacy_env.additional_library_paths == ()
    legacy_env.validate_python_executable()

    configured_env = ProfileEnv("configured_env", working_python, [tmp_path])
    assert configured_env.additional_python_paths == (tmp_path,)
    configured_env.validate()

    monkeypatch.setattr(exec_env, "ENV_REGISTRY", {})
    register_profile_env("legacy_registered_env", working_python)
    assert exec_env.ENV_REGISTRY["legacy_registered_env"] == ProfileEnv(
        "legacy_registered_env",
        working_python,
    )

    missing_python = tmp_path / "env" / "bin" / "python"
    with pytest.raises(FileNotFoundError, match="profiling env 'broken_env'"):
        ProfileEnv("broken_env", missing_python).validate_python_executable()

    missing_import_root = tmp_path / "missing-site-packages"
    with pytest.raises(
        FileNotFoundError,
        match="profiling env 'broken_imports' additional Python path does not exist",
    ):
        ProfileEnv(
            "broken_imports",
            working_python,
            (missing_import_root,),
        ).validate()

    import_file = tmp_path / "not-a-directory"
    import_file.write_text("", encoding="utf-8")
    with pytest.raises(
        NotADirectoryError,
        match="profiling env 'invalid_imports' additional Python path is not a directory",
    ):
        ProfileEnv("invalid_imports", working_python, (import_file,)).validate()


def test_energy_perf_uses_total_energy_counter(monkeypatch: pytest.MonkeyPatch):
    from profiling.profilers import energy as energy_mod
    from profiling.profilers.energy import Energy

    # The window is opt-in; this test is about what it does once opened.
    monkeypatch.setenv(energy_mod.ENERGY_ENV, "1")
    energy_mod._TOTAL_ENERGY_SUPPORTED_BY_GPU.clear()
    # Unmasked: the fake torch has no device UUID, so NVML resolves by index.
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    class FakeCuda:
        sync_calls = 0

        @staticmethod
        def is_available() -> bool:
            return True

        @staticmethod
        def current_device() -> int:
            return 0

        @staticmethod
        def synchronize() -> None:
            FakeCuda.sync_calls += 1

    class FakeTorch:
        cuda = FakeCuda

    class FakeNVMLError(Exception):
        def __init__(self, value: int):
            super().__init__(value)
            self.value = value

    class FakeNvml:
        NVML_ERROR_NOT_SUPPORTED = 999
        NVMLError = FakeNVMLError

        def __init__(self) -> None:
            self.total_energy_reads = [777, 1000, 1300]

        def nvmlInit(self) -> None:
            pass

        def nvmlDeviceGetHandleByIndex(self, device_idx: int) -> str:
            assert device_idx == 0
            return "handle"

        def nvmlDeviceGetUUID(self, handle: str) -> str:
            assert handle == "handle"
            return "GPU-counter"

        def nvmlDeviceGetTotalEnergyConsumption(self, handle: str) -> int:
            assert handle == "handle"
            return self.total_energy_reads.pop(0)

    fake_nvml = FakeNvml()
    fn_calls = 0

    def fn() -> None:
        nonlocal fn_calls
        fn_calls += 1

    monkeypatch.setattr(energy_mod, "nvml", fake_nvml)
    monkeypatch.setitem(sys.modules, "torch", FakeTorch)
    monkeypatch.setattr(Energy, "_estimate_iters", staticmethod(lambda *_, **__: 3))
    monkeypatch.setattr(energy_mod.time, "perf_counter", iter([0.0, 1.0]).__next__)

    assert Energy.perf(fn, warmup=0, min_duration_ms=1000) == pytest.approx(0.1)
    assert fn_calls == 3
    assert FakeCuda.sync_calls == 2


def test_energy_perf_resolves_remapped_cuda_device_by_uuid(
    monkeypatch: pytest.MonkeyPatch,
):
    from profiling.profilers import energy as energy_mod
    from profiling.profilers.energy import Energy

    # The window is opt-in; this test is about what it does once opened.
    monkeypatch.setenv(energy_mod.ENERGY_ENV, "1")
    energy_mod._TOTAL_ENERGY_SUPPORTED_BY_GPU.clear()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,1")

    class FakeCuda:
        sync_calls = 0

        @staticmethod
        def is_available() -> bool:
            return True

        @staticmethod
        def current_device() -> int:
            return 0

        @staticmethod
        def get_device_properties(device_idx: int) -> object:
            assert device_idx == 0
            # Torch's _CUuuid string omits the GPU- prefix required by NVML.
            return types.SimpleNamespace(uuid="physical-gpu-3")

        @staticmethod
        def synchronize() -> None:
            FakeCuda.sync_calls += 1

    class FakeTorch:
        cuda = FakeCuda

    class FakeNVMLError(Exception):
        pass

    class FakeNvml:
        NVMLError = FakeNVMLError

        def __init__(self) -> None:
            self.requested_uuids: list[str] = []
            self.total_energy_reads = [777, 1000, 1300]

        def nvmlInit(self) -> None:
            pass

        def nvmlDeviceGetHandleByUUID(self, uuid: str) -> str:
            self.requested_uuids.append(uuid)
            assert uuid == "GPU-physical-gpu-3"
            return "physical-handle-3"

        def nvmlDeviceGetHandleByIndex(self, device_idx: int) -> str:
            raise AssertionError(f"must not use logical CUDA index {device_idx} for NVML")

        def nvmlDeviceGetUUID(self, handle: str) -> str:
            assert handle == "physical-handle-3"
            return "GPU-physical-gpu-3"

        def nvmlDeviceGetTotalEnergyConsumption(self, handle: str) -> int:
            assert handle == "physical-handle-3"
            return self.total_energy_reads.pop(0)

    fake_nvml = FakeNvml()
    fn_calls = 0

    def fn() -> None:
        nonlocal fn_calls
        fn_calls += 1

    monkeypatch.setattr(energy_mod, "nvml", fake_nvml)
    monkeypatch.setitem(sys.modules, "torch", FakeTorch)
    monkeypatch.setattr(Energy, "_estimate_iters", staticmethod(lambda *_, **__: 3))
    monkeypatch.setattr(energy_mod.time, "perf_counter", iter([0.0, 1.0]).__next__)

    assert Energy.perf(fn, warmup=0, min_duration_ms=1000) == pytest.approx(0.1)
    assert fake_nvml.requested_uuids == ["GPU-physical-gpu-3"]
    assert fn_calls == 3
    assert FakeCuda.sync_calls == 2


def test_energy_perf_does_not_guess_nvml_index_when_uuid_is_unavailable(
    monkeypatch: pytest.MonkeyPatch,
):
    from profiling.profilers import energy as energy_mod
    from profiling.profilers.energy import Energy

    # The window is opt-in; this test is about what it does once opened.
    monkeypatch.setenv(energy_mod.ENERGY_ENV, "1")
    energy_mod._TOTAL_ENERGY_SUPPORTED_BY_GPU.clear()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")

    class FakeCuda:
        @staticmethod
        def is_available() -> bool:
            return True

        @staticmethod
        def current_device() -> int:
            return 0

    class FakeTorch:
        cuda = FakeCuda

    class FakeNVMLError(Exception):
        pass

    class FakeNvml:
        NVMLError = FakeNVMLError

        def nvmlInit(self) -> None:
            pass

        def nvmlDeviceGetHandleByIndex(self, device_idx: int) -> str:
            raise AssertionError(f"must not guess physical index from logical {device_idx}")

    monkeypatch.setattr(energy_mod, "nvml", FakeNvml())
    monkeypatch.setitem(sys.modules, "torch", FakeTorch)

    assert Energy.perf(lambda: None, warmup=0, min_duration_ms=1000) == 0.0


def test_energy_perf_uses_passed_timing_for_iteration_count(
    monkeypatch: pytest.MonkeyPatch,
):
    from profiling.profilers import energy as energy_mod
    from profiling.profilers.energy import Energy

    # The window is opt-in; this test is about what it does once opened.
    monkeypatch.setenv(energy_mod.ENERGY_ENV, "1")
    energy_mod._TOTAL_ENERGY_SUPPORTED_BY_GPU.clear()
    # Unmasked: the fake torch has no device UUID, so NVML resolves by index.
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    class FakeCuda:
        sync_calls = 0

        @staticmethod
        def is_available() -> bool:
            return True

        @staticmethod
        def current_device() -> int:
            return 0

        @staticmethod
        def synchronize() -> None:
            FakeCuda.sync_calls += 1

    class FakeTorch:
        cuda = FakeCuda

    class FakeNVMLError(Exception):
        def __init__(self, value: int):
            super().__init__(value)
            self.value = value

    class FakeNvml:
        NVML_ERROR_NOT_SUPPORTED = 999
        NVMLError = FakeNVMLError

        def __init__(self) -> None:
            self.total_energy_reads = [777, 1000, 1400]

        def nvmlInit(self) -> None:
            pass

        def nvmlDeviceGetHandleByIndex(self, device_idx: int) -> str:
            assert device_idx == 0
            return "handle"

        def nvmlDeviceGetUUID(self, handle: str) -> str:
            assert handle == "handle"
            return "GPU-passed-timing"

        def nvmlDeviceGetTotalEnergyConsumption(self, handle: str) -> int:
            assert handle == "handle"
            return self.total_energy_reads.pop(0)

    def unexpected_estimate(*args: object, **kwargs: object) -> int:
        del args, kwargs
        raise AssertionError("passed timing must bypass Energy._estimate_iters")

    fake_nvml = FakeNvml()
    fn_calls = 0

    def fn() -> None:
        nonlocal fn_calls
        fn_calls += 1

    monkeypatch.setattr(energy_mod, "nvml", fake_nvml)
    monkeypatch.setitem(sys.modules, "torch", FakeTorch)
    monkeypatch.setattr(Energy, "_estimate_iters", staticmethod(unexpected_estimate))
    monkeypatch.setattr(energy_mod.time, "perf_counter", iter([0.0, 1.0]).__next__)

    assert Energy.perf(
        fn,
        warmup=0,
        min_duration_ms=1000,
        per_iter_time_ms=250.0,
    ) == pytest.approx(0.1)
    assert fn_calls == 4
    assert FakeCuda.sync_calls == 2


def test_energy_window_restarts_cleanly_when_planned_iters_are_short(
    monkeypatch: pytest.MonkeyPatch,
):
    from profiling.profilers import energy as energy_mod
    from profiling.profilers.energy import Energy

    # The window is opt-in; this test is about what it does once opened.
    monkeypatch.setenv(energy_mod.ENERGY_ENV, "1")
    energy_mod._TOTAL_ENERGY_SUPPORTED_BY_GPU.clear()
    # Unmasked: the fake torch has no device UUID, so NVML resolves by index.
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    perf_counter_values = iter([0.0, 0.4, 10.0, 11.1])
    monkeypatch.setattr(energy_mod.time, "perf_counter", lambda: next(perf_counter_values))

    class FakeCuda:
        sync_calls = 0

        @staticmethod
        def is_available() -> bool:
            return True

        @staticmethod
        def current_device() -> int:
            return 0

        @staticmethod
        def synchronize() -> None:
            FakeCuda.sync_calls += 1

    class FakeTorch:
        cuda = FakeCuda

    class FakeNVMLError(Exception):
        def __init__(self, value: int):
            super().__init__(value)
            self.value = value

    class FakeNvml:
        NVML_ERROR_NOT_SUPPORTED = 999
        NVMLError = FakeNVMLError

        def __init__(self) -> None:
            self.total_energy_reads = [777, 1000, 1040, 2000, 3000]

        def nvmlInit(self) -> None:
            pass

        def nvmlDeviceGetHandleByIndex(self, device_idx: int) -> str:
            assert device_idx == 0
            return "handle"

        def nvmlDeviceGetUUID(self, handle: str) -> str:
            assert handle == "handle"
            return "GPU-clean-restart"

        def nvmlDeviceGetTotalEnergyConsumption(self, handle: str) -> int:
            assert handle == "handle"
            return self.total_energy_reads.pop(0)

    def unexpected_estimate(*args: object, **kwargs: object) -> int:
        del args, kwargs
        raise AssertionError("passed timing must bypass Energy._estimate_iters")

    fake_nvml = FakeNvml()
    fn_calls = 0

    def fn() -> None:
        nonlocal fn_calls
        fn_calls += 1

    monkeypatch.setattr(energy_mod, "nvml", fake_nvml)
    monkeypatch.setitem(sys.modules, "torch", FakeTorch)
    monkeypatch.setattr(Energy, "_estimate_iters", staticmethod(unexpected_estimate))

    assert Energy.perf(
        fn,
        warmup=0,
        min_duration_ms=1000,
        per_iter_time_ms=250.0,
    ) == pytest.approx(0.1)

    assert fn_calls == 14
    assert FakeCuda.sync_calls == 4
    assert fake_nvml.total_energy_reads == []


def test_energy_perf_falls_back_to_power_polling(monkeypatch: pytest.MonkeyPatch):
    from profiling.profilers import energy as energy_mod
    from profiling.profilers.energy import Energy

    # The window is opt-in; this test is about what it does once opened.
    monkeypatch.setenv(energy_mod.ENERGY_ENV, "1")
    energy_mod._TOTAL_ENERGY_SUPPORTED_BY_GPU.clear()
    # Unmasked: the fake torch has no device UUID, so NVML resolves by index.
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    class FakeCuda:
        @staticmethod
        def is_available() -> bool:
            return True

        @staticmethod
        def current_device() -> int:
            return 0

        @staticmethod
        def synchronize() -> None:
            pass

    class FakeTorch:
        cuda = FakeCuda

    class FakeNVMLError(Exception):
        def __init__(self, value: int):
            super().__init__(value)
            self.value = value

    class FakeNvml:
        NVML_ERROR_NOT_SUPPORTED = 999
        NVMLError = FakeNVMLError

        def __init__(self) -> None:
            self.total_energy_calls = 0

        def nvmlInit(self) -> None:
            pass

        def nvmlDeviceGetHandleByIndex(self, device_idx: int) -> str:
            assert device_idx == 0
            return "handle"

        def nvmlDeviceGetUUID(self, handle: str) -> str:
            assert handle == "handle"
            return "GPU-polling"

        def nvmlDeviceGetTotalEnergyConsumption(self, handle: str) -> int:
            assert handle == "handle"
            self.total_energy_calls += 1
            raise FakeNVMLError(self.NVML_ERROR_NOT_SUPPORTED)

    class FakePoller:
        def __init__(self, handle: object, *, poll_hz: int) -> None:
            assert handle == "handle"
            assert poll_hz == 100
            self.avg_watts = 50.0
            self.elapsed_s = 2.0
            self.error = None

        def __enter__(self) -> FakePoller:
            return self

        def __exit__(self, *args: object) -> None:
            pass

    fake_nvml = FakeNvml()
    fn_calls = 0

    def fn() -> None:
        nonlocal fn_calls
        fn_calls += 1

    monkeypatch.setattr(energy_mod, "nvml", fake_nvml)
    monkeypatch.setitem(sys.modules, "torch", FakeTorch)
    monkeypatch.setattr(Energy, "_estimate_iters", staticmethod(lambda *_, **__: 4))
    monkeypatch.setattr(energy_mod, "_NvmlPoller", FakePoller)

    assert Energy.perf(fn, warmup=0, min_duration_ms=1000) == pytest.approx(25.0)
    assert fn_calls == 4
    assert fake_nvml.total_energy_calls == 1


def test_torch_single_gemm_passes_timer_result_to_energy(
    monkeypatch: pytest.MonkeyPatch,
):
    from profiling.runners.gemm import torch as torch_gemm_runner

    class FakeCuda:
        @staticmethod
        def is_available() -> bool:
            return True

    class FakeTensor:
        def __init__(self, rows: int, columns: int) -> None:
            self._rows = rows
            self._columns = columns

        def numel(self) -> int:
            return self._rows * self._columns

    class FakeTorch:
        cuda = FakeCuda
        float16 = "float16"
        bfloat16 = "bfloat16"
        float32 = "float32"

        @staticmethod
        def randn(rows: int, columns: int, *, dtype: object, device: str) -> FakeTensor:
            assert dtype == "float16"
            assert device == "cuda"
            return FakeTensor(rows, columns)

        @staticmethod
        def mm(a: FakeTensor, b: FakeTensor) -> FakeTensor:
            return FakeTensor(a._rows, b._columns)

    captured_energy_kwargs: dict[str, object] = {}

    def fake_cupti(fn, **kwargs: object) -> float:
        fn()
        return 2.5

    def fake_energy_perf(fn, **kwargs: object) -> float:
        fn()
        captured_energy_kwargs.update(kwargs)
        return 0.25

    monkeypatch.setitem(sys.modules, "torch", FakeTorch)
    monkeypatch.setattr(torch_gemm_runner.Timer, "cupti", staticmethod(fake_cupti))
    monkeypatch.setattr(torch_gemm_runner.Energy, "perf", staticmethod(fake_energy_perf))

    metrics = torch_gemm_runner.profile_single_gemm(2, 3, 4, DType.FP16)

    assert metrics.time_ms == 2.5
    assert metrics.energy_j == 0.25
    assert captured_energy_kwargs["per_iter_time_ms"] == 2.5


def test_torch_linear_single_gemm_uses_model_weight_layout(
    monkeypatch: pytest.MonkeyPatch,
):
    from profiling.runners.gemm import torch as torch_gemm_runner

    class FakeCuda:
        @staticmethod
        def is_available() -> bool:
            return True

    class FakeTensor:
        def __init__(self, rows: int, columns: int) -> None:
            self.rows = rows
            self.columns = columns

        def numel(self) -> int:
            return self.rows * self.columns

    class FakeTorch(types.ModuleType):
        cuda = FakeCuda
        float16 = "float16"
        bfloat16 = "bfloat16"
        float32 = "float32"

        @staticmethod
        def randn(rows: int, columns: int, *, dtype: object, device: str) -> FakeTensor:
            return FakeTensor(rows, columns)

    functional = types.ModuleType("torch.nn.functional")
    captured_shapes = []

    def linear(activations: FakeTensor, weight: FakeTensor) -> FakeTensor:
        captured_shapes.append(
            ((activations.rows, activations.columns), (weight.rows, weight.columns))
        )
        return FakeTensor(activations.rows, weight.rows)

    functional.linear = linear
    torch_module = FakeTorch("torch")
    nn_module = types.ModuleType("torch.nn")
    nn_module.functional = functional
    torch_module.nn = nn_module
    monkeypatch.setitem(sys.modules, "torch", torch_module)
    monkeypatch.setitem(sys.modules, "torch.nn", nn_module)
    monkeypatch.setitem(sys.modules, "torch.nn.functional", functional)
    captured_timer_kwargs = {}
    monkeypatch.setattr(
        torch_gemm_runner.Timer,
        "cupti",
        staticmethod(
            lambda fn, **kwargs: (
                fn(),
                captured_timer_kwargs.update(kwargs),
                2.0,
            )[2]
        ),
    )
    monkeypatch.setattr(
        torch_gemm_runner.Energy,
        "perf",
        staticmethod(lambda fn, **kwargs: (fn(), 0.2)[1]),
    )

    metrics = torch_gemm_runner.profile_single_gemm_linear(2, 3, 4, DType.FP16)

    assert captured_shapes == [((2, 4), (3, 4)), ((2, 4), (3, 4))]
    assert metrics.time_ms == 2.0
    assert metrics.energy_j == 0.2
    assert captured_timer_kwargs == {"interval_union": True, "copies": COUNT_COPIES}


def test_single_gemm_perf_api_query_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(perf_api, "DB_PATH", tmp_path / "profile_db")
    spec = {"m": 16, "n": 32, "k": 64, "dtype": "fp16"}

    missing = perf_api.get_single_gemm_times([spec], backend="torch", gpu_name="NVIDIA B200")[0]
    assert isinstance(missing, MissingEntry)
    assert perf_api.count_missing_single_gemm([spec], backend="torch", gpu_name="NVIDIA B200") == 1

    profiler_spec = find_kernel_profiler_spec("single_gemm", "torch")
    table = Table(profiler_spec, perf_api.DB_PATH)
    args = SingleGemmArgs(m=16, n=32, k=64, dtype=DType.FP16)
    table.insert(
        [
            ProfileRow(
                args=args,
                metrics=ComputeMetrics(
                    time_ms=1.25,
                    tflops=0.006,
                    memory_bandwidth_gbps=0.001,
                    energy_j=0.0,
                ),
                gpu_name="NVIDIA B200",
                backend="torch",
            )
        ]
    )

    result = perf_api.get_single_gemm_times([spec], backend="torch", gpu_name="NVIDIA B200")[0]
    assert isinstance(result, ComputeMetrics)
    assert result.time_ms == 1.25
    assert perf_api.count_missing_single_gemm([spec], backend="torch", gpu_name="NVIDIA B200") == 0

    db_metadata = perf_api.get_db_metadata()
    assert db_metadata.schema_version == SCHEMA_VERSION
    assert db_metadata.schema_hash == SCHEMA_HASH
    assert db_metadata.created_at is not None
    assert db_metadata.last_migrated_at is not None

    table_metadata = table.metadata()
    assert table_metadata.row_count == 1
    assert table_metadata.schema_hash == SCHEMA_HASH
    assert table_metadata.profiler_git_hashes

    versions = perf_api.get_profiler_versions(["single_gemm"])
    assert versions
    assert versions[0].op_family == "single_gemm"


def test_profile_db_read_paths_do_not_mutate_existing_database(tmp_path: Path):
    db_path = tmp_path / "profile_db"
    profiler_spec = find_kernel_profiler_spec("single_gemm", "torch")
    table = Table(profiler_spec, db_path)
    args = SingleGemmArgs(m=8, n=8, k=8, dtype=DType.FP16)
    table.insert(
        [
            ProfileRow(
                args=args,
                metrics=ComputeMetrics(
                    time_ms=1.0,
                    tflops=0.1,
                    memory_bandwidth_gbps=0.2,
                    energy_j=0.0,
                ),
                gpu_name="NVIDIA H200",
                backend="torch",
            )
        ]
    )
    with closing(sqlite3.connect(table.db_file)) as conn, conn:
        conn.execute(
            "UPDATE _db_metadata SET value = '2000-01-01 00:00:00' WHERE key = 'last_migrated_at'"
        )

    def checksums() -> dict[str, tuple[str, int]]:
        # Every file in the directory: reads neither change one nor create one.
        return {
            path.name: (hashlib.sha256(path.read_bytes()).hexdigest(), path.stat().st_mtime_ns)
            for path in sorted(db_path.iterdir())
        }

    checksum_before = checksums()
    table.query([args], backend="torch", gpu_name="NVIDIA B200")
    table.exists([args], backend="torch", gpu_name="NVIDIA B200")
    table.metadata()
    get_db_metadata(db_path)
    get_profiler_versions(db_path, ["single_gemm"])
    get_profiler_versions(db_path)
    # A kind with no file reads as empty and is not created.
    rms_norm = Table(next(iter_kernel_profiler_specs("rms_norm")), db_path)
    rms_norm.metadata()
    checksum_after = checksums()

    assert checksum_after == checksum_before


def test_perf_api_force_refreshes_cached_rows_with_jit_disabled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(perf_api, "DB_PATH", tmp_path / "profile_db")
    spec = {"m": 8, "n": 8, "k": 8, "dtype": "fp16"}
    profiler_spec = find_kernel_profiler_spec("single_gemm", "torch")
    table = Table(profiler_spec, perf_api.DB_PATH)
    table.insert(
        [
            ProfileRow(
                args=SingleGemmArgs(m=8, n=8, k=8, dtype=DType.FP16),
                metrics=ComputeMetrics(
                    time_ms=99.0,
                    tflops=0.001,
                    memory_bandwidth_gbps=0.001,
                    energy_j=0.0,
                ),
                gpu_name="NVIDIA B200",
                backend="torch",
            )
        ]
    )

    set_default_pool(SingleResultPool())
    perf_api.disable_jit_profiling()
    try:
        result = perf_api.get_single_gemm_times(
            [spec],
            backend="torch",
            gpu_name="NVIDIA H200",
            force=True,
        )[0]
    finally:
        set_default_pool(None)
        perf_api.disable_jit_profiling()

    assert isinstance(result, ComputeMetrics)
    assert result.time_ms == 2.0
    cached = perf_api.get_single_gemm_times([spec], backend="torch", gpu_name="NVIDIA H200")[0]
    assert cached == result


def test_run_profile_batch_uses_gpu_pool_and_saves_table(tmp_path: Path):
    db_path = tmp_path / "profile_db"
    run_profile_batch(
        "single_gemm",
        [{"m": 8, "n": 8, "k": 8, "dtype": "fp16", "backend": "torch"}],
        pool=SingleResultPool(),
        db_path=db_path,
    )

    profiler_spec = find_kernel_profiler_spec("single_gemm", "torch")
    table = Table(profiler_spec, db_path)
    saved = table.query(
        [SingleGemmArgs(m=8, n=8, k=8, dtype=DType.FP16)],
        backend="torch",
        gpu_name="NVIDIA H200",
    )[0]
    assert isinstance(saved, ComputeMetrics)
    assert saved.time_ms == 2.0


def test_table_schema_uses_metric_family_columns(tmp_path: Path):
    profiler_spec = find_kernel_profiler_spec("single_gemm", "torch")
    table = Table(profiler_spec, tmp_path / "profile_db")
    table.insert(
        [
            ProfileRow(
                args=SingleGemmArgs(m=8, n=8, k=8, dtype=DType.FP16),
                metrics=ComputeMetrics(
                    time_ms=1.0,
                    tflops=0.1,
                    memory_bandwidth_gbps=0.2,
                    energy_j=0.0,
                ),
                gpu_name="NVIDIA B200",
                backend="torch",
            )
        ]
    )

    with closing(sqlite3.connect(table.db_file)) as conn:
        columns = {row[1] for row in conn.execute("PRAGMA table_info(single_gemm)")}

    assert {"time_ms", "tflops", "memory_bandwidth_gbps", "energy_j"} <= columns
    assert "algbw_gbps" not in columns
    assert "busbw_gbps" not in columns
    assert "message_size_bytes" not in columns


def test_table_schema_drops_metric_columns_from_other_family(tmp_path: Path):
    db_path = tmp_path / "profile_db"
    db_path.mkdir()
    with closing(sqlite3.connect(layout.kind_file(db_path, "single_gemm"))) as conn, conn:
        conn.execute(
            """
            CREATE TABLE single_gemm (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                gpu_name TEXT NOT NULL,
                backend TEXT NOT NULL,
                m INTEGER NOT NULL,
                n INTEGER NOT NULL,
                k INTEGER NOT NULL,
                dtype TEXT NOT NULL,
                profiler_git_hash TEXT NOT NULL,
                profiler_run_at TEXT NOT NULL,
                cuda_version TEXT,
                driver_version TEXT,
                backend_version TEXT,
                verified INTEGER NOT NULL DEFAULT 0,
                time_ms REAL,
                tflops REAL,
                memory_bandwidth_gbps REAL,
                algbw_gbps REAL,
                busbw_gbps REAL,
                energy_j REAL,
                is_outlier INTEGER NOT NULL DEFAULT 0,
                retry_count INTEGER NOT NULL DEFAULT 0,
                outlier_reason TEXT,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(gpu_name, backend, m, n, k, dtype)
            )
            """
        )

    profiler_spec = find_kernel_profiler_spec("single_gemm", "torch")
    table = Table(profiler_spec, db_path)
    table.insert(
        [
            ProfileRow(
                args=SingleGemmArgs(m=8, n=8, k=8, dtype=DType.FP16),
                metrics=ComputeMetrics(
                    time_ms=1.0,
                    tflops=0.1,
                    memory_bandwidth_gbps=0.2,
                    energy_j=0.0,
                ),
                gpu_name="NVIDIA B200",
                backend="torch",
            )
        ]
    )

    with closing(sqlite3.connect(table.db_file)) as conn:
        columns = {row[1] for row in conn.execute("PRAGMA table_info(single_gemm)")}

    assert {"time_ms", "tflops", "memory_bandwidth_gbps", "energy_j"} <= columns
    assert "algbw_gbps" not in columns
    assert "busbw_gbps" not in columns
    assert "message_size_bytes" not in columns


def test_registry_rejects_table_metric_family_conflicts():
    from profiling.db.registry import _validate_registry

    profiler_spec = find_kernel_profiler_spec("single_gemm", "torch")
    conflicting_spec = KernelProfilerSpec(
        kernel_kind="single_gemm",
        backend="other",
        runner_ref=RunnerRef("profiling.runners.gemm.torch", "profile_single_gemm"),
        table_name=profiler_spec.table_name,
        args_schema=profiler_spec.args_schema,
        metric_family=MetricFamily.COMM,
        batch_outlier_policy=profiler_spec.batch_outlier_policy,
    )

    with pytest.raises(ValueError, match="conflicting table contract for single_gemm"):
        _validate_registry((profiler_spec, conflicting_spec))


def test_registry_rejects_table_name_kind_mismatch():
    # The Rust bridge calls get_{kernel_kind}_times while Python exposes
    # get_{table_name}_times, so a spec whose table_name != kernel_kind would
    # make the cross-language facade name fail to resolve. The validator must
    # reject it at registration time. (This also subsumes the old "two kinds
    # sharing one table_name" hazard: distinct kinds now own distinct stems.)
    from profiling.db.registry import _validate_registry

    profiler_spec = find_kernel_profiler_spec("single_gemm", "torch")
    mismatched_spec = KernelProfilerSpec(
        kernel_kind="some_other_kind",
        backend="torch",
        runner_ref=RunnerRef("profiling.runners.gemm.torch", "profile_single_gemm"),
        table_name=profiler_spec.table_name,
        args_schema=profiler_spec.args_schema,
        metric_family=profiler_spec.metric_family,
        batch_outlier_policy=profiler_spec.batch_outlier_policy,
    )

    with pytest.raises(ValueError, match="must equal kernel_kind"):
        _validate_registry((profiler_spec, mismatched_spec))


def test_every_registered_spec_has_resolvable_cross_language_facade():
    # Cross-language drift guard: the Rust bridge calls get_{kernel_kind}_times /
    # count_missing_{kernel_kind}. For every registered spec that name must (a)
    # equal the table_name stem Python builds from, and (b) actually exist as a
    # generated facade on profiling.perf_api. This catches a Rust KIND that has
    # no Python counterpart before it fails at runtime as an AttributeError.
    from profiling.db.registry import iter_kernel_profiler_specs

    for spec in iter_kernel_profiler_specs():
        assert spec.table_name == spec.kernel_kind, (
            f"{spec.kernel_kind}:{spec.backend} has table_name {spec.table_name!r} "
            f"!= kernel_kind {spec.kernel_kind!r}"
        )
        for name in (f"get_{spec.kernel_kind}_times", f"count_missing_{spec.kernel_kind}"):
            assert hasattr(perf_api, name), (
                f"Rust bridge would call perf_api.{name} for kernel_kind "
                f"{spec.kernel_kind!r}, but no such facade is generated"
            )


def test_register_after_load_revalidates_and_rejects_duplicates(monkeypatch):
    # After _ensure_loaded has run, a late `register(...)` must re-validate so
    # a follow-up import cannot smuggle a duplicate (kind, backend) past the
    # one-shot validation.
    from profiling.db import registry as registry_module

    # Touch the registry once to ensure it's loaded, then swap in a private
    # copy so the test does not pollute the real module-level _REGISTRY.
    list(registry_module.iter_kernel_profiler_specs())
    monkeypatch.setattr(registry_module, "_REGISTRY", list(registry_module._REGISTRY))
    monkeypatch.setattr(registry_module, "_loaded", True)

    duplicate_spec = KernelProfilerSpec(
        kernel_kind="single_gemm",
        backend="torch",
        runner_ref=RunnerRef("profiling.runners.gemm.torch", "profile_single_gemm"),
        table_name="single_gemm",
        args_schema=SingleGemmArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
    )

    before = list(registry_module._REGISTRY)
    with pytest.raises(ValueError, match="duplicate profiler spec for single_gemm:torch"):
        registry_module.register(duplicate_spec)
    # Failed register() must not leave the bad spec in the registry.
    assert registry_module._REGISTRY == before


def test_table_rejects_metrics_outside_registered_family(tmp_path: Path):
    profiler_spec = find_kernel_profiler_spec("single_gemm", "torch")
    table = Table(profiler_spec, tmp_path / "profile_db")
    args = SingleGemmArgs(m=8, n=8, k=8, dtype=DType.FP16)

    with pytest.raises(ValueError, match="single_gemm is a compute metrics table"):
        table.insert(
            [
                ProfileRow(
                    args=args,
                    metrics=CommMetrics(
                        time_ms=1.0,
                        algbw_gbps=0.1,
                        busbw_gbps=0.2,
                        energy_j=0.0,
                    ),
                    gpu_name="NVIDIA B200",
                    backend="torch",
                ),
            ]
        )


def test_table_replacement_policy_overwrites_same_profile_point(tmp_path: Path):
    profiler_spec = find_kernel_profiler_spec("single_gemm", "torch")
    table = Table(profiler_spec, tmp_path / "profile_db")
    args = SingleGemmArgs(m=8, n=8, k=8, dtype=DType.FP16)

    table.insert(
        [
            ProfileRow(
                args=args,
                metrics=ComputeMetrics(
                    time_ms=1.0,
                    tflops=0.1,
                    memory_bandwidth_gbps=0.2,
                    energy_j=0.0,
                ),
                gpu_name="NVIDIA B200",
                backend="torch",
            )
        ]
    )
    table.insert(
        [
            ProfileRow(
                args=args,
                metrics=ComputeMetrics(
                    time_ms=2.0,
                    tflops=0.3,
                    memory_bandwidth_gbps=0.4,
                    energy_j=0.0,
                ),
                gpu_name="NVIDIA B200",
                backend="torch",
            )
        ]
    )

    saved = table.query([args], backend="torch", gpu_name="NVIDIA B200")[0]
    assert isinstance(saved, ComputeMetrics)
    assert saved.time_ms == 2.0
    assert saved.tflops == 0.3


def test_run_profile_batch_balances_specs_across_chunks(tmp_path: Path):
    specs = [
        {"m": m, "n": 8, "k": 16, "dtype": "torch.float16", "backend": "torch"} for m in range(1, 6)
    ]
    recording_chunks = [RecordingGpuChunk("NVIDIA H200"), RecordingGpuChunk("H200")]
    pool = RecordingPool(recording_chunks)

    results = run_profile_batch(
        "single_gemm",
        specs,
        pool=pool,
        db_path=tmp_path / "profile_db",
    )

    assert pool.acquire_calls == [(1, len(specs))]
    assert [
        [spec["m"] for spec in spec_batch]
        for spec_batch in recording_chunks[0].received_spec_batches
    ] == [[1, 3, 5]]
    assert [
        [spec["m"] for spec in spec_batch]
        for spec_batch in recording_chunks[1].received_spec_batches
    ] == [[2, 4]]
    assert [metric.time_ms if metric is not None else None for metric in results] == [
        1.0,
        2.0,
        3.0,
        4.0,
        5.0,
    ]

    profiler_spec = find_kernel_profiler_spec("single_gemm", "torch")
    table = Table(profiler_spec, tmp_path / "profile_db")
    assert table.metadata().row_count == len(specs)


def test_local_gpu_pool_yields_non_overlapping_chunks():
    reserved_chunks = list(LocalGpuPool(gpus=[0, 1, 2, 3, 4]).acquire_chunks(2, max_concurrent=3))

    assert [chunk.gpus for chunk in reserved_chunks] == [[0, 1], [2, 3]]


def test_find_idle_gpus_respects_parent_cuda_visible_devices(
    monkeypatch: pytest.MonkeyPatch,
):
    gpu_xml = (
        "<gpu>"
        "<uuid>{uuid}</uuid>"
        "<fb_memory_usage><used>0 MiB</used></fb_memory_usage>"
        "<utilization><gpu_util>0 %</gpu_util></utilization>"
        "</gpu>"
    )
    xml = (
        "<nvidia_smi_log>"
        + "".join(gpu_xml.format(uuid=f"GPU-{gpu_index}") for gpu_index in range(4))
        + "</nvidia_smi_log>"
    )

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,1")
    monkeypatch.setattr(
        "profiling.exec.local.subprocess.run",
        lambda *args, **kwargs: subprocess.CompletedProcess(
            args=args,
            returncode=0,
            stdout=xml,
            stderr="",
        ),
    )

    assert find_idle_gpus() == [3, 1]


def test_run_profile_batch_validates_specs_before_gpu_work():
    with pytest.raises(ValueError, match="missing required spec field 'k'"):
        run_profile_batch(
            "single_gemm",
            [{"m": 8, "n": 8, "dtype": "fp16", "backend": "torch"}],
            pool=ExplodingPool(),
        )


def test_run_profile_batch_rejects_unknown_backend_before_gpu_work():
    with pytest.raises(ValueError, match="unknown backend 'missing'"):
        run_profile_batch(
            "single_gemm",
            [{"m": 8, "n": 8, "k": 8, "dtype": "fp16", "backend": "missing"}],
            pool=ExplodingPool(),
        )


def test_perf_api_rejects_spec_backend_mismatch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(perf_api, "DB_PATH", tmp_path / "profile_db")
    with pytest.raises(ValueError, match="spec backend 'missing' does not match"):
        perf_api.get_single_gemm_times(
            [{"m": 8, "n": 8, "k": 8, "dtype": "fp16", "backend": "missing"}],
            backend="torch",
            gpu_name="NVIDIA B200",
        )


@pytest.mark.gpu
def test_single_gemm_perf_api_example_profile_cuda(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for the perf_api GEMM profiling example")

    gpu_name = torch.cuda.get_device_name(0)
    profile_specs = [
        {"m": m, "n": 8192, "k": 8192, "dtype": "fp16"}
        for m in [128, 256, 512, 1024, 2048, 4096, 8192]
    ]

    monkeypatch.setattr(perf_api, "DB_PATH", tmp_path / "profile_db")
    # This is the public-path example for future agents: enter through perf_api,
    # and let the facade's JIT miss path schedule the batch internally.
    set_default_pool(LocalGpuPool(gpus=[_first_visible_gpu_index()]))
    perf_api.disable_jit_profiling()
    try:
        assert perf_api.count_missing_single_gemm(
            profile_specs,
            backend="torch",
            gpu_name=gpu_name,
        ) == len(profile_specs)

        perf_api.enable_jit_profiling()
        profile_results = perf_api.get_single_gemm_times(
            profile_specs,
            backend="torch",
            gpu_name=gpu_name,
        )

        assert len(profile_results) == len(profile_specs)
        assert all(isinstance(result, ComputeMetrics) for result in profile_results)
        compute_results = [
            result for result in profile_results if isinstance(result, ComputeMetrics)
        ]
        assert all(result.time_ms > 0 for result in compute_results)
        assert all(result.tflops > 0 for result in compute_results)
        assert compute_results[-1].time_ms > compute_results[0].time_ms
        assert compute_results[-1].tflops > 100
        assert (
            perf_api.count_missing_single_gemm(
                profile_specs,
                backend="torch",
                gpu_name=gpu_name,
            )
            == 0
        )

        perf_api.disable_jit_profiling()
        cached_results = perf_api.get_single_gemm_times(
            profile_specs,
            backend="torch",
            gpu_name=gpu_name,
        )
        assert cached_results == profile_results
    finally:
        perf_api.disable_jit_profiling()
        set_default_pool(None)


def test_local_chunk_rejects_unknown_backend_before_subprocess():
    with pytest.raises(ValueError, match="unknown backend 'missing'"):
        LocalGpuChunk([0]).run(
            "single_gemm",
            [{"m": 8, "n": 8, "k": 8, "dtype": "fp16", "backend": "missing"}],
        )


def test_local_chunk_rejects_mixed_backends_before_subprocess(monkeypatch: pytest.MonkeyPatch):
    def fake_resolve_spec_backend(_: KernelKind, spec: dict) -> str:
        return str(spec["backend"])

    monkeypatch.setattr(
        "profiling.exec.payload.resolve_spec_backend",
        fake_resolve_spec_backend,
    )
    with pytest.raises(ValueError, match="chunk specs must share one backend"):
        LocalGpuChunk([0]).run(
            "single_gemm",
            [
                {"m": 8, "n": 8, "k": 8, "dtype": "fp16", "backend": "torch"},
                {"m": 8, "n": 8, "k": 8, "dtype": "fp16", "backend": "other"},
            ],
        )


@pytest.mark.parametrize("enabled", [True, False])
def test_local_chunk_puts_the_energy_policy_in_the_worker_payload(
    enabled: bool,
    monkeypatch: pytest.MonkeyPatch,
):
    """The payload is the channel, on every worker path.

    ``Energy.perf`` is read 96 runner call sites down, so the policy has to be
    process state by the time a runner loads; the payload is how that state gets
    into the worker's process rather than being inferred from an environment the
    controller hoped it inherited.
    """

    from profiling.profilers import energy as energy_mod

    # The host path; the container path is test_profile_container's.
    monkeypatch.setenv("VIBESIM_PROFILE_RUNTIME", "host")
    energy_mod.set_energy_enabled(enabled)
    seen: dict[str, object] = {}

    def fake_run(cmd, **kwargs):
        del cmd
        input_path = next(
            Path(argument) for argument in _last_command if argument.endswith("input.json")
        )
        seen["payload"] = json.loads(input_path.read_text(encoding="utf-8"))
        raise _StopWorker

    _last_command: list[str] = []
    real_host_command = local_exec._host_worker_command

    def capture_host_command(*args, **kwargs):
        cmd, env = real_host_command(*args, **kwargs)
        _last_command[:] = cmd
        return cmd, env

    monkeypatch.setattr(local_exec, "_host_worker_command", capture_host_command)
    monkeypatch.setattr(local_exec.subprocess, "run", fake_run)

    with pytest.raises(_StopWorker):
        LocalGpuChunk([0]).run(
            "single_gemm",
            [{"m": 8, "n": 8, "k": 8, "dtype": "fp16", "backend": "torch"}],
        )

    assert seen["payload"]["energy"] is enabled


class _StopWorker(Exception):
    """Ends the chunk once the payload has been read; no GPU is involved."""


def test_local_chunk_uses_selected_external_python_and_project_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    fake_python = tmp_path / "external_env" / "bin" / "python"
    fake_python.parent.mkdir(parents=True)
    fake_python.write_text("#!/bin/sh\n", encoding="utf-8")
    fake_python.chmod(0o755)
    first_import_root = tmp_path / "external_env" / "site-packages"
    second_import_root = tmp_path / "external_env" / "source"
    library_root = tmp_path / "external_env" / "lib"
    first_import_root.mkdir()
    second_import_root.mkdir()
    library_root.mkdir()

    profiler_spec = find_kernel_profiler_spec("single_gemm", "torch")
    external_profiler_spec = replace(profiler_spec, subprocess_env="external_env")

    def fake_find_kernel_profiler_spec(kernel_kind: KernelKind, backend: str):
        assert kernel_kind == "single_gemm"
        assert backend == "torch"
        return external_profiler_spec

    def fake_resolve_profile_env(name: str | None) -> ProfileEnv:
        assert name == "external_env"
        return ProfileEnv(
            "external_env",
            fake_python,
            (first_import_root, second_import_root),
            (library_root,),
        )

    captured: dict[str, object] = {}

    def fake_subprocess_run(cmd, *, env, capture_output, text, check, timeout):
        del capture_output, text, check, timeout
        captured["cmd"] = cmd
        captured["env"] = env
        output_path = Path(cmd[cmd.index("--worker-output") + 1])
        output_path.write_text(
            (
                '{"results":[{"ok":true,"metrics":{"kind":"compute",'
                '"time_ms":1.0,"tflops":0.1,"memory_bandwidth_gbps":0.2,'
                '"energy_j":0.0},"gpu_name":"NVIDIA B200"}],"gpu_uuids":["GPU-fake-2"]}'
            ),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="", stderr="")

    monkeypatch.setattr(
        "profiling.exec.local.find_kernel_profiler_spec",
        fake_find_kernel_profiler_spec,
    )
    monkeypatch.setattr("profiling.exec.local.resolve_profile_env", fake_resolve_profile_env)
    monkeypatch.setattr("profiling.exec.local.subprocess.run", fake_subprocess_run)
    # The worker reports the card it saw; the chunk checks it against index 2.
    monkeypatch.setattr(
        "profiling.exec.local.gpu_uuids_for_indices",
        lambda indices, _vendor: [f"GPU-fake-{index}" for index in indices],
    )
    # The launcher's PyO3 child points these at the project venv; an env with
    # its own interpreter must not import the project's Torch through them.
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(["/project/site-packages", "/existing"]))
    monkeypatch.setenv("PYTHONHOME", "/project/python-home")
    monkeypatch.setenv("VIRTUAL_ENV", "/project/.venv")
    monkeypatch.setenv("LD_LIBRARY_PATH", "/existing/lib")

    results = LocalGpuChunk([2]).run(
        "single_gemm",
        [{"m": 8, "n": 8, "k": 8, "dtype": "fp16", "backend": "torch"}],
    )

    assert captured["cmd"][:3] == [
        str(fake_python),
        "-m",
        "profiling.exec.local_worker",
    ]
    captured_env = captured["env"]
    assert isinstance(captured_env, dict)
    assert captured_env["CUDA_VISIBLE_DEVICES"] == "2"
    assert captured_env["PYTHONPATH"] == os.pathsep.join(
        [
            str(Path(__file__).parents[1]),
            str(first_import_root),
            str(second_import_root),
        ]
    )
    assert "PYTHONHOME" not in captured_env
    assert "VIRTUAL_ENV" not in captured_env
    assert captured_env["LD_LIBRARY_PATH"] == os.pathsep.join([str(library_root), "/existing/lib"])
    assert isinstance(results[0].metrics, ComputeMetrics)


def test_project_interpreter_worker_keeps_the_inherited_pythonpath(monkeypatch):
    from profiling.exec.env import _default_python, set_worker_python_env

    env = {"PYTHONPATH": "/existing", "PYTHONHOME": "/home"}
    set_worker_python_env(ProfileEnv("default_env", _default_python()), env)
    assert env["PYTHONPATH"] == os.pathsep.join([str(Path(__file__).parents[1]), "/existing"])
    assert env["PYTHONHOME"] == "/home"


def test_run_profile_batch_rejects_invalid_gpu_count():
    with pytest.raises(ValueError, match="gpu_count_fn must return >= 1"):
        run_profile_batch(
            "single_gemm",
            [{"m": 8, "n": 8, "k": 8, "dtype": "fp16", "backend": "torch"}],
            pool=ExplodingPool(),
            gpu_count_fn=lambda _: 0,
        )


def test_documented_profile_env_registry_complete():
    expected_envs = {
        "causal_conv1d_env",
        "deepinfer_env",
        "default_env",
        "flashinfer_pip_env",
        "flashinfer_kda_env",
        "msa2_env",
        "sglang_env",
        "sglang_ergo_env",
        "sglang_hy41_env",
        "vllm_deepgemm_e1f418c2_env",
        "vllm_env",
        "vllm_neuron_env",
        "vllm_nightly_env",
        "vllm_rocm_env",
    }
    assert set(ENV_REGISTRY) == expected_envs
    assert (
        ENV_REGISTRY["flashinfer_pip_env"].python_executable
        == ENV_REGISTRY["default_env"].python_executable
    )
    # The causal-conv1d wheel is ABI-matched to the project Torch, so its env
    # must run the project interpreter, not a venv with another Torch.
    assert (
        ENV_REGISTRY["causal_conv1d_env"].python_executable
        == ENV_REGISTRY["default_env"].python_executable
    )
    # vllm_env on the host is the fork's .venv, resolving Torch's CUDA runtime
    # from that venv first.
    vllm_env = ENV_REGISTRY["vllm_env"]
    assert vllm_env.additional_library_paths[0].parts[-2:] == ("torch", "lib")
    assert vllm_env.python_executable.parents[2] in vllm_env.additional_python_paths


def test_comm_launcher_interfaces_exist():
    assert issubclass(TorchMpLauncher, MultiGpuLauncher)
    assert issubclass(NvshmemLauncher, MultiGpuLauncher)
    assert issubclass(VllmLauncher, MultiGpuLauncher)

    with pytest.raises(ValueError):
        TorchMpLauncher(0)


@pytest.mark.gpu
def test_single_gemm_exec_smoke_cuda(tmp_path: Path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for the torch GEMM smoke test")

    db_path = tmp_path / "profile_db"
    gpu_name = torch.cuda.get_device_name(0)
    run_profile_batch(
        "single_gemm",
        [{"m": 16, "n": 16, "k": 16, "dtype": "fp16", "backend": "torch"}],
        pool=LocalGpuPool(gpus=[0]),
        db_path=db_path,
    )
    profiler_spec = find_kernel_profiler_spec("single_gemm", "torch")
    table = Table(profiler_spec, db_path)
    result = table.query(
        [SingleGemmArgs(m=16, n=16, k=16, dtype=DType.FP16)],
        backend="torch",
        gpu_name=gpu_name,
    )[0]
    assert isinstance(result, ComputeMetrics)
    assert result.time_ms > 0
    assert result.tflops >= 0


def _first_visible_gpu_index() -> int:
    raw_visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES")
    if not raw_visible_devices:
        return 0
    first_visible_device = raw_visible_devices.split(",", maxsplit=1)[0].strip()
    if not first_visible_device:
        return 0
    if not first_visible_device.isdecimal():
        pytest.skip("perf_api GEMM profiling example needs a numeric CUDA_VISIBLE_DEVICES mask")
    return int(first_visible_device)


def test_flashinfer_cutedsl_bf16_stops_at_the_same_row_count_in_the_simulator() -> None:
    from profiling.runners.gemm import flashinfer_bf16

    rust = Path(__file__).resolve().parents[1] / "simulator/kernel/kernels/single_gemm.rs"
    (value,) = re.findall(r"const CUTEDSL_BF16_M_MAX: u32 = (\d+);", rust.read_text())
    assert int(value) == flashinfer_bf16.MAX_M


def test_mxfp8_activation_bound_matches_the_simulator():
    # Defect: a shape past the bound kills the worker, and with it the whole batch.
    from profiling.runners.gemm import flashinfer_mxfp8

    rust = Path(__file__).resolve().parents[1] / "simulator/kernel/kernels/single_gemm.rs"
    pattern = r"const CUTEDSL_MXFP8_ACTIVATION_ELEMENTS: u64 = ([\d_]+);"
    (value,) = re.findall(pattern, rust.read_text())
    assert int(value) == flashinfer_mxfp8.MAX_ACTIVATION_ELEMENTS
    with pytest.raises(ValueError, match="m \\* k"):
        flashinfer_mxfp8._validate(524288, 1152, 5120, "mxfp8_e4m3")


def test_sglang_triton_fp8_bound_matches_the_simulator():
    # Defect: a shape past the bound kills the worker, and with it the whole batch.
    from profiling.runners.gemm import sglang_block32_fp8 as runner

    rust = Path(__file__).resolve().parents[1] / "simulator/kernel/kernels/single_gemm.rs"
    (value,) = re.findall(r"const SGLANG_TRITON_FP8_ELEMENTS: u64 = ([\d_]+);", rust.read_text())
    assert int(value) == runner.MAX_ELEMENTS
    assert runner._validate(262_144, 8192, 1280, "fp8_e4m3") == (262_144, 8192, 1280)
    for shape in [(524_288, 1152, 5120), (131_072, 25_600, 6144)]:
        with pytest.raises(ValueError, match="m \\* n and m \\* k"):
            runner._validate(*shape, "fp8_e4m3")


def test_flashinfer_cutedsl_bf16_is_a_pinned_tactic_bf16_sm10x_row():
    # Defect: a tuned BF16 row with no tactic file to pin it (re-tuned per
    # process), or one that accepts a k vLLM would route to F.linear.
    from profiling.runners.gemm import flashinfer_bf16

    spec = find_kernel_profiler_spec("single_gemm", "flashinfer_cutedsl_bf16")
    assert spec.subprocess_env == "vllm_env"
    assert spec.supports.compute == frozenset({DType.BF16})
    assert spec.supports.sm_targets == frozenset({"sm_100f"})
    assert spec.tactic_label() == "single_gemm.flashinfer_cutedsl_bf16"
    assert flashinfer_bf16.validate(32, 24896, 4096, "bf16") == (32, 24896, 4096)
    for bad in [
        (32, 24896, 4000, "bf16"),
        (32, 24896, 4096, "fp16"),
        (33, 24896, 4096, "bf16"),
        (0, 8, 128, "bf16"),
    ]:
        with pytest.raises(ValueError):
            flashinfer_bf16.validate(*bad)
