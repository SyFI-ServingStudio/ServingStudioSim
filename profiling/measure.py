"""Driver for ``python -m profiling measure`` — the trend+telemetry diagnostic.

This is an L1a-side, **cache-free** verb. Given one kernel spec it picks an idle
GPU and spawns the profiling worker with a ``measure`` block, so the shared
``Timer.cupti`` seam runs a sustained per-launch duration trend + NVML telemetry
(see ``profilers/trend.py``) and writes CSV plus ``summary.json`` into
``output_dir``. PNG rendering is optional. It never writes ``profile.db``.

Only CUPTI-timed compute kernels are supported: comm kinds are rejected up front,
and a compute runner that never reaches ``Timer.cupti`` is reported unsupported
via the worker's ``consumed`` flag (no hardcoded allowlist).
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from profiling.db.batch import check_reserved_gpus, check_same_gpu
from profiling.db.kind import KernelKind
from profiling.db.registry import (
    MetricFamily,
    find_kernel_profiler_spec,
    resolve_spec_backend,
)
from profiling.exec.env import (
    ContainerProfileEnv,
    ProfileEnv,
    compose_library_path,
    resolve_profile_env,
    set_worker_python_env,
)
from profiling.exec.local import (
    LocalGpuChunk,
    _container_worker_command,
    _log_tuning,
    autotune_policy,
    find_idle_gpus,
)
from profiling.gpu_policy import require_gpu
from reference_engines.autotune_guard import POLICY_ENV


class MeasureError(RuntimeError):
    """A ``measure`` invocation could not run (no GPU, unsupported kernel, worker fail)."""


def measure_kernel(
    kernel_kind: KernelKind,
    spec: dict[str, Any],
    *,
    backend: str | None = None,
    gpu_name: str | None = None,
    output_dir: str | Path,
    duration_s: float = 10.0,
    telemetry_hz: float = 20.0,
    clear_l2: bool = True,
    telemetry: bool = True,
    cuda_graph: bool = False,
) -> dict[str, Any]:
    """Run one trend+telemetry capture for ``spec`` and return the artifact summary."""

    # ``gpu_name`` is the GPU the caller asks to measure (None: whichever is idle).
    # The card is picked by idleness and must be that GPU before the worker starts;
    # the name the worker observed is carried back separately as provenance.
    spec = dict(spec)
    if backend is not None:
        spec["backend"] = backend
    resolved_backend = resolve_spec_backend(kernel_kind, spec)
    profiler_spec = find_kernel_profiler_spec(kernel_kind, resolved_backend)
    if profiler_spec.metric_family != MetricFamily.COMPUTE:
        raise MeasureError(
            f"measure supports COMPUTE (CUPTI) kernels only; "
            f"{kernel_kind}:{resolved_backend} is {profiler_spec.metric_family.value}"
        )
    if profiler_spec.supports.vendor != "NVIDIA":
        raise MeasureError(
            f"measure needs CUPTI; {kernel_kind}:{resolved_backend} runs on "
            f"{profiler_spec.supports.device_rule()}"
        )

    resolved_output_dir = Path(output_dir).resolve()
    resolved_output_dir.mkdir(parents=True, exist_ok=True)

    require_gpu(f"measuring {kernel_kind}:{resolved_backend}")
    idle_gpus = find_idle_gpus()
    if not idle_gpus:
        raise MeasureError("no idle GPU found for measure")
    gpu_index = idle_gpus[0]
    expected_gpu = check_reserved_gpus(
        kernel_kind, resolved_backend, gpu_name, [LocalGpuChunk([gpu_index])], 1
    )

    profiler_env = resolve_profile_env(profiler_spec.env_for_specs([spec]))
    profiler_env.validate()

    response = _run_worker(
        kernel_kind=kernel_kind,
        spec=spec,
        gpu_index=gpu_index,
        profiler_env=profiler_env,
        # The autotune decision is local.py's, like every L1 worker's: this
        # verb re-measures no DB row, so it tunes like a fill (before the
        # CUPTI window) and logs what it tuned.
        worker_env={**dict(profiler_spec.worker_env), POLICY_ENV: autotune_policy()},
        imex_channel=profiler_spec.imex_channel,
        measure_block={
            "output_dir": str(resolved_output_dir),
            "duration_s": duration_s,
            "telemetry_hz": telemetry_hz,
            "clear_l2": clear_l2,
            "telemetry": telemetry,
            "cuda_graph": cuda_graph,
        },
    )

    _log_tuning(kernel_kind, resolved_backend, response.get("autotune"))
    measure_result = response.get("measure") or {}
    if not measure_result.get("consumed"):
        raise MeasureError(
            f"{kernel_kind}:{resolved_backend} is not CUPTI-timed; "
            "measure supports CUPTI kernels only"
        )

    results = response.get("results") or []
    first = results[0] if results else {}
    runner_ok = bool(first.get("ok"))
    if runner_ok:
        check_same_gpu(expected_gpu, [first["gpu_name"]] if first.get("gpu_name") else [])
    return {
        "kernel_kind": kernel_kind,
        "backend": resolved_backend,
        "gpu_index": gpu_index,
        "gpu_name": gpu_name,
        # The worker already reports the physical GPU (torch device-0 name); keep
        # it as provenance instead of dropping it, so the measurement metadata can
        # state precisely what hardware observed the capture.
        "observed_gpu_name": first.get("gpu_name") if runner_ok else None,
        "output_dir": str(resolved_output_dir),
        "time_ms": measure_result.get("time_ms"),
        "artifacts": measure_result.get("artifacts", []),
        "metrics": first.get("metrics") if runner_ok else None,
        "runner_error": None if runner_ok else first.get("error"),
    }


def _run_worker(
    *,
    kernel_kind: KernelKind,
    spec: dict[str, Any],
    gpu_index: int,
    profiler_env: ProfileEnv | ContainerProfileEnv,
    measure_block: dict[str, Any],
    worker_env: dict[str, str] | None = None,
    imex_channel: bool = False,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="vibesim-measure-") as tmp:
        input_path = Path(tmp) / "input.json"
        worker_output = Path(tmp) / "output.json"
        input_path.write_text(
            json.dumps(
                {
                    "kernel_kind": kernel_kind,
                    "specs": [spec],
                    "measure": measure_block,
                }
            ),
            encoding="utf-8",
        )
        if isinstance(profiler_env, ContainerProfileEnv):
            output_dir = Path(measure_block["output_dir"]).resolve()
            cmd, env = _container_worker_command(
                profiler_env,
                [gpu_index],
                Path(tmp),
                additional_volumes=((output_dir, output_dir),),
                worker_env=worker_env,
                imex_channel=imex_channel,
            )
        else:
            env = os.environ.copy()
            env.update(worker_env or {})
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_index)
            set_worker_python_env(profiler_env, env)
            if profiler_env.additional_library_paths:
                env["LD_LIBRARY_PATH"] = compose_library_path(
                    profiler_env,
                    env.get("LD_LIBRARY_PATH"),
                )
            cmd = [
                str(profiler_env.python_executable),
                "-m",
                "profiling.exec.local_worker",
                "--worker-input",
                str(input_path),
                "--worker-output",
                str(worker_output),
            ]
        completed = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
        if completed.returncode != 0:
            error = completed.stderr.strip() or completed.stdout.strip() or "measure worker failed"
            raise MeasureError(error)
        return json.loads(worker_output.read_text(encoding="utf-8"))
