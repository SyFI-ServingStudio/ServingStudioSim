"""Subprocess worker entrypoint for local L1 profiling.

Agent note:
- This module is executed as ``python -m profiling.exec.local_worker`` inside
  the selected ``ProfileEnv``.
- Keep GPU selection, temp-file ownership, and subprocess command construction
  in ``profiling.exec.local``. This worker only consumes a JSON payload,
  lazy-loads the registered runner, executes specs, and writes JSON results.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import sys
import time
from pathlib import Path

from profiling.container.images import DERIVED_IMAGES, IMAGES
from profiling.db.batch import args_to_spec, coerce_args
from profiling.db.kind import KernelKind
from profiling.db.registry import find_kernel_profiler_spec
from profiling.exec.env import read_image_manifest
from profiling.exec.neuron_ls import visible_neuron_cores
from profiling.exec.payload import metrics_to_payload, resolve_chunk_backend
from profiling.instrument import emit, span
from profiling.profilers.energy import set_energy_enabled
from profiling.profilers.measure_context import (
    MeasureContext,
    clear_measure_context,
    set_measure_context,
)
from profiling.profilers.timer import append_trace
from profiling.runners.device import unsupported_device
from profiling.runners.metrics import RunnerResult
from reference_engines import autotune_guard

_PROCESS_STARTED = time.time()


def _worker_main(input_path: Path, output_path: Path) -> None:
    # _PROCESS_STARTED is captured at import, so this span covers the
    # interpreter's own start-up cost as seen from inside: torch and the backend
    # import, CUDA context creation, registry resolution.
    boot_started = _PROCESS_STARTED
    # Before any runner imports a tuner. The parent decided VIBESIM_AUTOTUNE
    # (profiling/exec/local.py:autotune_policy); an engine image has already
    # installed its own copy at interpreter start, which this then leaves alone.
    autotune_guard.install()
    worker_request = json.loads(input_path.read_text(encoding="utf-8"))
    kernel_kind: KernelKind = worker_request["kernel_kind"]
    chunk_specs = worker_request["specs"]
    backend = resolve_chunk_backend(kernel_kind, chunk_specs)
    profiler_spec = find_kernel_profiler_spec(kernel_kind, backend)

    # Settled before any runner loads, because `Energy.perf` is read 96 call
    # sites down and none of those signatures carries policy. Absent key → leave
    # the process default alone, so a payload written by an older controller
    # still runs.
    if "energy" in worker_request:
        set_energy_enabled(bool(worker_request["energy"]))

    # An optional `measure` block turns this run into the trend+telemetry probe:
    # the context makes the shared Timer.cupti seam capture per-launch durations
    # instead of a single mean, without touching the runner. Absent block → the
    # ordinary cache-fill path, byte-identical to before.
    measure_request = worker_request.get("measure")
    measure_context = (
        _build_measure_context(measure_request, kernel_kind, backend, chunk_specs)
        if measure_request is not None
        else None
    )

    # The chunk is homogeneous (one backend/gpu_count — enforced upstream), so the
    # worker dispatch is a single uniform list call. Coercion is hoisted here so
    # every runner receives already-coerced kwargs (the `batched` adapter and the
    # native comm runners stay schema-free). List-native comm runners spawn their
    # rank group once for the whole list; compute runners are wrapped by `batched`.
    # The backend's declared device requirement is checked here, once, against
    # the real device; runners keep only their shape-dependent checks.
    device_error = unsupported_device(profiler_spec.supports, f"{kernel_kind} {backend}")
    runner = profiler_spec.load_list_runner() if device_error is None else None
    kwargs_list = [
        args_to_spec(coerce_args(profiler_spec.args_schema, _strip_backend(chunk_spec)))
        for chunk_spec in chunk_specs
    ]
    if measure_context is not None:
        set_measure_context(measure_context)
    emit("worker.boot", boot_started, time.time(), kind=kernel_kind, specs=len(kwargs_list))
    try:
        if runner is None:
            results = [RunnerResult(error=device_error) for _ in kwargs_list]
        else:
            with span("worker.runner", kind=kernel_kind, specs=len(kwargs_list)):
                results = runner(kwargs_list)
    finally:
        if measure_context is not None:
            clear_measure_context()
    for result, kwargs in zip(results, kwargs_list, strict=True):
        if result.trace:
            row = {"kernel_kind": str(kernel_kind), "backend": backend, "args": kwargs}
            append_trace(row | result.trace)
    neuron = visible_neuron_cores() if profiler_spec.supports.vendor == "AWS" else []
    gpu_name = neuron[0].name if neuron else _current_gpu_name()
    runtime_versions = _runtime_versions(backend)
    row_provenance = profiler_spec.load_row_provenance()
    worker_results = [
        _to_payload(
            result,
            gpu_name,
            _with_row_provenance(runtime_versions, row_provenance, kwargs, result),
        )
        for result, kwargs in zip(results, kwargs_list, strict=True)
    ]

    # The cards this worker actually measured on; the controller rejects the
    # chunk unless they are exactly the ones it reserved (worker_gpu_mismatch).
    gpu_uuids = [core.uuid for core in neuron] if neuron else _visible_gpu_uuids()
    output: dict = {"results": worker_results, "gpu_uuids": gpu_uuids}
    # What an allowed run tuned, for the parent's per-kernel log; the guard of
    # whichever copy installed first holds the tally.
    output["autotune"] = _tuned()
    if measure_context is not None:
        # `consumed` stays False when the runner never reached Timer.cupti — the
        # driver reads this to reject non-CUPTI kernels for the `measure` verb.
        output["measure"] = {
            "consumed": measure_context.consumed,
            "time_ms": measure_context.time_ms,
            "artifacts": measure_context.artifacts,
        }
    output_path.write_text(json.dumps(output), encoding="utf-8")


def _tuned() -> list[dict]:
    # An engine image's site-packages copy installs first and so holds the
    # hooks; on any other interpreter this checkout's copy does.
    image_copy = sys.modules.get("vibesim_autotune_guard")
    return autotune_guard.tuned() + (image_copy.tuned() if image_copy is not None else [])


def _build_measure_context(
    measure_request: dict,
    kernel_kind: KernelKind,
    backend: str,
    chunk_specs: list[dict],
) -> MeasureContext:
    shape = _strip_backend(chunk_specs[0])
    return MeasureContext(
        output_dir=Path(measure_request["output_dir"]),
        label=f"{kernel_kind}:{backend}",
        shape=shape,
        duration_s=float(measure_request.get("duration_s", 10.0)),
        telemetry_hz=float(measure_request.get("telemetry_hz", 20.0)),
        clear_l2=bool(measure_request.get("clear_l2", True)),
        telemetry=bool(measure_request.get("telemetry", True)),
        cuda_graph=bool(measure_request.get("cuda_graph", False)),
    )


def _strip_backend(chunk_spec: dict) -> dict:
    """Drop the ``backend`` selector (already resolved to the chunk spec) so the
    remaining keys are exactly the runner's schema args."""
    return {key: value for key, value in chunk_spec.items() if key != "backend"}


def _to_payload(
    result: RunnerResult,
    gpu_name: str | None,
    runtime_versions: dict[str, str | None] | None = None,
) -> dict:
    """Render one ``RunnerResult`` into the worker's on-disk JSON shape that
    ``chunk_result_from_payload`` consumes (unchanged from the single-spec loop)."""
    if result.error is not None or result.metrics is None:
        return {"ok": False, "error": result.error}
    time_ms = result.metrics.time_ms
    if not (math.isfinite(time_ms) and time_ms > 0):
        return {"ok": False, "error": f"a time of {time_ms} ms is no measurement"}
    return {
        "ok": True,
        "metrics": metrics_to_payload(result.metrics),
        "gpu_name": gpu_name,
        **({"doubt": result.doubt, "retries": result.retries} if result.doubt else {}),
        **(runtime_versions or {}),
    }


def _with_row_provenance(
    runtime_versions: dict[str, str | None],
    row_provenance,
    kwargs: dict,
    result: RunnerResult,
) -> dict[str, str | None]:
    """Append the row's worker-state note (``KernelProfilerSpec.row_provenance_ref``)
    to ``backend_version``, the free-text provenance column every table has."""
    if row_provenance is None or result.metrics is None:
        return runtime_versions
    note = row_provenance(**kwargs)
    if not note:
        return runtime_versions
    version = runtime_versions.get("backend_version")
    return {**runtime_versions, "backend_version": f"{version}; {note}" if version else note}


def _current_gpu_name() -> str | None:
    try:
        import torch

        if torch.cuda.is_available():
            return str(torch.cuda.get_device_name(0))
    except ImportError:
        pass
    return None


def _visible_gpu_uuids() -> list[str] | None:
    """UUIDs of the CUDA devices this process can see, in device order, spelled as
    ``nvidia-smi`` or ``amd-smi`` spells them (``GPU-…``)."""
    try:
        import torch

        if torch.cuda.is_available():
            uuids = [
                str(torch.cuda.get_device_properties(index).uuid)
                for index in range(torch.cuda.device_count())
            ]
            if torch.version.hip:
                # The 16 bytes are the characters of HIP's own spelling, the serial in hex.
                uuids = [bytes.fromhex(uuid.replace("-", "")).decode() for uuid in uuids]
            return [f"GPU-{uuid}" for uuid in uuids]
    except ImportError:
        pass
    return None


def _image_version(inputs: str) -> str:
    """The image's input hash. A derived image has its base's manifest and is told apart by
    the files it patched, so those name it: by its own tag."""
    for variant in DERIVED_IMAGES.values():
        if variant["base_inputs"] == inputs and all(
            Path(file).is_file() and hashlib.sha256(Path(file).read_bytes()).hexdigest() == digest
            for file, digest in variant["files"].items()
        ):
            return variant["image"].rpartition(":")[2]
    return inputs


def _image() -> str:
    """The image this worker runs in, as a row records it.

    Most backends are not a package of their own, and a package version does not say which
    patches the image carries; the image's input hash covers both.
    """
    manifest = read_image_manifest()
    if manifest is None:
        return "image unknown"
    # A job may name another image for an env (images.py: IMAGES_ENV), so the env does not
    # tell which image this is. Some older images do not record their name.
    name = manifest.get("image") or next(
        i.name for i in IMAGES.values() if manifest["envs"][0] in i.envs
    )
    return f"image {name}:{_image_version(manifest['inputs'])}"


def _runtime_versions(backend: str) -> dict[str, str | None]:
    image = _image()
    try:
        import torch
    except ImportError:
        return {"cuda_version": None, "backend_version": image}

    package = "vllm" if backend.startswith("vllm") else backend
    try:
        backend_version = importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        backend_version = None
    if torch.version.hip:
        backend_version = f"{backend_version}; HIP {torch.version.hip}"
    return {
        "cuda_version": str(torch.version.cuda) if torch.version.cuda else None,
        "backend_version": f"{backend_version}; {image}" if backend_version else image,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker-input", type=Path, required=True)
    parser.add_argument("--worker-output", type=Path, required=True)
    args = parser.parse_args(argv)
    _worker_main(args.worker_input, args.worker_output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
