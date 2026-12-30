"""Local execution backend for L1 profiling."""

from __future__ import annotations

import functools
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import uuid
import xml.etree.ElementTree as ET
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from profiling.db.kind import KernelKind
from profiling.db.registry import find_kernel_profiler_spec
from profiling.exec import neuron_ls
from profiling.exec.amd_smi import AmdGpu, list_amd_gpus
from profiling.exec.container_user import container_user
from profiling.exec.env import (
    PROFILE_RUNTIME_ENV,
    ContainerProfileEnv,
    ProfileEnv,
    compose_library_path,
    resolve_profile_env,
    set_worker_python_env,
)
from profiling.exec.payload import chunk_result_from_payload, resolve_chunk_backend
from profiling.exec.pool import ChunkResult, GpuChunk, GpuPool
from profiling.gpu_policy import require_gpu
from profiling.instrument import TIMELINE_ENV, span
from profiling.profilers.energy import energy_enabled
from profiling.profilers.timer import CUPTI_BUDGET_ENV, CUPTI_TRACE_ENV
from profiling.runners import vllm_tactic_policy
from profiling.runners.autotune_cache import (
    tactic_cache_dir,
    tactic_file_stem,
    tactic_version_slug,
)
from reference_engines.autotune_guard import (
    ALLOW,
    FORBID,
    POLICY_ENV,
    PREFLIGHT_ENV,
    AutotuneForbiddenError,
    forbidden_line,
)

CONTAINER_INDUCTOR_CACHE_ENV = "VIBESIM_CONTAINER_INDUCTOR_CACHE"

# A chunk's worker gets ``floor + specs x per_spec`` seconds before it is
# killed and the chunk is failed, so a hung worker is caught well inside a
# Slurm job's --time. Both terms are measured, with a 10x margin on the
# per-spec one. Mega MoE fills (wt-dsv41-deepinfer, slurm-22917.out: 40 chunks
# of 68 specs, 30-34 s each; slurm-22920.out: 17 chunks of 431-494 specs,
# 40-115 s each) spent at most 0.50 s of chunk wall clock per spec, start-up
# included; 10x that is 5 s. The floor covers what a chunk pays once
# (container start, rank init, JIT: about 20 s of each 68-spec chunk there)
# with room for a cold JIT cache. Override both through the environment for a
# kernel whose specs are slower.
CHUNK_TIMEOUT_FLOOR_ENV = "VIBESIM_PROFILE_CHUNK_TIMEOUT_FLOOR_S"
SPEC_TIMEOUT_ENV = "VIBESIM_PROFILE_SPEC_TIMEOUT_S"
_DEFAULT_CHUNK_TIMEOUT_FLOOR_S = 900.0
_DEFAULT_SPEC_TIMEOUT_S = 5.0


def chunk_timeout_s(num_specs: int) -> float:
    """Wall-clock limit for one chunk's worker of ``num_specs`` specs."""
    floor = float(os.environ.get(CHUNK_TIMEOUT_FLOOR_ENV, _DEFAULT_CHUNK_TIMEOUT_FLOOR_S))
    per_spec = float(os.environ.get(SPEC_TIMEOUT_ENV, _DEFAULT_SPEC_TIMEOUT_S))
    return floor + num_specs * per_spec


# CDI name of IMEX channel 0, which fabric-handle cuMemCreate needs. Docker's
# --device passes a CDI name as a device request; the host registers the device
# in /etc/cdi/nvidia-imex.yaml (the NVIDIA toolkit's generated spec has no IMEX
# entry), and `docker info` lists it under CDI devices.
IMEX_CHANNEL_CDI_DEVICE = "nvidia.com/imex-channel=0"

_PROJECT_ROOT = Path(__file__).resolve().parents[2]

#: The image label holding the engine half of its persistent-cache key.
CACHE_KEY_LABEL = "ai.vibesim.cache-key"


# --- Autotune policy: the one place an L1 worker's VIBESIM_AUTOTUNE is decided.
#
#   jit-fill (rows missing from the DB)      allow: tuning a new shape is part of
#                                                   filling it; logged per kernel
#   --force / --fresh (rows already there)   forbid, unless --allow-autotune
#
# A refresh re-measures a row under the tactics an earlier run chose; one that
# re-derived them would compare a new search, not the kernel, with the old row.
_allow_autotune = False
_refreshing = False


def set_allow_autotune(allowed: bool) -> None:
    """``--allow-autotune``: let a refresh tune too."""

    global _allow_autotune
    _allow_autotune = allowed


@contextmanager
def refreshing_rows() -> Iterator[None]:
    """Mark the batches run inside as re-measuring existing rows."""

    global _refreshing
    previous, _refreshing = _refreshing, True
    try:
        yield
    finally:
        _refreshing = previous


def autotune_policy() -> str:
    return ALLOW if _allow_autotune or not _refreshing else FORBID


_CONTAINER_SOURCE_DIRS = ("profiling", "launcher", "gpu", "reference_engines")


class LocalGpuPool(GpuPool):
    """This host's GPUs of one vendor. An index counts that vendor's cards only."""

    def __init__(self, gpus: list[int] | None = None, vendor: str = "NVIDIA"):
        self.gpus = gpus
        self.vendor = vendor

    def acquire_chunks(self, k: int, max_concurrent: int = 1) -> Iterator[GpuChunk]:
        gpus_per_chunk = k
        if gpus_per_chunk < 1:
            raise ValueError(f"k must be >= 1, got {gpus_per_chunk}")
        if max_concurrent < 1:
            raise ValueError(f"max_concurrent must be >= 1, got {max_concurrent}")
        require_gpu("acquiring profiling GPUs")
        available_gpus = self.gpus if self.gpus is not None else find_idle_gpus(self.vendor)
        if len(available_gpus) < gpus_per_chunk:
            raise RuntimeError(
                f"need {gpus_per_chunk} idle {self.vendor} GPU(s), found {len(available_gpus)}"
            )
        # Yield non-overlapping chunks. run_profile_batch decides how to split
        # specs across them; this pool only owns local GPU slot selection.
        chunk_count = min(max_concurrent, len(available_gpus) // gpus_per_chunk)
        for chunk_index in range(chunk_count):
            start_gpu_index = chunk_index * gpus_per_chunk
            yield LocalGpuChunk(
                available_gpus[start_gpu_index : start_gpu_index + gpus_per_chunk], self.vendor
            )


class LocalGpuChunk(GpuChunk):
    def __init__(self, gpus: list[int], vendor: str = "NVIDIA"):
        self.gpus = gpus
        self.vendor = vendor

    def gpu_names(self) -> list[str]:
        if self.vendor == "AMD":
            return [gpu.name for gpu in _amd_gpus(self.gpus)]
        if self.vendor == "AWS":
            return [core.name for core in neuron_ls.whole_chips(self.gpus)]
        return [row[0] for row in _nvidia_smi_query("name", self.gpus)]

    def run(self, kernel_kind: KernelKind, specs: list[dict]) -> list[ChunkResult]:
        chunk_specs = specs
        if not chunk_specs:
            return []
        backend = resolve_chunk_backend(kernel_kind, chunk_specs)
        profiler_spec = find_kernel_profiler_spec(kernel_kind, backend)
        profiler_env = resolve_profile_env(profiler_spec.env_for_specs(chunk_specs))
        profiler_env.validate()

        policy = autotune_policy()
        container = isinstance(profiler_env, ContainerProfileEnv)
        if container and self.vendor != "NVIDIA":
            raise RuntimeError(
                f"{kernel_kind}:{backend} on an {self.vendor} GPU runs only inside its image "
                f"({profiler_env.image}), with {PROFILE_RUNTIME_ENV}=in-image"
            )
        gpu_uuids = gpu_uuids_for_indices(self.gpus) if container else None
        cache_dir = image_cache_dir(profiler_env.image, gpu_uuids) if container else None
        worker_env = dict(profiler_spec.worker_env)
        worker_env[POLICY_ENV] = policy
        if policy == FORBID:
            # A container's tactic dir is per base image (one FlashInfer); the
            # host's is shared by every env, so match the env's FlashInfer.
            found = autotune_preflight(
                kernel_kind,
                profiler_spec,
                chunk_specs,
                tactic_dir=(
                    cache_dir / "home" / ".cache" / "vibesim-autotune"
                    if cache_dir is not None
                    else tactic_cache_dir()
                ),
                device=self.gpu_names()[0],
                flashinfer_version=(
                    None if container else functools.partial(env_flashinfer_version, profiler_env)
                ),
            )
            if found:
                worker_env[PREFLIGHT_ENV] = found

        with tempfile.TemporaryDirectory(prefix="vibesim-profile-") as tmp:
            input_path = Path(tmp) / "input.json"
            output_path = Path(tmp) / "output.json"
            input_path.write_text(
                json.dumps(
                    {
                        "kernel_kind": kernel_kind,
                        "specs": chunk_specs,
                        # Measurement policy travels in the payload, like the
                        # `measure` block, because the payload is the one thing
                        # every worker gets the same way on every path -- host
                        # subprocess or container. Forwarding it in the
                        # environment instead meant a container worker silently
                        # used a different policy whenever the forwarding list
                        # fell behind.
                        "energy": energy_enabled(),
                    }
                ),
                encoding="utf-8",
            )
            container_name = None
            if isinstance(profiler_env, ContainerProfileEnv):
                # Named, so a worker that outlives its limit can be stopped:
                # killing the `docker run` client leaves the container running.
                container_name = f"vibesim-profile-{uuid.uuid4().hex[:16]}"
                cmd, env = _container_worker_command(
                    profiler_env,
                    self.gpus,
                    Path(tmp),
                    worker_env=worker_env,
                    imex_channel=profiler_spec.imex_channel,
                    cache_dir=cache_dir,
                    gpu_uuids=gpu_uuids,
                    container_name=container_name,
                )
            else:
                visible: Sequence[int | str] = self.gpus
                if self.vendor == "AMD":
                    # HIP's index depends on its other visibility variables; a UUID does not.
                    visible = gpu_uuids_for_indices(self.gpus, "AMD")
                elif self.vendor == "AWS":
                    visible = []  # no CUDA device; the cores have variables of their own
                    worker_env |= neuron_ls.worker_environment(self.gpus)
                cmd, env = _host_worker_command(
                    profiler_env,
                    visible,
                    input_path,
                    output_path,
                    worker_env=worker_env,
                )
            # The gap between this span and the worker.boot span inside it is
            # process/container start: fork, image, CUDA context.
            limit_s = chunk_timeout_s(len(chunk_specs))
            started = time.monotonic()
            try:
                with span("worker.subprocess", kind=kernel_kind, specs=len(chunk_specs)):
                    completed = subprocess.run(
                        cmd, env=env, capture_output=True, text=True, check=False, timeout=limit_s
                    )
            except subprocess.TimeoutExpired:
                # subprocess.run has SIGKILLed the worker (a host worker's torch
                # ranks follow it: torch.multiprocessing sets their parent-death
                # signal); a container has to be killed by name.
                if container_name is not None:
                    subprocess.run(
                        ["docker", "kill", container_name],
                        capture_output=True,
                        text=True,
                        check=False,
                        timeout=120,
                    )
                error = _worker_timeout_message(
                    kernel_kind, backend, chunk_specs, time.monotonic() - started, limit_s
                )
                return [ChunkResult(metrics=None, error=error) for _ in chunk_specs]
            if completed.returncode != 0:
                forbidden = forbidden_line(completed.stderr)
                if forbidden is not None:
                    # Not a row failure to retry or skip: the run itself is
                    # mis-set-up, and every later chunk would stop the same way.
                    raise AutotuneForbiddenError(
                        f"{kernel_kind} {backend}: the worker tried to tune under "
                        f"VIBESIM_AUTOTUNE={policy}; no row of this chunk was kept. {forbidden}"
                    )
                error = _worker_failure_message(completed)
                return [ChunkResult(metrics=None, error=error) for _ in chunk_specs]

            worker_response = json.loads(output_path.read_text(encoding="utf-8"))
            _log_tuning(kernel_kind, backend, worker_response.get("autotune"))
            _forward_diagnostics(completed.stderr)
            results = [
                chunk_result_from_payload(result_payload)
                for result_payload in worker_response["results"]
            ]
            # A number is only worth keeping if it was measured on the card this
            # chunk reserved. Checked once per chunk, and only when something
            # succeeded: an all-failed chunk keeps its own errors.
            if any(result.metrics is not None for result in results):
                mismatch = worker_gpu_mismatch(
                    self.gpus, worker_response.get("gpu_uuids"), self.vendor
                )
                if mismatch is not None:
                    return [ChunkResult(metrics=None, error=mismatch) for _ in chunk_specs]
            return results


def autotune_preflight(
    kernel_kind: KernelKind,
    profiler_spec: Any,
    specs: Sequence[dict],
    *,
    tactic_dir: Path | None,
    device: str,
    flashinfer_version: str | Callable[[], str] | None = None,
) -> str | None:
    """Check, before any worker starts, that a forbid run will not need to tune.

    Each spec of a row with a ``tactic_label`` needs its persisted FlashInfer
    tactic file (``profiling/runners/autotune_cache.py``); a row that re-tunes in
    every worker (``tunes_every_worker``) cannot run at all. Raises
    ``AutotuneForbiddenError`` listing every missing spec, else returns what it
    found (for ``PREFLIGHT_ENV``) or ``None`` when the row keeps no tactic file.

    With ``flashinfer_version`` (or a callable giving it, asked only when a
    row keeps tactic files) only that version's file counts: another
    version's tactics would not be read. A present file is necessary, not
    sufficient: it may lack a bucket this spec reaches. The worker's guard is
    the backstop for that, and reports it as a manifest/actual mismatch.
    """

    row = f"{kernel_kind} {profiler_spec.backend}"
    if profiler_spec.tunes_every_worker:
        raise AutotuneForbiddenError(
            f"{row} re-tunes its Triton kernels in every worker (AutotunePin), so it "
            f"cannot run under VIBESIM_AUTOTUNE=forbid; {len(specs)} spec(s) refused. "
            "Pass --allow-autotune to refresh these rows."
        )
    if profiler_spec.tactic_label is None:
        return None
    if callable(flashinfer_version):
        flashinfer_version = flashinfer_version()
    missing: list[str] = []
    files: set[str] = set()
    for spec in specs:
        args = {key: value for key, value in spec.items() if key != "backend"}
        stem = tactic_file_stem(profiler_spec.tactic_label(**args), device)
        suffix = f".fi{tactic_version_slug(flashinfer_version)}" if flashinfer_version else ".fi*"
        hits = sorted(tactic_dir.glob(f"{stem}{suffix}.json")) if tactic_dir is not None else []
        if hits:
            files.update(hit.name for hit in hits)
        else:
            missing.append(f"  {json.dumps(args, sort_keys=True)} -> {stem}{suffix}.json")
    if missing:
        raise AutotuneForbiddenError(
            f"{row}: {len(missing)} of {len(specs)} spec(s) have no persisted tactics in "
            f"{tactic_dir}, so measuring them would tune, which VIBESIM_AUTOTUNE=forbid "
            "refuses. Fill them with a jit-fill run (no --force/--fresh), or pass "
            "--allow-autotune. Missing:\n" + "\n".join(missing)
        )
    return f"tactic files {sorted(files)} in {tactic_dir}"


_FLASHINFER_VERSIONS: dict[Any, str] = {}
_VERSION_MARK = "VIBESIM_FLASHINFER_VERSION="


def env_flashinfer_version(profile_env: Any) -> str:
    """The `flashinfer.__version__` a host env's worker imports (what names
    its tactic files), probed under the worker's own interpreter, import path
    and library path. Raises when the probe fails: falling back to any
    version's file would let a forbid run pass on tactics it cannot read."""

    if profile_env in _FLASHINFER_VERSIONS:
        return _FLASHINFER_VERSIONS[profile_env]
    env = os.environ.copy()
    set_worker_python_env(profile_env, env)
    if profile_env.additional_library_paths:
        env["LD_LIBRARY_PATH"] = compose_library_path(profile_env, env.get("LD_LIBRARY_PATH"))
    command = [
        str(profile_env.python_executable),
        "-c",
        f"import flashinfer; print({_VERSION_MARK!r} + flashinfer.__version__)",
    ]
    try:
        result = subprocess.run(
            command, env=env, capture_output=True, text=True, check=False, timeout=120
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError(
            f"cannot tell which FlashInfer {profile_env.python_executable} imports: {exc}"
        ) from exc
    versions = [
        line[len(_VERSION_MARK) :].strip()
        for line in result.stdout.splitlines()
        if line.startswith(_VERSION_MARK)
    ]
    if result.returncode != 0 or len(versions) != 1 or not versions[0]:
        tail = (result.stderr or result.stdout).strip()[-500:]
        raise RuntimeError(
            f"cannot tell which FlashInfer {profile_env.python_executable} imports "
            f"(exit {result.returncode}): {tail}"
        )
    _FLASHINFER_VERSIONS[profile_env] = versions[0]
    return versions[0]


# A worker's stderr is kept only when it fails; lines it prints with this prefix
# (per-spec diagnostics a runner has no DB column for, e.g. a correctness check on
# every point) are passed on to this process's stderr after a successful chunk too.
DIAGNOSTIC_PREFIX = "VIBESIM_DIAG "


def _forward_diagnostics(stderr: str | None) -> None:
    for line in (stderr or "").splitlines():
        if line.startswith(DIAGNOSTIC_PREFIX):
            print(line, file=sys.stderr, flush=True)


def _log_tuning(kernel_kind: KernelKind, backend: str, tuned: list[dict] | None) -> None:
    """Print what a worker tuned (an allowed run), one line per op and shape."""

    if not tuned:
        return
    total = sum(entry["seconds"] for entry in tuned)
    print(
        f"[autotune] {kernel_kind} {backend}: tuned {len(tuned)} op/shape(s) in {total:.1f} s",
        file=sys.stderr,
        flush=True,
    )
    for entry in tuned:
        print(
            f"[autotune]   {entry['seconds']:8.2f} s  {entry['measurements']:5d} "
            f"measurement(s)  {entry['source']} {entry['what']}",
            file=sys.stderr,
            flush=True,
        )


_WORKER_STREAM_TAIL_CHARS = 2000


def _worker_timeout_message(
    kernel_kind: KernelKind,
    backend: str,
    specs: list[dict],
    elapsed_s: float,
    limit_s: float,
) -> str:
    """Name the chunk a timed-out worker was running, so it can be rerun."""

    def brief(spec: dict) -> str:
        text = json.dumps(spec, sort_keys=True)
        return text if len(text) <= 300 else text[:300] + "..."

    return (
        f"worker timed out after {elapsed_s:.0f} s (limit {limit_s:.0f} s for "
        f"{len(specs)} specs; {CHUNK_TIMEOUT_FLOOR_ENV} + specs x {SPEC_TIMEOUT_ENV}) "
        f"on {kernel_kind} {backend}: specs 1..{len(specs)} of this chunk, "
        f"first {brief(specs[0])}, last {brief(specs[-1])}"
    )


def _worker_failure_message(completed: subprocess.CompletedProcess[str]) -> str:
    """Describe a worker that exited non-zero, without hiding half the evidence.

    The previous version was ``stderr.strip() or stdout.strip()``. Container
    workers print a wrapper banner to stderr on every single run, so stderr was
    always non-empty, the ``or`` always short-circuited, and stdout was never
    reported. A chunk of 1426 specs then failed with nothing but that banner as
    the cause.

    The exit status was dropped entirely, which erased the one distinction that
    matters first: a negative ``returncode`` is a signal, so the worker was
    killed (OOM, segfault) rather than raising -- and a killed worker leaves no
    traceback to look for.

    Both streams are tailed rather than headed: a traceback ends with the
    exception, and a crash log ends with the crash.
    """

    status = completed.returncode
    if status < 0:
        try:
            name = signal.Signals(-status).name
        except ValueError:
            name = f"signal {-status}"
        headline = f"worker killed by {name} (returncode {status})"
    else:
        headline = f"worker exited {status}"

    parts = [headline]
    for label, stream in (("stderr", completed.stderr), ("stdout", completed.stdout)):
        text = (stream or "").strip()
        if not text:
            parts.append(f"{label}: <empty>")
            continue
        if len(text) > _WORKER_STREAM_TAIL_CHARS:
            text = "...(truncated)... " + text[-_WORKER_STREAM_TAIL_CHARS:]
        parts.append(f"{label}: {text}")
    return " | ".join(parts)


def _host_worker_command(
    profiler_env: ProfileEnv,
    gpus: Sequence[int | str],
    input_path: Path,
    output_path: Path,
    *,
    worker_env: Mapping[str, str] | None = None,
) -> tuple[list[str], dict[str, str]]:
    env = os.environ.copy()
    # The row's own worker policy (KernelProfilerSpec.worker_env) wins over the
    # inherited environment; the backend-owned variables below win over both.
    env.update(worker_env or {})
    # ROCm reads this one too, after its own two, which would renumber the cards it selects from.
    env["CUDA_VISIBLE_DEVICES"] = ",".join(str(gpu) for gpu in gpus)
    env.pop("HIP_VISIBLE_DEVICES", None)
    env.pop("ROCR_VISIBLE_DEVICES", None)
    # The Neuron engine gives each rank its core through this one and refuses a preset value.
    env.pop("NEURON_RT_VISIBLE_CORES", None)
    set_worker_python_env(profiler_env, env)
    if profiler_env.additional_library_paths:
        env["LD_LIBRARY_PATH"] = compose_library_path(profiler_env, env.get("LD_LIBRARY_PATH"))
    return (
        [
            str(profiler_env.python_executable),
            "-m",
            "profiling.exec.local_worker",
            "--worker-input",
            str(input_path),
            "--worker-output",
            str(output_path),
        ],
        env,
    )


def image_cache_key(image: str, gpu_uuids: Sequence[str]) -> str:
    """The persistent-cache directory name for ``image`` on the cards ``gpu_uuids``.

    An engine image carries ``<engine>-<base digest[:12]>`` in its
    ``ai.vibesim.cache-key`` label (``reference_engines/*/Dockerfile``); the key
    appends the cards' architecture, ``-sm<major><minor>``. So a rebuild that
    keeps the official base -- a patch, the capture venv, the guard -- keeps its
    caches, and only a new base or another GPU generation starts cold.

    That is safe because the patches cannot make a stale entry load. Every
    cache in the directory is content-addressed or keyed by what it compiled
    against: vLLM's compile cache hashes the traced source files and the config
    (``vllm/compilation/backends.py``), inductor's FX graph and autotune caches
    and Triton's kernel cache hash the source they compile, FlashInfer's JIT
    directory is keyed by its version and the architecture, and the persisted
    FlashInfer tactic files by device and FlashInfer version
    (``profiling/runners/autotune_cache.py``) -- versions only the base changes.
    A patched source file therefore misses and recompiles; it never reuses.

    An image without the label (the L1 ``default`` and ``flashinfer-kda``
    images) keeps one directory per tag, as before.
    """

    try:
        label = subprocess.run(
            [
                "docker",
                "image",
                "inspect",
                "--format",
                f'{{{{index .Config.Labels "{CACHE_KEY_LABEL}"}}}}',
                image,
            ],
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()
    except OSError:  # no container runtime here: nothing to read a label from
        label = ""
    if not label or label in ("<no value>", "unknown"):
        return image.replace("/", "_").replace(":", "_")
    return f"{label}-{gpu_arch(gpu_uuids)}"


def _nvidia_smi_query(fields: str, gpus: Sequence[str | int]) -> list[list[str]]:
    require_gpu("querying nvidia-smi")
    result = subprocess.run(
        [
            "nvidia-smi",
            f"--query-gpu={fields}",
            "--format=csv,noheader",
            "-i",
            ",".join(str(gpu) for gpu in gpus),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return [[cell.strip() for cell in line.split(",")] for line in result.stdout.splitlines()]


def gpu_arch(gpus: Sequence[str | int]) -> str:
    """``sm<major><minor>`` of the cards ``gpus`` (indices or UUIDs), which must agree."""

    caps = {row[0] for row in _nvidia_smi_query("compute_cap", [str(gpu) for gpu in gpus])}
    if len(caps) != 1:
        raise RuntimeError(f"GPUs {list(gpus)} report compute capabilities {sorted(caps)}")
    return "sm" + caps.pop().replace(".", "")


# A cache directory no run has used for this long belongs to a superseded image.
STALE_CACHE_SECONDS = 30 * 24 * 3600


def image_cache_dir(image: str, gpu_uuids: Sequence[str]) -> Path:
    """The JIT, compile and tactic cache directory for ``image`` on these cards
    (``image_cache_key``), pruning its stale siblings; each use touches its own."""

    root = Path(
        os.environ.get("VIBESIM_PROFILE_CACHE_DIR", Path.home() / ".cache" / "vibesim-profiler")
    ).resolve()
    key = image_cache_key(image, gpu_uuids)
    cache_dir = root / key
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.utime(cache_dir)
    # Siblings are this image's other tags (`<repo>_<tag>`, also what an engine
    # image used before it carried a key label) and, for an engine image, its
    # other bases and architectures (`<engine>-...`).
    prefixes = {(image.rpartition(":")[0] if ":" in image else image).replace("/", "_") + "_"}
    if key.startswith(("vllm-", "sglang-")):
        prefixes.add(key.split("-", 1)[0] + "-")
    now = time.time()
    for sibling in {path for prefix in prefixes for path in root.glob(f"{prefix}*")}:
        if sibling != cache_dir and now - sibling.stat().st_mtime > STALE_CACHE_SECONDS:
            shutil.rmtree(sibling, ignore_errors=True)
    return cache_dir


# What the container's interpreter runs, on the exchange directory mounted at /io.
_LOCAL_WORKER_ARGUMENTS = (
    "-m",
    "profiling.exec.local_worker",
    "--worker-input",
    "/io/input.json",
    "--worker-output",
    "/io/output.json",
)


def _container_worker_command(
    profiler_env: ContainerProfileEnv,
    gpus: list[int],
    exchange_dir: Path,
    additional_volumes: tuple[tuple[Path, Path], ...] = (),
    *,
    worker_env: Mapping[str, str] | None = None,
    imex_channel: bool = False,
    cache_dir: Path | None = None,
    gpu_uuids: Sequence[str] | None = None,
    container_name: str | None = None,
    worker_arguments: Sequence[str] = _LOCAL_WORKER_ARGUMENTS,
) -> tuple[list[str], dict[str, str]]:
    # Address the cards by UUID, never by index, and twice: in the runtime's
    # device request and in CUDA_VISIBLE_DEVICES. See gpu_uuids_for_indices.
    gpu_uuids = list(gpu_uuids) if gpu_uuids is not None else gpu_uuids_for_indices(gpus)
    if cache_dir is None:
        cache_dir = image_cache_dir(profiler_env.image, gpu_uuids)
    gpu_request = f'"device={",".join(gpu_uuids)}"'
    # A container does not inherit this process's environment, so measurement
    # policy has to be handed over explicitly; the host worker gets it for free
    # through os.environ.copy(). Anything here that changes what a number MEANS
    # belongs on this list, or a container row would silently be measured under
    # a different policy than the host rows it sits beside. The energy window is
    # not on the list because it rides the JSON payload, which both worker paths
    # read identically -- that is the shape the rest of these should move to.
    policy_args = [
        argument
        for name in (
            CUPTI_BUDGET_ENV,
            CUPTI_TRACE_ENV,
            TIMELINE_ENV,
            *vllm_tactic_policy.ENV_NAMES,
        )
        if name in os.environ
        for argument in ("--env", f"{name}={os.environ[name]}")
    ]
    # Forwarding a path in the environment is only half the handover: the path
    # has to exist inside the container too. The trace file is the one policy
    # value that names a host path, and without this the container silently
    # writes nothing while the host workers beside it trace normally -- a
    # diagnostic that is blank for exactly the runs you most wanted to inspect.
    # Mounted at its own absolute path so one env value works on both sides.
    # Same handover as the trace: a path forwarded in the environment is only
    # half the job, the directory has to exist inside the container too.
    # The row's own worker policy (KernelProfilerSpec.worker_env) is handed
    # over the same way.
    policy_args += [
        argument
        for name, value in (worker_env or {}).items()
        for argument in ("--env", f"{name}={value}")
    ]
    host_paths = [os.environ.get(CUPTI_TRACE_ENV), os.environ.get(TIMELINE_ENV)]
    mounted: list[str] = []
    trace_volume_args = []
    for host_path in host_paths:
        if not host_path:
            continue
        parent = str(Path(host_path).parent.resolve())
        if parent in mounted:
            continue
        mounted.append(parent)
        trace_volume_args += ["--volume", f"{parent}:{parent}"]
    # Set empty to leave inductor on its ephemeral /tmp default. Exists so the
    # persistent cache can be A/B'd against the old behaviour on one card: a
    # compile cache is not supposed to change a measured number, and the only
    # way to say that about this one is to measure both.
    inductor_cache = os.environ.get(
        CONTAINER_INDUCTOR_CACHE_ENV, "/cache/home/.cache/torchinductor"
    )
    inductor_args = ["--env", f"TORCHINDUCTOR_CACHE_DIR={inductor_cache}"] if inductor_cache else []
    source_volume_args = _container_source_volume_args()
    volume_args = [
        argument
        for host_path, container_path in additional_volumes
        for argument in ("--volume", f"{host_path.resolve()}:{container_path}")
    ]
    return (
        [
            "docker",
            "run",
            "--rm",
            *(["--name", container_name] if container_name else []),
            "--network",
            "none",
            "--ipc",
            "host",
            "--gpus",
            gpu_request,
            # The worker never relies on the image's ENTRYPOINT: an engine image
            # also runs captures, on another interpreter.
            "--entrypoint",
            profiler_env.python,
            # Only backends that allocate fabric memory ask for the channel.
            *(["--device", IMEX_CHANNEL_CDI_DEVICE] if imex_channel else []),
            "--user",
            container_user(),
            # Pins the worker to the reserved cards even when the runtime hands
            # the container more of them than it asked for (gpu_uuids_for_indices).
            # CUDA accepts UUIDs here and keeps their order as device order.
            "--env",
            f"CUDA_VISIBLE_DEVICES={','.join(gpu_uuids)}",
            "--env",
            "HOME=/cache/home",
            "--env",
            "USER=vibesim",
            "--env",
            "LOGNAME=vibesim",
            # The CUPTI timer's extension; its default under TMPDIR, /tmp here,
            # would rebuild it in every container.
            "--env",
            "MOESIM_CUPTI_BUILD_DIR=/cache/cupti-ext",
            # Inductor defaults to /tmp/torchinductor_<user>, and /tmp inside a
            # --rm container dies with the container, so every submission
            # recompiles from nothing. /cache is the bind mount below, so this
            # points it at the same place the host workers already use.
            # Triton and FlashInfer need no equivalent: both derive their cache
            # from HOME, which is already inside /cache.
            *inductor_args,
            *policy_args,
            "--volume",
            f"{exchange_dir.resolve()}:/io",
            "--volume",
            f"{cache_dir}:/cache",
            *trace_volume_args,
            *source_volume_args,
            *volume_args,
            profiler_env.image,
            *worker_arguments,
        ],
        os.environ.copy(),
    )


def _container_source_volume_args() -> list[str]:
    """Overlay this checkout's worker code on the image, read-only.

    The image owns the dependency boundary: the alignment checkouts, their
    virtual environments and native extensions. ServingStudioSim's pure-Python
    worker code and GPU catalog come from the checkout, so a code change never
    rebuilds an image. The copy baked into the image only serves its build-time
    self-check.
    """

    volume_args: list[str] = []
    for directory in _CONTAINER_SOURCE_DIRS:
        host_path = (_PROJECT_ROOT / directory).resolve()
        if not host_path.is_dir():
            raise FileNotFoundError(f"container source directory does not exist: {host_path}")
        volume_args.extend(("--volume", f"{host_path}:/opt/vibesim/{directory}:ro"))
    return volume_args


def _nvidia_smi_xml() -> ET.Element | None:
    require_gpu("querying nvidia-smi")
    try:
        result = subprocess.run(
            ["nvidia-smi", "-q", "-x"],
            capture_output=True,
            text=True,
            check=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None
    return ET.fromstring(result.stdout)


def _amd_gpus(gpu_indices: Sequence[int]) -> list[AmdGpu]:
    by_index = {gpu.index: gpu for gpu in list_amd_gpus()}
    missing = [index for index in gpu_indices if index not in by_index]
    if missing:
        raise RuntimeError(f"amd-smi lists no GPU {missing}, only {sorted(by_index)}")
    return [by_index[index] for index in gpu_indices]


def gpu_uuids_for_indices(gpu_indices: Sequence[int], vendor: str = "NVIDIA") -> list[str]:
    """Name the cards at ``gpu_indices`` by UUID, for a reader in another view.

    A GPU index only means something relative to the device list the process
    that read it could see, and a container runtime reads a different one: under
    a device cgroup (Slurm's ``ConstrainDevices``, say) the one allocated card
    enumerates here as index 0, while ``dockerd`` sits outside that cgroup and
    resolves ``--gpus device=0`` to the host's first card. Passing the index
    across that boundary silently profiles whatever GPU 0 happens to be —
    someone else's job, or every concurrent worker piling onto one card. A UUID
    names the same silicon in both views, so the container path uses it.

    The device request alone is not enough. A rootless Podman inside a Slurm job
    (what ``docker`` is on cayenne since 2026-11-05) accepts ``--gpus`` and
    ignores it: every container gets all of the job's GPUs and CUDA picks the
    first, so the concurrent workers of a multi-GPU job all measured on job
    GPU 0, up to 2.4x slow and irreproducible. The container command therefore
    also sets ``CUDA_VISIBLE_DEVICES`` to the same UUIDs, which holds under
    either runtime, and ``worker_gpu_mismatch`` rejects a chunk whose worker
    still saw something else.

    Raises when a UUID cannot be established, rather than falling back to the
    index: the fallback is exactly the mis-targeting this exists to prevent.
    """

    if vendor == "AMD":
        return [gpu.uuid for gpu in _amd_gpus(gpu_indices)]
    if vendor == "AWS":
        return [core.uuid for core in neuron_ls.whole_chips(gpu_indices)]
    root = _nvidia_smi_xml()
    if root is None:
        raise RuntimeError("nvidia-smi is required to address container GPUs by UUID")

    uuid_by_index: dict[int, str] = {}
    for gpu_index, gpu in enumerate(root.findall("gpu")):
        gpu_uuid = (gpu.findtext("uuid") or "").strip()
        if gpu_uuid:
            uuid_by_index[gpu_index] = gpu_uuid

    missing = [gpu_index for gpu_index in gpu_indices if gpu_index not in uuid_by_index]
    if missing:
        raise RuntimeError(
            f"nvidia-smi reported no UUID for GPU index(es) {missing}; "
            f"indices visible here are {sorted(uuid_by_index)}"
        )
    return [uuid_by_index[gpu_index] for gpu_index in gpu_indices]


def worker_gpu_mismatch(
    gpu_indices: Sequence[int], worker_uuids: Sequence[str] | None, vendor: str = "NVIDIA"
) -> str | None:
    """Why a worker's measurements cannot be kept, or None when it saw the reserved cards.

    The worker reports the UUIDs of the CUDA devices it could see, in device
    order (``local_worker``'s ``gpu_uuids``). Anything but exactly the reserved
    cards, in reservation order, means the numbers came from some other card or
    from a card shared with another worker, so none of them is stored.
    """

    requested = gpu_uuids_for_indices(gpu_indices, vendor)
    observed = list(worker_uuids or [])
    if observed == requested:
        return None
    return (
        f"worker GPU mismatch: reserved {requested} (indices {list(gpu_indices)}) "
        f"but the worker saw {observed or 'no GPU UUIDs'}"
    )


def find_idle_gpus(
    vendor: str = "NVIDIA", memory_threshold_mb: int = 1000, util_threshold_pct: int = 10
) -> list[int]:
    if vendor == "AMD":
        gpus = [(gpu.index, gpu.uuid, gpu.used_mb, gpu.busy_pct) for gpu in list_amd_gpus()]
        restrictions = ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES")
    elif vendor == "AWS":
        return [core.index for core in neuron_ls.visible_neuron_cores() if not core.busy]
    else:
        root = _nvidia_smi_xml()
        gpus = [
            (
                index,
                (gpu.findtext("uuid") or "").strip(),
                int(gpu.findtext("fb_memory_usage/used", "999999 MiB").split()[0]),
                int(gpu.findtext("utilization/gpu_util", "100 %").split()[0]),
            )
            for index, gpu in enumerate(root.findall("gpu") if root is not None else [])
        ]
        restrictions = ("CUDA_VISIBLE_DEVICES",)

    idle = [
        index
        for index, _uuid, used_mb, busy_pct in gpus
        if used_mb < memory_threshold_mb and busy_pct < util_threshold_pct
    ]
    masks = {os.environ[name] for name in restrictions if name in os.environ}
    if not masks:
        return idle
    if len(masks) > 1:
        # HIP applies one after the other, each renumbering what the last one left.
        raise RuntimeError(f"{', '.join(restrictions)} are set to different GPUs: {sorted(masks)}")
    (restricted,) = masks
    # The variable is itself ordered. Preserve that order when choosing chunks, so a
    # parent mask like "3,1" stays "3,1" in worker subprocesses.
    by_token = {str(index): index for index, *_ in gpus}
    by_token |= {uuid: index for index, uuid, *_ in gpus if uuid}
    visible = [by_token.get(token.strip()) for token in restricted.split(",")]
    return [index for index in dict.fromkeys(visible) if index in idle]
