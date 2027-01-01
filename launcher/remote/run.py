"""The sending side of `--remote`: plan here, run there, bring results back.

One invocation is one remote job and blocks until it ends:

1. Plan locally, as the command would (`plan_simulation`, the predictor's
   config), to learn where results go and to reject a bad command before
   anything is shipped. Outputs must be relative paths under ``logs/``.
2. Register a managed job here when the caller runs inside one, and seed the
   remote output directory with the identity files that registration produced
   (``experiment.meta.json``, ``prediction.meta.json``), which the remote run
   then keeps. The remote run itself never registers (`node.py`).
3. Ship the tree (`source.py`), give the remote its venv and binaries
   (`node.py build`), and start the job (`launch.py`) with ``--no-gpu
   --no-plot``.
4. Relay the job's output, with a heartbeat at least once a minute so a
   supervising agent does not take a long, quiet run for a hung one.
5. Copy the results back to the same relative path here, write
   ``remote-run.json`` beside them, and report the managed status.

The experiment stays on the remote in full; the copy leaves out the bulky
per-iteration logs (``raw/cost_log/``) and plots unless the remote is
``ephemeral``.
"""

from __future__ import annotations

import dataclasses
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath

from ..cli import GlobalOptions
from . import image_send, launch
from .config import AUTO_GPUS, Remote, RemoteConfigError, load_remote
from .layout import Layout
from .node import PROFILE_DB_DIR, SHIPPED_MARKER
from .source import (
    REPO_ROOT,
    Source,
    SourceError,
    collect,
    source_stamp,
    venv_key,
)
from .transport import Transport, TransportError, q

LOGS = REPO_ROOT / "logs"
POLL_SECONDS = 10.0
HEARTBEAT_SECONDS = 60.0
# A job seen neither running nor finished this many polls in a row is lost
# (one missed `squeue` answer is not enough).
LOST_POLLS = 3
# Polls that cannot reach the remote for this long end the wait; the job may
# still be running there.
UNREACHABLE_SECONDS = 600.0
SIMULATION_COPY_EXCLUDES = ("raw/cost_log/", "plots/", "/experiment.meta.json")
REMOTE_RECORD = "remote-run.json"
FINAL_STATUSES = frozenset({"ready", "failed", "interrupted"})


class RemoteRunError(RuntimeError):
    """The remote run cannot proceed; the message says why."""


class _Interrupted(Exception):
    pass


@dataclass
class JobOutcome:
    job_id: str
    exit_code: int
    slurm_id: str | None
    started_at: str
    finished_at: str
    detail: str = ""


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _say(message: str) -> None:
    print(f"[remote] {message}", flush=True)


def _warn(message: str) -> None:
    print(f"[remote] warning: {message}", file=sys.stderr, flush=True)


def _env_prefix(env: dict[str, str]) -> str:
    return "".join(f"export {key}={q(value)}; " for key, value in env.items())


class Session:
    """One remote run: the remote, how to reach it, and the shipped source."""

    def __init__(self, remote: Remote):
        self.remote = remote
        if remote.platform is not None:
            from reference_engines import PLATFORM_ENV

            # Every image tag this run names (the capture's, a kernel job's)
            # is the compute nodes' image, not this machine's.
            os.environ[PLATFORM_ENV] = remote.platform
        self.transport = Transport(remote)
        # `files: shared` moves files with a local copy; commands still run on
        # the access host.
        self.data = (
            Transport(dataclasses.replace(remote, ssh=None))
            if remote.files == "shared"
            else self.transport
        )
        self.layout = Layout(remote.workdir)
        self.source: Source | None = None
        self.bin_dir: PurePosixPath | None = None
        # A GPU job runs on a profiler image's own interpreter (`prepare_image_job`),
        # in a container of it on a `docker` remote.
        self.image_python: PurePosixPath | None = None
        self.container: launch.Container | None = None
        # The job's own venv, when it is not the version's (CPU) `.venv`.
        self.job_venv: PurePosixPath | None = None
        # Managed jobs this run registered, with the status last reported.
        self.managed: list[list] = []

    # ── managed status ────────────────────────────────────────────────────

    def track(self, job):
        """Register a managed job (None when unmanaged) for `report` and `settle`."""

        if job is not None:
            self.managed.append([job, None])
        return job

    def report(self, job, status: str, **kwargs) -> None:
        for entry in self.managed:
            if entry[0] is job:
                entry[1] = status
                _report(job, status, **kwargs)

    def settle(self, status: str) -> None:
        """Report ``status`` for every job the run left unfinished."""

        for job, last in self.managed:
            if last not in FINAL_STATUSES:
                self.report(job, status)

    # ── code ──────────────────────────────────────────────────────────────

    def ship(self) -> Source:
        source = collect()
        self.source = source
        src = self.layout.src(source.version)
        # Touched, so `prune` counts it among the newest versions again.
        shipped = self.transport.run(
            f"test -f {q(src / SHIPPED_MARKER)} && touch {q(src / SHIPPED_MARKER)}", check=False
        )
        if shipped.returncode == 0:
            _say(f"code version {source.version} already on {self.remote.name}")
            return source
        src_root = self.layout.workdir / "src"
        previous = self.transport.run(
            f"cd {q(src_root)} 2>/dev/null && ls -1t | while read -r d; do "
            f'[ -f "$d/{SHIPPED_MARKER}" ] && echo "$d" && break; done',
            check=False,
        ).stdout.strip()
        incoming = src_root / f".incoming-{source.version}-{uuid.uuid4().hex[:8]}"
        self.transport.run(f"mkdir -p {q(incoming)} {q(self.layout.logs)}")
        options = ["--from0", "--files-from=-"]
        if previous:
            # Unchanged files become hard links to the previous version.
            options.append(f"--link-dest={src_root / previous}")
        _say(
            f"shipping code version {source.version} ({len(source.files)} files"
            + (f", linked against {previous}" if previous else "")
            + ")"
        )
        self.data.rsync(
            f"{source.root}/",
            self.data.remote_spec(incoming, directory=True),
            options=options,
            input="\0".join(source.files),
        )
        if collect().version != source.version:
            # The copy is not the version it would be named: a file changed
            # while it was sent (an editor, another agent in this tree).
            self.transport.run(f"rm -rf {q(incoming)}", check=False)
            raise RemoteRunError("the checkout changed while it was shipped; run again")
        self.transport.write_text(
            incoming / ".source-stamp.json", json.dumps(source_stamp(source), indent=2) + "\n"
        )
        # A concurrent sender may have shipped the same version meanwhile.
        self.transport.run(
            f"cd {q(incoming)} && ln -sfn ../../logs logs && cd .. && "
            f"if [ -e {q(src)} ]; then rm -rf {q(incoming)}; "
            f"else mv {q(incoming)} {q(src)}; fi && touch {q(src / SHIPPED_MARKER)}"
        )
        return source

    def _venv_script(self, key: str, groups: tuple[str, ...]) -> str:
        """Create venv ``key`` with ``groups`` once per remote, under a host lock."""

        source = self.source
        assert source is not None
        venv = self.layout.venv(key)
        ready = venv / ".vibesim-ready"
        lock = self.remote.node_local / f"vibesim-remote-{key}-venv.lock"
        sync = f"UV_PROJECT_ENVIRONMENT={q(venv)} uv sync --frozen --no-default-groups " + " ".join(
            f"--group {group}" for group in groups
        )
        sync = (
            f"if [ ! -f {q(ready)} ]; then cd {q(self.layout.src(source.version))} && "
            f"{sync} && touch {q(ready)}; fi"
        )
        return (
            f"if [ ! -f {q(ready)} ]; then mkdir -p {q(self.remote.node_local)}; "
            f"echo '[remote] creating venv {key} ({' '.join(groups)})'; "
            f"flock {q(lock)} bash -c {q(sync)}; fi; "
        )

    def prepare(self, job_groups: tuple[str, ...] | None = None) -> PurePosixPath:
        """The remote venv and binaries for the shipped version; returns the bin dir.

        The version's ``.venv`` is always the CPU venv, which builds and runs the
        job runner. ``job_groups`` gives the job a venv of its own with those groups.
        """

        source = self.source
        assert source is not None
        src = self.layout.src(source.version)
        script = (
            # The sender's venv must not leak in when the access host is this one.
            f"set -e; unset VIRTUAL_ENV; {_env_prefix(self.remote.env)}"
            + self._venv_script(source.venv_key, source.groups)
        )
        if job_groups is not None:
            key = venv_key(source.root, job_groups)
            self.job_venv = self.layout.venv(key)
            script += self._venv_script(key, job_groups)
        script += (
            f"ln -sfn ../../venvs/{source.venv_key} {q(src / '.venv')}; "
            f"cd {q(src)} && .venv/bin/python -m launcher.remote.node build "
            f"{q(self.layout.workdir)} {source.version} --node-local {q(self.remote.node_local)}"
        )
        if self.transport.stream(script) != 0:
            raise RemoteRunError(f"{self.remote.name}: preparing version {source.version} failed")
        resolved = self.transport.run(f"readlink -f {q(src / 'bin')}").stdout.strip()
        self.bin_dir = PurePosixPath(resolved)
        self.transport.run(
            f"cd {q(src)} && .venv/bin/python -m launcher.remote.node prune "
            f"{q(self.layout.workdir)} --keep {self.remote.keep_versions} "
            f"--protect {source.version} --node-local {q(self.remote.node_local)}",
            check=False,
        )
        return self.bin_dir

    # ── files ─────────────────────────────────────────────────────────────

    def remote_logs_path(self, local: Path) -> PurePosixPath:
        return self.layout.logs / local.resolve().relative_to(LOGS.resolve()).as_posix()

    def push_files(self, paths: list[Path]) -> None:
        """Copy local files under ``logs/`` to the same place under the remote's."""

        for path in paths:
            destination = self.remote_logs_path(path)
            self.transport.run(f"mkdir -p {q(destination.parent)}")
            self.data.rsync(str(path), self.data.remote_spec(destination))

    def push_tree(self, local: Path) -> None:
        """Copy a local directory under ``logs/`` to the same place under the remote's."""

        destination = self.remote_logs_path(local)
        self.transport.run(f"mkdir -p {q(destination)}")
        self.data.rsync(f"{local}/", self.data.remote_spec(destination, directory=True))

    def copy_back(self, local: Path, *, excludes: tuple[str, ...] = ()) -> str | None:
        """`fetch`, reporting a failed copy instead of raising; returns its error."""

        try:
            self.fetch(local, excludes=excludes)
        except TransportError as exc:
            _warn(f"copying {local.relative_to(REPO_ROOT)} back failed: {exc}")
            return str(exc).splitlines()[0]
        return None

    def fetch(self, local: Path, *, excludes: tuple[str, ...] = ()) -> None:
        local.mkdir(parents=True, exist_ok=True)
        if self.remote.ephemeral:
            # The remote may not exist tomorrow: keep everything but identity.
            excludes = tuple(e for e in excludes if e.startswith("/"))
        self.data.rsync(
            self.data.remote_spec(self.remote_logs_path(local), directory=True),
            f"{local}/",
            options=[f"--exclude={pattern}" for pattern in excludes],
        )

    # ── the job ───────────────────────────────────────────────────────────

    def run_job(
        self, argv: list[str], *, env: dict[str, str] | None = None, keep_db: bool = False
    ) -> JobOutcome:
        """Run ``python -m launcher ARGV`` there; ``keep_db`` keeps its profile DB copy."""

        source, bin_dir = self.source, self.bin_dir
        assert source is not None and (bin_dir is not None or self.image_python is not None)
        job_id = f"{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"
        jobdir = self.layout.job(job_id)
        src = self.layout.src(source.version)
        job = {
            "job_id": job_id,
            "version": source.version,
            "src": str(src),
            "argv": argv,
            "env": {**self.remote.env, **(env or {})},
            "keep_db": keep_db,
            "venv": str(self.job_venv or src / ".venv"),
            **({"python": str(self.image_python)} if self.image_python else {}),
            "node_local": str(self.remote.node_local),
            "bin_dir": "" if bin_dir is None else str(bin_dir),
            "sender": socket.gethostname(),
            "created_at": _now(),
        }
        self.transport.write_text(jobdir / "job.json", json.dumps(job, indent=2) + "\n")
        started = _now()
        submitted = launch.submit(
            self.transport,
            self.remote,
            job_id=job_id,
            jobdir=jobdir,
            cwd=src,
            remote_python=self.image_python or self.layout.python(source.version),
            container=self.container,
        )
        where = f"Slurm job {submitted.handle}" if submitted.slurm else f"pid {submitted.handle}"
        _say(f"job {job_id} started on {self.transport.host_label} ({where})")
        status = self._wait(submitted, job_id)
        return JobOutcome(
            job_id=job_id,
            exit_code=status.exit_code if status.exit_code is not None else 1,
            slurm_id=submitted.handle if submitted.slurm else None,
            started_at=started,
            finished_at=_now(),
            detail=status.detail,
        )

    def _wait(self, submitted: launch.Submitted, job_id: str) -> launch.Status:
        offset, lost_polls = 0, 0
        began = last_output = last_contact = time.monotonic()
        previous = signal.signal(signal.SIGTERM, _raise_interrupted)
        try:
            delay = 2.0
            while True:
                time.sleep(delay)
                delay = POLL_SECONDS
                try:
                    status = launch.poll(self.transport, submitted, offset)
                except TransportError as exc:
                    silent = time.monotonic() - last_contact
                    if silent >= UNREACHABLE_SECONDS:
                        raise RemoteRunError(
                            f"lost contact with {self.transport.host_label} for "
                            f"{silent / 60:.0f} min; job {job_id} may still be running "
                            f"there ({self.layout.job(job_id)})"
                        ) from exc
                    _warn(f"poll failed, retrying: {exc}")
                    continue
                last_contact = time.monotonic()
                if status.log_chunk:
                    sys.stdout.write(status.log_chunk)
                    sys.stdout.flush()
                    last_output = time.monotonic()
                offset = status.log_size
                if status.log_total > offset:
                    delay = 0.2  # more output is already waiting
                    continue
                if status.exit_code is not None:
                    return status
                lost_polls = lost_polls + 1 if status.lost else 0
                if lost_polls >= LOST_POLLS:
                    _warn(f"job {job_id} vanished without an exit code ({status.detail})")
                    return status
                if time.monotonic() - last_output >= HEARTBEAT_SECONDS:
                    minutes = (time.monotonic() - began) / 60
                    state = f", {status.detail}" if status.detail else ""
                    _say(f"job {job_id} still running ({minutes:.0f} min{state})")
                    last_output = time.monotonic()
        except (KeyboardInterrupt, _Interrupted):
            _say(f"interrupted; stopping job {job_id}")
            launch.cancel(self.transport, submitted)
            raise KeyboardInterrupt from None
        finally:
            signal.signal(signal.SIGTERM, previous)

    def ensure_image(self, tag: str) -> str:
        """Make ``tag`` present on the remote, sending it from here if needed; its id."""

        inspect = "docker image inspect --format '{{.Id}}' "
        found = self.transport.run(inspect + q(tag), check=False)
        if found.returncode == 0:
            return found.stdout.strip()
        local = subprocess.run(
            ["docker", "image", "inspect", "--format", "{{.Id}} {{.Size}}", tag],
            capture_output=True,
            text=True,
            check=False,
        )
        if local.returncode != 0:
            raise RemoteRunError(
                f"image {tag} is neither on {self.remote.name} nor here; build it first "
                "(python -m profiling.container.images build NAME)"
            )
        image_id, size = local.stdout.split()
        _say(f"sending image {tag} ({int(size) / 1e9:.1f} GB) to {self.remote.name}")
        try:
            image_send.send(self.transport, tag, say=_say)
        except image_send.ImageSendError as exc:
            raise RemoteRunError(f"sending image {tag} failed: {exc}") from None
        sent = self.transport.run(inspect + q(tag)).stdout.strip()
        if sent != image_id:
            raise RemoteRunError(f"{self.remote.name} loaded {tag} as {sent}, not {image_id}")
        return sent

    def prepare_image_job(
        self, env_name: str, tag: str, *, capture: bool = False, gpu_count: int = 1
    ) -> str:
        """Run the next job on the interpreter of profiler image ``tag``.

        On an `in-image` remote (a pod) the remote is that image; on a `docker`
        remote the job is one container of it, sent from here when the remote
        lacks it. Nothing is built or installed there. The image's manifest must
        serve ``env_name``; ``capture`` picks its capture interpreter over the one
        that runs kernel workers. Returns the image inputs (a pod, which has no
        docker to name an image id) or the image id.
        """

        from profiling.exec.env import IMAGE_MANIFEST

        assert self.source is not None
        pod = self.remote.profile_runtime == "in-image"
        pyxis = self.remote.profile_runtime == "pyxis"
        squashfs = None
        if pyxis:
            self.check_container_host()
        if pod:
            found = self.transport.run(f"cat {q(IMAGE_MANIFEST)}", check=False)
            image_id = ""
        elif pyxis:
            assert self.remote.images is not None
            squashfs = self.remote.images / (tag.replace(":", "+") + ".sqsh")
            found = self.transport.run(
                f"unsquashfs -cat {q(squashfs)} {q(str(IMAGE_MANIFEST).lstrip('/'))}",
                check=False,
            )
            if found.returncode != 0:
                raise RemoteRunError(
                    f"{self.remote.name} has no squashfs of {tag} at {squashfs}; build it there "
                    "(python -m profiling.container.enroot_build plan/build)"
                )
            image_id = squashfs.name
        else:
            self.check_container_host()
            image_id = self.ensure_image(tag)
            found = self.transport.run(
                f"docker run --rm --network none --entrypoint cat {q(tag)} {q(IMAGE_MANIFEST)}",
                check=False,
            )
        # Some hosts wrap docker and print a banner first.
        text = found.stdout[found.stdout.find("{") :] if "{" in found.stdout else ""
        try:
            manifest = json.loads(text.splitlines()[0]) if text else None
        except ValueError:
            manifest = None
        if found.returncode != 0 or not isinstance(manifest, dict):
            where = f"{self.remote.name} (profile_runtime: in-image)" if pod else f"image {tag}"
            raise RemoteRunError(
                f"{where} has no profiler image manifest at {IMAGE_MANIFEST}"
                + (": it does not run a profiler image" if pod else "")
            )
        from profiling.container.images import manifest_identity

        manifest_env, inputs = manifest_identity(env_name, tag)
        if pod and manifest.get("inputs") != inputs:
            raise RemoteRunError(
                f"{env_name} needs image {tag}, but {self.remote.name} runs an image "
                f"with inputs {manifest.get('inputs')}"
            )
        if manifest_env not in manifest.get("envs", ()):
            raise RemoteRunError(
                f"{env_name} needs image {tag}, but its manifest serves {manifest.get('envs')}"
            )
        python = manifest.get("capture_python") if capture else manifest.get("python")
        if not python:
            raise RemoteRunError(f"image {tag} runs no alignment captures (no capture_python)")
        self.image_python = PurePosixPath(python)
        if pod:
            return inputs
        if pyxis:
            assert squashfs is not None
            labels = self.transport.run(
                f"unsquashfs -cat {q(squashfs)} etc/vibesim-image-labels.json", check=False
            ).stdout
            try:
                label = str(json.loads(labels).get("ai.vibesim.cache-key", ""))
            except ValueError:
                label = ""
            slurm = self.remote.slurm
            self.container = launch.Container(
                image=tag,
                python=self.image_python,
                workdir=self.layout.workdir,
                node_local=self.remote.node_local,
                mounts=self.remote.mounts,
                gpu_count=gpu_count,
                cache_label="" if label in ("", "unknown") else label,
                runtime="pyxis",
                squashfs=str(squashfs),
                nodes=1 if slurm is None else slurm.nodes,
            )
            return image_id
        label = self.transport.run(
            "docker image inspect --format "
            + q('{{index .Config.Labels "ai.vibesim.cache-key"}}')
            + f" {q(tag)}",
            check=False,
        ).stdout.strip()
        self.container = launch.Container(
            image=tag,
            python=self.image_python,
            workdir=self.layout.workdir,
            node_local=self.remote.node_local,
            mounts=self.remote.mounts,
            gpus=self.remote.gpus,
            gpu_wait=self.remote.gpu_wait,
            gpu_count=gpu_count,
            cache_label="" if label in ("", "<no value>", "unknown") else label,
        )
        return image_id

    def check_container_host(self) -> None:
        """Fail early, by name, on a remote that cannot run a GPU container."""

        if self.remote.profile_runtime == "pyxis":
            report = self.transport.run(
                "srun --help 2>/dev/null | grep -q -- --container-image || echo missing=pyxis; "
                "command -v unsquashfs >/dev/null || echo missing=unsquashfs",
                check=False,
            ).stdout
            missing = [line.split("=", 1)[1] for line in report.splitlines() if "=" in line]
            if missing:
                raise RemoteRunError(f"{self.remote.name} cannot run pyxis jobs: {missing}")
            return

        report = self.transport.run(
            "command -v docker >/dev/null || { echo 'missing=docker'; exit 0; }; "
            "docker info --format '{{.ServerVersion}}' >/dev/null 2>&1 "
            "|| echo 'missing=docker-access'; "
            "command -v rsync >/dev/null || echo 'missing=rsync'; "
            "v=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null "
            "| head -1); "
            'echo "driver=$v"; '
            f'echo "free_gb=$(df -Pk {q(self.layout.workdir.parent)} '
            "| awk 'NR==2 {print int($4/1048576)}')\"",
            check=False,
        ).stdout
        fields = [line.split("=", 1) for line in report.splitlines() if "=" in line]
        missing = [value for key, value in fields if key == "missing"]
        if missing:
            raise RemoteRunError(
                f"{self.remote.name} cannot run GPU containers: missing {', '.join(missing)} "
                "(docker with GPU support, and this user in the docker group)"
            )
        values = dict(fields)
        driver = values.get("driver", "")
        _say(
            f"{self.remote.name}: docker ok, NVIDIA driver {driver or 'not visible here'}, "
            f"{values.get('free_gb', '?')} GB free under {self.layout.workdir.parent}"
        )

    def fetch_job_file(self, job_id: str, name: str, local: Path) -> None:
        self.data.rsync(self.data.remote_spec(self.layout.job(job_id) / name), str(local))

    def fetch_job_directory(self, job_id: str, name: str, local: Path) -> None:
        """Copy the job directory's subdirectory ``name`` to ``local``."""
        local.mkdir(parents=True, exist_ok=True)
        self.data.rsync(
            self.data.remote_spec(self.layout.job(job_id) / name, directory=True), f"{local}/"
        )

    def record(
        self,
        local_root: Path,
        outcome: JobOutcome,
        command: list[str],
        *,
        copied_back: str | None = None,
        **extra: object,
    ) -> None:
        source = self.source
        assert source is not None
        record = {
            "schema_version": 1,
            "remote": self.remote.name,
            "host": self.transport.host_label,
            "remote_path": str(self.remote_logs_path(local_root)),
            "code_version": source.version,
            "bin_dir": None if self.bin_dir is None else str(self.bin_dir),
            "job_id": outcome.job_id,
            "slurm_job_id": outcome.slurm_id,
            "command": command,
            "started_at": outcome.started_at,
            "finished_at": outcome.finished_at,
            "exit_code": outcome.exit_code,
            "copied_back": copied_back
            or ("all" if self.remote.ephemeral else "without raw/cost_log and plots"),
            **extra,
        }
        local_root.mkdir(parents=True, exist_ok=True)
        (local_root / REMOTE_RECORD).write_text(json.dumps(record, indent=2) + "\n", "utf-8")


def _raise_interrupted(_signum, _frame):
    raise _Interrupted


def _report(job, status: str, **kwargs) -> None:
    """A managed status update that may not fail the run (e.g. an expired token)."""

    try:
        job.report(status, **kwargs)
    except Exception as exc:
        _warn(f"could not report managed status {status!r}: {exc}")


# ── inputs and outputs ────────────────────────────────────────────────────


def _require_repo_cwd() -> None:
    if Path.cwd().resolve() != REPO_ROOT.resolve():
        raise RemoteRunError(
            f"run --remote from the checkout root ({REPO_ROOT}): relative paths in the "
            "command must mean the same thing on the remote"
        )


def _under_logs(path: Path, what: str) -> Path:
    resolved = path.resolve()
    if not resolved.is_relative_to(LOGS.resolve()) or resolved == LOGS.resolve():
        raise RemoteRunError(f"{what} {path} must be a directory under logs/ for --remote")
    return resolved


def _input_files(paths: list[Path], source: Source) -> list[Path]:
    """Input files the remote lacks: the ones under ``logs/`` (which is not shipped).

    An input outside the checkout, or ignored by git outside ``logs/`` and
    ``trace/``, cannot reach the remote and is an error.
    """

    shipped = set(source.files)
    extra: list[Path] = []
    for path in paths:
        resolved = path.resolve()
        if not resolved.is_relative_to(REPO_ROOT.resolve()):
            raise RemoteRunError(f"input {path} is outside the checkout; --remote cannot ship it")
        if resolved.is_relative_to(LOGS.resolve()):
            extra.append(resolved)
        elif resolved.relative_to(REPO_ROOT.resolve()).as_posix() not in shipped:
            raise RemoteRunError(f"input {path} is ignored by git, so --remote does not ship it")
    return extra


# ── commands ──────────────────────────────────────────────────────────────


def _simulation(session: Session, argv: list[str]) -> int:
    from ..__main__ import parse_simulation_args, plan_simulation
    from ..managed_run import EXPERIMENT_METADATA_FILENAME, prepare_experiment
    from ..sweep import _experiment_root, _sweep_axes, log_dir_of

    args = parse_simulation_args(argv)
    for flag, used in (
        ("--dry-run", args.dry_run),
        ("--cache-report", args.cache_report),
        ("--export-missing", args.export_missing is not None),
        ("--emit-backends", args.emit_backends is not None),
        ("--profile", args.profile),
    ):
        if used:
            raise RemoteRunError(f"{flag} runs locally; drop --remote")
    plan = plan_simulation(args)
    if isinstance(plan, int):
        return plan
    candidates = plan.candidates
    single = len(candidates) == 1
    root = Path(log_dir_of(candidates[0])) if single else _experiment_root(candidates)
    root = _under_logs(root, "the experiment root")

    source = session.ship()
    inputs = _input_files([Path(p) for p in args.presets], source)
    managed = session.track(
        prepare_experiment(
            root, run_count=len(candidates), axes=[] if single else _sweep_axes(candidates)
        )
    )
    session.push_files([*inputs, root / EXPERIMENT_METADATA_FILENAME])
    session.prepare()
    session.report(managed, "running")
    command = [*argv, "--no-gpu", "--no-plot"]
    outcome = session.run_job(command)
    session.report(managed, "analysis_running")
    copy_error = session.copy_back(root, excludes=SIMULATION_COPY_EXCLUDES)
    session.record(root, outcome, command, copied_back=copy_error and f"incomplete: {copy_error}")
    exit_code = outcome.exit_code or (1 if copy_error else 0)
    session.report(managed, "ready" if exit_code == 0 else "failed")
    verdict = "done" if exit_code == 0 else _failure(outcome, copy_error and "the copy back failed")
    _say(
        f"{verdict}: "
        f"{root.relative_to(REPO_ROOT)} (remote copy: "
        f"{session.transport.host_label}:{session.remote_logs_path(root)})"
    )
    return exit_code


def _failure(outcome: JobOutcome, problem: str | None) -> str:
    if outcome.exit_code == 0 and problem:
        return f"failed ({problem})"
    return f"failed (exit {outcome.exit_code})"


def _timing_predict(session: Session, argv: list[str]) -> int:
    from ..managed_job import prepare_managed_job
    from ..timing_predict import (
        _build_argparse,
        _load_config,
        _predict_descriptor,
        _prediction_id,
    )

    args = _build_argparse().parse_intermixed_args(argv)
    if args.dry_run:
        raise RemoteRunError("--dry-run runs locally; drop --remote")
    if not args.configs:
        raise RemoteRunError("timing-predict: no config given")
    planned: list[tuple[Path, Path, dict]] = []
    inputs: list[Path] = []
    for name in args.configs:
        config_path = Path(name).resolve()
        if not config_path.is_file():
            raise RemoteRunError(f"{name}: not a file")
        cfg = _load_config(config_path)
        if not isinstance(cfg.get("log_dir"), str) or not cfg["log_dir"]:
            raise RemoteRunError(f"{name}: timing-predict config requires log_dir")
        # Relative to the checkout root, as `timing_predict.run_one` reads it.
        log_dir = _under_logs(REPO_ROOT / cfg["log_dir"], "log_dir")
        inputs.append(config_path)
        cases = cfg.get("cases_file")
        if isinstance(cases, str) and cases and not cases.startswith("hf://"):
            cases_path = Path(cases)
            if not cases_path.is_absolute():
                cases_path = config_path.parent / cases_path
            inputs.append(cases_path)
        planned.append((config_path, log_dir, cfg))

    source = session.ship()
    extra = _input_files(inputs, source)
    jobs = []
    seeds: list[Path] = []
    for config_path, log_dir, cfg in planned:
        prediction_id = _prediction_id(log_dir)
        job = session.track(
            prepare_managed_job(
                "timing_predict",
                log_dir,
                descriptor=_predict_descriptor(config_path, cfg),
                analyzer_resource_id=prediction_id,
            )
        )
        jobs.append(job)
        if job is not None and not (log_dir / "prediction.meta.json").is_file():
            # The remote prediction keeps this id (`_prediction_id`).
            log_dir.mkdir(parents=True, exist_ok=True)
            seed = log_dir / "prediction.meta.json"
            seed.write_text(json.dumps({"prediction_id": prediction_id}) + "\n", "utf-8")
            seeds.append(seed)
    session.push_files([*extra, *seeds])
    # A seed is not a prediction's metadata; the remote writes the real file.
    for seed in seeds:
        seed.unlink()
    session.prepare()
    for job in jobs:
        session.report(job, "running")
    command = ["timing-predict", *argv, "--no-gpu", "--no-plot"]
    outcome = session.run_job(command)
    exit_code = outcome.exit_code
    for (config_path, log_dir, cfg), job in zip(planned, jobs, strict=True):
        copy_error = session.copy_back(log_dir)
        session.record(
            log_dir, outcome, command, copied_back=copy_error and f"incomplete: {copy_error}"
        )
        metadata = log_dir / "prediction.meta.json"
        complete = (
            copy_error is None
            and metadata.is_file()
            and len(json.loads(metadata.read_text("utf-8"))) > 1
        )
        exit_code = exit_code or (0 if complete else 1)
        if not complete:
            # A failed remote prediction leaves only the seed behind.
            metadata.unlink(missing_ok=True)
        if complete:
            session.report(job, "ready", summary=_predict_descriptor(config_path, cfg))
        else:
            session.report(job, "failed")
        _say(f"{'done' if complete else 'failed'}: {log_dir.relative_to(REPO_ROOT)}")
    return exit_code


def _display_path(path: Path) -> Path:
    """`path` below the repository when it lies there; VIBESIM_PROFILE_DB may point elsewhere."""
    return path.relative_to(REPO_ROOT) if path.is_relative_to(REPO_ROOT) else path


def _merge_profile_db(job_db: Path, report: Path) -> str:
    """Fold a remote job's profile DB into this checkout's, under its write lease."""

    from profiling.db.layout import replace_directory
    from profiling.db.merge import merge_profile_databases

    from ..process.leases import LauncherLeases

    target = Path(
        os.environ.get("VIBESIM_PROFILE_DB", REPO_ROOT / "profiling" / PROFILE_DB_DIR)
    ).resolve()
    with LauncherLeases(REPO_ROOT).profile_database(write=True):
        target.mkdir(parents=True, exist_ok=True)
        merged = target.with_name(f".{target.name}.remote-{uuid.uuid4().hex[:8]}")
        result = merge_profile_databases(target, job_db, merged, report_path=report)
        if not result.published:
            raise RemoteRunError(
                f"the remote rows conflict with {target}; nothing was merged. "
                f"Review {report} (the job's DB is kept at {job_db})"
            )
        replace_directory(merged, target)
    inserted = sum(table.inserted_rows for table in result.tables)
    mixed = [
        f"{group.kind}/{group.backend} on {group.gpu_name}"
        for group in result.mixed_versions
        if group.mixed_by_merge
    ]
    message = f"{inserted} new row(s) merged into {_display_path(target)}"
    if mixed:
        message += f"; now of more than one version: {', '.join(mixed)} (see {report})"
    return message


def _fold_job_db(session: Session, job_id: str, output_dir: Path) -> tuple[str, bool]:
    """Copy the job's profile DB back and merge it; returns (what happened, merged)."""

    held = Path(tempfile.mkdtemp(prefix="vibesim-remote-db-"))
    job_db, keep = held / PROFILE_DB_DIR, False
    try:
        session.fetch_job_directory(job_id, PROFILE_DB_DIR, job_db)
        return _merge_profile_db(job_db, output_dir / "remote-profile-db.merge-report.json"), True
    except TransportError as exc:
        return f"not merged: the job's profile DB was not copied back ({exc})", False
    except RemoteRunError as exc:
        keep = True  # a conflict: the message points at the kept DB
        return f"not merged: {exc}", False
    finally:
        if not keep:
            shutil.rmtree(held, ignore_errors=True)


def _kernel_fill(session: Session, args) -> int:
    """Measure a work list (`launcher --export-missing`) on the remote; merge its rows here.

    A GPU job runs in one profiler image, which serves only its own profile
    envs, so the list is split per image and each part is one job.
    """

    from profiling.container.images import IMAGES_ENV
    from profiling.db.registry import find_kernel_profiler_spec
    from profiling.exec.env import PROFILE_RUNTIME_ENV, container_image
    from profiling.plan import UNITS_SCHEMA_VERSION

    if args.db is not None:
        raise RemoteRunError("--db cannot be used with --remote: rows merge into this profile DB")
    if args.output_dir is None:
        raise RemoteRunError("kernel-profile fill --remote requires --output-dir under logs/")
    output_dir = _under_logs(args.output_dir, "--output-dir")
    units = json.loads(args.work.read_text("utf-8"))["units"]
    by_env: dict[str, list[dict]] = {}
    for unit in units:
        profiler_spec = find_kernel_profiler_spec(unit["kernel_kind"], unit["backend"])
        env_name = (profiler_spec.env_for_specs(unit["specs"]) if profiler_spec else None) or "default_env"
        by_env.setdefault(env_name, []).append(unit)
    if not by_env:
        _say(f"{args.work}: nothing to measure")
        return 0
    output_dir.mkdir(parents=True, exist_ok=True)
    if session.remote.slurm is not None:
        session.remote = dataclasses.replace(
            session.remote,
            slurm=dataclasses.replace(session.remote.slurm, gpus=max(session.remote.slurm.gpus, 1)),
        )
    session.ship()
    status = 0
    for env_name, env_units in sorted(by_env.items()):
        image = container_image(env_name)
        part_dir = output_dir / env_name
        part_dir.mkdir(parents=True, exist_ok=True)
        work = part_dir / "work.json"
        work.write_text(
            json.dumps({"schema_version": UNITS_SCHEMA_VERSION, "units": env_units}, indent=1)
            + "\n"
        )
        specs = sum(len(unit["specs"]) for unit in env_units)
        _say(f"{env_name}: {specs} spec(s) in {len(env_units)} unit(s), image {image}")
        image_id = session.prepare_image_job(env_name, image)
        session.push_files([work])
        command = [
            "kernel-profile",
            "fill",
            "--work",
            str(work.relative_to(REPO_ROOT)),
            "--output-dir",
            str(part_dir.relative_to(REPO_ROOT)),
        ]
        outcome = session.run_job(
            command,
            env={
                PROFILE_RUNTIME_ENV: "in-image",
                IMAGES_ENV: json.dumps({env_name: image}),
                "VIBESIM_PROFILE_CACHE_DIR": str(session.layout.workdir / "cache"),
            },
            keep_db=True,
        )
        copy_error = session.copy_back(part_dir)
        merged, merge_ok = "not merged (the job did not finish)", False
        if outcome.exit_code in (0, 1):
            # Exit 1 is a list with failed units: the rows it did measure still count.
            merged, merge_ok = _fold_job_db(session, outcome.job_id, part_dir)
        (_say if merge_ok else _warn)(f"{env_name}: {merged}")
        session.record(
            part_dir,
            outcome,
            command,
            copied_back=f"incomplete: {copy_error}" if copy_error else "all",
            image=image,
            image_id=image_id,
            profile_runtime=session.remote.profile_runtime,
            profile_db=merged,
        )
        ok = outcome.exit_code == 0 and copy_error is None and merge_ok
        _say(f"{'done' if ok else _failure(outcome, None if merge_ok else merged)}: {env_name}")
        status = status or (0 if ok else outcome.exit_code or 1)
    return status


def _kernel_profile(session: Session, argv: list[str]) -> int:
    from profiling.artifacts import MEASUREMENT_METADATA_FILENAME, PROFILE_METADATA_FILENAME
    from profiling.cli import (
        _load_specs,
        _measurement_id,
        _profile_id,
        _resolve_profiler_spec,
        _spec_gpu_count,
        build_parser,
        measure_descriptor,
        measure_output_dir,
        run_descriptor,
    )
    from profiling.container.images import IMAGES_ENV
    from profiling.exec.env import PROFILE_RUNTIME_ENV, container_image

    from ..managed_job import prepare_managed_job

    args = build_parser(prog="python -m launcher kernel-profile").parse_args(argv)
    if args.command == "fill":
        return _kernel_fill(session, args)
    if args.command not in ("run", "measure"):
        raise RemoteRunError(f"kernel-profile {args.command} runs locally; drop --remote")
    if args.db is not None:
        raise RemoteRunError(
            "--db cannot be used with --remote: the remote job writes its own copy, "
            "merged back into this checkout's profile.db (VIBESIM_PROFILE_DB)"
        )
    measure = args.command == "measure"
    if args.output_dir is None and not measure:
        raise RemoteRunError("kernel-profile run --remote requires --output-dir under logs/")
    output_dir = _under_logs(
        measure_output_dir(args) if measure else args.output_dir, "--output-dir"
    )
    specs = _load_specs(args.spec, args.specs)
    profiler_spec = _resolve_profiler_spec(args.table, args.backend)
    env_name = profiler_spec.env_for_specs(specs) or "default_env"
    image = container_image(env_name)
    if session.remote.slurm is not None:
        gpus = max(session.remote.slurm.gpus, _spec_gpu_count(profiler_spec, specs))
        session.remote = dataclasses.replace(
            session.remote, slurm=dataclasses.replace(session.remote.slurm, gpus=gpus)
        )

    source = session.ship()
    extra = _input_files([args.specs] if args.specs is not None else [], source)
    if measure:
        kind, metadata_name, id_key = (
            "kernel_measure",
            MEASUREMENT_METADATA_FILENAME,
            "measurement_id",
        )
        resource_id, descriptor = _measurement_id(output_dir), measure_descriptor(args)
    else:
        kind, metadata_name, id_key = "kernel_profile", PROFILE_METADATA_FILENAME, "profile_id"
        resource_id = _profile_id(output_dir)
        descriptor = run_descriptor(args, profiler_spec, specs)
    job = session.track(
        prepare_managed_job(
            kind, output_dir, descriptor=descriptor, analyzer_resource_id=resource_id
        )
    )
    seeds: list[Path] = []
    if job is not None and not (output_dir / metadata_name).is_file():
        # The remote run keeps this id (`_profile_id` / `_measurement_id`).
        output_dir.mkdir(parents=True, exist_ok=True)
        seed = output_dir / metadata_name
        seed.write_text(json.dumps({id_key: resource_id}) + "\n", "utf-8")
        seeds.append(seed)
    session.push_files([*extra, *seeds])
    for seed in seeds:
        seed.unlink()
    # One container of the image (or the pod that is it) runs controller and
    # workers on the image's interpreter; nothing is built on the remote.
    image_id = session.prepare_image_job(
        env_name, image, gpu_count=_spec_gpu_count(profiler_spec, specs)
    )
    _say(f"{args.table}/{args.backend} runs in {image} on {session.remote.name}")
    session.report(job, "running")
    command = ["kernel-profile", *argv]
    keep_db = not measure and not args.fresh
    outcome = session.run_job(
        command,
        env={
            PROFILE_RUNTIME_ENV: "in-image",
            # The shipped tree has no git to compute the tag from.
            IMAGES_ENV: json.dumps({env_name: image}),
            "VIBESIM_PROFILE_CACHE_DIR": str(session.layout.workdir / "cache"),
        },
        keep_db=keep_db,
    )
    session.report(job, "analysis_running")
    copy_error = session.copy_back(output_dir)
    merged, merge_ok = "not merged (the run wrote no rows)", True
    if keep_db and outcome.exit_code in (0, 1):
        # Exit 1 is a run with missing rows: the rows it did measure still count.
        merged, merge_ok = _fold_job_db(session, outcome.job_id, output_dir)
        (_say if merge_ok else _warn)(merged)
    session.record(
        output_dir,
        outcome,
        command,
        copied_back=f"incomplete: {copy_error}" if copy_error else "all",
        image=image,
        # A pod has no docker to name an image id; its manifest names the inputs.
        **(
            {"image_inputs": image_id}
            if session.remote.profile_runtime == "in-image"
            else {"image_id": image_id}
        ),
        profile_runtime=session.remote.profile_runtime,
        profile_db=merged,
    )
    metadata = output_dir / metadata_name
    complete = metadata.is_file() and len(json.loads(metadata.read_text("utf-8"))) > 1
    if not complete:
        # A failed remote run leaves only the seed behind.
        metadata.unlink(missing_ok=True)
    ok = outcome.exit_code == 0 and complete and copy_error is None and merge_ok
    session.report(job, "ready" if ok else "failed")
    problem = "the copy back failed" if copy_error else None if merge_ok else merged
    verdict = "done" if ok else _failure(outcome, problem)
    _say(
        f"{verdict}: "
        f"{output_dir.relative_to(REPO_ROOT)} (remote copy: "
        f"{session.transport.host_label}:{session.remote_logs_path(output_dir)})"
    )
    return outcome.exit_code or (0 if ok else 1)


def _nodes(config: Path) -> int:
    import yaml

    server = (yaml.safe_load(config.read_text("utf-8")) or {}).get("server") or {}
    return int(server.get("nnodes") or 1)


def _world_size(config: Path) -> int:
    import yaml

    server = (yaml.safe_load(config.read_text("utf-8")) or {}).get("server") or {}
    return int(server.get("tp_size") or 1) * int(server.get("dp_size") or 1)


def _engine(config: Path) -> str:
    import yaml

    raw = yaml.safe_load(config.read_text("utf-8")) or {}
    return str(raw.get("engine_build") or raw.get("engine") or "vllm")


def _alignment_campaign(session: Session, argv: list[str]) -> int:
    """Profile passes of a campaign, captured in a container on the remote.

    Only the capture runs there: the cases are rendered here (against a host
    profile naming the remote's paths), the ready ones are sent, one job captures
    and finishes them, sharing servers as a local run does, and each case's phase
    directory comes back whole, `.nsys-rep` included. Labeling and every later
    phase run here on what came back.
    """

    from profiling.container.images import IMAGES_ENV
    from profiling.exec.env import PROFILE_RUNTIME_ENV, container_image

    from ..alignment_campaign import execute
    from ..alignment_campaign.cli import _build_parser, _resolve_pack, _selected_cases

    args = _build_parser().parse_args(argv)
    if args.verb != "run":
        raise RemoteRunError(
            f"alignment-campaign {args.verb} runs here; only `run --phase <profile pass>` "
            "goes to a remote"
        )
    if args.dry_run:
        raise RemoteRunError("--dry-run stays local; drop --remote")
    pack = _resolve_pack(args.pack)
    assert pack is not None
    cases = _selected_cases(pack, args.case, args.alignment_phase)
    if args.capture_only:
        # The finish needs the paths of the machine that captured.
        raise RemoteRunError("--capture-only is local; a remote job also finishes its captures")
    for phase in args.phase:
        if any(pack.variant_of(case).pass_named(phase) is None for case in cases):
            raise RemoteRunError(
                f"{phase} is not a profile pass of {pack.name}: only captures run remotely"
            )
    phases = "+".join(args.phase)
    out_root = _under_logs(Path(args.out_root), "--out-root")
    plans = execute.plan_phases(
        pack, out_root, args.phase, cases=cases, refresh=args.refresh, resume=args.resume
    )
    ready = [plan for plan in plans if plan.selected]
    for plan in plans:
        if not plan.selected:
            _say(plan.describe().strip())
    if not ready:
        _say(f"{phases}: no case is ready")
        return 0 if all(plan.state == "complete" for plan in plans) else 1
    configs = [plan.directory / f"{plan.phase}.yaml" for plan in ready]
    engines = {_engine(config) for config in configs}
    if len(engines) != 1:
        raise RemoteRunError(f"one remote job runs one engine; these cases use {sorted(engines)}")
    env_name = f"{engines.pop().replace('-', '_')}_env"
    image = container_image(env_name)
    gpus = max(_world_size(config) for config in configs)
    nodes = {_nodes(config) for config in configs}
    if len(nodes) != 1:
        raise RemoteRunError(f"one remote job has one node count; these use {sorted(nodes)}")
    node_count = nodes.pop()
    if node_count > 1 and session.remote.profile_runtime != "pyxis":
        raise RemoteRunError(
            f"a {node_count}-node server needs profile_runtime: pyxis on {session.remote.name}"
        )
    if session.remote.slurm is not None:
        session.remote = dataclasses.replace(
            session.remote,
            slurm=dataclasses.replace(
                session.remote.slurm,
                # Per node: Slurm's --gres counts one node's GPUs.
                gpus=max(session.remote.slurm.gpus, gpus // node_count),
                nodes=node_count,
            ),
        )
    elif (
        session.remote.profile_runtime == "docker"
        and session.remote.gpus != (AUTO_GPUS,)
        and len(session.remote.gpus) < gpus
    ):
        raise RemoteRunError(
            f"{phases} needs {gpus} GPU(s); {session.remote.name} lists "
            f"{len(session.remote.gpus)} under gpus"
        )

    session.ship()
    image_id = session.prepare_image_job(env_name, image, capture=True, gpu_count=gpus)
    for directory in dict.fromkeys(plan.directory for plan in ready):
        session.push_tree(directory)
    pack_arg = (
        args.pack
        if not Path(args.pack).is_dir()
        else str(Path(args.pack).resolve().relative_to(REPO_ROOT.resolve()))
    )
    command = [
        "alignment-campaign",
        "run",
        "--pack",
        pack_arg,
        "--out-root",
        str(out_root.relative_to(REPO_ROOT)),
        *[token for phase in args.phase for token in ("--phase", phase)],
        *[
            token
            for slug in dict.fromkeys(plan.case_slug for plan in ready)
            for token in ("--case", slug)
        ],
        *(["--refresh"] if args.refresh else []),
        *(["--resume"] if args.resume else []),
        # The job already runs in the engine image: the capture runs here, with
        # no container of its own, and owns its warm-up (`capture_unhosted`).
        "--runtime",
        "host",
        *(["--allow-autotune"] if args.allow_autotune else []),
    ]
    _say(f"{phases}: {len(ready)} pass(es) on {session.remote.name} in {image}")
    outcome = session.run_job(
        command,
        env={
            PROFILE_RUNTIME_ENV: "in-image",
            IMAGES_ENV: json.dumps({env_name: image}),
            "VIBESIM_PROFILE_CACHE_DIR": str(session.layout.workdir / "cache"),
        },
    )
    failed = []
    for plan in ready:
        phase_dir = plan.directory / plan.phase
        copy_error = session.copy_back(phase_dir)
        if copy_error:
            # A partial copy must not look complete here and skip the re-run.
            (phase_dir / ".complete").unlink(missing_ok=True)
        session.record(
            phase_dir,
            outcome,
            command,
            copied_back=f"incomplete: {copy_error}" if copy_error else "all",
            image=image,
            image_id=image_id,
            profile_runtime=session.remote.profile_runtime,
        )
        variant = pack.variant_of(pack.case_named(plan.case_slug))
        complete = copy_error is None and execute.phase_complete(
            plan.directory, variant, plan.phase
        )
        _say(f"[{plan.phase}] {plan.case_slug}: {'ok' if complete else 'not complete'}")
        if not complete:
            failed.append(f"{plan.case_slug}/{plan.phase}")
    ok = outcome.exit_code == 0 and not failed
    verdict = (
        "done" if ok else _failure(outcome, f"incomplete: {', '.join(failed)}" if failed else None)
    )
    _say(f"{verdict}: {out_root.relative_to(REPO_ROOT)} ({phases})")
    return outcome.exit_code or (0 if ok else 1)


COMMANDS: dict[str | None, Callable[[Session, list[str]], int]] = {
    None: _simulation,
    "timing-predict": _timing_predict,
    "kernel-profile": _kernel_profile,
    "alignment-campaign": _alignment_campaign,
}


#: What an `in-image` remote (a pod) runs: GPU work only, on the image's interpreters.
GPU_COMMANDS = ("kernel-profile", "alignment-campaign")


def run(subcommand: str | None, argv: list[str], options: GlobalOptions) -> int:
    if subcommand not in COMMANDS:
        print(
            f"python -m launcher: --remote {subcommand} is not implemented yet",
            file=sys.stderr,
        )
        return 2
    try:
        _require_repo_cwd()
        remote = load_remote(options.remote or "", options.remote_set)
        if remote.profile_runtime == "in-image" and subcommand not in GPU_COMMANDS:
            raise RemoteRunError(
                f"{remote.name} is a profiler image (profile_runtime: in-image), which runs "
                f"only GPU work ({', '.join(GPU_COMMANDS)}); run `{subcommand or 'simulation'}` "
                "here or on a docker remote"
            )
    except (RemoteConfigError, RemoteRunError) as exc:
        print(f"python -m launcher --remote: {exc}", file=sys.stderr)
        return 2
    session = Session(remote)
    try:
        return COMMANDS[subcommand](session, argv)
    except (RemoteConfigError, RemoteRunError, SourceError, TransportError) as exc:
        session.settle("failed")
        print(f"python -m launcher --remote: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        session.settle("interrupted")
        return 130
    except BaseException:
        session.settle("failed")
        raise
