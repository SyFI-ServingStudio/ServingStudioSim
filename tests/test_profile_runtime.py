"""Which environment runs a profile env's worker: the image
`profiling/container/images.py` assigns it, or (`VIBESIM_PROFILE_RUNTIME=host`)
its host interpreter."""

from __future__ import annotations

import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import pytest

from profiling.container import images
from profiling.db.batch import execute_profile_batch
from profiling.db.registry import KernelProfilerSpec
from profiling.exec import env as profile_env
from profiling.exec import local_worker
from profiling.exec.env import (
    ENV_REGISTRY,
    IMAGE_MANIFEST_ENV,
    PROFILE_RUNTIME_ENV,
    ContainerProfileEnv,
    ProfileEnv,
    container_image,
    resolve_profile_env,
)
from profiling.exec.payload import chunk_result_from_payload
from profiling.exec.pool import GpuChunk, GpuPool
from profiling.runners.metrics import ComputeMetrics, RunnerResult


def _inputs(root: Path) -> None:
    image = images.IMAGES["default"]
    for relative in (image.dockerfile, *image.inputs):
        (root / relative).parent.mkdir(parents=True, exist_ok=True)
        (root / relative).write_text(relative)


def test_an_image_tag_follows_its_dependency_inputs_only(tmp_path):
    _inputs(tmp_path)
    image = images.IMAGES["default"]
    tag = image.tag(tmp_path)
    assert tag.startswith("vibesim-profiler-default:")
    (tmp_path / "profiling" / "cli.py").parent.mkdir(exist_ok=True)
    (tmp_path / "profiling" / "cli.py").write_text("changed source")
    assert image.tag(tmp_path) == tag
    (tmp_path / "uv.lock").write_text("a new lock")
    assert image.tag(tmp_path) != tag


def test_every_imaged_env_is_a_registered_host_env():
    for image in images.IMAGES.values():
        for name in image.envs:
            assert isinstance(ENV_REGISTRY[name], ProfileEnv), name


def test_every_registered_env_has_an_image():
    for name in ENV_REGISTRY:
        assert images.image_for_env(name) is not None, name


def test_the_container_runtime_is_the_default(monkeypatch):
    monkeypatch.delenv(PROFILE_RUNTIME_ENV, raising=False)
    env = resolve_profile_env(None)
    assert isinstance(env, ContainerProfileEnv)
    assert env.name == "default_env"
    assert env.image == images.IMAGES["default"].tag()
    assert container_image("vllm_env") == images.IMAGES["vllm"].tag()


def test_the_host_runtime_runs_the_registered_interpreter(monkeypatch):
    monkeypatch.setenv(PROFILE_RUNTIME_ENV, "host")
    assert resolve_profile_env("vllm_env") is ENV_REGISTRY["vllm_env"]


def test_an_override_names_the_image(monkeypatch):
    monkeypatch.delenv(PROFILE_RUNTIME_ENV, raising=False)
    monkeypatch.setenv(images.IMAGES_ENV, '{"sglang_env": "vibesim-profiler-sglang:sent"}')
    assert resolve_profile_env("sglang_env").image == "vibesim-profiler-sglang:sent"
    monkeypatch.setenv(images.IMAGES_ENV, '["not", "a", "map"]')
    with pytest.raises(images.ImageError, match=images.IMAGES_ENV):
        resolve_profile_env("sglang_env")


def test_an_env_without_an_image_runs_only_on_the_host(monkeypatch):
    monkeypatch.setitem(ENV_REGISTRY, "local_env", ProfileEnv("local_env", Path("/bin/true")))
    monkeypatch.delenv(PROFILE_RUNTIME_ENV, raising=False)
    with pytest.raises(ValueError, match="local_env.*has no image"):
        resolve_profile_env("local_env")
    monkeypatch.setenv(PROFILE_RUNTIME_ENV, "host")
    assert resolve_profile_env("local_env").name == "local_env"


def test_a_missing_image_names_its_build_command(monkeypatch):
    monkeypatch.setattr(
        "profiling.exec.env.subprocess.run",
        lambda *a, **k: __import__("subprocess").CompletedProcess(a, 1, "", "No such image"),
    )
    monkeypatch.setattr("profiling.exec.env.shutil.which", lambda _: "/usr/bin/docker")
    with pytest.raises(FileNotFoundError, match="images build flashinfer-kda"):
        ContainerProfileEnv("flashinfer_kda_env", "vibesim-profiler-flashinfer-kda:0123", "/opt/venv/bin/python").validate()


def test_the_first_docker_contact_runs_outside_the_callers_process_group(monkeypatch):
    """A Slurm job's `docker` shim starts a job-scoped runtime service on first use.
    Started inside the predictor's process group it outlives the predictor and the
    launcher reports (and kills) it as a leaked descendant."""
    from profiling.exec.container_user import rootless_runtime

    seen = []

    def run(argv, **kwargs):
        seen.append((argv[:2], kwargs.get("start_new_session")))
        return __import__("subprocess").CompletedProcess(argv, 0, "sha256:x", "")

    monkeypatch.setattr("profiling.exec.env.subprocess.run", run)
    monkeypatch.setattr("profiling.exec.env.shutil.which", lambda _: "/usr/bin/docker")
    ContainerProfileEnv("vllm_env", "vibesim-profiler-vllm:0123", "/usr/bin/python3").validate()
    monkeypatch.setattr("profiling.exec.container_user.subprocess.run", run)
    rootless_runtime.cache_clear()
    try:
        rootless_runtime()
    finally:
        rootless_runtime.cache_clear()
    assert seen == [(["docker", "image"], True), (["docker", "info"], True)]


def test_an_unknown_runtime_is_rejected(monkeypatch):
    monkeypatch.setenv(PROFILE_RUNTIME_ENV, "docker")
    with pytest.raises(ValueError, match=PROFILE_RUNTIME_ENV):
        resolve_profile_env("default_env")


def test_the_selfcheck_refuses_an_unknown_env_but_not_a_capture_only_one(monkeypatch, capsys):
    from profiling.container import selfcheck

    assert selfcheck.main([]) == 2
    assert selfcheck.main(["no_such_env"]) == 1
    assert "unknown profile envs: no_such_env" in capsys.readouterr().err
    monkeypatch.setattr(selfcheck, "iter_kernel_profiler_specs", lambda: [])
    assert selfcheck.main(["vllm_nightly_env"]) == 0


def _manifest(tmp_path, monkeypatch, **fields):
    manifest = {
        "inputs": "abc123",
        "envs": ["vllm_env"],
        "python": "/opt/v/.venv/bin/python",
        "python_paths": ["/opt/extra"],
        **fields,
    }
    path = tmp_path / "vibesim-profiler-image.json"
    path.write_text(json.dumps(manifest))
    monkeypatch.setenv(IMAGE_MANIFEST_ENV, str(path))
    monkeypatch.setenv(PROFILE_RUNTIME_ENV, "in-image")
    monkeypatch.setenv(images.IMAGES_ENV, '{"vllm_env": "vibesim-profiler-vllm:abc123"}')


def test_in_image_runs_the_images_env_on_its_own_interpreter(tmp_path, monkeypatch):
    _manifest(tmp_path, monkeypatch)
    env = resolve_profile_env("vllm_env")
    assert env == ProfileEnv(
        "vllm_env",
        Path("/opt/v/.venv/bin/python"),
        additional_python_paths=(Path("/opt/extra"),),
        isolated_site_packages=True,
    )


def test_in_image_refuses_another_env_and_another_build(tmp_path, monkeypatch):
    _manifest(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="serves only"):
        resolve_profile_env(None)
    _manifest(tmp_path, monkeypatch, inputs="other")
    with pytest.raises(ValueError, match="built from inputs other"):
        resolve_profile_env("vllm_env")


def test_in_image_outside_an_image_says_so(tmp_path, monkeypatch):
    monkeypatch.setenv(PROFILE_RUNTIME_ENV, "in-image")
    monkeypatch.delenv(IMAGE_MANIFEST_ENV, raising=False)
    monkeypatch.setattr(profile_env, "IMAGE_MANIFEST", tmp_path / "absent.json")
    with pytest.raises(FileNotFoundError, match="does not run in a profiler image"):
        resolve_profile_env("vllm_env")


class _WorkerPool(GpuPool, GpuChunk):
    """One B200 whose worker is the real one, in this process."""

    def __init__(self, tmp_path):
        self.request, self.output = tmp_path / "in.json", tmp_path / "out.json"

    def acquire_chunks(self, k, max_concurrent):
        yield self

    def gpu_names(self):
        return ["NVIDIA B200"]

    def run(self, kernel_kind, specs):
        self.request.write_text(json.dumps({"kernel_kind": kernel_kind, "specs": specs}))
        local_worker._worker_main(self.request, self.output)
        results = json.loads(self.output.read_text())["results"]
        return [chunk_result_from_payload(result) for result in results]


@pytest.fixture
def stored_image(tmp_path, monkeypatch):
    """Writes one row through a batch and its worker, and reads back the version it holds."""
    own, named = tmp_path / "own.json", tmp_path / "named.json"
    own.write_text('{"image": "own", "inputs": "aaaa", "envs": ["default_env"]}')
    named.write_text('{"image": "named", "inputs": "bbbb", "envs": ["default_env"]}')
    monkeypatch.setattr(profile_env, "IMAGE_MANIFEST", own)
    monkeypatch.delenv(IMAGE_MANIFEST_ENV, raising=False)
    torch = SimpleNamespace(version=SimpleNamespace(cuda="13.2", hip=None))
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr(local_worker, "unsupported_device", lambda *_: None)
    monkeypatch.setattr(local_worker, "_current_gpu_name", lambda: "NVIDIA B200")
    monkeypatch.setattr(local_worker, "_visible_gpu_uuids", lambda: ["GPU-0"])
    metrics = ComputeMetrics(1.0, 1.0, 1.0)
    monkeypatch.setattr(
        KernelProfilerSpec,
        "load_list_runner",
        lambda _self: lambda specs: [RunnerResult(metrics=metrics) for _ in specs],
    )

    def store() -> str:
        spec = {"m": 8, "n": 8, "k": 8, "dtype": "bf16", "backend": "torch"}
        db = tmp_path / "db"
        execute_profile_batch("single_gemm", [spec], pool=_WorkerPool(tmp_path), db_path=db)
        with closing(sqlite3.connect(db / "single_gemm.db")) as conn:
            ((version,),) = conn.execute(
                "SELECT r.backend_version FROM single_gemm t JOIN _profile_run r USING (run_key)"
            ).fetchall()
        return version

    return SimpleNamespace(store=store, own=own, named=named, db=tmp_path / "db")


def test_a_stored_row_names_the_image_of_the_named_manifest(stored_image, monkeypatch):
    # Defect: the worker read only the image's own file, so a row filled with the variable
    # named the wrong image, or none.
    monkeypatch.setenv(IMAGE_MANIFEST_ENV, str(stored_image.named))
    assert stored_image.store().endswith("image named:bbbb")


def test_without_the_variable_a_stored_row_names_the_images_own_manifest(stored_image):
    assert stored_image.store().endswith("image own:aaaa")


def test_a_stored_row_says_when_its_image_is_unknown(stored_image):
    stored_image.own.unlink()
    assert stored_image.store().endswith("image unknown")


def test_a_manifest_without_an_image_name_is_named_by_its_env(stored_image):
    stored_image.own.write_text('{"inputs": "aaaa", "envs": ["default_env"]}')
    assert stored_image.store().endswith("image default:aaaa")


def _stores_no_row(stored_image, monkeypatch, path: Path) -> None:
    error = f"{path.name} is not a profiler image manifest"
    with pytest.raises(ValueError, match=error):
        stored_image.store()
    assert not (stored_image.db / "single_gemm.db").exists()
    monkeypatch.setenv(PROFILE_RUNTIME_ENV, "in-image")
    with pytest.raises(ValueError, match=error):
        resolve_profile_env("default_env")


def test_a_named_manifest_that_is_missing_stores_no_row(stored_image, monkeypatch):
    stored_image.named.unlink()
    monkeypatch.setenv(IMAGE_MANIFEST_ENV, str(stored_image.named))
    _stores_no_row(stored_image, monkeypatch, stored_image.named)


@pytest.mark.parametrize("which", ["named", "own"])
@pytest.mark.parametrize(
    "content",
    [
        "not json",
        "null",  # Defect: read as no manifest, so the row said its image was unknown.
        "[]",
        "{}",
        '{"image": "x", "inputs": null, "envs": ["default_env"]}',  # Defect: "image x:None".
        '{"image": "x", "inputs": "aaaa", "envs": []}',
        '{"image": "x", "inputs": "aaaa", "envs": [null]}',
        '{"image": "", "inputs": "aaaa", "envs": ["default_env"]}',
        '{"image": null, "inputs": "aaaa", "envs": ["default_env"]}',
        '{"inputs": "aaaa", "envs": ["no_such_env"]}',
    ],
)
def test_a_damaged_manifest_stores_no_row(stored_image, monkeypatch, which, content):
    path = getattr(stored_image, which)
    path.write_text(content)
    if which == "named":
        monkeypatch.setenv(IMAGE_MANIFEST_ENV, str(path))
    _stores_no_row(stored_image, monkeypatch, path)


def test_an_image_builds_only_from_a_checkout_that_is_exactly_its_gitlink(tmp_path):
    import subprocess

    def git(where, *args):
        subprocess.run(
            ["git", "-C", str(where), "-c", "user.name=t", "-c", "user.email=t@t", *args],
            check=True,
            capture_output=True,
        )

    root, checkout = tmp_path / "root", tmp_path / "root" / "sub"
    checkout.mkdir(parents=True)
    git(checkout, "init", "-q")
    (checkout / ".gitignore").write_text("build/\n")
    git(checkout, "add", ".gitignore")
    git(checkout, "commit", "-qm", "c")
    head = subprocess.run(
        ["git", "-C", str(checkout), "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    git(root, "init", "-q")
    git(root, "update-index", "--add", "--cacheinfo", f"160000,{head},sub")
    image = images.Image(name="x", dockerfile="x", envs=("e",), submodules=("sub",))

    (checkout / "__pycache__").mkdir()
    (checkout / "__pycache__" / "m.pyc").write_bytes(b"")
    images._require_pinned_checkouts(image, root)  # never copied into an image

    # An ignored build output and an untracked file are copied in all the same.
    for stray in ("build/_C.so", "notes.txt"):
        (checkout / stray).parent.mkdir(exist_ok=True)
        (checkout / stray).write_text("x")
        with pytest.raises(images.ImageError, match="untracked or ignored"):
            images._require_pinned_checkouts(image, root)
        (checkout / stray).unlink()


def test_a_superseded_image_tags_jit_cache_is_removed_once_stale(tmp_path, monkeypatch):
    import os
    import time

    from profiling.exec import local

    monkeypatch.setenv("VIBESIM_PROFILE_CACHE_DIR", str(tmp_path))
    old = time.time() - local.STALE_CACHE_SECONDS - 60
    for name in ("vibesim-profiler-vllm_old", "vibesim-profiler-vllm_recent", "other_old"):
        (tmp_path / name).mkdir()
    for name in ("vibesim-profiler-vllm_old", "other_old"):
        os.utime(tmp_path / name, (old, old))

    # No cache-key label (no runtime here, or a non-engine image): one per tag.
    monkeypatch.setattr(local, "image_cache_key", lambda image, _uuids: image.replace(":", "_"))
    cache = local.image_cache_dir("vibesim-profiler-vllm:new", [])

    assert cache == tmp_path / "vibesim-profiler-vllm_new"
    # Only the same image's stale tags go; another image's cache is its own.
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "other_old",
        "vibesim-profiler-vllm_new",
        "vibesim-profiler-vllm_recent",
    ]


def test_an_engine_cache_prunes_its_old_bases_and_unlabelled_tags(monkeypatch, tmp_path) -> None:
    import os
    import time

    from profiling.exec import local

    monkeypatch.setenv("VIBESIM_PROFILE_CACHE_DIR", str(tmp_path))
    old = time.time() - local.STALE_CACHE_SECONDS - 60
    stale = ("vllm-oldbase-sm100", "vibesim-profiler-vllm_pre-label", "sglang-oldbase-sm100")
    for name in (*stale, "vllm-recent-sm100"):
        (tmp_path / name).mkdir()
    for name in stale:
        os.utime(tmp_path / name, (old, old))

    monkeypatch.setattr(local, "image_cache_key", lambda _image, _uuids: "vllm-newbase-sm100")
    cache = local.image_cache_dir("vibesim-profiler-vllm:new", [])

    assert cache == tmp_path / "vllm-newbase-sm100"
    # The other engine's caches are its own, however old.
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "sglang-oldbase-sm100",
        "vllm-newbase-sm100",
        "vllm-recent-sm100",
    ]


def _derived(tmp_path, monkeypatch, content: bytes):
    """A derived env `vllm_patched_env` of the manifest's vllm image, one patched file."""
    import hashlib

    installed = tmp_path / "patched.py"
    installed.write_bytes(content)
    monkeypatch.setitem(
        images.DERIVED_IMAGES,
        "vllm_patched_env",
        {
            "image": "vibesim-profiler-vllm:abc123-patched",
            "base_env": "vllm_env",
            "base_inputs": "abc123",
            "files": {str(installed): hashlib.sha256(b"patched").hexdigest()},
        },
    )
    monkeypatch.delenv(images.IMAGES_ENV, raising=False)


def test_a_derived_image_runs_on_its_bases_manifest_only_with_its_patched_files(
    tmp_path, monkeypatch
):
    # Catches: a derived env refused because its base image's manifest does not
    # list it, or timing the unpatched kernel in the base image under its name.
    _manifest(tmp_path, monkeypatch)
    _derived(tmp_path, monkeypatch, b"patched")
    env = resolve_profile_env("vllm_patched_env")
    assert env.name == "vllm_patched_env"
    assert env.python_executable == Path("/opt/v/.venv/bin/python")
    _derived(tmp_path, monkeypatch, b"stock")
    with pytest.raises(ValueError, match="patched.py differs"):
        resolve_profile_env("vllm_patched_env")


def test_a_derived_image_is_named_by_its_own_tag_and_never_runs_on_the_host(
    tmp_path, monkeypatch
):
    _derived(tmp_path, monkeypatch, b"patched")
    assert container_image("vllm_patched_env") == "vibesim-profiler-vllm:abc123-patched"
    assert images.manifest_identity(
        "vllm_patched_env", "vibesim-profiler-vllm:abc123-patched"
    ) == ("vllm_env", "abc123")
    monkeypatch.setenv(PROFILE_RUNTIME_ENV, "host")
    with pytest.raises(ValueError, match="derived image"):
        resolve_profile_env("vllm_patched_env")
