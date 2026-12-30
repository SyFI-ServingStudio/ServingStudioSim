"""A backend runs on one vendor's GPUs, and nothing is read or measured on another's.

The queries refuse a (backend, GPU) pair that cannot exist even when a row is
stored under it, and a batch refuses a wrong card before any worker starts.
"""

from __future__ import annotations

import dataclasses
import sqlite3
import sys
from contextlib import closing

import pytest
from fixtures.fake_torch import fake_cuda_torch

from profiling import facade
from profiling.db import registry
from profiling.db.args import DType
from profiling.db.batch import coerce_args, execute_profile_batch
from profiling.db.registry import (
    BackendSupport,
    backend_supports,
    find_kernel_profiler_spec,
    iter_kernel_profiler_specs,
)
from profiling.db.table import ProfileRow, Table
from profiling.exec.pool import ChunkResult, GpuChunk, GpuPool
from profiling.gpu_catalog import load_gpu_catalog, repo_root
from profiling.gpu_policy import NO_GPU_ENV
from profiling.runners.device import unsupported_device
from profiling.runners.metrics import CommMetrics, ComputeMetrics

GEMM = {"m": 8, "n": 8, "k": 8, "dtype": "bf16"}
ALL_REDUCE = {"message_size_bytes": 1024, "num_gpus": 4, "dtype": "bf16", "fabric": "nvlink"}


@pytest.fixture
def amd_gemm(monkeypatch) -> str:
    """A single_gemm backend for AMD GPUs, beside the registered CUDA ones."""
    torch = find_kernel_profiler_spec("single_gemm", "torch")
    amd = dataclasses.replace(
        torch, backend="rocm_test", supports=BackendSupport(compute=None, vendor="AMD")
    )
    registry._validate_registry([*registry._REGISTRY, amd])
    monkeypatch.setattr(registry, "_REGISTRY", [*registry._REGISTRY, amd])
    return amd.backend


def _store(db_path, kind: str, backend: str, spec: dict, gpu: str, metrics) -> None:
    profiler_spec = find_kernel_profiler_spec(kind, backend)
    args = coerce_args(profiler_spec.args_schema, spec)
    Table(profiler_spec, db_path).insert(
        [ProfileRow(args=args, metrics=metrics, gpu_name=gpu, backend=backend)]
    )


def _compute(time_ms: float = 1.0) -> ComputeMetrics:
    return ComputeMetrics(time_ms=time_ms, tflops=0.1, memory_bandwidth_gbps=0.2, energy_j=0.0)


class _Chunk(GpuChunk):
    def __init__(self, cards: list[str], worker_sees: str | None = None):
        self.cards = cards
        self.worker_sees = worker_sees or cards[0]
        self.runs = 0

    def gpu_names(self) -> list[str]:
        return self.cards

    def run(self, kernel_kind, specs):
        self.runs += 1
        return [ChunkResult(metrics=_compute(), observed_gpu_name=self.worker_sees) for _ in specs]


class _Pool(GpuPool):
    def __init__(self, *chunks: list[str], worker_sees: str | None = None):
        self.chunks = [_Chunk(cards, worker_sees) for cards in chunks]

    def acquire_chunks(self, k, max_concurrent):
        yield from self.chunks

    @property
    def runs(self) -> int:
        return sum(chunk.runs for chunk in self.chunks)


def test_a_cuda_backend_runs_on_no_other_vendors_gpu() -> None:
    others = [gpu["name"] for gpu in load_gpu_catalog() if gpu["vendor"] != "NVIDIA"]
    assert "MI300X" in others
    for spec in iter_kernel_profiler_specs():
        if spec.supports.vendor == "NVIDIA":
            for gpu in others:
                assert spec.supports.gpu_error(gpu) is not None, (spec.kernel_kind, spec.backend)


def test_the_vendor_is_checked_apart_from_the_dtype(amd_gemm) -> None:
    def supports(gpu):
        return backend_supports("single_gemm", amd_gemm, DType.BF16, gpu=gpu)

    assert supports("MI300X") and supports("AMD MI300X")
    assert supports(None)
    assert not supports("NVIDIA B200")
    assert not supports("Some Future GPU")


@pytest.mark.parametrize(
    "supports",
    [
        BackendSupport(compute=None, vendor="amd"),
        BackendSupport(compute=None, vendor="AMD", sm_targets=frozenset({"sm_90a"})),
        BackendSupport(compute=None, vendor="AMD", min_compute_capability=(9, 0)),
    ],
)
def test_the_registry_rejects_an_impossible_vendor_rule(supports) -> None:
    torch = find_kernel_profiler_spec("single_gemm", "torch")
    with pytest.raises(ValueError, match="gpu/spec.json does not name|CUDA compute capability"):
        registry._validate_registry([dataclasses.replace(torch, supports=supports)])


def test_every_stored_row_is_on_a_gpu_its_backend_runs_on() -> None:
    """The check must not lose a measurement the repository already has."""
    registered = {(s.kernel_kind, s.backend): s for s in iter_kernel_profiler_specs()}
    checked = 0
    for path in sorted((repo_root() / "profiling" / "profile_db").glob("*.db")):
        with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True)) as conn:
            pairs = conn.execute(f'SELECT DISTINCT backend, gpu_name FROM "{path.stem}"').fetchall()
        for backend, gpu in pairs:
            spec = registered.get((path.stem, backend))
            if spec is not None:
                assert spec.supports.gpu_error(gpu) is None, (path.stem, backend, gpu)
                checked += 1
    assert checked > 100


@pytest.mark.parametrize("gpu", ["MI300X", "Some Future GPU"])
@pytest.mark.parametrize(
    ("kind", "backend", "spec", "metrics"),
    [
        ("single_gemm", "torch", GEMM, _compute()),
        # nccl declares no dtype, so a dtype check alone would let it through.
        (
            "all_reduce",
            "nccl",
            ALL_REDUCE,
            CommMetrics(time_ms=1.0, algbw_gbps=1.0, busbw_gbps=1.0),
        ),
    ],
)
def test_no_query_reads_a_row_stored_under_an_impossible_gpu(
    tmp_path, gpu, kind, backend, spec, metrics
) -> None:
    _store(tmp_path, kind, backend, spec, gpu, metrics)
    query = {"backend": backend, "gpu_name": gpu, "db_path": tmp_path}
    with pytest.raises(ValueError, match=f"{kind}:{backend}"):
        facade.run_kind_times(kind, [spec], jit_enabled=False, **query)
    with pytest.raises(ValueError, match=f"{kind}:{backend}"):
        facade.rows_present(kind, [spec], **query)
    count = facade._make_count_missing(kind, "count", lambda: tmp_path)
    with pytest.raises(ValueError, match=f"{kind}:{backend}"):
        count([spec], backend=backend, gpu_name=gpu)


def test_a_stored_amd_row_is_read_without_a_gpu(tmp_path, monkeypatch, amd_gemm) -> None:
    monkeypatch.setenv(NO_GPU_ENV, "1")
    monkeypatch.setattr(
        "profiling.exec.get_default_pool", lambda: pytest.fail("a stored row needs no GPU")
    )
    _store(tmp_path, "single_gemm", amd_gemm, GEMM, "MI300X", _compute(0.5))
    outcome = facade.run_kind_times(
        "single_gemm",
        [GEMM],
        backend=amd_gemm,
        gpu_name="MI300X",
        db_path=tmp_path,
        jit_enabled=True,
    )
    assert outcome.results[0].time_ms == 0.5


@pytest.mark.parametrize(
    "chunks",
    [
        pytest.param([["NVIDIA B200"]], id="wrong-card"),
        pytest.param([["MI300X"], ["NVIDIA B200"]], id="wrong-card-in-another-chunk"),
        pytest.param([["Some Future GPU"]], id="unknown-card"),
    ],
)
def test_a_wrong_card_starts_no_worker_and_stores_no_row(tmp_path, amd_gemm, chunks) -> None:
    pool = _Pool(*chunks)
    with pytest.raises(ValueError, match="gpu/spec.json|physical GPU"):
        execute_profile_batch(
            "single_gemm",
            [GEMM | {"backend": amd_gemm}, GEMM | {"m": 16, "backend": amd_gemm}],
            pool=pool,
            db_path=tmp_path,
            gpu_name="MI300X",
        )
    assert pool.runs == 0
    table = Table(find_kernel_profiler_spec("single_gemm", amd_gemm), tmp_path)
    assert table.metadata().row_count == 0


@pytest.mark.parametrize(
    ("cards", "error"),
    [
        (["NVIDIA B200", "NVIDIA H200"], "different physical GPU SKUs"),
        (["NVIDIA B200"], "reserved 2 GPU"),  # the second card is not named
    ],
)
def test_every_card_of_a_multi_gpu_chunk_is_checked(tmp_path, cards, error) -> None:
    pool = _Pool(cards)
    with pytest.raises((ValueError, RuntimeError), match=error):
        execute_profile_batch(
            "single_gemm",
            [GEMM | {"backend": "torch"}],
            pool=pool,
            db_path=tmp_path,
            gpu_count_fn=lambda _spec: 2,
        )
    assert pool.runs == 0


@pytest.mark.parametrize("requested", [None, "B200-SXM-180GB"])
@pytest.mark.parametrize("worker_sees", ["NVIDIA H200", "MI300X"])
def test_a_worker_on_another_gpu_than_reserved_stores_no_row(
    tmp_path, requested, worker_sees
) -> None:
    pool = _Pool(["NVIDIA B200"], worker_sees=worker_sees)
    with pytest.raises(ValueError, match="do not resolve to the same canonical SKU"):
        execute_profile_batch(
            "single_gemm",
            [GEMM | {"backend": "torch"}],
            pool=pool,
            db_path=tmp_path,
            gpu_name=requested,
        )
    assert pool.runs == 1
    table = Table(find_kernel_profiler_spec("single_gemm", "torch"), tmp_path)
    assert table.metadata().row_count == 0


@pytest.mark.parametrize("requested", [None, "B200-SXM-180GB"])
def test_aliases_of_the_reserved_gpu_agree_and_the_key_is_unchanged(tmp_path, requested) -> None:
    """The row's key is the requested name, or the worker's own when none was requested."""
    pool = _Pool(["B200-SXM-180GB"], worker_sees="NVIDIA B200")
    outcome = execute_profile_batch(
        "single_gemm",
        [GEMM | {"backend": "torch"}],
        pool=pool,
        db_path=tmp_path,
        gpu_name=requested,
    )
    key = requested or "NVIDIA B200"
    assert outcome.provenance.requested_gpu_name == key
    assert outcome.provenance.observed_gpu_name == "NVIDIA B200"
    profiler_spec = find_kernel_profiler_spec("single_gemm", "torch")
    args = coerce_args(profiler_spec.args_schema, GEMM)
    (row,) = Table(profiler_spec, tmp_path).query([args], backend="torch", gpu_name=key)
    assert row.time_ms == 1.0


def test_a_batch_for_an_impossible_gpu_reserves_no_card(tmp_path) -> None:
    pool = _Pool()
    pool.acquire_chunks = lambda *args, **kwargs: pytest.fail("no card should be reserved")
    with pytest.raises(ValueError, match="single_gemm:torch needs an NVIDIA GPU, not MI300X"):
        execute_profile_batch(
            "single_gemm",
            [GEMM | {"backend": "torch"}],
            pool=pool,
            db_path=tmp_path,
            gpu_name="MI300X",
        )


def test_without_a_requested_gpu_the_reserved_card_must_run_the_backend(tmp_path) -> None:
    pool = _Pool(["MI300X"])
    with pytest.raises(ValueError, match="single_gemm:torch needs an NVIDIA GPU"):
        execute_profile_batch(
            "single_gemm", [GEMM | {"backend": "torch"}], pool=pool, db_path=tmp_path
        )
    assert pool.runs == 0


def test_measure_starts_no_worker_on_another_gpu(tmp_path, monkeypatch) -> None:
    from profiling import measure

    monkeypatch.delenv(NO_GPU_ENV, raising=False)
    monkeypatch.setattr(measure, "find_idle_gpus", lambda: [0])
    monkeypatch.setattr(measure.LocalGpuChunk, "gpu_names", lambda _self: ["NVIDIA B200"])
    monkeypatch.setattr(measure, "_run_worker", lambda **_: pytest.fail("no worker should start"))
    with pytest.raises(ValueError, match="do not resolve to the same canonical SKU"):
        measure.measure_kernel(
            "single_gemm", GEMM, backend="torch", gpu_name="NVIDIA H200", output_dir=tmp_path
        )


@pytest.mark.parametrize("requested", [None, "NVIDIA B200"])
def test_measure_refuses_a_worker_on_another_gpu(tmp_path, monkeypatch, requested) -> None:
    from profiling import measure

    monkeypatch.delenv(NO_GPU_ENV, raising=False)
    monkeypatch.setattr(measure, "find_idle_gpus", lambda: [0])
    monkeypatch.setattr(measure.LocalGpuChunk, "gpu_names", lambda _self: ["NVIDIA B200"])
    monkeypatch.setattr(
        measure,
        "resolve_profile_env",
        lambda _name: measure.ProfileEnv("default_env", sys.executable),
    )
    worker = {"ok": True, "gpu_name": "NVIDIA H200", "metrics": {}}
    monkeypatch.setattr(
        measure, "_run_worker", lambda **_: {"measure": {"consumed": True}, "results": [worker]}
    )

    def run():
        return measure.measure_kernel(
            "single_gemm", GEMM, backend="torch", gpu_name=requested, output_dir=tmp_path
        )

    with pytest.raises(ValueError, match="do not resolve to the same canonical SKU"):
        run()
    # A failed runner keeps its own error.
    worker.update(ok=False, error="boom")
    assert run()["runner_error"] == "boom"


def test_a_rocm_device_is_not_taken_for_the_cuda_capability_it_reports(monkeypatch) -> None:
    hopper = BackendSupport(compute=None, sm_targets=frozenset({"sm_90a"}))
    amd = BackendSupport(compute=None, vendor="AMD")

    monkeypatch.setitem(
        sys.modules, "torch", fake_cuda_torch((9, 0), "AMD Instinct MI210", hip="10.1.0")
    )
    assert unsupported_device(hopper, "k b") == "k b needs sm_90a, got AMD Instinct MI210"
    assert unsupported_device(amd, "k b") is None

    monkeypatch.setitem(sys.modules, "torch", fake_cuda_torch((9, 0), "NVIDIA H200"))
    assert unsupported_device(hopper, "k b") is None
    assert unsupported_device(amd, "k b") == "k b needs an AMD GPU, got NVIDIA H200 with SM90"
