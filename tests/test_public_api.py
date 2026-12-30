"""The public API serves the kernel library read-only.

The simulator's introspection, the kind docs and the model catalog are
fixtures; the profiling registry and a small profile DB directory are real.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from dataclasses import asdict
from pathlib import Path

import httpx
import pytest
import yaml
from fastapi.testclient import TestClient

from profiling.db import layout, storage
from profiling.db.args import DType
from profiling.db.doc import CUPTI_METHOD, KernelDoc, arg_docs, kernel_doc
from profiling.db.registry import BackendSupport, iter_kernel_profiler_specs
from profiling.db.table import ProfileRow, Table
from profiling.kernels.nvfp4_fused_moe import Nvfp4FusedMoeArgs
from profiling.kernels.single_gemm import SingleGemmArgs
from profiling.runners.metrics import ComputeMetrics
from public_api import attention, predict
from public_api import kernels as library
from public_api.access_log import AccessLog
from public_api.app import PREFIX, create_app
from public_api.deployments import Config, DeploymentIndex, Member, Preset, config_id
from public_api.kernels import PROVENANCE, REPO_ROOT, KernelLibrary
from public_api.limits import RateLimiter
from public_api.sources import Sources

GEMM_ARGS = {"m": "INTEGER", "n": "INTEGER", "k": "INTEGER", "dtype": "TEXT"}
PROV = ("abc123", "2026-09-01T00:00:00+00:00", "12.9", "580", None)
GEMM_ROWS = [
    ("NVIDIA H200", "torch", 1, 6144, 4096, "bf16", 0.01, 5.0, 100.0, None, *PROV),
    ("NVIDIA H200", "torch", 8, 6144, 4096, "bf16", 0.02, 20.0, 200.0, None, *PROV),
    ("NVIDIA H200", "torch", 8, 4096, 4096, "bf16", 0.02, 13.0, 150.0, None, *PROV),
    ("NVIDIA B200", "torch_linear", 8, 6144, 4096, "fp16", 0.01, 40.0, 300.0, None, *PROV),
]
GEMM_DOC = KernelDoc(
    title="Dense GEMM",
    summary="One matrix multiply.",
    description="C = A · B.",
    category="GEMM",
    formula=("C[m, n] = A[m, k] · B[k, n]",),
    default_metric="tflops",
    method=CUPTI_METHOD,
)


class FixtureSources(Sources):
    """Real profile DB access, canned simulator introspection."""

    def kernel_list(self) -> list[dict]:
        return [{"kind": "single_gemm", "compute_dtype": "dtype", "kv_dtype": None}]


@pytest.fixture
def db(tmp_path: Path) -> Path:
    """A profile DB directory holding ``single_gemm``'s file."""
    root = tmp_path / "profile_db"
    root.mkdir()
    conn = sqlite3.connect(layout.kind_file(root, "single_gemm"))
    conn.execute(storage.RUN_SCHEMA)
    conn.execute(
        storage.kind_table_schema(
            "single_gemm",
            [f"{c} {t} NOT NULL" for c, t in GEMM_ARGS.items()],
            ["time_ms REAL", "tflops REAL", "memory_bandwidth_gbps REAL", "energy_j REAL"],
        )
    )
    for gpu, backend, *rest in GEMM_ROWS:
        args = dict(zip(GEMM_ARGS, rest[:4], strict=True))
        metrics, (git_hash, run_at, *versions) = rest[4:8], rest[8:]
        conn.execute(
            "insert into single_gemm (gpu_name, backend, m, n, k, dtype, args_hash, run_key, "
            "profiler_run_at, time_ms, tflops, memory_bandwidth_gbps, energy_j) "
            f"values ({', '.join('?' * 13)})",
            (
                gpu,
                backend,
                *args.values(),
                storage.args_hash(args, GEMM_ARGS),
                storage.run_key(conn, (git_hash, *versions)),
                storage.epoch(run_at),
                *metrics,
            ),
        )
    conn.commit()
    conn.close()
    return root


@pytest.fixture(autouse=True)
def docs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        library, "kernel_doc", lambda kind: GEMM_DOC if kind == "single_gemm" else None
    )


CHECKPOINT = "meta-llama/Meta-Llama-3-8B"
PRESET = "Meta-Llama-3-8B/dense"
GEMM_IDENTITY = {"n": 6144, "k": 4096, "dtype": "bf16"}
GEMM_CELLS = [{"m": m, **GEMM_IDENTITY} for m in (1, 8, 16)]
GEMM_CONFIG = config_id("single_gemm", "NVIDIA H200", GEMM_IDENTITY)


def _member(tp_size: int) -> Member:
    return Member(
        preset=PRESET,
        params={"tp_size": tp_size},
        gpu="NVIDIA H200",
        arch={"type": "dense", "tp_size": tp_size},
        block={},
        predict={"cases": "fields"},
        sections=[
            {
                "section": "layer",
                "slots": [
                    {
                        "name": "qkv",
                        "kernel": "single_gemm",
                        "config": GEMM_CONFIG,
                        "backends": ["torch"],
                    }
                ],
            }
        ],
    )


def _index() -> DeploymentIndex:
    """One preset of two members over one gemm config, three cells of which
    the fixture database measured two on the H200; the tp 2 member lacks one."""
    index = DeploymentIndex(
        None,
        {"prefill": ["input_len"]},
        {CHECKPOINT: {"name": "Llama 3 8B", "family": "Llama", "config": "llama3_8b"}},
        {"dense": "TP"},
    )
    members = [_member(1), _member(2)]
    index.presets[PRESET] = Preset(
        id=PRESET,
        checkpoint=CHECKPOINT,
        arch="dense",
        gpu="NVIDIA H200",
        # tp 4 is an axis value the constraint drops: no member has it.
        axes=[{"name": "tp_size", "values": [1, 2, 4]}],
        members=members,
        space={"derived": {"tp": "tp_size"}, "constraints": ["tp <= 2"]},
    )
    index.configs[GEMM_CONFIG] = Config(
        id=GEMM_CONFIG,
        kind="single_gemm",
        profile_kind="single_gemm",
        gpu="NVIDIA H200",
        identity=GEMM_IDENTITY,
        grid={
            "cache_coords": ["m"],
            "axes": [[1.0, 8.0, 16.0]],
            "cells": GEMM_CELLS,
            "infeasible": [2],
        },
        uses={(PRESET, 0): ["layer.qkv"], (PRESET, 1): ["layer.qkv"]},
    )
    index.check(lambda member: {"layer.qkv": 1} if member.params["tp_size"] == 2 else {})
    return index


@pytest.fixture
def client(db: Path, tmp_path: Path) -> TestClient:
    return TestClient(create_app(KernelLibrary(FixtureSources(db_path=db), _index()), tmp_path))


def test_catalog_lists_every_kind_with_coverage_and_the_models(client: TestClient) -> None:
    catalog = client.get(f"{PREFIX}/kernels").json()
    kernels = {k["kind"]: k for k in catalog["kernels"]}
    gemm = kernels["single_gemm"]
    assert gemm["documented"] and gemm["category"] == "GEMM"
    assert gemm["rows"] == 4
    assert gemm["used_by"] == [PRESET]
    assert kernels["rms_norm"]["used_by"] == []
    assert gemm["precisions"] == ["bf16", "fp16"]
    assert {"gpu": "NVIDIA B200", "backend": "torch_linear", "precision": "fp16", "rows": 1} in (
        gemm["coverage"]
    )
    # A kind with no table is still listed.
    assert kernels["rms_norm"]["rows"] == 0
    assert [g["name"] for g in catalog["gpus"]] == ["NVIDIA H200", "NVIDIA B200"]
    peaks = catalog["gpus"][0]["peaks"]
    assert peaks["memory_bandwidth_gbps"]["value"] > 0
    assert peaks["busbw_gbps"]["note"].startswith("NVLink")
    # Throughput ceilings are per compute dtype, for the dtypes the rows record.
    assert set(peaks["tflops"]["by_dtype"]) == {"bf16", "fp16"}
    assert catalog["snapshot"]["last_measured_at"] == PROV[1]
    assert catalog["models"] == [
        {
            "checkpoint": "meta-llama/Meta-Llama-3-8B",
            "name": "Llama 3 8B",
            "family": "Llama",
            "config": "llama3_8b",
        }
    ]


def test_kernel_detail_joins_docs_args_and_backends(client: TestClient) -> None:
    kernel = client.get(f"{PREFIX}/kernels/single_gemm").json()
    assert [a["name"] for a in kernel["args"] if a["precision"]] == ["dtype"]
    types = {a["name"]: a["type"] for a in kernel["args"]}
    assert types == {"m": "number", "n": "number", "k": "number", "dtype": "dtype"}
    # Units and meanings are the kind module's own arg(...) docs.
    documented = arg_docs(SingleGemmArgs)
    assert [(a["unit"], a["doc"]) for a in kernel["args"]] == [
        (d["unit"], d["doc"]) for d in documented.values()
    ]
    assert kernel["metrics"][1] == {"name": "tflops", "label": "Throughput", "unit": "TFLOPS"}
    assert set(kernel["backends"]["torch"]) >= {"summary", "url", "supports", "env"}
    # torch has no device requirement: any CUDA GPU.
    assert kernel["backends"]["torch"]["supports"]["gpus"] is None
    assert kernel["method"].startswith(CUPTI_METHOD)
    assert kernel["view"] is None


def test_every_kinds_reference_source_is_in_the_repo() -> None:
    for kind in {spec.kernel_kind for spec in iter_kernel_profiler_specs()}:
        KernelLibrary._reference(kernel_doc(kind).reference)


def test_a_backends_gpus_follow_its_compute_capability() -> None:
    sm10x = library._supports(BackendSupport(compute=None, sm_targets=frozenset({"sm_100f"})))
    assert sm10x["sm_targets"] == ["sm_100f"]
    assert "H200-SXM-141GB" not in sm10x["gpus"]
    assert {"B200-SXM-180GB", "B300-SXM-288GB"} <= set(sm10x["gpus"])
    fp8 = library._supports(BackendSupport(compute=None, min_compute_capability=(8, 9)))
    assert fp8["min_compute_capability"] == "8.9"
    assert "L40S" in fp8["gpus"] and not any(gpu.startswith("A100") for gpu in fp8["gpus"])


# The FP8 block-scale backend of this kind takes FP8 weights in 128-wide blocks.
_FP8_BLOCK_BACKEND = "flashinfer_trtllm_fp8_block_sm100"
_MXFP4_BACKEND = "flashinfer_trtllm_sm100_mxfp4"
# Weight-only: MXFP4 weights, BF16 activations and BF16 MMA.
_MXFP4_BF16_BACKEND = "flashinfer_trtllm_sm100_mxfp4_bf16"
_MXFP4_SM120_BACKEND = "flashinfer_cutlass_sm120_mxfp4"
_WEIGHT_FORMAT = {
    _FP8_BLOCK_BACKEND: DType.FP8_E4M3,
    _MXFP4_BACKEND: DType.MXFP4_E2M1,
    _MXFP4_BF16_BACKEND: DType.MXFP4_E2M1,
    _MXFP4_SM120_BACKEND: DType.MXFP4_E2M1,
}
_GROUP_SIZE = {
    _FP8_BLOCK_BACKEND: 128,
    _MXFP4_BACKEND: 32,
    _MXFP4_BF16_BACKEND: 32,
    _MXFP4_SM120_BACKEND: 32,
}
_ROUTING = {
    _FP8_BLOCK_BACKEND: "deepseek_v3",
    _MXFP4_BACKEND: "precomputed_dsv4",
    _MXFP4_BF16_BACKEND: "deepseek_v3",
    _MXFP4_SM120_BACKEND: "precomputed_dsv4",
}
# The tensor-core precision each backend declares; the weight format but for
# the weight-only backend.
_COMPUTE = {**_WEIGHT_FORMAT, _MXFP4_BF16_BACKEND: DType.BF16}


def _nvfp4_row(backend: str) -> ProfileRow:
    return ProfileRow(
        args=Nvfp4FusedMoeArgs(
            num_tokens=16,
            hidden_size=6144,
            intermediate_size=2048,
            num_experts=4,
            num_local_experts=4,
            top_k=2,
            input_dtype=DType.BF16,
            weight_format=_WEIGHT_FORMAT.get(backend, DType.NVFP4_E2M1),
            group_size=_GROUP_SIZE.get(backend, 16),
            routing_method=_ROUTING.get(backend, "minimax2"),
            n_group=1,
            topk_group=1,
            routed_scaling_numerator=5,
            routed_scaling_denominator=2,
            per_expert_batches=(8, 8, 8, 8),
        ),
        metrics=ComputeMetrics(time_ms=0.05, tflops=100.0, memory_bandwidth_gbps=1.0),
        gpu_name="NVIDIA B200",
        backend=backend,
        profiler_git_hash="abc",
        profiler_run_at="2026-09-26T00:00:00+00:00",
    )


class Nvfp4Sources(FixtureSources):
    """The kind's compute dtype is the field Rust tags `#[compute_dtype]`
    (`Nvfp4FusedMoeKernelConfig::COMPUTE_DTYPE_FIELD`, pinned in Rust and
    against the binary below)."""

    def kernel_list(self) -> list[dict]:
        return [{"kind": "nvfp4_fused_moe", "compute_dtype": "weight_format", "kv_dtype": None}]


def test_nvfp4_fused_moe_precision_is_each_backends_weight_format(tmp_path: Path) -> None:
    path = tmp_path / "nvfp4"
    for spec in iter_kernel_profiler_specs("nvfp4_fused_moe"):
        Table(spec, path).insert([_nvfp4_row(spec.backend)])
    client = TestClient(create_app(KernelLibrary(Nvfp4Sources(db_path=path), _index())))

    catalog = client.get(f"{PREFIX}/kernels").json()
    kernel = next(k for k in catalog["kernels"] if k["kind"] == "nvfp4_fused_moe")
    # Not bf16: that is input_dtype, the activation before in-kernel quantization.
    assert kernel["precisions"] == ["fp8_e4m3", "mxfp4_e2m1", "nvfp4_e2m1"]
    assert catalog["precisions"] == ["fp8_e4m3", "mxfp4_e2m1", "nvfp4_e2m1"]
    (b200,) = catalog["gpus"]
    assert b200["peaks"]["tflops"] == {
        "by_dtype": {"fp8_e4m3": 4500.0, "mxfp4_e2m1": 9000.0, "nvfp4_e2m1": 9000.0},
        "note": "dense",
    }

    detail = client.get(f"{PREFIX}/kernels/nvfp4_fused_moe").json()
    assert [a["name"] for a in detail["args"] if a["precision"]] == ["weight_format"]
    types = {a["name"]: a["type"] for a in detail["args"]}
    assert types["weight_format"] == types["input_dtype"] == "dtype"
    assert {
        name: backend["supports"]["compute"] for name, backend in detail["backends"].items()
    } == {name: [_COMPUTE.get(name, DType.NVFP4_E2M1).value] for name in detail["backends"]}


@pytest.mark.usefixtures("debug_build")
def test_the_binary_tags_nvfp4_weight_format_as_the_compute_dtype(tmp_path: Path) -> None:
    entries = Sources(db_path=tmp_path / "unused").kernel_list()
    (entry,) = [e for e in entries if e["kind"] == "nvfp4_fused_moe"]
    assert entry["compute_dtype"] == "weight_format"


def test_rows_filter_by_typed_columns(client: TestClient) -> None:
    rows = client.get(
        f"{PREFIX}/kernels/single_gemm/rows", params={"gpu": "NVIDIA H200", "n": "6144"}
    )
    document = rows.json()
    assert document["columns"][:6] == ["gpu", "backend", "m", "n", "k", "dtype"]
    assert [row[2] for row in document["rows"]] == [1, 8]
    assert document["provenance"] == [dict(zip(PROVENANCE, PROV))]


def test_only_a_kind_that_reports_exposed_time_has_its_column(client: TestClient) -> None:
    def metrics(kind: str) -> list[str]:
        return [m["name"] for m in client.get(f"{PREFIX}/kernels/{kind}").json()["metrics"]]

    assert "exposed_time_ms" not in metrics("single_gemm")
    assert "exposed_time_ms" in metrics("official_target_moe")


def test_rows_as_csv(client: TestClient) -> None:
    response = client.get(
        f"{PREFIX}/kernels/single_gemm/rows", params={"backend": "torch_linear", "format": "csv"}
    )
    assert response.headers["content-type"].startswith("text/csv")
    header, row = response.text.strip().splitlines()
    assert header.startswith("gpu,backend,m,n,k,dtype,time_ms") and header.endswith(
        "backend_version"
    )
    assert row.startswith("NVIDIA B200,torch_linear,8,6144,4096,fp16")


@pytest.mark.parametrize(
    ("path", "params", "status"),
    [
        ("/kernels/no_such_kind", {}, 404),
        ("/kernels/no_such_kind/rows", {}, 404),
        ("/kernels/single_gemm/rows", {"hidden": "1"}, 400),
        ("/kernels/single_gemm/rows", {"n": "big"}, 400),
        ("/kernels/single_gemm/rows", {"format": "xml"}, 400),
    ],
)
def test_bad_requests(client: TestClient, path: str, params: dict, status: int) -> None:
    assert client.get(f"{PREFIX}{path}", params=params).status_code == status


def _snapshot(root: Path) -> dict[str, tuple[str, int]]:
    """Every file under the directory ``root``: its sha256 and mtime."""
    return {
        path.name: (hashlib.sha256(path.read_bytes()).hexdigest(), path.stat().st_mtime_ns)
        for path in sorted(root.iterdir())
    }


def test_the_database_is_never_written(client: TestClient, db: Path) -> None:
    before = _snapshot(db)
    for path in (
        "/kernels",
        "/kernels/single_gemm",
        "/kernels/single_gemm/rows",
        "/kernels/single_gemm/rows?format=csv",
    ):
        assert client.get(f"{PREFIX}{path}").status_code == 200
    assert _snapshot(db) == before
    with (
        FixtureSources(db_path=db).connect("single_gemm") as conn,
        pytest.raises(sqlite3.OperationalError),
    ):
        conn.execute("delete from single_gemm")
    # A kind with no file is not created by reading it.
    with FixtureSources(db_path=db).connect("rms_norm") as conn:
        assert conn.execute("select count(*) from sqlite_master").fetchone() == (0,)
    assert _snapshot(db) == before


def test_a_kind_doc_declares_its_view(db: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(library, "kernel_doc", kernel_doc)
    client = TestClient(create_app(KernelLibrary(FixtureSources(db_path=db), _index())))
    view = client.get(f"{PREFIX}/kernels/nvfp4_fused_moe").json()["view"]
    assert view == asdict(kernel_doc("nvfp4_fused_moe").view)
    assert (view["series"]["field"], view["workload"]["field"]) == (
        "folded_rank_position",
        "expert_demand",
    )
    assert client.get(f"{PREFIX}/kernels/moe_finalize_routing").json()["view"] is None


def test_every_checkpoint_in_the_catalog_names_a_config_file() -> None:
    catalog = yaml.safe_load((REPO_ROOT / "model" / "catalog.yaml").read_text())
    for checkpoint, entry in catalog.items():
        assert "/" in checkpoint, f"{checkpoint}: key a checkpoint by its Hugging Face repo"
        assert {"name", "family", "config"} <= set(entry), checkpoint
        assert (REPO_ROOT / "model" / "config" / f"{entry['config']}.json").is_file(), checkpoint


def test_a_configs_grid_joins_the_rows_measured_on_its_gpu(client: TestClient) -> None:
    [listed] = client.get(f"{PREFIX}/kernels/single_gemm/configs").json()["configs"]
    assert listed["id"] == GEMM_CONFIG
    assert listed["measured"] == {"torch": 2}
    assert (listed["fixed"], listed["swept"]) == (GEMM_IDENTITY, ["m"])
    assert listed["uses"] == [
        {"preset": PRESET, "params": {"tp_size": 1}, "roles": ["layer.qkv"]},
        {"preset": PRESET, "params": {"tp_size": 2}, "roles": ["layer.qkv"]},
    ]

    detail = client.get(f"{PREFIX}/kernels/single_gemm/configs/{GEMM_CONFIG}").json()
    assert detail["identity"] == GEMM_IDENTITY
    assert [p["coords"] for p in detail["points"]] == [[1.0], [8.0], [16.0]]
    assert [p["feasible"] for p in detail["points"]] == [True, True, False]
    # The B200 row of the same args belongs to another GPU's config.
    assert [p["measured"] for p in detail["points"]] == [
        {
            "torch": {
                "time_ms": 0.01,
                "tflops": 5.0,
                "memory_bandwidth_gbps": 100.0,
                "energy_j": None,
                "outlier": False,
            }
        },
        {
            "torch": {
                "time_ms": 0.02,
                "tflops": 20.0,
                "memory_bandwidth_gbps": 200.0,
                "energy_j": None,
                "outlier": False,
            }
        },
        {},
    ]
    assert client.get(f"{PREFIX}/kernels/single_gemm/configs/0000000000000000").status_code == 404
    assert client.get(f"{PREFIX}/kernels/nvfp4_fused_moe/configs/{GEMM_CONFIG}").status_code == 404


def test_models_list_presets_and_a_tree_is_named_by_its_axes(client: TestClient) -> None:
    [checkpoint] = client.get(f"{PREFIX}/models").json()["checkpoints"]
    [preset] = checkpoint["presets"]
    assert preset["id"] == PRESET
    assert preset["arch_name"] == "TP"
    # Described by its parameters: no member list.
    assert "members" not in preset
    assert preset["axes"] == [{"name": "tp_size", "values": [1, 2, 4]}]
    assert preset["derived"] == {"tp": "tp_size"}
    assert preset["constraints"] == ["tp <= 2"]
    assert preset["configurations"] == 2
    assert preset["predictable"] == 1
    assert preset["default"] == {"tp_size": 1}

    tree = client.get(f"{PREFIX}/models/{PRESET}/tree", params={"tp_size": 1}).json()
    assert tree["configs"][GEMM_CONFIG]["identity"] == GEMM_IDENTITY
    assert tree["configs"][GEMM_CONFIG]["missing"] == 0
    lacking = client.get(f"{PREFIX}/models/{PRESET}/tree", params={"tp_size": 2}).json()
    assert lacking["configs"][GEMM_CONFIG]["missing"] == 1
    assert lacking["missing"] == {"single_gemm": 1}
    # A combination the constraints drop names them; a value off the axis names the axis.
    dropped = client.get(f"{PREFIX}/models/{PRESET}/tree", params={"tp_size": 4})
    assert dropped.status_code == 400
    assert "['tp <= 2']" in dropped.json()["detail"]["message"]
    assert dropped.json()["detail"]["constraints"] == ["tp <= 2"]
    off_axis = client.get(f"{PREFIX}/models/{PRESET}/tree", params={"tp_size": 8})
    assert off_axis.status_code == 400
    assert "tp_size is one of ['1', '2', '4']" in off_axis.json()["detail"]["message"]
    assert client.get(f"{PREFIX}/models/Nope/dense/tree").status_code == 404


def test_predict_refuses_what_it_cannot_cost(client: TestClient) -> None:
    def post(tp_size: int, cases: list) -> object:
        return client.post(
            f"{PREFIX}/predict",
            json={"preset": PRESET, "params": {"tp_size": tp_size}, "cases": cases},
        )

    lacking = post(2, [{"prefill": []}])
    assert lacking.status_code == 409
    assert "lacks profile.db rows: single_gemm 1" in lacking.json()["detail"]
    assert post(1, []).status_code == 400
    # Bad input answers 400 before the member's missing rows answer 409.
    assert post(2, []).status_code == 400
    assert client.post(f"{PREFIX}/predict", json={"preset": PRESET}).status_code == 422


def test_every_request_is_recorded_with_what_a_prediction_ran_on(db: Path, tmp_path: Path) -> None:
    log_dir = tmp_path / "access"
    client = TestClient(
        create_app(
            KernelLibrary(FixtureSources(db_path=db), _index()),
            tmp_path,
            access_log=AccessLog(log_dir),
        )
    )
    client.get(f"{PREFIX}/health", headers={"user-agent": "probe/1"})
    client.get(f"{PREFIX}/kernels/no_such_kind")
    client.post(
        f"{PREFIX}/predict",
        json={"preset": PRESET, "params": {"tp_size": 2}, "cases": [{"prefill": []}]},
    )

    (day,) = log_dir.iterdir()
    lines = [json.loads(line) for line in day.read_text().splitlines()]
    assert day.name == f"{lines[0]['ts'][:10]}.jsonl"
    assert [(r["method"], r["path"], r["status"]) for r in lines] == [
        ("GET", f"{PREFIX}/health", 200),
        ("GET", f"{PREFIX}/kernels/no_such_kind", 404),
        ("POST", f"{PREFIX}/predict", 409),
    ]
    assert lines[0]["ua"] == "probe/1" and lines[0]["ms"] >= 0
    assert lines[2]["note"] == {
        "preset": PRESET,
        "params": {"tp_size": 2},
        "cases": 1,
        "analyze": False,
    }


def test_only_a_predictions_routes_are_forwarded(client: TestClient) -> None:
    # This service runs no Analyzer; a route outside a prediction is no route.
    assert client.get(f"{PREFIX}/analyzer/predictions/abc/descriptor").status_code == 503
    assert client.get(f"{PREFIX}/analyzer/runs").status_code == 404


def test_a_forwarded_report_names_its_prediction_not_the_host_path(
    db: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from public_api import app as app_module

    log_dir = tmp_path.resolve() / "72dd8769"
    config = REPO_ROOT / "model" / "config" / "glm52_nvfp4.json"

    def analyzer(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json={"log_dir": str(log_dir), "caveats": [f"{config} declares"]}
        )

    real = httpx.AsyncClient
    monkeypatch.setattr(
        app_module.httpx,
        "AsyncClient",
        lambda **kwargs: real(transport=httpx.MockTransport(analyzer), **kwargs),
    )
    kernels = KernelLibrary(FixtureSources(db_path=db), _index())
    client = TestClient(create_app(kernels, tmp_path, "http://analyzer"))
    answer = client.get(f"{PREFIX}/analyzer/predictions/p_1/subjects/scoped-optimality/report")
    # A caveat that quotes a repo file names it by its repo path.
    assert answer.json() == {
        "log_dir": "72dd8769",
        "caveats": ["model/config/glm52_nvfp4.json declares"],
    }


def test_the_kernel_kinds_are_the_docs_vocabulary(db: Path, tmp_path: Path) -> None:
    """Served from the kind DOCs in process, as the Analyzer serves them, so
    Read more names kernels without an Analyzer round trip."""
    from profiling.db.doc import kind_vocabulary

    kernels = KernelLibrary(FixtureSources(db_path=db), _index())
    client = TestClient(create_app(kernels, tmp_path, None))
    assert client.get(f"{PREFIX}/analyzer/kernel-kinds").json() == kind_vocabulary()


def test_a_failed_run_names_no_host_path(tmp_path: Path) -> None:
    scratch, log_dir = tmp_path / "scratch", tmp_path / "runs" / "abc"
    error = f"parsing JSON cases file {scratch}/cases.json: unknown field"
    assert (
        predict._cause(error, "the whole log", scratch, log_dir)
        == "parsing JSON cases file cases.json: unknown field"
    )
    # A panic writes no error; the end of the log stands in.
    assert predict._cause(None, f"panicked at {log_dir}/x\n", scratch, log_dir) == "panicked at x"


ITER_FIELDS = {
    "groups": [
        {"name": "prefill_chunk_pairs", "type": "int_pair_list"},
        {"name": "decode_kv_lens", "type": "int_list"},
        {"name": "decode_count", "type": "int"},
        {"name": "average_decode_length", "type": "int"},
    ]
}
FFN_FIELDS = {"case": [{"name": "tokens_per_group", "type": "int_list"}]}


def test_a_query_spells_one_case_by_its_fields_types() -> None:
    shape = {"selector": "iter", "groups": 2}
    case = predict.query_case(
        shape,
        ITER_FIELDS,
        {"prefill_chunk_pairs": "0:512,128:64", "decode_kv_lens": "100,200", "tp_size": "2"},
    )
    group = {"prefill_chunk_pairs": [[0, 512], [128, 64]], "decode_kv_lens": [100, 200]}
    # Every group alike; a name that is no field is the member's, not the case's.
    assert case == {"groups": [group, group]}
    assert predict.query_case(
        shape, ITER_FIELDS, {"decode_count": "64", "average_decode_length": "4096"}
    ) == {"groups": [{"decode_count": 64, "average_decode_length": 4096}] * 2}
    ffn = predict.query_case(
        {"selector": "ffn", "groups": 2}, FFN_FIELDS, {"tokens_per_group": "8,8"}
    )
    assert ffn == {"tokens_per_group": [8, 8]}
    with pytest.raises(predict.BadCases, match="is not a int_pair_list"):
        predict.query_case(shape, ITER_FIELDS, {"prefill_chunk_pairs": "512"})
    with pytest.raises(predict.BadCases, match="give at least one of"):
        predict.query_case(shape, ITER_FIELDS, {})


def _iter_index() -> DeploymentIndex:
    index = _index()
    index.case_fields = {"iter": ITER_FIELDS, "ffn": FFN_FIELDS}
    for member in index.presets[PRESET].members:
        member.predict = {"selector": "iter", "groups": 2}
    return index


def test_get_predict_costs_one_case_and_names_the_post_it_equals(
    db: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ran = []

    def fake(runs_dir, member, cases, build_type="release", *, analyze=False, fraction=None):
        ran.append((member.params, cases, analyze))
        return {"cases": [{"sections": []}], "kernel_time_share": {}}

    monkeypatch.setattr(predict, "predict", fake)
    limit = RateLimiter(2, 60.0)
    client = TestClient(
        create_app(
            KernelLibrary(FixtureSources(db_path=db), _iter_index()), tmp_path, predict_limit=limit
        )
    )
    query = {"preset": PRESET, "tp_size": "1", "decode_count": "8", "average_decode_length": "1024"}
    answer = client.get(f"{PREFIX}/predict", params=query)
    assert answer.status_code == 200
    case = {"groups": [{"decode_count": 8, "average_decode_length": 1024}] * 2}
    assert ran == [({"tp_size": 1}, [case], False)]
    assert answer.json()["request"] == {"preset": PRESET, "params": {"tp_size": 1}, "cases": [case]}
    assert answer.headers["cache-control"] == "public, max-age=3600"
    # A fetch that names the answer it holds runs nothing and counts nothing.
    again = client.get(
        f"{PREFIX}/predict", params=query, headers={"if-none-match": answer.headers["etag"]}
    )
    assert again.status_code == 304 and len(ran) == 1
    # Refused input counts nothing either.
    assert client.get(f"{PREFIX}/predict", params={**query, "tp_size": "4"}).status_code == 400
    assert client.get(f"{PREFIX}/predict", params={**query, "decode_count": "x"}).status_code == 400
    assert client.get(f"{PREFIX}/predict", params={"tp_size": "1"}).status_code == 422
    # GET and POST share one limit.
    post = {"preset": PRESET, "params": {"tp_size": 1}, "cases": [case]}
    assert client.post(f"{PREFIX}/predict", json=post).status_code == 200
    assert client.get(f"{PREFIX}/predict", params={**query, "decode_count": "9"}).status_code == 429


def test_a_huge_decode_count_is_refused_before_the_simulator_runs(
    db: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def run_one(*args, **kwargs):
        raise AssertionError("the simulator ran")

    monkeypatch.setattr(predict.launcher, "run_one", run_one)
    client = TestClient(
        create_app(KernelLibrary(FixtureSources(db_path=db), _iter_index()), tmp_path)
    )
    query = {"preset": PRESET, "tp_size": "1", "average_decode_length": "1024"}
    for count in ("4294967295", str(predict.MAX_DECODE_REQUESTS + 1)):
        answer = client.get(f"{PREFIX}/predict", params={**query, "decode_count": count})
        assert answer.status_code == 400
        assert f"at most {predict.MAX_DECODE_REQUESTS}" in answer.json()["detail"]
    listed = [{"groups": [{"decode_kv_lens": [8] * (predict.MAX_DECODE_REQUESTS + 1)}] * 2}]
    answer = client.post(
        f"{PREFIX}/predict", json={"preset": PRESET, "params": {"tp_size": 1}, "cases": listed}
    )
    assert answer.status_code == 400


def test_the_decode_request_bound_is_the_simulators() -> None:
    source = (Path(__file__).parents[1] / "simulator/commands/timing_predict.rs").read_text()
    (bound,) = re.findall(r"pub const MAX_DECODE_REQUESTS: u32 = ([\d_]+);", source)
    assert int(bound) == predict.MAX_DECODE_REQUESTS


def test_tokens_per_step_counts_the_accepted_drafts_and_the_sampled_token() -> None:
    for fraction, tokens in [(0.5, 5.0), (1.0, 9.0), (0.0, 1.0), (0.25, 3.0)]:
        answer = predict.speculative(8, fraction, 10.0)
        assert answer == {
            "draft_tokens": 8,
            "accepted_draft_fraction": fraction,
            "tokens_per_step": tokens,
            "decode_tpot_ms": 10.0 / tokens,
        }
    # A case with no decode request has no decode TPOT.
    assert predict.speculative(8, 0.5, None)["decode_tpot_ms"] is None


def _speculative_member(draft_tokens: int = 8) -> Member:
    member = _member(1)
    member.predict = {"selector": "speculative_iter", "groups": 1, "query_width": draft_tokens + 1}
    member.missing = {}
    return member


def test_only_a_drafting_member_takes_an_accepted_draft_fraction() -> None:
    drafting = _speculative_member()
    assert predict.draft_tokens(drafting) == 8
    assert predict.accepted_draft_fraction(drafting, None) == 0.5
    assert predict.accepted_draft_fraction(drafting, 1) == 1.0
    for bad in (-0.1, 1.5, "0.5", True):
        with pytest.raises(predict.BadCases, match="accepted_draft_fraction"):
            predict.accepted_draft_fraction(drafting, bad)
    plain = _member(1)
    plain.predict = {"selector": "iter", "groups": 2}
    assert predict.draft_tokens(plain) is None
    assert predict.accepted_draft_fraction(plain, None) is None
    with pytest.raises(predict.BadCases, match="does not draft"):
        predict.accepted_draft_fraction(plain, 0.5)


def test_a_drafting_members_cases_get_their_speculative_yield(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def run_one(*args, **kwargs):
        return True

    def read(member, cases, log_dir):
        return {
            "cases": [{"sections": [{"total_ms": 20.0}]} for _ in cases],
            "kernel_time_share": {},
        }

    monkeypatch.setattr(predict.launcher, "run_one", run_one)
    monkeypatch.setattr(predict, "_read", read)
    monkeypatch.setattr(predict, "_write_config", lambda *args: tmp_path / "config.json")
    cases = [
        {"groups": [{"decode_count": 8, "average_decode_length": 4096}]},
        {"groups": [{"prefill_chunk_pairs": [[0, 512]]}]},
    ]
    member = _speculative_member()
    default, high = (
        predict.predict(tmp_path, member, cases, fraction=fraction)["cases"]
        for fraction in (None, 0.8)
    )
    assert default[0]["speculative"] == predict.speculative(8, 0.5, 20.0)
    assert default[0]["speculative"]["decode_tpot_ms"] == 4.0
    assert high[0]["speculative"]["tokens_per_step"] == pytest.approx(7.4)
    # Prefill only: the yield, but no decode TPOT.
    assert default[1]["speculative"]["decode_tpot_ms"] is None
    # A member that does not draft answers as before, and refuses a fraction.
    plain = _member(1)
    plain.predict, plain.missing = {"selector": "iter", "groups": 1}, {}
    assert "speculative" not in predict.predict(tmp_path, plain, cases[:1])["cases"][0]
    with pytest.raises(predict.BadCases, match="does not draft"):
        predict.predict(tmp_path, plain, cases[:1], fraction=0.5)


def test_get_predict_passes_the_accepted_draft_fraction(
    db: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = []

    def fake(runs_dir, member, cases, build_type="release", *, analyze=False, fraction=None):
        seen.append(fraction)
        return {"cases": [{"sections": []}], "kernel_time_share": {}}

    monkeypatch.setattr(predict, "predict", fake)
    client = TestClient(
        create_app(KernelLibrary(FixtureSources(db_path=db), _iter_index()), tmp_path)
    )
    query = {"preset": PRESET, "tp_size": "1", "decode_count": "8", "average_decode_length": "1024"}
    answer = client.get(f"{PREFIX}/predict", params={**query, "accepted_draft_fraction": "0.8"})
    assert answer.status_code == 200 and seen == [0.8]
    assert answer.json()["request"]["accepted_draft_fraction"] == 0.8
    plain = client.get(f"{PREFIX}/predict", params=query)
    assert seen[-1] is None and "accepted_draft_fraction" not in plain.json()["request"]


def test_a_fraction_on_a_member_that_lacks_rows_and_does_not_draft_is_400(
    db: Path, tmp_path: Path
) -> None:
    client = TestClient(
        create_app(KernelLibrary(FixtureSources(db_path=db), _iter_index()), tmp_path)
    )
    # tp 2 lacks a row: without the fraction it answers 409.
    answer = client.post(
        f"{PREFIX}/predict",
        json={
            "preset": PRESET,
            "params": {"tp_size": 2},
            "cases": [{"groups": [{"decode_count": 8, "average_decode_length": 1024}] * 2}],
            "accepted_draft_fraction": 0.5,
        },
    )
    assert answer.status_code == 400
    assert "does not draft" in answer.json()["detail"]


def test_get_and_post_refuse_an_out_of_range_fraction_alike(
    db: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def run_one(*args, **kwargs):
        raise AssertionError("the simulator ran")

    monkeypatch.setattr(predict.launcher, "run_one", run_one)
    index = _iter_index()
    index.case_fields = {"speculative_iter": ITER_FIELDS}
    for member in index.presets[PRESET].members:
        member.predict = {"selector": "speculative_iter", "groups": 1, "query_width": 9}
    client = TestClient(create_app(KernelLibrary(FixtureSources(db_path=db), index), tmp_path))
    case = {"decode_count": "8", "average_decode_length": "1024"}
    for fraction in (2, -0.1):
        got = client.get(
            f"{PREFIX}/predict",
            params={"preset": PRESET, "tp_size": "1", **case, "accepted_draft_fraction": fraction},
        )
        posted = client.post(
            f"{PREFIX}/predict",
            json={
                "preset": PRESET,
                "params": {"tp_size": 1},
                "cases": [{"groups": [{"decode_count": 8, "average_decode_length": 1024}]}],
                "accepted_draft_fraction": fraction,
            },
        )
        assert got.status_code == posted.status_code == 400
        assert got.json() == posted.json()
        assert "must be in [0, 1]" in got.json()["detail"]


# One part of each growth: a compressed per-token part split over 4 GPUs, a
# sliding window kept whole on each, and one state per request; and a draft's
# window the engine keeps in a pool of its own, which counts like any other.
FP8 = {"label": "fp8 e4m3", "tensors": [{"dtype": "fp8_e4m3"}]}
BF16 = {"label": "bf16", "tensors": [{"dtype": "bf16"}]}
FP32 = {"label": "fp32", "tensors": [{"dtype": "fp32"}]}
KV = {
    "attention_shards": 4,
    "layout": {
        "parts": [
            {
                "name": "c4_kv",
                "model": "target",
                "precision": FP8,
                "growth": {"kind": "per_token", "tokens_per_entry": 4},
                "bytes_per_entry": 400,
                "one_copy_bytes_per_entry": 400,
                "per_gpu_bytes_per_entry": 100.0,
                "placement": {"shards": 4, "replicas": 1},
                "prefix_reusable": True,
                "overhead": {
                    "padded_bytes_per_entry": None,
                    "copies": None,
                    "stored_in": "shared_pool",
                },
            },
            {
                "name": "swa",
                "model": "target",
                "precision": BF16,
                "growth": {"kind": "sliding_window", "window_tokens": 128},
                "bytes_per_entry": 40,
                "one_copy_bytes_per_entry": 10,
                "per_gpu_bytes_per_entry": 10.0,
                "placement": {"shards": 1, "replicas": 4},
                "prefix_reusable": True,
                "overhead": {
                    "padded_bytes_per_entry": None,
                    "copies": None,
                    "stored_in": "shared_pool",
                },
            },
            {
                "name": "state",
                "model": "target",
                "precision": FP32,
                "growth": {"kind": "per_request"},
                "bytes_per_entry": 4000,
                "one_copy_bytes_per_entry": 1000,
                "per_gpu_bytes_per_entry": 1000.0,
                "placement": {"shards": 1, "replicas": 4},
                "prefix_reusable": False,
                "overhead": {
                    "padded_bytes_per_entry": 6000,
                    "copies": 2,
                    "stored_in": "shared_pool",
                },
            },
            {
                "name": "draft_swa",
                "model": "draft",
                "precision": BF16,
                "growth": {"kind": "sliding_window", "window_tokens": 64},
                "bytes_per_entry": 80,
                "one_copy_bytes_per_entry": 80,
                "per_gpu_bytes_per_entry": 20.0,
                "placement": {"shards": 4, "replicas": 1},
                "prefix_reusable": True,
                "overhead": {
                    "padded_bytes_per_entry": None,
                    "copies": None,
                    "stored_in": "own_pool",
                },
            },
        ],
        "engine": {"block_tokens": None, "fixed_device_bytes": 0},
    },
}


def test_a_requests_kv_cache_is_each_parts_entries_times_its_entry() -> None:
    sizes = attention.sizes(KV, 1001)
    c4, swa, state, draft = sizes["parts"]
    assert (c4["model"], c4["precision"]["label"]) == ("target", "fp8 e4m3")
    # Where the engine keeps a part is the only engine field passed on.
    assert c4["overhead"] == {"stored_in": "shared_pool"}
    assert state["overhead"] == {"stored_in": "shared_pool"}
    # A compressed part rounds its entries up; a window holds at most its tokens.
    assert (c4["tokens_held"], c4["entries"]) == (1001, 251)
    assert c4["bytes"] == {"one_copy": 100400, "per_gpu": 25100.0, "partition": 100400}
    assert (swa["tokens_held"], swa["entries"]) == (128, 128)
    assert swa["bytes"] == {"one_copy": 1280, "per_gpu": 1280.0, "partition": 5120}
    assert (state["tokens_held"], state["entries"]) == (None, 1)
    # The draft's window counts like any other part, though its engine keeps
    # it in a pool of its own.
    assert (draft["model"], draft["overhead"]) == ("draft", {"stored_in": "own_pool"})
    assert draft["bytes"] == {"one_copy": 5120, "per_gpu": 1280.0, "partition": 5120}
    assert sizes["total"] == {"one_copy": 107800, "per_gpu": 28660.0, "partition": 114640}
    assert sizes["per_token"] == {"one_copy": 100, "per_gpu": 25.0, "partition": 100}
    assert sizes["window"] == {"one_copy": 6400, "per_gpu": 2560.0, "partition": 10240}
    assert sizes["per_request"] == {"one_copy": 1000, "per_gpu": 1000.0, "partition": 4000}
    assert sum(p["share"] for p in sizes["parts"]) == pytest.approx(1.0)
    # Below the window it holds every token.
    assert attention.sizes(KV, 100)["parts"][1]["entries"] == 100


def test_get_attention_sizes_one_members_kv_cache_at_a_length(db: Path, tmp_path: Path) -> None:
    index = _index()
    for member in index.presets[PRESET].members:
        member.predict = {"selector": "iter", "groups": 1, "max_model_len": 4096}
    index.presets[PRESET].members[0].kv_cache = KV
    client = TestClient(create_app(KernelLibrary(FixtureSources(db_path=db), index), tmp_path))

    def get(**query) -> object:
        return client.get(f"{PREFIX}/attention", params={"preset": PRESET, **query})

    answer = get(tp_size=1, tokens=1001)
    assert answer.status_code == 200
    document = answer.json()
    assert (document["params"], document["tokens"], document["max_model_len"]) == (
        {"tp_size": 1},
        1001,
        4096,
    )
    assert document["kv_cache"]["attention_shards"] == 4
    assert document["kv_cache"]["total"] == {
        "one_copy": 107800,
        "per_gpu": 28660.0,
        "partition": 114640,
    }
    assert answer.headers["cache-control"] == "public, max-age=3600"
    assert get(tp_size=1, tokens=4097).status_code == 400
    assert get(tp_size=1, tokens=0).status_code == 400
    assert get(tp_size=1).status_code == 422
    assert get(tp_size=4, tokens=10).status_code == 400
    # A member without a KV cache (an FFN side) answers why.
    assert get(tp_size=2, tokens=10).status_code == 409


def test_the_get_routes_document_their_query_in_openapi(db: Path, tmp_path: Path) -> None:
    """An agent that reads only openapi.json learns every parameter: the case
    fields of GET /predict, spelled per type, and GET /attention's tokens."""
    client = TestClient(
        create_app(KernelLibrary(FixtureSources(db_path=db), _iter_index()), tmp_path)
    )
    paths = client.get(f"{PREFIX}/openapi.json").json()["paths"]
    predict_get = paths[f"{PREFIX}/predict"]["get"]
    params = {p["name"]: p for p in predict_get["parameters"]}
    assert {"preset", "prefill_chunk_pairs", "decode_kv_lens", "tokens_per_group"} <= set(params)
    assert "0:2048,128:64" in params["prefill_chunk_pairs"]["description"]
    assert "tp_size=2" in predict_get["description"]
    attention_get = paths[f"{PREFIX}/attention"]["get"]
    assert {p["name"] for p in attention_get["parameters"]} == {"preset", "tokens"}
    assert attention_get["summary"] == "One request's KV cache at a context length"
    # POST /predict keeps its body.
    assert "requestBody" in paths[f"{PREFIX}/predict"]["post"]


def test_leaf_limits_are_keyed_like_the_cost_log_rows(tmp_path):
    payloads = tmp_path / "payloads"
    payloads.mkdir()
    row = {"pool_tag": "predict", "worker_id": 0, "iter_id": 1, "section": "iter", "layer": 0}
    columns = {"ms": [0.5], "locked": {"bound": ["memory"], "hardware_ms": [0.25]}}
    (payloads / "kernel_limits_leaves.json").write_text(
        json.dumps({"available": True, "rows": [{**row, **columns}]})
    )
    assert predict._leaf_limits(tmp_path) == ({(1, "iter", 0): columns}, None)
    reason = "cost_log holds 2048 rows (> 1024)"
    (payloads / "kernel_limits_leaves.json").write_text(
        json.dumps({"available": False, "meta": {"reason": reason}})
    )
    assert predict._leaf_limits(tmp_path) == ({}, reason)
    limits, why = predict._leaf_limits(tmp_path / "missing")
    assert limits == {}
    assert why.startswith("kernel-limits payload unreadable")
