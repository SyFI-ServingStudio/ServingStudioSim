"""Registration and Torch-runner tests for persistent DSA decode top-k."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import fields
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from fixtures.fake_torch import fake_cuda_torch

from profiling import perf_api
from profiling.db.args import DType
from profiling.db.batch import coerce_args
from profiling.db.outlier import BatchOutlierPolicy
from profiling.db.registry import MetricFamily, find_kernel_profiler_spec, known_backends
from profiling.kernels.dsa_persistent_topk_decode import (
    KIND,
    DsaPersistentTopkDecodeArgs,
)
from profiling.runners.attention.dsa_persistent_topk_decode_reference import (
    dsa_persistent_topk_decode_reference,
)
from profiling.runners.exceptions import KernelLaunchFailed, ProfilerNotImplemented

_TORCH_BACKEND = "torch"
_NATIVE_BACKEND = "vllm_cuda"
_FORK_BACKEND = "vllm_fork_cuda"
_COOPERATIVE_BACKEND = "vllm_cuda_cooperative"
_BASE_SPEC = {
    "batch_size": 16,
    "context_len": 8192,
    "next_n": 2,
    "max_model_len": 1048576,
    "top_k": 2048,
    "logits_row_stride": 1048576,
    "logits_dtype": "fp32",
    "index_dtype": "int32",
    "context_mode": "uniform",
}


def test_args_field_order_and_dtype_coercion() -> None:
    assert [field.name for field in fields(DsaPersistentTopkDecodeArgs)] == [
        "batch_size",
        "context_len",
        "next_n",
        "max_model_len",
        "top_k",
        "logits_row_stride",
        "logits_dtype",
        "index_dtype",
        "context_mode",
    ]
    args = coerce_args(
        DsaPersistentTopkDecodeArgs,
        _BASE_SPEC | {"batch_size": "16", "next_n": "2"},
    )
    assert args == DsaPersistentTopkDecodeArgs(
        batch_size=16,
        context_len=8192,
        next_n=2,
        max_model_len=1048576,
        top_k=2048,
        logits_row_stride=1048576,
        logits_dtype=DType.FP32,
        index_dtype="int32",
        context_mode="uniform",
    )


def test_registration_support_policy_and_facades() -> None:
    torch_spec = find_kernel_profiler_spec(KIND, _TORCH_BACKEND)
    native_spec = find_kernel_profiler_spec(KIND, _NATIVE_BACKEND)

    assert KIND == "dsa_persistent_topk_decode"
    # The fork build is its own backend; tests/test_dsa_persistent_topk_decode_fork.py
    # covers its registration. The cooperative backend is the small-batch dispatch;
    # deep_select is the fork's opt-in decode top-k on SM100.
    assert known_backends(KIND) == [
        _TORCH_BACKEND,
        _NATIVE_BACKEND,
        _FORK_BACKEND,
        _COOPERATIVE_BACKEND,
        "deep_select",
        "vllm_cuda_graph",
    ]
    deep_select = find_kernel_profiler_spec(KIND, "deep_select")
    assert deep_select.supports.allows(DType.FP32, gpu="NVIDIA B200")
    assert not deep_select.supports.allows(DType.FP32, gpu="NVIDIA H200")
    for spec in (torch_spec, native_spec):
        assert spec.kernel_kind == spec.table_name == KIND
        assert spec.args_schema is DsaPersistentTopkDecodeArgs
        assert spec.metric_family is MetricFamily.COMPUTE
        assert spec.batch_outlier_policy == BatchOutlierPolicy()
        assert spec.supports.kv is None
        assert spec.supports.allows(DType.FP32, gpu="NVIDIA H200")
        assert not spec.supports.allows(DType.BF16, gpu="NVIDIA H200")
        assert spec.supports.allows(DType.FP32, gpu="NVIDIA H100")
        assert spec.runner_ref.module_name == (
            "profiling.runners.attention.dsa_persistent_topk_decode"
        )
    assert torch_spec.supports.allows(DType.FP32, gpu="NVIDIA B200")
    assert native_spec.supports.allows(DType.FP32, gpu="NVIDIA B200")
    assert torch_spec.subprocess_env is None
    assert torch_spec.runner_ref.function_name == ("profile_dsa_persistent_topk_decode_torch")
    assert native_spec.subprocess_env == "vllm_env"
    assert native_spec.runner_ref.function_name == ("profile_dsa_persistent_topk_decode_vllm_cuda")
    assert hasattr(perf_api, "get_dsa_persistent_topk_decode_times")
    assert hasattr(perf_api, "count_missing_dsa_persistent_topk_decode")


def test_registry_barrel_import_is_lazy() -> None:
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; import profiling.kernels; "
                "print('torch' in sys.modules); "
                "print('profiling.runners.attention.dsa_persistent_topk_decode' "
                "in sys.modules)"
            ),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert completed.stdout.splitlines() == ["False", "False"]


def test_runner_ref_resolves_without_importing_torch() -> None:
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; from profiling.db.registry import "
                "find_kernel_profiler_spec; runner = find_kernel_profiler_spec("
                "'dsa_persistent_topk_decode', 'torch').runner_ref.load(); "
                "print(runner.__module__); print(runner.__name__); "
                "print('torch' in sys.modules)"
            ),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert completed.stdout.splitlines() == [
        "profiling.runners.attention.dsa_persistent_topk_decode",
        "profile_dsa_persistent_topk_decode_torch",
        "False",
    ]


def test_native_runner_ref_resolves_without_importing_heavy_stack() -> None:
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; from profiling.db.registry import "
                "find_kernel_profiler_spec; runner = find_kernel_profiler_spec("
                "'dsa_persistent_topk_decode', 'vllm_cuda').runner_ref.load(); "
                "print(runner.__module__); print(runner.__name__); "
                "print('torch' in sys.modules); print('vllm' in sys.modules); "
                "print('profiling.runners.attention.dsa_persistent_topk_native.loader' "
                "in sys.modules)"
            ),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert completed.stdout.splitlines() == [
        "profiling.runners.attention.dsa_persistent_topk_decode",
        "profile_dsa_persistent_topk_decode_vllm_cuda",
        "False",
        "False",
        "False",
    ]


def test_native_source_manifest_and_required_hashes_are_enforced() -> None:
    from profiling.runners.attention.dsa_persistent_topk_native import loader

    asset_root = Path(loader.__file__).resolve().parent
    manifest = json.loads((asset_root / "source_manifest.json").read_text(encoding="utf-8"))
    verified = loader.verify_vendored_sources()
    assert manifest["upstream"] == {
        "project": "vLLM",
        "version": "v0.23.0",
        "commit": "0fc695fc6d1d82e9a5ac6835ac8e4e1c83703665",
        "repository": "https://github.com/vllm-project/vllm",
        "license": "Apache-2.0",
    }
    assert manifest["implementation"] == {
        "kind": "corrected_v0_23_derived",
        "correction_id": "all-cooperative-radix-with-radix-iteration-v1",
        "correction_manifest": "correction_manifest.json",
        "description": (
            "The loader preserves byte-identical upstream assets and compiles "
            "deterministic corrected copies in its worker-local cache."
        ),
    }
    assert verified["upstream/topk.cu"] == (
        "2c90ef9391e1d6bd6ca65c05841597569cf629451f25a1ed4446aa5b34f1d917"
    )
    assert verified["upstream/persistent_topk.cuh"] == (
        "1d92c234493599e4d57d793eda2cf3b8efa246415425dd2ac881935b25b950ee"
    )
    assert verified["correction_manifest.json"] == (
        "a6e00159afa31b110950e1fbfcbe3118df8c549bf56f01052f7eeb99c549d001"
    )
    assert set(verified) == {record["local_path"] for record in manifest["files"]}
    for relative, expected in verified.items():
        assert hashlib.sha256((asset_root / relative).read_bytes()).hexdigest() == expected


def test_native_source_hash_failure_is_clear_and_precedes_build(tmp_path) -> None:
    from profiling.runners.attention.dsa_persistent_topk_native import loader

    copied = tmp_path / "native"
    shutil.copytree(Path(loader.__file__).resolve().parent, copied)
    with (copied / "upstream" / "topk.cu").open("ab") as handle:
        handle.write(b"\n// tampered\n")
    with pytest.raises(loader.NativeExtensionLoadError, match="source hash mismatch.*topk.cu"):
        loader.verify_vendored_sources(copied)


def test_native_correction_derivation_is_deterministic_and_preserves_upstream(
    tmp_path,
) -> None:
    from profiling.runners.attention.dsa_persistent_topk_native import loader

    asset_root = Path(loader.__file__).resolve().parent
    upstream_hashes = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (asset_root / "upstream").iterdir()
    }
    first = tmp_path / "first"
    second = tmp_path / "second"
    expected = {
        "binding.cpp": "ea1b70c6f70fd2ce683706e5ea0f444a8d57b97747b07609fce74f3497839d6d",
        "persistent_topk.cuh": ("e0aeea8a0bb7d4be12c45b7d643c24489054d8410aa0e07648cb291050411a94"),
        "topk.cu": "937bece0a889b353b1c2e9148a55f00c37a1791cd1d5e6f05bb7fb98da675084",
        "torch_utils.h": "f619e1943039a67a3254f7e0679e1f3e0faa9d8fccae795f3b20df9e91a8a429",
    }

    assert loader._derive_corrected_sources(first) == expected
    assert loader._derive_corrected_sources(second) == expected
    assert {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (asset_root / "upstream").iterdir()
    } == upstream_hashes
    assert (first / "topk.cu").read_bytes() == (second / "topk.cu").read_bytes()
    assert (first / "persistent_topk.cuh").read_bytes() == (
        second / "persistent_topk.cuh"
    ).read_bytes()


def test_corrected_source_encodes_all_radix_and_radix_iteration_invariants(
    tmp_path,
) -> None:
    from profiling.runners.attention.dsa_persistent_topk_native import loader

    source_dir = tmp_path / "corrected"
    loader._derive_corrected_sources(source_dir)
    host = (source_dir / "topk.cu").read_text(encoding="utf-8")
    kernel = (source_dir / "persistent_topk.cuh").read_text(encoding="utf-8")

    assert "if (num_rows > 32 && max_smem_per_block >= 128 * 1024)" not in host
    assert "static_cast<uint32_t>(max_seq_len) > static_cast<uint32_t>(TopK)" in host
    assert "FilteredTopK fallback failed" not in host
    assert "if (cta_in_group != 0 && params.max_seq_len <= TopK) return;" in kernel
    assert "uint32_t radix_iter = 0;" in kernel
    assert "barrier_phase, radix_iter, tx);" in kernel
    assert "radix_iter++;" in kernel
    assert "barrier_phase, iter, tx);" not in kernel
    dispatch = kernel[
        kernel.index("for (uint32_t iter = 0;") : kernel.index("}  // namespace persistent")
    ]
    assert "histogram_2048_topk<TopK>" not in dispatch
    assert "histogram_256_topk<TopK>" not in dispatch


def test_native_correction_and_derived_source_tampering_fail(tmp_path) -> None:
    from profiling.runners.attention.dsa_persistent_topk_native import loader

    asset_root = Path(loader.__file__).resolve().parent
    copied = tmp_path / "native"
    shutil.copytree(asset_root, copied)
    correction_path = copied / "correction_manifest.json"
    correction_path.write_text(correction_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(
        loader.NativeExtensionLoadError,
        match="source hash mismatch for correction_manifest.json",
    ):
        loader.verify_vendored_sources(copied)

    source_dir = tmp_path / "derived"
    expected = loader._derive_corrected_sources(source_dir)
    with (source_dir / "persistent_topk.cuh").open("ab") as handle:
        handle.write(b"\n// tampered\n")
    with pytest.raises(loader.NativeExtensionLoadError, match="build-source mismatch"):
        loader._verify_derived_sources(source_dir, expected)


def test_native_fingerprint_and_marker_include_correction_identity(tmp_path) -> None:
    from profiling.runners.attention.dsa_persistent_topk_native import loader

    fake_torch = SimpleNamespace(
        __version__="2.10.0+cu128",
        version=SimpleNamespace(cuda="12.8"),
    )
    source_hashes = loader.verify_vendored_sources()
    correction = loader._read_correction_manifest()
    fingerprint = loader._build_fingerprint(fake_torch, source_hashes, correction)
    assert fingerprint == loader._build_fingerprint(fake_torch, source_hashes, correction)

    source_dir = tmp_path / "corrected_source"
    derived = loader._derive_corrected_sources(source_dir)
    artifact = tmp_path / "extension.so"
    artifact.write_bytes(b"synthetic extension")
    marker = tmp_path / "complete.json"
    loader._write_complete_marker(
        marker,
        artifact=artifact,
        fingerprint=fingerprint,
        source_hashes=source_hashes,
        derived_source_hashes=derived,
        correction=correction,
    )
    loader._validate_complete_marker(
        marker,
        artifact=artifact,
        fingerprint=fingerprint,
        source_hashes=source_hashes,
        derived_source_hashes=derived,
        correction=correction,
        source_dir=source_dir,
    )
    payload = json.loads(marker.read_text(encoding="utf-8"))
    payload["correction"]["id"] = "tampered"
    marker.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(loader.NativeExtensionLoadError, match="correction mismatch"):
        loader._validate_complete_marker(
            marker,
            artifact=artifact,
            fingerprint=fingerprint,
            source_hashes=source_hashes,
            derived_source_hashes=derived,
            correction=correction,
            source_dir=source_dir,
        )


def test_native_build_lock_serializes_concurrent_workers(tmp_path) -> None:
    from profiling.runners.attention.dsa_persistent_topk_native.loader import (
        _exclusive_build_lock,
    )

    lock = tmp_path / "extension.lock"
    first_entered = threading.Event()
    allow_first_exit = threading.Event()
    order: list[str] = []

    def first() -> None:
        with _exclusive_build_lock(lock):
            order.append("first-enter")
            first_entered.set()
            assert allow_first_exit.wait(timeout=5)
            order.append("first-exit")

    def second() -> None:
        assert first_entered.wait(timeout=5)
        with _exclusive_build_lock(lock):
            order.append("second-enter")

    first_thread = threading.Thread(target=first)
    second_thread = threading.Thread(target=second)
    first_thread.start()
    second_thread.start()
    assert first_entered.wait(timeout=5)
    time.sleep(0.05)
    assert order == ["first-enter"]
    allow_first_exit.set()
    first_thread.join(timeout=5)
    second_thread.join(timeout=5)
    assert not first_thread.is_alive()
    assert not second_thread.is_alive()
    assert order == ["first-enter", "first-exit", "second-enter"]


def test_native_corrected_cache_builds_once_and_reuses_marker(monkeypatch, tmp_path) -> None:
    from profiling.runners.attention.dsa_persistent_topk_native import loader

    fake_torch = SimpleNamespace(
        __version__="2.10.0+cu128",
        version=SimpleNamespace(cuda="12.8"),
    )
    state: dict[str, object | None] = {"op": None}
    build_count = 0
    load_count = 0

    monkeypatch.setattr(loader, "_cache_root", lambda: tmp_path / "cache")
    monkeypatch.setattr(loader, "_validate_runtime", lambda _torch: None)
    monkeypatch.setattr(loader, "_registered_op", lambda _torch: state["op"])

    def fake_build(_torch, *, build_dir, source_dir, extension_name):
        nonlocal build_count
        build_count += 1
        assert source_dir.is_dir()
        artifact = build_dir / f"{extension_name}.so"
        artifact.write_bytes(b"corrected native extension")
        state["op"] = object()
        return artifact

    def fake_load(_torch, artifact):
        nonlocal load_count
        load_count += 1
        assert artifact.read_bytes() == b"corrected native extension"
        state["op"] = object()
        return state["op"]

    monkeypatch.setattr(loader, "_build_library", fake_build)
    monkeypatch.setattr(loader, "_load_library", fake_load)

    first = loader.load_persistent_topk_op(fake_torch)
    assert first is state["op"]
    state["op"] = None  # Model a fresh worker loading the completed cache.
    second = loader.load_persistent_topk_op(fake_torch)
    assert second is state["op"]
    assert first is not second
    assert build_count == 1
    assert load_count == 1
    assert len(list((tmp_path / "cache").glob("*/complete.json"))) == 1


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"batch_size": 0}, "batch_size >= 1"),
        ({"next_n": 0}, "next_n > 0"),
        ({"next_n": -1}, "next_n > 0"),
        ({"context_len": -1}, "context_len must be >= 0"),
        (
            {"context_len": 0, "next_n": 2},
            "context_len must be >= next_n - 1",
        ),
        ({"max_model_len": 0}, "max_model_len must be > 0"),
        ({"context_len": 1048577}, "context_len must be <= max_model_len"),
        ({"logits_row_stride": 0}, "positive and >= max_model_len"),
        ({"logits_row_stride": 1048575}, "positive and >= max_model_len"),
        ({"logits_dtype": DType.BF16}, "logits_dtype=fp32"),
        ({"index_dtype": "int64"}, "index_dtype='int32'"),
        ({"context_mode": "mixed"}, "requires context_mode in"),
    ],
)
def test_rejects_unsupported_args_before_allocation(monkeypatch, overrides, match) -> None:
    from profiling.runners.attention import dsa_persistent_topk_decode as runner

    allocated = False

    def fail_if_allocated(*args, **kwargs):
        nonlocal allocated
        allocated = True
        raise AssertionError("operand allocation must not run")

    monkeypatch.setattr(runner, "_build_operands", fail_if_allocated)
    kwargs = dict(_BASE_SPEC)
    kwargs.update(overrides)
    with pytest.raises((TypeError, ValueError), match=match):
        runner.profile_dsa_persistent_topk_decode_torch(**kwargs)
    assert not allocated


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"batch_size": 0}, "batch_size >= 1"),
        ({"next_n": 0}, "next_n > 0"),
        ({"context_len": -1}, "context_len must be >= 0"),
        ({"max_model_len": 0}, "max_model_len must be > 0"),
        ({"logits_dtype": DType.BF16}, "logits_dtype=fp32"),
        ({"index_dtype": "int64"}, "index_dtype='int32'"),
        ({"context_mode": "mixed"}, "requires context_mode in"),
    ],
)
def test_native_rejects_unsupported_args_before_import_or_allocation(
    monkeypatch, overrides, match
) -> None:
    from profiling.runners.attention import dsa_persistent_topk_decode as runner

    reached_worker_path = False

    def fail_worker_path(*args, **kwargs):
        nonlocal reached_worker_path
        reached_worker_path = True
        raise AssertionError("native worker path must not run")

    monkeypatch.setattr(runner, "build_native_operands", fail_worker_path)
    monkeypatch.setattr(runner, "_load_native_op", fail_worker_path)
    kwargs = dict(_BASE_SPEC)
    kwargs.update(overrides)
    with pytest.raises((TypeError, ValueError), match=match):
        runner.profile_dsa_persistent_topk_decode_vllm_cuda(**kwargs)
    assert not reached_worker_path


def test_validate_accepts_ordinary_speculative_and_zero_context() -> None:
    from profiling.runners.attention.dsa_persistent_topk_decode import validate_args

    ordinary = validate_args(**(_BASE_SPEC | {"batch_size": 1, "context_len": 0, "next_n": 1}))
    speculative = validate_args(**_BASE_SPEC)
    assert ordinary[:3] == (1, 0, 1)
    assert speculative[:3] == (16, 8192, 2)


def test_path_choice_follows_compute_capability_not_gpu_name() -> None:
    from profiling.runners.attention.dsa_persistent_topk_decode import _uses_native_extension

    # Any sm_90 part runs the corrected extension (built for sm_90 only).
    assert _uses_native_extension(fake_cuda_torch((9, 0), "NVIDIA H100"))
    assert _uses_native_extension(fake_cuda_torch((9, 0), "NVIDIA H200"))
    # Everything else uses the image vLLM op, with the overflow tolerance.
    assert not _uses_native_extension(fake_cuda_torch((10, 0), "NVIDIA B200"))
    assert not _uses_native_extension(fake_cuda_torch((12, 0), "NVIDIA RTX PRO 6000"))


def test_large_batches_are_accepted() -> None:
    from profiling.runners.attention.dsa_persistent_topk_decode import validate_args

    assert validate_args(**(_BASE_SPEC | {"batch_size": 257}))[0] == 257
    assert validate_args(**(_BASE_SPEC | {"batch_size": 4096}))[0] == 4096


def test_operand_layout_and_rank_two_length_ramp() -> None:
    from profiling.runners.attention.dsa_persistent_topk_decode import _build_operands

    operands = _build_operands(
        torch,
        batch_size=3,
        context_len=5,
        next_n=2,
        max_model_len=8,
        top_k=4,
        logits_row_stride=11,
        device="cpu",
    )

    assert operands.logits_backing.shape == (6, 11)
    assert operands.logits_backing.stride() == (11, 1)
    assert operands.logits.shape == (6, 8)
    assert operands.logits.stride() == (11, 1)
    assert not operands.logits.is_contiguous()
    assert operands.logits.untyped_storage().data_ptr() == (
        operands.logits_backing.untyped_storage().data_ptr()
    )
    assert operands.lengths.shape == (3, 2)
    assert operands.lengths.tolist() == [[4, 5], [4, 5], [4, 5]]
    assert operands.flat_lengths.tolist() == [4, 5, 4, 5, 4, 5]
    assert operands.lengths.dtype is torch.int32
    assert operands.lengths.is_contiguous()
    assert operands.out.shape == (6, 4)
    assert operands.out.stride() == (4, 1)
    assert operands.out.dtype is torch.int32
    assert operands.valid_mask.shape == (6, 8)
    assert operands.long_row_indices.tolist() == [1, 3, 5]
    assert bool(torch.isfinite(operands.logits).all())
    assert bool(torch.any(operands.logits < 0))
    assert bool(torch.any(operands.logits > 0))
    assert operands.logits[0].unique().numel() == 8


def test_operand_layout_for_ordinary_and_fully_padded_rows() -> None:
    from profiling.runners.attention.dsa_persistent_topk_decode import _build_operands

    ordinary = _build_operands(
        torch,
        batch_size=2,
        context_len=7,
        next_n=1,
        max_model_len=8,
        top_k=4,
        logits_row_stride=8,
        device="cpu",
    )
    padded = _build_operands(
        torch,
        batch_size=2,
        context_len=0,
        next_n=1,
        max_model_len=8,
        top_k=4,
        logits_row_stride=8,
        device="cpu",
    )
    assert ordinary.lengths.tolist() == [[7], [7]]
    assert padded.lengths.tolist() == [[0], [0]]
    assert padded.long_row_indices.numel() == 0


def test_native_operand_layout_has_exact_workspace_without_composite_intermediates() -> None:
    from profiling.runners.attention.dsa_persistent_topk_decode import (
        WORKSPACE_BYTES,
        build_native_operands,
    )

    operands = build_native_operands(
        torch,
        batch_size=3,
        context_len=5,
        next_n=2,
        max_model_len=8,
        top_k=4,
        logits_row_stride=11,
        device="cpu",
    )
    assert operands.logits_backing.shape == (6, 11)
    assert operands.logits.shape == (6, 8)
    assert operands.logits.stride() == (11, 1)
    assert operands.lengths.shape == (3, 2)
    assert operands.lengths.tolist() == [[4, 5], [4, 5], [4, 5]]
    assert operands.flat_lengths.tolist() == [4, 5, 4, 5, 4, 5]
    assert operands.out.shape == (6, 4)
    assert operands.workspace.shape == (WORKSPACE_BYTES,)
    assert operands.workspace.dtype is torch.uint8
    assert operands.workspace.is_contiguous()
    assert not hasattr(operands, "valid_mask")
    assert not hasattr(operands, "natural_output")
    assert not hasattr(operands, "long_row_indices")


def test_vectorized_composite_matches_reference_and_preserves_inputs() -> None:
    from profiling.runners.attention.dsa_persistent_topk_decode import (
        _build_operands,
        _torch_composite,
    )

    operands = _build_operands(
        torch,
        batch_size=2,
        context_len=513,
        next_n=2,
        max_model_len=520,
        top_k=512,
        logits_row_stride=528,
        device="cpu",
    )
    logits_before = operands.logits_backing.clone()
    lengths_before = operands.lengths.clone()
    expected = torch.full_like(operands.out, -99)
    dsa_persistent_topk_decode_reference(
        operands.logits,
        operands.lengths,
        expected,
        top_k=512,
        max_seq_len=513,
    )
    out_ptr = operands.out.untyped_storage().data_ptr()

    actual = _torch_composite(operands)

    assert actual is operands.out
    assert actual.untyped_storage().data_ptr() == out_ptr
    assert torch.equal(actual, expected)
    assert actual[0].tolist() == list(range(512))
    assert all(0 <= index < 513 for index in actual[1].tolist())
    assert torch.equal(actual[0], actual[2])
    assert torch.equal(actual[1], actual[3])
    assert torch.equal(operands.logits_backing, logits_before)
    assert torch.equal(operands.lengths, lengths_before)


def test_uniform_random_rows_hold_seeded_independent_scores() -> None:
    """uniform_random must not fall back to the increasing template: the select's
    time follows the score distribution, so a silent fallback mis-times every row."""
    from profiling.runners.attention.dsa_persistent_topk_decode import (
        _build_operands,
        _torch_composite,
    )

    def build():
        return _build_operands(
            torch,
            batch_size=2,
            context_len=600,
            next_n=1,
            max_model_len=640,
            top_k=512,
            logits_row_stride=640,
            device="cpu",
            context_mode="uniform_random",
        )

    operands = build()
    logits = operands.logits_backing
    assert torch.equal(logits, build().logits_backing)
    assert not torch.equal(logits[0], logits[1])
    assert not torch.equal(logits[0].sort().values, logits[0])
    expected = torch.full_like(operands.out, -99)
    dsa_persistent_topk_decode_reference(
        operands.logits, operands.lengths, expected, top_k=512, max_seq_len=600
    )
    actual = _torch_composite(operands)
    assert torch.equal(actual.sort(dim=1).values, expected.sort(dim=1).values)


def test_uniform_measured_rows_follow_the_measured_score_quantiles() -> None:
    """uniform_measured draws i.i.d. scores from the measured inverse CDF: seeded,
    independent across rows, and with the table's quantiles (including the
    chunked fill past _MEASURED_FILL_ROWS rows)."""
    import numpy

    from profiling.runners.attention import dsa_persistent_topk_decode as runner

    def build():
        return runner._build_operands(
            torch,
            batch_size=runner._MEASURED_FILL_ROWS + 3,
            context_len=4000,
            next_n=1,
            max_model_len=4096,
            top_k=512,
            logits_row_stride=4096,
            device="cpu",
            context_mode="uniform_measured",
        )

    operands = build()
    logits = operands.logits_backing
    assert torch.equal(logits, build().logits_backing)
    assert not torch.equal(logits[0], logits[1])
    assert not torch.equal(logits[-1], logits[0])
    p = torch.tensor(runner._MEASURED_SCORE_PROBABILITIES)
    q = torch.tensor(runner._MEASURED_SCORE_QUANTILES)
    assert bool((p[1:] > p[:-1]).all()) and bool((q[1:] >= q[:-1]).all())
    assert float(logits.min()) >= float(q[0]) and float(logits.max()) <= float(q[-1])
    for prob in (0.1, 0.5, 0.9, 0.99):
        want = float(numpy.interp(prob, p.numpy(), q.numpy()))
        got = float(torch.quantile(logits[:, :4096].flatten()[: 1 << 20], prob))
        assert abs(got - want) < 0.02 * (float(q[-1]) - float(q[0]))
    expected = torch.full_like(operands.out, -99)
    dsa_persistent_topk_decode_reference(
        operands.logits, operands.lengths, expected, top_k=512, max_seq_len=4000
    )
    actual = runner._torch_composite(operands)
    assert torch.equal(actual.sort(dim=1).values, expected.sort(dim=1).values)


def test_semantic_validation_accepts_reference_equivalent_operands() -> None:
    from profiling.runners.attention.dsa_persistent_topk_decode import (
        _build_operands,
        _validate_semantics,
    )

    operands = _build_operands(
        torch,
        batch_size=2,
        context_len=513,
        next_n=2,
        max_model_len=520,
        top_k=512,
        logits_row_stride=528,
        device="cpu",
    )
    _validate_semantics(torch, operands, top_k=512, max_seq_len=513)


def test_composite_short_rows_use_local_indices_and_minus_one() -> None:
    from profiling.runners.attention.dsa_persistent_topk_decode import (
        _build_operands,
        _torch_composite,
    )

    operands = _build_operands(
        torch,
        batch_size=1,
        context_len=3,
        next_n=2,
        max_model_len=8,
        top_k=4,
        logits_row_stride=8,
        device="cpu",
    )
    actual = _torch_composite(operands)
    assert actual.tolist() == [[0, 1, -1, -1], [0, 1, 2, -1]]


def test_composite_long_rows_select_local_top_values() -> None:
    from profiling.runners.attention.dsa_persistent_topk_decode import (
        _build_operands,
        _torch_composite,
    )

    operands = _build_operands(
        torch,
        batch_size=1,
        context_len=7,
        next_n=1,
        max_model_len=8,
        top_k=3,
        logits_row_stride=8,
        device="cpu",
    )
    operands.logits[0, :7].copy_(torch.tensor([-2.0, 7.0, 1.0, 6.0, -3.0, 5.0, 4.0]))
    actual = _torch_composite(operands)
    assert actual[0].tolist() == [1, 3, 5]
    assert operands.logits[0, actual[0].long()].tolist() == [7.0, 6.0, 5.0]


def test_both_backends_accept_every_kernel_top_k() -> None:
    from profiling.runners.attention import dsa_persistent_topk_decode as runner

    # GLM-5.3-Flash kpool: 2048 pools of an 8192-token request, token-wide rows.
    kpool = _BASE_SPEC | {"context_len": 2048, "max_model_len": 8192, "top_k": 512}
    kpool["logits_row_stride"] = 8192
    assert runner.validate_args(**kpool)[4] == 512
    assert runner.validate_args(**(kpool | {"top_k": 1024}))[4] == 1024
    for profile in (
        runner.profile_dsa_persistent_topk_decode_torch,
        runner.profile_dsa_persistent_topk_decode_vllm_cuda,
    ):
        with pytest.raises(ProfilerNotImplemented, match=r"top_k in \[512, 1024, 2048\], got 256"):
            profile(**(kpool | {"top_k": 256}))


def test_overflow_exemption_follows_the_path_each_row_takes() -> None:
    from profiling.runners.attention.dsa_persistent_topk_decode import (
        _medium_overflow_explains,
    )

    # The stride-524288 linspace template crowds a short prefix into a few
    # coarse bins, overflowing whichever buffered path the row takes.
    template = torch.linspace(-1.0, 1.0, 524288)
    top_k = 512
    for length, kept_start, rows_that_buffer, rows_that_do_not in (
        (65536, 52000, 33, 1),  # FilteredTopK long path vs cooperative radix
        (16384, 1000, 4, 64),  # medium histogram_256_topk vs FilteredTopK short
        (8192, 7168, 4, None),  # decode path (<=32 rows)
        (8192, 7168, 64, None),  # FilteredTopK short path (>32 rows)
    ):
        row = template[:length]
        expected = row[torch.arange(length - top_k, length)]
        kept = torch.arange(kept_start, kept_start + top_k)
        assert _medium_overflow_explains(torch, row, kept, expected, num_rows=rows_that_buffer)
        if rows_that_do_not is not None:
            assert not _medium_overflow_explains(
                torch, row, kept, expected, num_rows=rows_that_do_not
            )
        # A selection below the threshold bin (index 0 is -1.0) is not an overflow.
        below = torch.cat([torch.arange(1), kept[1:]])
        assert not _medium_overflow_explains(torch, row, below, expected, num_rows=rows_that_buffer)
    # A spread-out row fills no buffer, so a wrong selection stays a failure.
    spread = torch.linspace(-1.0, 1.0, 8192)
    spread_expected = spread[torch.arange(8192 - top_k, 8192)]
    kept = torch.arange(7168, 7168 + top_k)
    assert not _medium_overflow_explains(torch, spread, kept, spread_expected, num_rows=4)


def test_logical_bytes_accounts_only_valid_prefixes_lengths_and_output() -> None:
    from profiling.runners.attention.dsa_persistent_topk_decode import logical_bytes

    # B=3, next_n=2 yields lengths [4, 5] for each request.
    assert logical_bytes(batch_size=3, context_len=5, next_n=2, top_k=4) == (
        4 * 3 * (4 + 5) + 4 * 6 + 4 * 6 * 4
    )
    assert logical_bytes(batch_size=2, context_len=0, next_n=1, top_k=4) == (4 * 2 + 4 * 2 * 4)
    with pytest.raises(ValueError, match="batch_size must be > 0"):
        logical_bytes(batch_size=0, context_len=5, next_n=2, top_k=4)
    with pytest.raises(ValueError, match="context_len must be >= next_n - 1"):
        logical_bytes(batch_size=1, context_len=0, next_n=2, top_k=4)


def test_ragged_requests_keep_the_longest_context_and_the_fill() -> None:
    from profiling.runners.attention import dsa_persistent_topk_decode as runner

    for shape, longest_at in (("power", -1), ("exp", 0), ("one_long", 0)):
        mode = f"ragged_measured_{shape}_fill25"
        lengths = runner.request_context_lens(64, 32768, 4, mode)
        assert len(lengths) == 64 and min(lengths) >= 4
        assert max(lengths) == lengths[longest_at] == 32768
        assert sum(lengths) == pytest.approx(0.25 * 64 * 32768, rel=0.01)
        assert runner.logical_bytes(
            batch_size=64, context_len=32768, next_n=4, top_k=512, context_mode=mode
        ) == (4 * sum(4 * n - 6 for n in lengths) + 4 * 256 + 4 * 256 * 512)
    operands = runner._build_common_operands(
        torch,
        batch_size=3,
        context_len=20,
        next_n=2,
        max_model_len=32,
        top_k=4,
        logits_row_stride=32,
        context_mode="ragged_measured_exp_fill50",
        device="cpu",
    )
    last = runner.request_context_lens(3, 20, 2, "ragged_measured_exp_fill50")
    assert operands[2].tolist() == [[n - 1, n] for n in last]


def test_profile_uses_cuda_event_total_and_returns_compute_metrics(monkeypatch) -> None:
    from profiling.runners.attention import dsa_persistent_topk_decode as runner

    operands = runner._build_operands(
        torch,
        batch_size=1,
        context_len=3,
        next_n=1,
        max_model_len=8,
        top_k=4,
        logits_row_stride=8,
        device="cpu",
    )
    monkeypatch.setattr(runner, "_build_operands", lambda *args, **kwargs: operands)
    monkeypatch.setattr(runner, "_validate_semantics", lambda *args, **kwargs: None)

    calls = []

    def fake_cuda_event(kernel, *, warmup):
        calls.append(("timer", warmup, kernel()))
        return 0.5

    def fake_energy(kernel, *, warmup, per_iter_time_ms):
        calls.append(("energy", warmup, per_iter_time_ms, kernel()))
        return 0.25

    monkeypatch.setattr(runner.Timer, "cuda_event", fake_cuda_event)
    monkeypatch.setattr(runner.Energy, "perf", fake_energy)

    metrics = runner.profile_dsa_persistent_topk_decode_torch(
        **(
            _BASE_SPEC
            | {
                "batch_size": 1,
                "context_len": 3,
                "next_n": 1,
            }
        )
    )

    assert calls[0][:2] == ("timer", 5)
    assert calls[0][2] is operands.out
    assert calls[1][:3] == ("energy", 5, 0.5)
    assert calls[1][3] is operands.out
    assert metrics.time_ms == 0.5
    assert metrics.energy_j == 0.25
    assert metrics.tflops == 0.0
    assert metrics.memory_bandwidth_gbps > 0


def test_profile_translates_runtime_failure(monkeypatch) -> None:
    from profiling.runners.attention import dsa_persistent_topk_decode as runner

    monkeypatch.setattr(runner, "_validate_semantics", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        runner,
        "_build_operands",
        lambda *args, **kwargs: SimpleNamespace(),
    )
    monkeypatch.setattr(
        runner.Timer,
        "cuda_event",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("synthetic failure")),
    )
    with pytest.raises(KernelLaunchFailed, match="synthetic failure"):
        runner.profile_dsa_persistent_topk_decode_torch(**_BASE_SPEC)


def test_native_call_forwards_exact_operands_and_metadata() -> None:
    from profiling.runners.attention.dsa_persistent_topk_decode import (
        build_native_operands,
        native_call,
    )

    operands = build_native_operands(
        torch,
        batch_size=2,
        context_len=7,
        next_n=2,
        max_model_len=8,
        top_k=4,
        logits_row_stride=8,
        device="cpu",
    )
    calls = []

    def fake_op(*args):
        calls.append(args)
        return None

    returned = native_call(fake_op, operands, top_k=4, max_seq_len=7)
    assert returned is None
    assert calls == [
        (
            operands.logits,
            operands.lengths,
            operands.out,
            operands.workspace,
            4,
            7,
        )
    ]


def test_native_semantic_validation_matches_reference_and_preserves_storage() -> None:
    from profiling.runners.attention.dsa_persistent_topk_decode import (
        build_native_operands,
        validate_native_semantics,
    )

    operands = build_native_operands(
        torch,
        batch_size=2,
        context_len=513,
        next_n=2,
        max_model_len=520,
        top_k=512,
        logits_row_stride=528,
        device="cpu",
    )

    def reference_op(logits, lengths, out, workspace, top_k, max_seq_len):
        assert workspace is operands.workspace
        dsa_persistent_topk_decode_reference(
            logits,
            lengths,
            out,
            top_k=top_k,
            max_seq_len=max_seq_len,
        )
        return None

    validate_native_semantics(
        torch,
        reference_op,
        operands,
        top_k=512,
        max_seq_len=513,
    )


def test_native_semantic_validation_accepts_ties_and_rejects_lower_values() -> None:
    """Any top_k among scores tied at the k-th is valid; a lower score is not."""
    from profiling.runners.attention.dsa_persistent_topk_decode import (
        build_native_operands,
        validate_native_semantics,
    )

    operands = build_native_operands(
        torch,
        batch_size=1,
        context_len=600,
        next_n=1,
        max_model_len=600,
        top_k=512,
        logits_row_stride=600,
        device="cpu",
    )
    # 510 scores above 88.0 (positions 90..599), then three tied at 88.0
    # (positions 87, 88, 89) for the last two slots.
    scores = torch.arange(600, dtype=torch.float32)
    scores[87] = scores[89] = 88.0
    operands.logits_backing[0].copy_(scores)
    top = list(range(90, 600))

    def returning(picks):
        def op(logits, lengths, out, workspace, top_k, max_seq_len):
            out[0] = torch.tensor(picks, dtype=out.dtype)

        return op

    for tied in ((87, 88), (88, 89), (87, 89)):
        validate_native_semantics(
            torch, returning(top + list(tied)), operands, top_k=512, max_seq_len=600
        )
    with pytest.raises(RuntimeError, match="long-row reference values"):
        validate_native_semantics(
            torch, returning(top + [88, 0]), operands, top_k=512, max_seq_len=600
        )


@pytest.mark.parametrize(
    ("exception_name", "expected_type"),
    [
        ("NativeExtensionUnsupported", ProfilerNotImplemented),
        ("NativeExtensionBuildError", KernelLaunchFailed),
        ("NativeExtensionLoadError", KernelLaunchFailed),
    ],
)
def test_native_loader_failures_translate_to_typed_profiler_errors(
    monkeypatch, exception_name, expected_type
) -> None:
    from profiling.runners.attention import dsa_persistent_topk_decode as runner
    from profiling.runners.attention import dsa_persistent_topk_native as native

    exception_type = getattr(native, exception_name)

    def fail(_torch):
        raise exception_type("synthetic native failure")

    monkeypatch.setattr(native, "load_persistent_topk_op", fail)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _device: (9, 0))
    with pytest.raises(expected_type, match="synthetic native failure"):
        runner._load_native_op(torch)


@pytest.mark.parametrize("next_n", [1, 6])
def test_native_profile_times_only_complete_op_and_returns_metrics(monkeypatch, next_n) -> None:
    from profiling.runners.attention import dsa_persistent_topk_decode as runner

    operands = runner.build_native_operands(
        torch,
        batch_size=1,
        context_len=7,
        next_n=next_n,
        max_model_len=8,
        top_k=4,
        logits_row_stride=8,
        device="cpu",
    )
    events = []

    def fake_op(*args):
        events.append(("op", args))
        return None

    monkeypatch.setattr(runner, "_uses_native_extension", lambda _torch: True)
    monkeypatch.setattr(runner, "_load_native_op", lambda _torch: fake_op)
    monkeypatch.setattr(runner, "build_native_operands", lambda *args, **kwargs: operands)
    monkeypatch.setattr(runner, "validate_native_semantics", lambda *args, **kwargs: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: events.append(("sync",)))

    def fake_cupti(kernel, *, warmup):
        events.append(("timer", warmup))
        assert kernel() is None
        return 0.25

    def fake_energy(kernel, *, warmup, per_iter_time_ms):
        events.append(("energy", warmup, per_iter_time_ms))
        assert kernel() is None
        return 0.125

    monkeypatch.setattr(runner.Timer, "cupti", fake_cupti)
    monkeypatch.setattr(runner.Energy, "perf", fake_energy)
    metrics = runner.profile_dsa_persistent_topk_decode_vllm_cuda(
        **(_BASE_SPEC | {"batch_size": 1, "context_len": 7, "next_n": next_n})
    )

    assert [event[0] for event in events] == ["sync", "timer", "op", "energy", "op"]
    assert all(event[1][0] is operands.logits for event in events if event[0] == "op")
    assert metrics.time_ms == 0.25
    assert metrics.energy_j == 0.125
    assert metrics.tflops == 0.0
    assert metrics.memory_bandwidth_gbps > 0


def test_native_profile_translates_op_runtime_failure(monkeypatch) -> None:
    from profiling.runners.attention import dsa_persistent_topk_decode as runner

    operands = runner.build_native_operands(
        torch,
        batch_size=1,
        context_len=3,
        next_n=1,
        max_model_len=8,
        top_k=4,
        logits_row_stride=8,
        device="cpu",
    )

    def fail_op(*args):
        raise RuntimeError("synthetic pinned op failure")

    monkeypatch.setattr(runner, "_uses_native_extension", lambda _torch: True)
    monkeypatch.setattr(runner, "_load_native_op", lambda _torch: fail_op)
    monkeypatch.setattr(runner, "build_native_operands", lambda *args, **kwargs: operands)
    monkeypatch.setattr(runner, "validate_native_semantics", lambda *args, **kwargs: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(runner.Timer, "cupti", lambda kernel, **kwargs: kernel())
    with pytest.raises(KernelLaunchFailed, match="synthetic pinned op failure"):
        runner.profile_dsa_persistent_topk_decode_vllm_cuda(
            **(_BASE_SPEC | {"batch_size": 1, "context_len": 3, "next_n": 1})
        )


@pytest.mark.parametrize(
    ("function_name", "expected_max_seq_len"),
    [
        ("profile_dsa_persistent_topk_decode_vllm_cuda", 7),
        ("profile_dsa_persistent_topk_decode_vllm_cuda_graph", 4096),
    ],
)
def test_graph_backend_passes_capture_time_max_seq_len(
    monkeypatch, function_name, expected_max_seq_len
) -> None:
    from profiling.runners.attention import dsa_persistent_topk_decode as runner

    spec = find_kernel_profiler_spec(KIND, "vllm_cuda_graph")
    assert spec.subprocess_env == "vllm_env"
    assert spec.runner_ref.module_name == "profiling.runners.attention.dsa_persistent_topk_decode"
    assert spec.runner_ref.function_name == "profile_dsa_persistent_topk_decode_vllm_cuda_graph"

    operands = runner.build_native_operands(
        torch,
        batch_size=1,
        context_len=7,
        next_n=1,
        max_model_len=8,
        top_k=4,
        logits_row_stride=8,
        device="cpu",
    )
    seen = []
    monkeypatch.setattr(runner, "_uses_native_extension", lambda _torch: True)
    monkeypatch.setattr(runner, "_load_native_op", lambda _torch: lambda *a: seen.append(a[5]))
    monkeypatch.setattr(runner, "build_native_operands", lambda *args, **kwargs: operands)
    monkeypatch.setattr(runner, "validate_native_semantics", lambda *args, **kwargs: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(runner.Timer, "cupti", lambda kernel, **kwargs: (kernel(), 0.25)[1])
    monkeypatch.setattr(runner.Energy, "perf", lambda kernel, **kwargs: 0.0)
    getattr(runner, function_name)(
        **(
            _BASE_SPEC
            | {
                "batch_size": 1,
                "context_len": 7,
                "next_n": 1,
                "max_model_len": 4096,
                "logits_row_stride": 4096,
            }
        )
    )
    assert seen and set(seen) == {expected_max_seq_len}
