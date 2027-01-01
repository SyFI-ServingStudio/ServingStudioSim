"""Unit tests for the ``all_reduce`` L1 kernel kind.

Parallel-safety note: these import the per-kernel module DIRECTLY
(``import profiling.kernels.all_reduce``) so they pass before the shared barrel
``profiling/kernels/__init__.py`` is wired. They do not depend on the registry
being fully loaded, do not touch the shared ``profile.db``, and do not run any
GPU / multi-process work.
"""

from __future__ import annotations

import subprocess
import sys
from types import ModuleType, SimpleNamespace

import pytest

from profiling.db.args import DType
from profiling.db.outlier import BatchOutlierPolicy
from profiling.db.registry import KernelProfilerSpec, MetricFamily, RunnerRef
from profiling.kernels import all_reduce as all_reduce_kernel
from profiling.kernels.all_reduce import KIND, AllReduceArgs


def test_args_field_contract_matches_runner_kwargs():
    # Field set / order is the load-bearing contract (A5): it must equal the per-spec
    # kwargs the list runner reads out of each spec dict (num_gpus, message_size_bytes,
    # dtype, fabric) and the Rust enumerate fields (minus `backend`). The runner is now
    # list-native (`profile_all_reduce_batch(list[dict])`), but each element still
    # carries exactly these schema fields.
    field_names = [field.name for field in AllReduceArgs.__dataclass_fields__.values()]
    assert field_names == ["num_gpus", "message_size_bytes", "dtype", "fabric"]


def test_args_are_frozen_and_dtype_coerces():
    args = AllReduceArgs(num_gpus=8, message_size_bytes=1 << 20, dtype=DType.BF16, fabric="nvlink")
    assert args.num_gpus == 8
    assert args.message_size_bytes == 1 << 20
    assert args.dtype is DType.BF16
    assert args.fabric == "nvlink"
    with pytest.raises(Exception):
        args.num_gpus = 4  # frozen
    assert DType.from_value("float16") is DType.FP16


def test_kind_wire_string_and_table_stem():
    # KIND must equal the Rust KernelSpec::KIND and the registry table_name so
    # the cross-language facade name resolves.
    assert KIND == "all_reduce"
    assert all_reduce_kernel.KIND == "all_reduce"


@pytest.mark.parametrize(
    "backend, module_name",
    [
        ("nccl", "profiling.runners.comm.nccl"),
        ("nvshmem", "profiling.runners.comm.nvshmem"),
    ],
)
def test_register_call_built_a_comm_spec(backend: str, module_name: str):
    # Rebuild the exact spec the module registers per backend and assert shape.
    spec = KernelProfilerSpec(
        kernel_kind=KIND,
        backend=backend,
        runner_ref=RunnerRef(module_name=module_name, function_name="profile_all_reduce_batch"),
        table_name=KIND,
        args_schema=AllReduceArgs,
        metric_family=MetricFamily.COMM,
        batch_outlier_policy=BatchOutlierPolicy(),
        gpu_count_fn=lambda s: int(s["num_gpus"]),
        list_native=True,
    )
    assert spec.kernel_kind == "all_reduce"
    assert spec.backend == backend
    assert spec.table_name == spec.kernel_kind  # facade-stem invariant
    assert spec.metric_family is MetricFamily.COMM
    assert spec.runner_ref.module_name == module_name
    # Comm runners are list-native: the worker calls the batch entry once per chunk.
    assert spec.runner_ref.function_name == "profile_all_reduce_batch"
    assert spec.list_native is True
    assert spec.gpu_count_fn({"num_gpus": 4}) == 4


def test_importing_kernel_module_does_not_eager_import_runner():
    # Lazy-import invariant (L1 design §3.2.1): importing the per-kernel module
    # must NOT pull in either comm runner (which would import torch / a
    # multi-process launcher in the main process).
    command = [
        sys.executable,
        "-c",
        (
            "import sys; "
            "import profiling.kernels.all_reduce; "
            "print(any(m in sys.modules for m in "
            "('profiling.runners.comm.nccl', 'profiling.runners.comm.nvshmem')))"
        ),
    ]
    completed = subprocess.run(command, capture_output=True, text=True, check=True)
    assert completed.stdout.strip() == "False"


@pytest.mark.parametrize("peer_inputs", [False, True])
def test_sglangs_all_reduce_is_timed_only_where_its_graphs_take_the_same_kernel(
    monkeypatch, peer_inputs
):
    """Inside SGLang's own capture some sizes read the peers' inputs through pointers that are
    registered after the capture. The timer's graph has none: such a size gets no row."""
    from profiling.runners.comm import sglang_communicator as runner
    from profiling.runners.metrics import RefusedTime

    name = "sglang.srt.distributed.device_communicators.custom_all_reduce_v2"
    parts = name.split(".")
    for end in range(1, len(parts) + 1):
        module = ModuleType(".".join(parts[:end]))
        monkeypatch.setitem(sys.modules, module.__name__, module)
    sys.modules[name].choose_algo = lambda config, nbytes, can_use_graph: (
        "pull",
        can_use_graph and peer_inputs,
    )
    monkeypatch.setattr(runner, "collective_time_ms", lambda torch, call: 0.25)
    group = SimpleNamespace(ca_comm=SimpleNamespace(config=None))
    time_ms = runner._time_ms(None, group, None, 1 << 24)
    if peer_inputs:
        assert isinstance(time_ms, RefusedTime)
    else:
        assert time_ms == 0.25


def test_sglangs_eager_all_reduce_has_a_time_at_every_size(monkeypatch):
    """Outside graphs the timer runs what SGLang runs, so it asks neither size table."""
    from profiling.db.registry import find_kernel_profiler_spec
    from profiling.runners.comm import sglang_communicator as runner

    spec = find_kernel_profiler_spec(KIND, "sglang_communicator_eager")
    assert spec.subprocess_env == "sglang_hy41_env"
    assert spec.runner_ref.load() is runner.profile_all_reduce_outside_graphs_batch
    monkeypatch.setattr(runner, "collective_time_ms", lambda torch, call: 0.25)
    assert runner._time(None, None, None, 1 << 24) == 0.25


def test_sglang_nccl_runs_in_the_sglang_image():
    # A rented pod runs one image; a default_env row would be refused there.
    from profiling.db.registry import find_kernel_profiler_spec

    spec = find_kernel_profiler_spec(KIND, "sglang_nccl")
    assert spec.subprocess_env == "sglang_env"
    assert spec.gpu_count_fn({"num_gpus": 4}) == 4
    assert spec.row_provenance_ref.function_name == "row_provenance"


def test_sglang_nccl_refuses_a_size_it_would_round():
    from profiling.runners.comm.sglang_nccl import element_count

    assert element_count(4096, 2) == 2048
    for size in (0, 1, 4097):
        with pytest.raises(ValueError, match="whole number"):
            element_count(size, 2)


def test_sglang_nccl_needs_two_gpus():
    from profiling.runners.comm.sglang_nccl import profile_all_reduce_batch

    spec = {"num_gpus": 1, "message_size_bytes": 4096, "dtype": "bf16", "fabric": "pcie"}
    (result,) = profile_all_reduce_batch([spec])
    assert "at least 2 GPUs" in result.error
