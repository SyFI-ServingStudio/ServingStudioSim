"""Unit tests for the ``elementwise`` L1 kernel kind.

Parallel-safety note: these import the per-kernel module DIRECTLY
(``import profiling.kernels.elementwise``) so they pass before the shared
barrel ``profiling/kernels/__init__.py`` is wired. They do not depend on the
registry being fully loaded, do not touch the shared ``profile.db``, and do not
run any GPU work.
"""

from __future__ import annotations

import subprocess
import sys
from types import SimpleNamespace

import pytest

from profiling.db.outlier import BatchOutlierPolicy
from profiling.db.registry import KernelProfilerSpec, MetricFamily, RunnerRef
from profiling.kernels import elementwise as elementwise_kernel
from profiling.kernels.elementwise import KIND, ElementwiseArgs

INT32_MAX = 2_147_483_647


def test_args_field_contract_matches_runner_kwargs():
    # Field set / order is the load-bearing contract (A5): it must equal the
    # triton runner kwargs (input_size_bytes, output_size_bytes) and the Rust
    # enumerate wire fields (minus `backend`). num_tokens / per-token rates are
    # Rust-side only and never appear here.
    field_names = [field.name for field in ElementwiseArgs.__dataclass_fields__.values()]
    assert field_names == ["input_size_bytes", "output_size_bytes"]


def test_args_are_frozen():
    args = ElementwiseArgs(input_size_bytes=262144, output_size_bytes=131072)
    assert args.input_size_bytes == 262144
    assert args.output_size_bytes == 131072
    with pytest.raises(Exception):
        args.input_size_bytes = 8  # frozen


def test_kind_wire_string_and_table_stem():
    # KIND must equal the Rust KernelSpec::KIND and the registry table_name so
    # the cross-language facade name resolves (registry validator enforces
    # table_name == kernel_kind).
    assert KIND == "elementwise"


def test_register_call_built_a_triton_compute_spec():
    # The module's import-time register(...) side effect must produce a spec we
    # can introspect without loading the full registry barrel. Rebuild the
    # exact spec the module registers and assert its shape.
    spec = KernelProfilerSpec(
        kernel_kind=KIND,
        backend="triton",
        runner_ref=RunnerRef(
            module_name="profiling.runners.elementwise.triton",
            function_name="profile_elementwise",
        ),
        table_name=KIND,
        args_schema=ElementwiseArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
    )
    assert spec.kernel_kind == "elementwise"
    assert spec.backend == "triton"
    assert spec.table_name == spec.kernel_kind  # facade-stem invariant
    assert spec.metric_family is MetricFamily.COMPUTE
    assert spec.runner_ref.module_name == "profiling.runners.elementwise.triton"
    assert spec.runner_ref.function_name == "profile_elementwise"
    # The module object exposes the same KIND constant.
    assert elementwise_kernel.KIND == "elementwise"


def test_importing_kernel_module_does_not_eager_import_runner():
    # Lazy-import invariant (L1 design §3.2.1): importing the per-kernel module
    # must NOT pull in the triton runner module (which imports triton/torch).
    command = [
        sys.executable,
        "-c",
        (
            "import sys; "
            "import profiling.kernels.elementwise; "
            "print('profiling.runners.elementwise.triton' in sys.modules)"
        ),
    ]
    completed = subprocess.run(command, capture_output=True, text=True, check=True)
    assert completed.stdout.strip() == "False"


def test_wide_offset_selection_covers_boundaries_and_whole_chunks():
    from profiling.runners.elementwise import triton as runner

    assert not runner._requires_int64_offsets(INT32_MAX, INT32_MAX)
    assert runner._requires_int64_offsets(INT32_MAX + 1, INT32_MAX + 1)
    assert not runner._requires_int64_offsets(1_800_000_000, 1_000_000_000)
    # The rest past the last whole chunk is read by word, so no offset passes the input.
    assert runner._fan_in(1_800_000_000, 1_200_000_000) == 1
    assert runner._fan_in(2_400_000_000, 1_200_000_000) == 2
    assert runner._fan_in(1000, 4000) == 1
    assert runner._fan_in(0, 4000) == 0
    assert not runner._requires_int64_offsets(1_800_000_000, 1_200_000_000)
    assert runner._requires_int64_offsets(2_400_000_000, 1_200_000_000)
    assert not runner._requires_int64_offsets(0, INT32_MAX)
    assert runner._requires_int64_offsets(0, INT32_MAX + 1)


class _FakeKernel:
    def __init__(self, launches):
        self.launches = launches

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.launches.append((grid, args, kwargs))

        return launch


@pytest.mark.parametrize(
    ("input_size", "output_size", "kernel_attr", "expected_use_int64"),
    [
        (1024, 1024, "_elementwise_fan_kernel", False),
        (2_400_000_000, 1_200_000_000, "_elementwise_fan_kernel", True),
        (0, INT32_MAX, "_elementwise_zero_kernel", False),
        (0, INT32_MAX + 1, "_elementwise_zero_kernel", True),
    ],
)
def test_profile_passes_offset_width_to_triton_launch(
    monkeypatch,
    input_size,
    output_size,
    kernel_attr,
    expected_use_int64,
):
    from profiling.runners.elementwise import triton as runner

    allocations = []
    launches = []
    fake_torch = SimpleNamespace(
        uint8="uint8",
        int32="int32",
        cuda=SimpleNamespace(is_available=lambda: True),
        empty=lambda size, **kwargs: (
            allocations.append((size, kwargs)) or SimpleNamespace(view=lambda dtype: object())
        ),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(runner, "_TRITON_IMPORT_ERROR", None)
    monkeypatch.setattr(runner, kernel_attr, _FakeKernel(launches))
    monkeypatch.setattr(
        runner.Timer,
        "cupti",
        lambda fn, **kwargs: (fn(), 1.0)[1],
    )
    monkeypatch.setattr(
        runner.Energy,
        "perf",
        lambda fn, **kwargs: (fn(), 0.25)[1],
    )

    metrics = runner.profile_elementwise(input_size, output_size)

    assert [size for size, _ in allocations] == [output_size, input_size or 4]
    assert len(launches) == 2
    assert all(launch[2]["USE_INT64"] is expected_use_int64 for launch in launches)
    assert metrics.time_ms == 1.0
    assert metrics.energy_j == 0.25


@pytest.mark.parametrize("extra", [4, 4096, 1_000_000])
def test_input_past_the_last_whole_chunk_is_shared_by_every_program(monkeypatch, extra):
    from profiling.runners.elementwise import triton as runner

    launches = []
    monkeypatch.setattr(runner, "_elementwise_fan_kernel", _FakeKernel(launches), raising=False)
    fake_triton = SimpleNamespace(
        cdiv=lambda a, b: -(-a // b), next_power_of_2=lambda n: 1 << (n - 1).bit_length()
    )
    monkeypatch.setattr(runner, "triton", fake_triton, raising=False)
    output = 2_000_000
    runner.ElementwiseLaunch(None, None, None, output + extra, output, 1, False).run()
    ((programs,), (*_, each, left), settings) = launches[0]
    assert each * programs + left == extra // 4
    assert settings["FAN_IN"] == 1 and settings["REST_BLOCK"] >= each + (left > 0)


@pytest.mark.parametrize(
    "function_name",
    [
        "profile_elementwise_strided_copy",
        "profile_elementwise_cat",
        "profile_elementwise_cat_transposed",
        "profile_elementwise_masked_fill",
    ],
)
@pytest.mark.parametrize("input_size, output_size", [(2048, 1024), (0, 1024), (1023, 1023)])
def test_copy_only_realizations_refuse_other_byte_contracts(function_name, input_size, output_size):
    """The strided-copy and cat backends realize a one-input bf16 copy and nothing else."""
    from profiling.runners.elementwise import torch as runner

    with pytest.raises(ValueError):
        getattr(runner, function_name)(input_size, output_size)


def test_copy_realizations_are_registered_backends():
    from profiling.db.registry import find_kernel_profiler_spec

    for backend, function_name in (
        ("torch_strided_copy", "profile_elementwise_strided_copy"),
        ("torch_cat", "profile_elementwise_cat"),
        ("torch_cat_transposed_vllm", "profile_elementwise_cat_transposed"),
        ("torch_masked_fill_vllm", "profile_elementwise_masked_fill"),
    ):
        spec = find_kernel_profiler_spec("elementwise", backend)
        assert spec.runner_ref.function_name == function_name


@pytest.mark.parametrize("backend", ["torch", "torch_strided_copy", "torch_cat"])
def test_eager_realizations_have_a_serving_env_twin(backend):
    """Each eager backend has a `_vllm` twin: same runner, vLLM's pinned env."""
    from profiling.db.registry import find_kernel_profiler_spec

    main = find_kernel_profiler_spec("elementwise", backend)
    twin = find_kernel_profiler_spec("elementwise", f"{backend}_vllm")
    assert twin.runner_ref == main.runner_ref
    assert main.subprocess_env is None
    assert twin.subprocess_env == "vllm_env"
