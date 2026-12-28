"""``all_gather`` / ``reduce_scatter`` registrations (NCCL, training collectives).

Catches a schema that drifts from the Rust payload contract
(``simulator/engine/src/timing/kernels/{all_gather,reduce_scatter}.rs`` emit exactly
``num_gpus, message_size_bytes, dtype, fabric``): a renamed or reordered field
would make every simulator lookup miss its rows. Also catches a registry row
whose runner entry does not exist in ``profiling.runners.comm.nccl``.
No GPU, no DB.
"""

from __future__ import annotations

import dataclasses
import importlib

import pytest

from profiling.db.registry import MetricFamily, iter_kernel_profiler_specs

RUST_PAYLOAD_FIELDS = ["num_gpus", "message_size_bytes", "dtype", "fabric"]


@pytest.mark.parametrize("kind", ["all_gather", "reduce_scatter"])
def test_nccl_row_matches_rust_payload_and_has_a_runner(kind: str) -> None:
    specs = [spec for spec in iter_kernel_profiler_specs() if spec.kernel_kind == kind]
    assert [spec.backend for spec in specs] == ["nccl"]
    spec = specs[0]
    assert [field.name for field in dataclasses.fields(spec.args_schema)] == RUST_PAYLOAD_FIELDS
    assert spec.metric_family is MetricFamily.COMM
    assert spec.list_native is True
    assert spec.gpu_count_fn({"num_gpus": 8}) == 8
    runner_module = importlib.import_module(spec.runner_ref.module_name)
    assert callable(getattr(runner_module, spec.runner_ref.function_name))
