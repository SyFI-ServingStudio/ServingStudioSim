"""Contracts for the FlashInfer direct-write exchange rows."""

from __future__ import annotations

import inspect

import pytest

from profiling.db.registry import iter_kernel_profiler_specs
from profiling.runners.comm import flashinfer_direct_exchange as runner

_ROWS = {
    "num_gpus": 8,
    "per_rank_tokens": [2] * 8,
    "hidden_size": 7168,
    "dtype": "bf16",
    "fabric": "nvlink",
}
_BLOCKS = {
    "num_gpus": 8,
    "blocks_per_peer": 128,
    "value_elements": 3072,
    "stats_elements": 16,
    "value_dtype": "bf16",
    "fabric": "nvlink",
}


@pytest.mark.parametrize("leg", ["gather", "reduce_scatter"])
def test_mixed_comm_refuses_what_flashinfer_cannot_run(leg):
    assert runner.spec_error(_ROWS, leg) is None
    # An uneven split must fail: MixedComm would silently exchange equal shards.
    ragged = {**_ROWS, "per_rank_tokens": [4, 2, 2, 2, 2, 2, 1, 1]}
    assert "equal" in runner.spec_error(ragged, leg)
    three = {**_ROWS, "num_gpus": 3, "per_rank_tokens": [2] * 3}
    assert "2, 4 or 8" in runner.spec_error(three, leg)
    assert "multiple of 8" in runner.spec_error({**_ROWS, "hidden_size": 100}, leg)
    assert "nvlink" in runner.spec_error({**_ROWS, "fabric": "infiniband"}, leg)


def test_all_to_all_refuses_what_flashinfer_cannot_run():
    assert runner.spec_error(_BLOCKS, "all_to_all") is None
    # An odd number of log-sum-exps has to be sent with one unused.
    assert "even" in runner.spec_error({**_BLOCKS, "stats_elements": 15}, "all_to_all")
    assert "16-byte" in runner.spec_error({**_BLOCKS, "value_elements": 100}, "all_to_all")
    assert "bf16" in runner.spec_error({**_BLOCKS, "value_dtype": "fp32"}, "all_to_all")


def test_each_backend_times_its_own_leg_and_never_nccl(monkeypatch):
    # The backend names the mode: two backends on one mode would store the same time twice.
    seen = {}
    monkeypatch.setattr(runner, "_run", lambda specs, leg, mode: (leg, mode))
    for spec in iter_kernel_profiler_specs():
        if spec.runner_ref.module_name == runner.__name__:
            entry = getattr(runner, spec.runner_ref.function_name)
            seen[(spec.kernel_kind, spec.backend)] = entry([])
    assert seen == {
        ("row_all_gather", "flashinfer_mixed_comm_multicast"): ("gather", "FUSED_OPT_WAITS_MC"),
        ("row_all_gather", "flashinfer_mixed_comm_unicast"): ("gather", "FUSED_OPT_WAITS_UC"),
        ("moe_ep_reduce_scatter", "flashinfer_mixed_comm_multicast"): (
            "reduce_scatter",
            "FUSED_OPT_WAITS_MC",
        ),
        ("moe_ep_reduce_scatter", "flashinfer_mixed_comm_unicast"): (
            "reduce_scatter",
            "FUSED_OPT_WAITS_UC",
        ),
        ("partial_output_all_to_all", "flashinfer_mnnvl"): ("all_to_all", None),
    }


def test_every_leg_accepts_what_the_batch_runner_passes(monkeypatch):
    # Defect: the legs kept two arguments the batch runner had stopped passing, so every
    # backend failed at launch; only a GPU run would have shown it.
    class Launcher:
        def __init__(self, num_gpus, backend):
            pass

        def run(self, body, **kwargs):
            inspect.signature(body).bind(rank=0, world_size=2, **kwargs)
            return [{"time_ms": 1, "algbw_gbps": 1, "busbw_gbps": 1}]

    monkeypatch.setattr(runner, "TorchMpLauncher", Launcher)
    for leg, mode, spec in (
        ("gather", "FUSED_OPT_WAITS_MC", _ROWS),
        ("reduce_scatter", "FUSED_OPT_WAITS_UC", _ROWS),
        ("all_to_all", None, _BLOCKS),
    ):
        assert [r.error for r in runner._run([spec], leg, mode)] == [None]
