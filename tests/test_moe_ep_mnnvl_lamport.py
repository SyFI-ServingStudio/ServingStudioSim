"""Contracts for the fixed-pattern MNNVL exchange rows (runners/comm/moe_ep_mnnvl_lamport.py)."""

from __future__ import annotations

from profiling.runners.comm import moe_ep_mnnvl_lamport as runner
from profiling.runners.comm.mnnvl_fixed_exchange import DispatchRow, ExchangeLayout

_GATHER = {
    "num_gpus": 8,
    "per_rank_tokens": [128] * 8,
    "hidden_size": 4096,
    "top_k": 8,
    "activation_dtype": "nvfp4_e2m1",
    "fabric": "nvlink",
}
_SCATTER = {
    "num_gpus": 8,
    "per_rank_tokens": [128] * 8,
    "hidden_size": 4096,
    "dtype": "bf16",
    "fabric": "nvlink",
}


def test_dispatch_row_is_vllms_naive_prepare_payload():
    # GLM-5.3-Flash: 2048 packed NVFP4 + 256 e4m3 scales + 32 fp32 weights + 32 int32 ids.
    row = DispatchRow.nvfp4(4096, 8)
    assert (row.payload, row.scales, row.weights, row.ids, row.total) == (2048, 256, 32, 32, 2368)
    layout = ExchangeLayout.build(8, 1024, row, 4096)
    assert layout.dispatch_set >= 8 * 1024 * 2368
    assert layout.partials_set >= 8 * 1024 * 4096 * 2
    assert layout.total == layout.partials + 2 * layout.partials_set


def test_spec_error_names_what_the_kernels_cannot_run():
    assert runner.spec_error(_GATHER, "dispatch") is None
    assert runner.spec_error(_SCATTER, "pull") is None
    assert (
        "nvfp4"
        in runner.spec_error({**_GATHER, "activation_dtype": "mxfp8_e4m3"}, "dispatch").lower()
    )
    assert "multiple of 256" in runner.spec_error(
        {**_GATHER, "hidden_size": 4000}, "quant_dispatch"
    )
    assert "bf16" in runner.spec_error({**_SCATTER, "dtype": "fp32"}, "combine")
    assert "2..8" in runner.spec_error(
        {**_SCATTER, "num_gpus": 16, "per_rank_tokens": [1] * 16}, "combine"
    )
    assert "no tokens" in runner.spec_error({**_SCATTER, "per_rank_tokens": [0] * 8}, "combine")


def test_bf16_row_layout_sends_one_plane():
    row = DispatchRow.bf16(4096)
    assert (row.payload, row.scales, row.weights, row.ids, row.total) == (0, 8192, 0, 0, 8192)
    layout = ExchangeLayout.build(4, 656, row, 4096)
    assert layout.dispatch_set >= 4 * 656 * 8192
    # A group member with no rows is a legal ragged gather.
    assert (
        runner.spec_error({**_SCATTER, "num_gpus": 2, "per_rank_tokens": [8, 0]}, "gather") is None
    )


def test_every_registered_entry_times_a_leg_the_runner_knows(monkeypatch):
    """A registry row whose entry function names a leg without a timing body would
    fail only inside the GPU worker."""
    from profiling.db.registry import iter_kernel_profiler_specs

    entries = [
        spec.runner_ref.function_name
        for spec in iter_kernel_profiler_specs()
        if spec.runner_ref.module_name == runner.__name__
    ]
    seen = []
    monkeypatch.setattr(runner, "_run", lambda kwargs_list, leg: seen.append(leg) or [])
    for entry in entries:
        getattr(runner, entry)([])
    assert entries and len(set(seen)) == len(entries)
    assert set(seen) <= set(runner._TIME_LEG)


def test_a_batch_of_mixed_row_widths_launches_once_per_width(monkeypatch):
    # Defect: a fill puts every width of a kernel into one batch, and the runner refused it.
    launches = []

    class Launcher:
        def __init__(self, num_gpus, backend):
            pass

        def run(self, body, *, specs):
            launches.append([spec["hidden_size"] for spec in specs])
            if specs[0]["hidden_size"] == 512:
                raise RuntimeError("no workspace")
            return [
                {
                    "time_ms": s["hidden_size"] + s["per_rank_tokens"][0],
                    "algbw_gbps": 1,
                    "busbw_gbps": 1,
                }
                for s in specs
            ]

    monkeypatch.setattr(runner, "TorchMpLauncher", Launcher)
    batch = [
        {**_SCATTER, "hidden_size": hidden, "per_rank_tokens": [rows] * 8}
        for hidden, rows in ((7168, 1), (2048, 1), (512, 1), (7168, 3), (2048, 2))
    ]
    results = runner.profile_moe_ep_reduce_scatter_batch(batch)
    assert launches == [[7168, 7168], [2048, 2048], [512]]
    assert [r.metrics and r.metrics.time_ms for r in results] == [7169, 2049, None, 7171, 2050]
    assert "no workspace" in results[2].error
