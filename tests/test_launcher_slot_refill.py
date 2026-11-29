"""A sweep refills its simulation slots as soon as runs exit, whatever the disk.

20261129_21_bigsweep_clean took 32 min for ~18 min of work: each run's journal
writes (fsync'd, on a busy spinning disk) ran on the event loop, so exits were
noticed minutes late and freed slots sat idle. `_launch_one` now does that file
work in threads and takes a run's directory lease only once it has a slot.
"""

import asyncio
import contextlib
import time

from launcher import sweep
from launcher.process.spec import ProcessResult
from launcher.workflow import ResourceScheduler


def _install(monkeypatch, tmp_path, *, slow_io_seconds, sim_seconds, leases):
    held = {"now": 0, "max": 0}

    @contextlib.asynccontextmanager
    async def run_directory(log_dir):
        held["now"] += 1
        held["max"] = max(held["max"], held["now"])
        leases.append(log_dir)
        try:
            yield
        finally:
            held["now"] -= 1

    @contextlib.asynccontextmanager
    async def shared_database():
        yield

    class Leases:
        def run_directory(self, log_dir):
            return run_directory(log_dir)

        def profile_database(self, write=False):
            return shared_database()

    def slow(*args, **kwargs):
        time.sleep(slow_io_seconds)  # a blocking fsync on a busy disk

    def prepare(log_dir, *args):
        slow()
        return (["sim"], {}, None)

    async def run_process(argv, log_dir, **kwargs):
        await asyncio.sleep(sim_seconds)
        return ProcessResult(argv=("sim",), pid=1, process_group_id=1, exit_code=0, elapsed_seconds=0)

    class Validation:
        paths = []

    monkeypatch.setattr(sweep, "_LAUNCHER_LEASES", Leases())
    monkeypatch.setattr(sweep, "_prepare_simulation", prepare)
    monkeypatch.setattr(sweep, "run_logged_process", run_process)
    monkeypatch.setattr(sweep, "validate_simulation_artifacts", lambda log_dir: (slow(), Validation())[1])
    monkeypatch.setattr(sweep, "_mark_complete", lambda log_dir: slow())
    monkeypatch.setattr(sweep, "_is_complete", lambda log_dir: False)
    monkeypatch.setattr(sweep.RunJournal, "update", lambda self, *a, **k: slow())
    return held


def _sweep(tmp_path, runs, parallelism):
    scheduler = ResourceScheduler(parallelism)

    async def main():
        return await asyncio.gather(
            *(
                sweep._launch_one(
                    {"io": {"log_dir": str(tmp_path / f"r{index}")}},
                    "release",
                    analyze=False,
                    scheduler=scheduler,
                    render=False,
                )
                for index in range(runs)
            )
        )

    started = time.monotonic()
    results = asyncio.run(main())
    return results, time.monotonic() - started


def test_slow_journal_writes_do_not_stall_the_slots(monkeypatch, tmp_path):
    leases = []
    _install(monkeypatch, tmp_path, slow_io_seconds=0.05, sim_seconds=0.2, leases=leases)
    results, elapsed = _sweep(tmp_path, runs=24, parallelism=8)
    assert all(results)
    # 3 waves of 0.2 s simulations plus per-run file work that overlaps them.
    # On the event loop, 24 runs x ~8 blocking writes x 0.05 s would take ~10 s.
    assert elapsed < 4.0, elapsed


def test_a_run_takes_its_directory_lease_only_with_a_slot(monkeypatch, tmp_path):
    leases = []
    held = _install(monkeypatch, tmp_path, slow_io_seconds=0.0, sim_seconds=0.05, leases=leases)
    results, _ = _sweep(tmp_path, runs=30, parallelism=3)
    assert all(results)
    assert len(leases) == 30
    # Post-exit validation still holds the lease past the slot, so allow the
    # runs finishing beside the running ones, but never all 30 at once.
    assert held["max"] <= 6, held["max"]
