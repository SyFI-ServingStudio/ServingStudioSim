"""The memory gate keeps a sweep's runs within the host's RAM, whatever
--parallelism says (20261203: 240 x ~7 GB AgentX runs hung a 1.5 TB host)."""

import asyncio
import contextlib

from launcher import sweep
from launcher.process.spec import ProcessResult
from launcher.workflow import ResourceScheduler
from launcher.workflow.memory import GIB, MemoryGate, read_meminfo


class Host:
    """A fake host: each started run holds `per_run` bytes of private memory."""

    def __init__(self, total_gb, per_run_gb):
        self.total = int(total_gb * GIB)
        self.per_run = int(per_run_gb * GIB)
        self.live: set[int] = set()
        self.max_live = 0

    def meminfo(self):
        return {"MemTotal": self.total, "MemAvailable": self.total - self.per_run * len(self.live)}

    def rss_of(self, pid):
        return self.per_run if pid in self.live else None

    def start(self, pid):
        self.live.add(pid)
        self.max_live = max(self.max_live, len(self.live))


def gate(host, *, reserve_gb, default_gb):
    return MemoryGate(
        reserve_bytes=int(reserve_gb * GIB),
        default_estimate_bytes=int(default_gb * GIB),
        poll_seconds=0.001,
        meminfo=host.meminfo,
        rss_of=host.rss_of,
        log=lambda line: None,
    )


def test_a_run_waits_until_it_fits_above_the_reserve():
    host = Host(total_gb=40, per_run_gb=4)
    memory = gate(host, reserve_gb=10, default_gb=8)

    async def main():
        first = await memory.admit("k")  # nothing running: always starts
        first.started(1)
        host.start(1)
        # 36 GB free - (8 - 4) growth of the first - 10 reserve = 22 >= 8.
        second = await memory.admit("k")
        second.started(2)
        host.start(2)
        # 32 - 4 - 4 - 10 = 14 >= 8.
        third = await memory.admit("k")
        third.started(3)
        host.start(3)
        # 28 - 12 - 10 = 6 < 8: the fourth waits until one ends.
        fourth = asyncio.ensure_future(memory.admit("k"))
        await asyncio.sleep(0.02)
        assert not fourth.done()
        host.live.discard(1)
        first.succeeded = True
        memory.release(first, succeeded=True)
        # The finished run measured 4 GB: estimate 4.4; 32 - 2 x 0.4 - 10 >= 4.4.
        assert memory.estimate("k") == int(4 * GIB * 1.1)
        await asyncio.wait_for(fourth, 1.0)

    asyncio.run(main())


def test_the_first_run_starts_even_when_it_does_not_fit():
    host = Host(total_gb=8, per_run_gb=4)
    memory = gate(host, reserve_gb=10, default_gb=8)
    ticket = asyncio.run(memory.admit("k"))
    assert ticket.key == "k"


def test_a_failed_run_does_not_lower_the_estimate():
    host = Host(total_gb=100, per_run_gb=0.1)
    memory = gate(host, reserve_gb=1, default_gb=8)

    async def main():
        ticket = await memory.admit("k")
        ticket.started(1)
        host.start(1)
        memory.release(ticket, succeeded=False)

    asyncio.run(main())
    assert memory.estimate("k") == 8 * GIB


def test_a_running_peak_above_the_default_raises_the_estimate():
    host = Host(total_gb=100, per_run_gb=12)
    memory = gate(host, reserve_gb=1, default_gb=8)

    async def main():
        ticket = await memory.admit("k")
        ticket.started(1)
        host.start(1)
        memory.headroom()  # samples the running run
        return memory.estimate("k"), memory.estimate("other")

    assert asyncio.run(main()) == (12 * GIB, 8 * GIB)


def test_off_by_environment(monkeypatch):
    monkeypatch.setenv("VIBESIM_MEM_GATE", "off")
    assert MemoryGate.from_env() is None


def test_from_env_reads_the_knobs(monkeypatch):
    monkeypatch.delenv("VIBESIM_MEM_GATE", raising=False)
    monkeypatch.setenv("VIBESIM_RUN_MEM_GB", "3")
    monkeypatch.setenv("VIBESIM_MEM_RESERVE_GB", "20")
    memory = MemoryGate.from_env()
    assert memory is not None
    assert memory.default_estimate_bytes == 3 * GIB
    assert memory.reserve_bytes == 20 * GIB


def test_read_meminfo_in_bytes(tmp_path):
    path = tmp_path / "meminfo"
    path.write_text("MemTotal:       1000 kB\nMemAvailable:    600 kB\nHugePages_Total:       0\n")
    assert read_meminfo(str(path)) == {
        "MemTotal": 1024000,
        "MemAvailable": 614400,
        "HugePages_Total": 0,
    }


def test_a_sweep_at_parallelism_240_stays_within_memory(monkeypatch, tmp_path):
    """240 slots, room for (100 - 10) / 7 = 12 runs: the sweep never holds more
    than 12 at once and every run still finishes."""
    host = Host(total_gb=100, per_run_gb=7)
    pids = iter(range(1, 10_000))

    @contextlib.asynccontextmanager
    async def nothing(*args, **kwargs):
        yield

    class Leases:
        def run_directory(self, log_dir):
            return nothing()

        def profile_database(self, write=False):
            return nothing()

    async def run_process(argv, log_dir, *, on_start=None, **kwargs):
        pid = next(pids)
        host.start(pid)
        if on_start is not None:
            on_start(pid)
        await asyncio.sleep(0.01)
        host.live.discard(pid)
        return ProcessResult(
            argv=("sim",), pid=pid, process_group_id=pid, exit_code=0, elapsed_seconds=0
        )

    class Validation:
        paths = []

    monkeypatch.setattr(sweep, "_LAUNCHER_LEASES", Leases())
    monkeypatch.setattr(sweep, "write_artifact_kind", lambda *a, **k: None)
    monkeypatch.setattr(sweep, "binary_path", lambda build_type: "sim")
    monkeypatch.setattr(sweep, "build_cli_command", lambda *a, **k: ["sim"])
    monkeypatch.setattr(sweep.metadata, "write_run_metadata", lambda *a, **k: None)
    monkeypatch.setattr(sweep, "_build_subprocess_env", lambda: {})
    monkeypatch.setattr(sweep, "run_logged_process", run_process)
    monkeypatch.setattr(sweep, "validate_simulation_artifacts", lambda log_dir: Validation())
    monkeypatch.setattr(sweep, "_mark_complete", lambda log_dir: None)
    monkeypatch.setattr(sweep, "_is_complete", lambda log_dir: False)
    monkeypatch.setattr(sweep.RunJournal, "update", lambda self, *a, **k: None)

    scheduler = ResourceScheduler(240, memory=gate(host, reserve_gb=10, default_gb=16))

    async def main():
        return await asyncio.gather(
            *(
                sweep._launch_one(
                    {
                        "io": {"log_dir": str(tmp_path / f"r{index}")},
                        "workload": {"trace_files": ["t.csv"]},
                    },
                    "release",
                    analyze=False,
                    scheduler=scheduler,
                    render=False,
                )
                for index in range(60)
            )
        )

    assert all(asyncio.run(main()))
    assert host.max_live <= 12, host.max_live
    # Once runs finished, the measured 7 GB replaced the 16 GB default.
    assert host.max_live > (100 - 10) // 16
    assert scheduler.memory.estimate((None, ("t.csv",))) == int(7 * GIB * 1.1)
