"""Time of each execution of a compiled program on Trainium cores, from the runtime's system trace.

The trace has one ``nc_exec_running`` interval per physical core and execution. A rank runs on
two of them, and the ranks of one execution share its ``exec_id`` and ``model_id``. An execution
that lacks a core, or has one twice, is refused: the trace drops events when its buffer is full.
"""

from __future__ import annotations

import json
import re
import subprocess
from collections import defaultdict
from pathlib import Path
from typing import NamedTuple

_EXPLORER = "/opt/aws/neuron/bin/neuron-explorer"
_RUNNING = "nc_exec_running"
_CORES_PER_RANK = 2


class Execution(NamedTuple):
    start_ns: int
    # The compiler's cache key of the program that ran.
    program: str
    time_ms: float


def export_trace(profiles: Path, output: Path) -> list[dict]:
    """The core intervals of the system trace the runtime wrote under ``profiles``."""
    command = [_EXPLORER, "view", "-d", str(profiles), "--output-format", "json"]
    command += ["--ignore-device-profile", "--system-trace-filter-event-type", _RUNNING]
    command += ["--output-file", str(output), "--disable-ui", "--force"]
    subprocess.run(command, check=True, capture_output=True, text=True)
    return json.loads(output.read_text())["trace_event"]


def executions(events: list[dict], ranks: int) -> list[Execution]:
    """The group's executions in start order, each the union of its cores' intervals."""
    grouped = defaultdict(list)
    for event in events:
        if event["name"] == _RUNNING:
            grouped[event["exec_id"], event["model_id"]].append(event)
    found = []
    for (exec_id, _model), cores in grouped.items():
        by_rank = defaultdict(set)
        for core in cores:
            by_rank[core["process_id"]].add(core["device_core_idx"])
        seen = sorted(core for rank in by_rank.values() for core in rank)
        if (
            len(by_rank) != ranks
            or any(len(rank) != _CORES_PER_RANK for rank in by_rank.values())
            or not len(cores) == len(seen) == len(set(seen))
        ):
            raise RuntimeError(
                f"execution {exec_id} has {len(cores)} intervals on cores {seen} of "
                f"{len(by_rank)} ranks, not one on each of {ranks} x {_CORES_PER_RANK} cores"
            )
        programs = {_program(core["model_name"]) for core in cores}
        if len(programs) != 1:
            raise RuntimeError(f"the ranks of execution {exec_id} ran {sorted(programs)}")
        spans = [(core["timestamp"], core["timestamp"] + core["duration"]) for core in cores]
        found.append(Execution(min(spans)[0], programs.pop(), _union_ns(spans) / 1e6))
    if not found:
        raise RuntimeError("the system trace has no execution")
    return sorted(found)


def split_phases(runs: list[Execution], prompts: int) -> tuple[list[float], list[float]]:
    """The (prefill, decode) times of a run of ``prompts`` prompts through two programs.

    The engine never mixes the phases and prefills one prompt per step, so the first
    execution is a prefill and its program runs once per prompt.
    """
    programs = list(dict.fromkeys(run.program for run in runs))
    if len(programs) != 2:
        raise RuntimeError(f"expected one prefill and one decode program, the run used {programs}")
    prefill, decode = ([run.time_ms for run in runs if run.program == name] for name in programs)
    if len(prefill) != prompts:
        raise RuntimeError(f"{prompts} prompts ran {len(prefill)} prefills")
    return prefill, decode


def _program(model_name: str) -> str:
    match = re.search(r"/compile_cache/([^/]+)/", model_name)
    if match is None:
        raise RuntimeError(f"no compiler cache key in {model_name!r}")
    return match[1]


def _union_ns(spans: list[tuple[int, int]]) -> int:
    total = 0
    end = min(spans)[0]
    for start, stop in sorted(spans):
        if stop <= start:
            raise RuntimeError("a core's interval has no length")
        total += max(0, stop - max(start, end))
        end = max(end, stop)
    return total


__all__ = ["Execution", "executions", "export_trace", "split_phases"]
