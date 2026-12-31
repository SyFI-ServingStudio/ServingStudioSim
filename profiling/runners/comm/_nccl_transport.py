"""Which transport NCCL used between the ranks, read from NCCL's own log.

On GPUs without NVLink the same call has two costs: NCCL moves the data straight between the
GPUs where the machine allows it, and through host memory where it does not. A device query
says what is possible, not what NCCL chose, so the runner reads the choice: with
``NCCL_DEBUG=INFO`` and the subsystems below, NCCL writes one line per connection when it
makes it. It writes none per call, so the log is on during the timed run.
"""

from __future__ import annotations

import os
import re
import sys
import tempfile
from collections import Counter
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from profiling.runners.comm._batch import all_error, run_comm_batch
from profiling.runners.comm._launcher import MultiGpuLauncher
from profiling.runners.metrics import RunnerResult

# "Channel 03/0 : 0[0] -> 1[1] via P2P/CUMEM", "Channel 00 : 3[3] -> 0[0] via SHM/direct",
# "Channel 00/0 : 1[0] -> 0[0] [send] via NET/Socket/0".
_CONNECTION = re.compile(
    r"Channel \d+(?:/\d+)? : (\d+)\[\d+\] -> (\d+)\[\d+\] (?:\[\w+\] )?via ([\w/ ]+)"
)
# Pattern 4 is the ring; the first type is the slowest link between two of its GPUs.
_RING_LINK = re.compile(r"Pattern 4, .* type (\w+)/\w+")
_VERSION = re.compile(r"NCCL version (\S+)")

# Lines with this prefix leave the worker after a successful run too
# (``profiling.exec.local.DIAGNOSTIC_PREFIX``).
_DIAGNOSTIC = "VIBESIM_DIAG "

# Per fabric: the transport of every connection, and whether the ring runs over NVLink.
_REQUIRED = {"nvlink": ("P2P", True), "pcie_p2p": ("P2P", False), "pcie": ("SHM", None)}


class WrongTransport(ValueError):
    pass


def check_transport(log: str, fabric: str, world_size: int) -> str:
    """What the connections in ``log`` (every rank's) ran on, as a note for the rows.

    Raises when one of them is not what ``fabric`` names, or when a rank logged none."""
    if fabric not in _REQUIRED:
        raise WrongTransport(f"no transport is known for fabric {fabric!r}, only {[*_REQUIRED]}")
    connections = [
        (int(source), int(target), path.strip())
        for source, target, path in _CONNECTION.findall(log)
    ]
    silent = set(range(world_size)) - {source for source, _, _ in connections}
    if silent:
        raise WrongTransport(f"NCCL logged no connection from rank {sorted(silent)}")
    transport, over_nvlink = _REQUIRED[fabric]
    paths = Counter(path for _, _, path in connections)
    if any(path.split("/")[0] != transport for path in paths):
        raise WrongTransport(f"{fabric} needs {transport} everywhere, NCCL used {dict(paths)}")
    links = set(_RING_LINK.findall(log))
    if over_nvlink is not None and (
        not links or any((link == "NVL") != over_nvlink for link in links)
    ):
        raise WrongTransport(f"{fabric} does not match the ring's links {sorted(links)}")
    version = ", ".join(sorted(set(_VERSION.findall(log)))) or "unknown version"
    used = ", ".join(f"{count} x {path}" for path, count in sorted(paths.items()))
    return f"NCCL {version}: connections {used}; ring link {'/'.join(sorted(links)) or 'unknown'}"


@contextmanager
def _logging(directory: str):
    """Ranks started inside write NCCL's connection log into ``directory``, a file each."""
    wanted = {
        "NCCL_DEBUG": "INFO",
        "NCCL_DEBUG_SUBSYS": "INIT,GRAPH,P2P",
        "NCCL_DEBUG_FILE": f"{directory}/%p.log",
    }
    before = {name: os.environ.get(name) for name in wanted}
    os.environ.update(wanted)
    try:
        yield
    finally:
        for name, value in before.items():
            if value is None:
                del os.environ[name]
            else:
                os.environ[name] = value


_note: str | None = None


def run_on_fabric(
    launcher: MultiGpuLauncher, per_rank: Callable[..., Any], kwargs_list: list[dict]
) -> list[RunnerResult]:
    """:func:`run_comm_batch`, without a row unless NCCL used the fabric the specs name."""
    global _note
    fabrics = {str(spec["fabric"]) for spec in kwargs_list}
    if len(fabrics) != 1:
        return all_error(len(kwargs_list), f"one rank group has one fabric, got {sorted(fabrics)}")
    with tempfile.TemporaryDirectory(prefix="nccl-log-") as directory:
        with _logging(directory):
            results = run_comm_batch(launcher, per_rank, kwargs_list)
        log = "".join(path.read_text(errors="replace") for path in Path(directory).iterdir())
    if all(result.error is not None for result in results):
        return results
    for line in log.splitlines():
        if _CONNECTION.search(line) or _RING_LINK.search(line):
            # Without the host name and process ids in front.
            print(_DIAGNOSTIC + line[line.index("NCCL INFO") :], file=sys.stderr)
    try:
        _note = check_transport(log, fabrics.pop(), launcher.num_gpus)
    except WrongTransport as exc:
        return all_error(len(kwargs_list), str(exc))
    return results


def row_provenance(**_spec: Any) -> str | None:
    """The transport note of the batch this worker just measured."""
    return _note
