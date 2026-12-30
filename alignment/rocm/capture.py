"""What one ROCm rank's capture says, before any iteration is assigned.

`rocpd.py` and `kineto.py` each read one file into a `Capture`; `parse.py`
assigns iterations and builds the normalized document from it. A field the file
does not record is `None` here, never a stand-in value.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass


@dataclass(frozen=True)
class HostCall:
    """The host API call that launched a dispatch."""

    tid: int
    start_ns: int


@dataclass(frozen=True)
class Dispatch:
    """One kernel execution on the GPU."""

    #: Increases with launch order inside the process.
    launch_id: int
    name: str
    start_ns: int
    end_ns: int
    stream_id: int
    #: `None` when the capture did not trace the host API.
    launched_by: HostCall | None
    #: Work-groups along y; `None` when the format does not record the grid.
    groups_y: int | None = None

    @property
    def duration_ns(self) -> int:
        return self.end_ns - self.start_ns


@dataclass(frozen=True)
class Marker:
    """One host range, with the label the engine gave it."""

    tid: int
    start_ns: int
    end_ns: int
    label: str


@dataclass(frozen=True)
class Capture:
    """One process on one GPU."""

    path: str
    #: "rocpd" or "kineto".
    kind: str
    pid: int | None
    gpu: str
    #: What the timestamps count from. Two captures are comparable only if both
    #: state it and agree; `None` when the file does not state it.
    clock: str | int | None
    #: Distinguishes two captures from one capture given twice.
    identity: tuple
    #: The rank the file itself states, if it does.
    rank: int | None
    dispatches: list[Dispatch]
    markers: list[Marker]
    #: Copies and fills recorded as memory operations, not kernels: (count, total
    #: ns). `None` when the file holds none, which may mean they were not traced.
    memory_operations: tuple[int, int] | None

    def __post_init__(self) -> None:
        if not self.dispatches:
            raise ValueError(f"{self.path}: the capture has no kernel dispatch")
        unnamed = sum(not item.name for item in self.dispatches)
        if unnamed:
            raise ValueError(f"{self.path}: {unnamed} dispatches have no kernel name")
        untimed = [
            item for item in self.dispatches if item.start_ns <= 0 or item.end_ns < item.start_ns
        ]
        if untimed:
            raise ValueError(
                f"{self.path}: {len(untimed)} dispatches have no valid start and end time "
                f"(first: {untimed[0].name!r}, launch {untimed[0].launch_id})"
            )
        repeated = [
            launch_id
            for launch_id, count in Counter(item.launch_id for item in self.dispatches).items()
            if count > 1
        ]
        if repeated:
            raise ValueError(
                f"{self.path}: launch ids {sorted(repeated)[:5]} appear on more than one "
                f"dispatch ({len(repeated)} ids in total)"
            )
        seen = Counter(
            (item.stream_id, item.start_ns, item.end_ns, item.name)
            for item in self.dispatches
            if item.duration_ns
        )
        if twice := [key for key, count in seen.items() if count > 1]:
            raise ValueError(
                f"{self.path}: {len(twice)} kernels are recorded more than once on one stream "
                f"with the same times (first: {twice[0][3]!r} at {twice[0][1]})"
            )
