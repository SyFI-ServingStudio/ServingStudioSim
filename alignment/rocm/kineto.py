"""Read one rank's PyTorch profiler trace (Kineto Chrome JSON, optionally gzipped).

A kernel is a complete event of category `kernel`; the host call that launched
it is the `cuda_runtime` event with the same `correlation` (Kineto keeps that
category name on ROCm). Engine markers are `user_annotation` events. Copies are
separate `gpu_memcpy` and `gpu_memset` events. ROCm 6.2 traces carry no launch grid.
"""

from __future__ import annotations

import gzip
import json
from decimal import Decimal
from pathlib import Path

from .capture import Capture, Dispatch, HostCall, Marker

GZIP_MAGIC = b"\x1f\x8b"
#: Events whose `pid` is the process. On GPU events it is the device.
HOST_CATEGORIES = frozenset({"cpu_op", "cuda_runtime", "user_annotation"})
MEMORY_CATEGORIES = frozenset({"gpu_memcpy", "gpu_memset"})
GPU_CATEGORIES = MEMORY_CATEGORIES | {"kernel"}


def read_kineto(path: Path) -> Capture:
    raw = Path(path).read_bytes()
    if raw.startswith(GZIP_MAGIC):
        raw = gzip.decompress(raw)
    # Timestamps are microseconds with a nanosecond fraction. A float holds
    # neither an absolute one nor the sum with its duration to the nanosecond.
    trace = json.loads(raw, parse_float=Decimal)
    if not isinstance(trace, dict) or "traceEvents" not in trace:
        raise ValueError(f"{path}: not a Kineto trace (no traceEvents)")
    events = [
        event
        for event in trace["traceEvents"]
        if event.get("cat") in {*HOST_CATEGORIES, *GPU_CATEGORIES}
    ]
    for event in events:
        if event.get("ph") != "X":
            raise ValueError(
                f"{path}: {event['cat']} event {event.get('name')!r} has phase "
                f"{event.get('ph')!r}, not a complete event"
            )

    calls: dict[int, HostCall] = {}
    host_pids = {_field(event, "pid", path) for event in events if event["cat"] in HOST_CATEGORIES}
    for event in events:
        if event["cat"] != "cuda_runtime":
            continue
        correlation = _arg(event, "correlation", path)
        if correlation in calls:
            raise ValueError(f"{path}: more than one host call has correlation {correlation}")
        calls[correlation] = HostCall(
            tid=_field(event, "tid", path), start_ns=_nanoseconds(event, "ts", path)
        )

    dispatches, devices = [], set()
    memory = [0, 0]
    for event in events:
        if event["cat"] in MEMORY_CATEGORIES:
            memory[0] += 1
            memory[1] += _nanoseconds(event, "dur", path)
        if event["cat"] != "kernel":
            continue
        start = _nanoseconds(event, "ts", path)
        correlation = _arg(event, "correlation", path)
        devices.add(_arg(event, "device", path))
        grid = event["args"].get("grid") or []
        dispatches.append(
            Dispatch(
                launch_id=correlation,
                name=event.get("name") or "",
                start_ns=start,
                end_ns=start + _nanoseconds(event, "dur", path),
                stream_id=_arg(event, "stream", path),
                launched_by=calls.get(correlation),
                groups_y=grid[1] if len(grid) == 3 else None,
            )
        )
    if len(devices) > 1:
        raise ValueError(
            f"{path}: kernels ran on devices {sorted(devices)}; a rank's trace has exactly one GPU"
        )
    if len(host_pids) > 1:
        raise ValueError(f"{path}: the trace holds host processes {sorted(host_pids)}")
    dispatches.sort(key=lambda item: item.launch_id)

    device = next(iter(devices), None)
    names = {item.get("id"): item.get("name") for item in trace.get("deviceProperties") or []}
    return Capture(
        path=str(path),
        kind="kineto",
        pid=next(iter(host_pids), None),
        gpu=f"{names.get(device) or 'unnamed GPU'} (device {device} of its process)",
        clock=trace.get("baseTimeNanoseconds"),
        identity=tuple((item.launch_id, item.start_ns, item.end_ns) for item in dispatches),
        rank=(trace.get("distributedInfo") or {}).get("rank"),
        dispatches=dispatches,
        markers=[
            Marker(
                tid=_field(event, "tid", path),
                start_ns=_nanoseconds(event, "ts", path),
                end_ns=_nanoseconds(event, "ts", path) + _nanoseconds(event, "dur", path),
                label=event.get("name") or "",
            )
            for event in events
            if event["cat"] == "user_annotation"
        ],
        memory_operations=(memory[0], memory[1]) if memory[0] else None,
    )


def _arg(event: dict, field: str, path: Path) -> int:
    value = (event.get("args") or {}).get(field)
    if value is None:
        raise ValueError(f"{path}: {event.get('cat')} event {event.get('name')!r} has no {field}")
    return int(value)


def _field(event: dict, field: str, path: Path):
    value = event.get(field)
    if value is None:
        raise ValueError(f"{path}: {event.get('cat')} event {event.get('name')!r} has no {field}")
    return value


def _nanoseconds(event: dict, field: str, path: Path) -> int:
    return int((Decimal(_field(event, field, path)) * 1000).to_integral_value())
