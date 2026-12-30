"""ROCm captures -> normalized alignment files.

Tests named `real_*` read kernels, launches and times that the PyTorch profiler
recorded on an AMD GPU (`tests/fixtures/rocm/README.md`). Everything else is
constructed, including every rocpd database, iteration marker and multi-rank case.
"""

from __future__ import annotations

import gzip
import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path

import pytest

from alignment.__main__ import main as alignment_main
from alignment.nsys.evidence import kernel_category
from alignment.nsys.parse import build_iteration_details, build_kernel_name_index
from alignment.nsys.parse import parse_trace as nsys_parse_trace
from alignment.nsys.parsed_io import read_parsed
from alignment.rocm import parse as rocm_parse
from alignment.rocm.parse import (
    BEFORE_FIRST,
    OTHER_THREAD,
    OUTSIDE,
    SENTINEL_KERNEL,
    parse_captures,
    read_capture,
)

FIXTURES = Path(__file__).parent / "fixtures" / "rocm"
REAL_KINETO = FIXTURES / "kineto_mi250_rocm6.2.json.gz"
SCHEMA = (FIXTURES / "rocpd_schema_3.0.0.sql").read_text()

NODE = {"id": 1, "hash": 1, "machine_id": "node-a"}
THREAD = 77


@dataclass
class K:
    """A constructed kernel: launched at `launch` by `tid`, run in [start, end)."""

    name: str | None
    launch: int | None
    start: int
    end: int
    stream: int = 1
    tid: int = THREAD
    launch_id: int | None = None
    groups_y: int = 1


def sentinel(iteration: int, start: int) -> K:
    return K(SENTINEL_KERNEL, None, start, start + 1, groups_y=iteration + 1)


def _insert(connection, table: str, rows: list[dict]) -> None:
    for row in rows:
        columns = ", ".join(f'"{name}"' for name in row)
        marks = ", ".join("?" for _ in row)
        connection.execute(
            f'INSERT INTO "rocpd_{table}_g" ({columns}) VALUES ({marks})', list(row.values())
        )


def write_rocpd(path: Path, tables: dict[str, list[dict]], *, guid: str = "", node=NODE) -> Path:
    guid = guid or path.stem
    connection = sqlite3.connect(path)
    connection.executescript(SCHEMA.replace("{{uuid}}", "_g").replace("{{guid}}", guid))
    _insert(
        connection,
        "metadata",
        [{"tag": "schema_version", "value": "3"}, {"tag": "guid", "value": guid}],
    )
    _insert(connection, "info_node", [node])
    _insert(connection, "info_process", tables.pop("info_process", [{"id": 9, "nid": 1, "pid": 9}]))
    for table, rows in tables.items():
        owned = {"nid": 1, "pid": 9} if table not in ("string", "event") else {}
        _insert(connection, table, [{**owned, **row} for row in rows])
    connection.commit()
    connection.close()
    return path


def constructed_tables(kernels: list[K], ranges=(), *, agent: int = 2) -> dict[str, list[dict]]:
    """`ranges` are `(label, start, end)` or `(label, start, end, tid)`."""
    names = sorted({item.name for item in kernels if item.name is not None})
    strings = {"hipLaunchKernel": 1, "roctxThreadRangeA": 2}
    tables = {
        "string": [{"id": value, "string": key} for key, value in strings.items()],
        "info_agent": [
            {"id": index, "type": "GPU", "type_index": index - 2, "product_name": "constructed"}
            for index in (2, 3)
        ],
        "info_kernel_symbol": [
            {"id": index, "code_object_id": 1, "display_name": name}
            for index, name in enumerate(names, start=1)
        ],
        "event": [],
        "region": [],
        "kernel_dispatch": [],
        "memory_copy": [],
    }

    def event(stack_id: int, extdata: str = "{}") -> int:
        tables["event"].append(
            {"id": len(tables["event"]) + 1, "stack_id": stack_id, "extdata": extdata}
        )
        return len(tables["event"])

    def region(name_id: int, tid: int, start: int, end: int, event_id: int) -> None:
        tables["region"].append(
            {"tid": tid, "start": start, "end": end, "name_id": name_id, "event_id": event_id}
        )

    for ordinal, item in enumerate(kernels, start=1):
        stack = 1000 + ordinal
        if item.launch is not None:
            region(1, item.tid, item.launch, item.launch + 1, event(stack))
        tables["kernel_dispatch"].append(
            {
                "tid": item.tid,
                "agent_id": agent,
                "kernel_id": 999 if item.name is None else names.index(item.name) + 1,
                "dispatch_id": item.launch_id or ordinal,
                "queue_id": 1,
                "stream_id": item.stream,
                "start": item.start,
                "end": item.end,
                "workgroup_size_x": 64,
                "workgroup_size_y": 1,
                "workgroup_size_z": 1,
                "grid_size_x": 64,
                "grid_size_y": item.groups_y,
                "grid_size_z": 1,
                "event_id": event(stack),
            }
        )
    for index, (label, start, end, *tid) in enumerate(ranges):
        region(
            2, *(tid or [THREAD]), start, end, event(5000 + index, json.dumps({"message": label}))
        )
    return tables


def constructed_rocpd(
    path: Path, kernels: list[K], ranges=(), *, agent: int = 2, **options
) -> Path:
    return write_rocpd(path, constructed_tables(kernels, ranges, agent=agent), **options)


def constructed_kineto(path: Path, kernels: list[K], ranges=(), *, scale=1000, **top) -> Path:
    def event(category, name, start, end, tid, **args):
        return {
            "ph": "X", "cat": category, "name": name, "pid": 9, "tid": tid,
            "ts": start / scale, "dur": (end - start) / scale, "args": args,
        }  # fmt: skip

    events = []
    for ordinal, item in enumerate(kernels, start=1):
        launch_id = item.launch_id or ordinal
        if item.launch is not None:
            events.append(
                event("cuda_runtime", "hipLaunchKernel", item.launch, item.launch + 1, item.tid,
                      correlation=launch_id)
            )  # fmt: skip
        events.append(
            event("kernel", item.name, item.start, item.end, item.stream, device=0,
                  stream=item.stream, correlation=launch_id)
        )  # fmt: skip
    events += [
        event("user_annotation", label, start, end, *(tid or [THREAD]))
        for label, start, end, *tid in ranges
    ]
    path.write_text(json.dumps({"traceEvents": events, "baseTimeNanoseconds": 5, **top}))
    return path


WRITERS = {"rocpd": constructed_rocpd, "kineto": constructed_kineto}


def owned_names(document: dict) -> dict[tuple[int, int, str], list[str]]:
    names = document["kernel_names"]
    return {
        (row["device_id"], detail["iteration"], row["phase"]): [
            names[kernel["name_id"]] for kernel in row["kernels"]
        ]
        for detail in document["iteration_details"]
        for row in detail["ranges"]
    }


# --- real captures ---------------------------------------------------------------


def test_real_kineto_trace_is_read_to_the_nanosecond():
    capture = read_capture(REAL_KINETO)

    assert len(capture.dispatches) == 14
    assert all(item.launched_by for item in capture.dispatches)
    # "ts": 4203669603771.648, "dur": 6.88
    first = capture.dispatches[0]
    assert (first.start_ns, first.end_ns) == (4203669603771648, 4203669603778528)
    assert capture.memory_operations == (2, 22441 + 15720)
    assert capture.gpu == "AMD Radeon Graphics (device 2 of its process)"
    gemms = [item for item in capture.dispatches if item.name.startswith("Cijk_")]
    assert gemms and {kernel_category(item.name) for item in gemms} == {"gemm_or_cutlass"}


def test_real_kineto_trace_without_markers_is_refused():
    with pytest.raises(ValueError, match="no iteration marker"):
        parse_captures([REAL_KINETO])


def test_real_kineto_autograd_kernels_are_not_the_marked_threads(tmp_path):
    """The marker is constructed, the two launching threads are recorded."""
    trace = json.loads(gzip.decompress(REAL_KINETO.read_bytes()))
    for event in trace["traceEvents"]:
        if event.get("name") == "ProfilerStep#1":
            event["name"] = "vllm_iteration(1): forward"
    path = tmp_path / "trace.json.gz"
    path.write_bytes(gzip.compress(json.dumps(trace).encode()))

    document = parse_captures([path])

    summary = document["captures"][0]
    assert summary["in_iterations"] == len(owned_names(document)[0, 1, "forward"]) == 7
    assert summary["in_no_iteration"][OTHER_THREAD]["dispatches"] == 7
    assert summary["memory_operations_not_included"]["count"] == 2


# --- ownership, constructed ------------------------------------------------------

TWO_ITERATIONS = [
    ("vllm_iteration(7): preprocess", 100, 200),
    ("vllm_iteration(7): forward", 200, 300),
    ("vllm_iteration(8): forward", 400, 500),
]


@pytest.mark.parametrize("kind", WRITERS)
def test_constructed_every_dispatch_is_owned_or_counted(tmp_path, kind):
    kernels = [
        K("warmup", 50, 60, 70),
        K("prepare", 150, 160, 170),
        K("late", 290, 350, 380),  # runs after its marker closed
        K("between", 310, 390, 395),
        K("later", 295, 420, 440, tid=THREAD + 1),  # a thread with no markers
        K("next", 410, 450, 470),
    ]
    document = parse_captures([WRITERS[kind](tmp_path / "rank0.x", kernels, TWO_ITERATIONS)])

    assert owned_names(document) == {
        (0, 7, "preprocess"): ["prepare"],
        (0, 7, "forward"): ["late"],
        (0, 8, "forward"): ["next"],
    }
    summary = document["captures"][0]
    assert summary["in_no_iteration"] == {
        OUTSIDE: {"dispatches": 2, "total_ns": 15},
        OTHER_THREAD: {"dispatches": 1, "total_ns": 20},
    }
    assert summary["dispatches"] == summary["in_iterations"] + 3


def test_constructed_nested_marker_owns_before_the_one_around_it(tmp_path):
    ranges = [
        ("vllm_iteration(1): execute", 100, 500),
        ("vllm_iteration(1): forward", 150, 200),
        ("vllm_iteration(1): sample", 300, 350),
    ]
    kernels = [K("a", 160, 170, 180), K("b", 250, 260, 270), K("c", 310, 320, 330)]
    document = parse_captures([constructed_rocpd(tmp_path / "x.db", kernels, ranges)])

    assert owned_names(document) == {
        (0, 1, "execute"): ["b"],
        (0, 1, "forward"): ["a"],
        (0, 1, "sample"): ["c"],
    }


def test_constructed_markers_without_launch_records_are_refused(tmp_path):
    kernels = [K("a", 150, 160, 170), K("b", None, 180, 190)]
    path = constructed_rocpd(tmp_path / "x.db", kernels, TWO_ITERATIONS)
    with pytest.raises(ValueError, match="1 of 2 kernels have no record of the host call"):
        parse_captures([path])


def test_constructed_sentinels_split_by_launch_order_and_carry_the_index(tmp_path):
    kernels = [
        K("warmup", None, 100, 110),
        sentinel(20, 120),
        K("a", None, 130, 140),
        # Launched in iteration 20 on another stream, still running in 21.
        K("side", None, 175, 190, stream=2),
        sentinel(21, 170),
        K("b", None, 180, 195),
    ]
    document = parse_captures([constructed_rocpd(tmp_path / "x.db", kernels)])

    assert document["iteration_marker"] == "sentinel_index"
    assert owned_names(document) == {
        (0, 20, "forward"): ["a", "side"],
        (0, 21, "forward"): ["b"],
    }
    summary = document["captures"][0]
    assert summary["sentinels"] == 2
    assert summary["in_no_iteration"] == {BEFORE_FIRST: {"dispatches": 1, "total_ns": 10}}


def test_constructed_sentinel_index_that_does_not_increase_is_refused(tmp_path):
    kernels = [sentinel(5, 100), K("a", None, 110, 120), sentinel(5, 130), K("b", None, 140, 150)]
    with pytest.raises(ValueError, match="do not increase"):
        parse_captures([constructed_rocpd(tmp_path / "x.db", kernels)])


def test_constructed_iteration_before_a_missing_sentinel_is_left_out(tmp_path):
    """Without the sentinel of 6, its kernels cannot be told from those of 5."""
    kernels = [sentinel(4, 100), K("a", None, 110, 120), sentinel(5, 130), K("b", None, 140, 150)]
    kernels += [K("of 6", None, 160, 170), sentinel(7, 180), K("c", None, 190, 200)]
    document = parse_captures([constructed_rocpd(tmp_path / "x.db", kernels)])
    assert document["iterations"] == [4, 7]
    assert "left out: iteration 5 has no sentinel right after it" in "\n".join(
        rocm_parse._report(document)
    )


def test_constructed_sentinels_without_a_grid_number_iterations_only_relatively(tmp_path):
    kernels = [sentinel(5, 100), K("a", None, 110, 120), sentinel(6, 130), K("b", None, 140, 150)]
    path = constructed_kineto(tmp_path / "trace.json", kernels)
    document = parse_captures([path])
    assert document["iteration_marker"] == "sentinel_order"
    assert document["iterations"] == [0, 1]

    metrics = tmp_path / "metrics.jsonl"
    metrics.write_text(json.dumps({"iteration_index": 5, "prefill_tokens": 8}) + "\n")
    with pytest.raises(ValueError, match="cannot be joined with metrics"):
        parse_captures([path], metrics)

    trace = json.loads(path.read_text())
    for event in trace["traceEvents"]:
        event["args"]["grid"] = [1, {100: 6, 130: 7}.get(round(event["ts"] * 1000), 1), 1]
    path.write_text(json.dumps(trace))
    assert parse_captures([path])["iterations"] == [5, 6]


def test_constructed_requested_window_is_counted_apart_from_unowned(tmp_path):
    kernels = [K("a", 250, 260, 270), K("b", 350, 360, 370), K("c", 410, 420, 430)]
    path = constructed_rocpd(tmp_path / "x.db", kernels, TWO_ITERATIONS)
    document = parse_captures([path], iteration_start=8)

    summary = document["captures"][0]
    assert document["iterations"] == [8]
    assert (summary["in_iterations"], summary["outside_requested_iterations"]) == (1, 1)
    assert summary["in_no_iteration"][OUTSIDE]["dispatches"] == 1
    with pytest.raises(ValueError, match="the captures hold none of them"):
        parse_captures([path], iteration_start=9)


def test_constructed_metrics_type_the_iterations_and_must_cover_them(tmp_path):
    path = constructed_rocpd(
        tmp_path / "x.db", [K("a", 250, 260, 270), K("c", 410, 420, 430)], TWO_ITERATIONS
    )
    metrics = tmp_path / "metrics.jsonl"
    prefill = {"iteration_index": 7, "prefill_tokens": 2048}
    decode = {"iteration_index": 8, "decode_requests": 32}
    metrics.write_text(json.dumps(prefill) + "\n" + json.dumps(decode) + "\n")
    details = parse_captures([path], metrics)["iteration_details"]
    assert [item["iteration_type"] for item in details] == ["prefill", "decode"]

    metrics.write_text(json.dumps(prefill) + "\n")
    with pytest.raises(ValueError, match=r"iterations \[8\] have no metrics record"):
        parse_captures([path], metrics)


def test_constructed_kernel_that_starts_after_its_launch_returned_is_owned_by_the_launch(tmp_path):
    """The rows rocprofv3 writes: the dispatch shares its stack id with an HSA-level
    launch region, which lies inside a `hipLaunchKernel` region of another id."""
    tables = constructed_tables([K("a", 290, 350, 380), K("b", 410, 450, 470)], TWO_ITERATIONS)
    tables["string"][0]["string"] = "hsa_signal_store_screlease"
    tables["string"].append({"id": 3, "string": "hipLaunchKernel"})
    for index, start in enumerate((289, 409)):
        event_id = len(tables["event"]) + 1
        tables["event"].append({"id": event_id, "stack_id": 9000 + index, "extdata": "{}"})
        tables["region"].append(
            {"tid": THREAD, "start": start, "end": start + 4, "name_id": 3, "event_id": event_id}
        )
    path = write_rocpd(tmp_path / "x.db", tables)
    assert [item.launched_by.start_ns for item in read_capture(path).dispatches] == [290, 410]
    assert owned_names(parse_captures([path])) == {
        (0, 7, "preprocess"): [],
        (0, 7, "forward"): ["a"],
        (0, 8, "forward"): ["b"],
    }


@pytest.mark.parametrize("kind", WRITERS)
@pytest.mark.parametrize(
    ("ranges", "message"),
    [
        ([("vllm_iteration(9): forward", 450, 400)], "1 iteration markers have no valid start"),
        ([("vllm_iteration(9): forward", 250, 425)], "overlap on one thread"),
        ([("vllm_iteration(9): forward", 220, 240)], "overlap on one thread"),
        ([("vllm_iteration(7): sample", 250, 350)], "overlap on one thread"),
        ([("vllm_iteration(8): sample", 400, 500)], "overlap on one thread"),
        ([("vllm_iteration(7): forward", 600, 700)], "repeats a marker"),
    ],
)
def test_constructed_markers_with_no_single_owner_are_refused(tmp_path, kind, ranges, message):
    path = WRITERS[kind](tmp_path / "x.x", [K("a", 210, 220, 230)], [*TWO_ITERATIONS, *ranges])
    with pytest.raises(ValueError, match=message):
        parse_captures([path])


def test_constructed_markers_that_only_touch_or_run_on_another_thread_are_kept(tmp_path):
    ranges = [*TWO_ITERATIONS, ("vllm_iteration(9): forward", 250, 450, THREAD + 1)]
    ranges.append(("vllm_iteration(10): forward", 500, 600))
    kernels = [K("a", 260, 270, 280), K("b", 260, 290, 300, tid=THREAD + 1), K("c", 500, 510, 520)]
    document = parse_captures([constructed_rocpd(tmp_path / "x.db", kernels, ranges)])
    assert document["iterations"] == [7, 9, 10]


def grid_trace(path: Path, kernels: list[K], grids: dict[int, object]) -> Path:
    """A constructed Kineto trace whose kernels starting at a key carry that grid."""
    constructed_kineto(path, kernels)
    trace = json.loads(path.read_text())
    for event in trace["traceEvents"]:
        if (start := round(event["ts"] * 1000)) in grids:
            event["args"]["grid"] = grids[start]
    path.write_text(json.dumps(trace))
    return path


@pytest.mark.parametrize("lacking", [None, [], [1], [1, None, 1]])
def test_constructed_sentinels_of_which_some_have_no_grid_are_refused(tmp_path, lacking):
    kernels = [sentinel(5, 100), K("a", None, 110, 120), sentinel(6, 130), K("b", None, 140, 150)]
    path = grid_trace(tmp_path / "x.json", kernels, {100: [1, 6, 1], 130: lacking})
    with pytest.raises(ValueError, match="1 of 2 sentinels have no launch grid"):
        parse_captures([path])


@pytest.mark.parametrize(("last", "closed"), [(0, True), (1, False), (None, False)])
def test_constructed_report_says_what_closes_the_last_sentinel_iteration(tmp_path, last, closed):
    kernels = [sentinel(0, 100), K("a", None, 110, 120), sentinel(1, 130), K("b", None, 140, 150)]
    path = constructed_kineto(tmp_path / "x.json", kernels)
    report = "\n".join(rocm_parse._report(parse_captures([path], iteration_end=last)))
    assert ("iteration 1 runs to the end of the capture" in report) is not closed
    assert "iteration 0 runs" not in report


def test_constructed_kernel_before_its_launch_is_reported(tmp_path):
    path = constructed_rocpd(tmp_path / "x.db", [K("a", 250, 240, 260)], TWO_ITERATIONS)
    document = parse_captures([path])
    assert document["captures"][0]["started_before_launch"] == 1
    assert "1 kernels start before their launch" in "\n".join(rocm_parse._report(document))


# --- incomplete or damaged files, constructed ------------------------------------


@pytest.mark.parametrize("kind", WRITERS)
@pytest.mark.parametrize(
    ("kernels", "message"),
    [
        ([K("", 210, 220, 230)], "1 dispatches have no kernel name"),
        ([K("a", 210, 0, 0)], "no valid start and end time"),
        ([K("a", 210, 230, 220)], "no valid start and end time"),
        ([], "no kernel dispatch"),
    ],
)
def test_constructed_incomplete_dispatches_are_refused(tmp_path, kind, kernels, message):
    with pytest.raises(ValueError, match=message):
        parse_captures([WRITERS[kind](tmp_path / "x.x", kernels, TWO_ITERATIONS)])


@pytest.mark.parametrize("kind", WRITERS)
def test_constructed_repeated_dispatch_is_refused(tmp_path, kind):
    kernels = [K("a", None, 220, 230, launch_id=4), K("a", None, 220, 230, launch_id=4)]
    with pytest.raises(ValueError, match=r"launch ids \[4\] appear on more than one"):
        parse_captures([WRITERS[kind](tmp_path / "x.x", kernels, TWO_ITERATIONS)])


@pytest.mark.parametrize("kind", WRITERS)
def test_constructed_dispatch_recorded_twice_under_two_ids_is_refused(tmp_path, kind):
    kernels = [K("a", 210, 220, 230), K("a", 211, 220, 230)]
    with pytest.raises(ValueError, match="1 kernels are recorded more than once"):
        parse_captures([WRITERS[kind](tmp_path / "x.x", kernels, TWO_ITERATIONS)])


@pytest.mark.parametrize(
    ("table", "column"),
    [
        ("dispatch", "dispatch_id"),
        ("dispatch", "start"),
        ("dispatch", "end"),
        ("dispatch", "stream_id"),
        ("dispatch", "queue_id"),
        ("host call", "tid"),
        ("host call", "start"),
        ("marker", "end"),
        ("process", "pid"),
    ],
)
def test_constructed_rocpd_null_is_named_and_counted(tmp_path, monkeypatch, table, column):
    """AMD's tables declare these NOT NULL; a tool that copies rows may not."""
    monkeypatch.setitem(globals(), "SCHEMA", SCHEMA.replace("NOT NULL", ""))
    tables = constructed_tables([K("a", 210, 220, 230)], TWO_ITERATIONS[1:2])
    tables["info_process"] = [{"id": 9, "nid": 1, "pid": 9}]
    row = {
        "dispatch": tables["kernel_dispatch"][0],
        "host call": tables["region"][0],
        "marker": tables["region"][1],
        "process": tables["info_process"][0],
    }[table]
    row[column] = None
    with pytest.raises(ValueError, match=f"1 {table} rows have no {column}"):
        read_capture(write_rocpd(tmp_path / "x.db", tables))


@pytest.mark.parametrize("column", ["grid_size_y", "workgroup_size_y"])
def test_constructed_rocpd_sentinel_without_a_grid_is_counted(tmp_path, monkeypatch, column):
    monkeypatch.setitem(globals(), "SCHEMA", SCHEMA.replace("NOT NULL", ""))
    tables = constructed_tables([sentinel(5, 100), K("a", None, 110, 120), sentinel(6, 130)])
    tables["kernel_dispatch"][0][column] = None
    with pytest.raises(ValueError, match="1 of 2 sentinels have no launch grid"):
        parse_captures([write_rocpd(tmp_path / "x.db", tables)])


def test_constructed_rocpd_null_agent_is_refused(tmp_path, monkeypatch):
    monkeypatch.setitem(globals(), "SCHEMA", SCHEMA.replace("NOT NULL", ""))
    tables = constructed_tables([K("a", 210, 220, 230), K("b", 211, 231, 240)])
    tables["kernel_dispatch"][0]["agent_id"] = None
    with pytest.raises(ValueError, match="exactly one GPU"):
        read_capture(write_rocpd(tmp_path / "x.db", tables))


def test_constructed_rocpd_dispatch_without_a_kernel_symbol_is_refused(tmp_path):
    with pytest.raises(ValueError, match="no kernel name"):
        parse_captures([constructed_rocpd(tmp_path / "x.db", [K(None, 210, 220, 230)])])


def test_constructed_rocpd_queues_without_streams_are_refused(tmp_path):
    tables = constructed_tables([K("a", 210, 220, 230, stream=0), K("b", 211, 221, 231, stream=0)])
    tables["kernel_dispatch"][1]["queue_id"] = 2
    with pytest.raises(ValueError, match="did not record HIP streams"):
        read_capture(write_rocpd(tmp_path / "x.db", tables))


def test_constructed_rocpd_must_hold_one_process_and_one_gpu(tmp_path):
    kernels = [K("a", 210, 220, 230), K("b", 211, 231, 240)]
    tables = constructed_tables(kernels)
    tables["kernel_dispatch"][1]["agent_id"] = 3
    with pytest.raises(ValueError, match="exactly one GPU"):
        read_capture(write_rocpd(tmp_path / "gpus.db", tables))
    tables = constructed_tables(kernels)
    tables["info_process"] = [{"id": 9, "nid": 1, "pid": 9}, {"id": 10, "nid": 1, "pid": 10}]
    with pytest.raises(ValueError, match="holds 2 processes"):
        read_capture(write_rocpd(tmp_path / "processes.db", tables))


def test_constructed_foreign_files_are_refused(tmp_path):
    database = tmp_path / "nsys.sqlite"
    connection = sqlite3.connect(database)
    connection.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start INTEGER)")
    connection.commit()
    connection.close()
    with pytest.raises(ValueError, match="not a rocpd database"):
        read_capture(database)
    other = tmp_path / "other.json"
    other.write_text("{}")
    with pytest.raises(ValueError, match="not a Kineto trace"):
        read_capture(other)
    truncated = tmp_path / "truncated.json.gz"
    truncated.write_bytes(REAL_KINETO.read_bytes()[:3000])
    with pytest.raises(EOFError):
        read_capture(truncated)


@pytest.mark.parametrize("field", ["correlation", "device", "stream", "ts", "dur"])
def test_constructed_kineto_kernel_missing_a_field_is_refused(tmp_path, field):
    path = constructed_kineto(tmp_path / "x.json", [K("a", None, 220, 230)], TWO_ITERATIONS)
    trace = json.loads(path.read_text())
    kernel = next(event for event in trace["traceEvents"] if event["cat"] == "kernel")
    holder = kernel if field in kernel else kernel["args"]
    for damage in (lambda: holder.update({field: None}), lambda: holder.pop(field)):
        damage()
        path.write_text(json.dumps(trace))
        with pytest.raises(ValueError, match=f"kernel event 'a' has no {field}"):
            read_capture(path)


def test_constructed_kineto_kernel_without_a_duration_event_is_refused(tmp_path):
    path = constructed_kineto(tmp_path / "x.json", [K("a", None, 220, 230)], TWO_ITERATIONS)
    trace = json.loads(path.read_text())
    next(event for event in trace["traceEvents"] if event["cat"] == "kernel")["ph"] = "B"
    path.write_text(json.dumps(trace))
    with pytest.raises(ValueError, match="has phase 'B', not a complete event"):
        read_capture(path)


def test_constructed_kineto_absolute_timestamps_keep_their_nanoseconds(tmp_path):
    path = tmp_path / "x.json"
    path.write_text(
        '{"traceEvents": [{"ph": "X", "cat": "kernel", "name": "a", "pid": 0, "tid": 1,'
        ' "ts": 1735632360123456.789, "dur": 0.123,'
        ' "args": {"device": 0, "stream": 1, "correlation": 3}}]}'
    )
    (item,) = read_capture(path).dispatches
    assert (item.start_ns, item.end_ns) == (1735632360123456789, 1735632360123456912)


# --- several ranks, constructed --------------------------------------------------

RCCL = "ncclDevKernel_Generic"


def rank_kernels(shift: int = 0) -> list[K]:
    return [
        K("gemm", 210, 220 + shift, 240),
        K(RCCL, 220, 245, 260),
        K("gemm", 410, 420, 440 + shift),
        K(RCCL, 420, 455, 470),
    ]


@pytest.mark.parametrize("kind", WRITERS)
def test_constructed_ranks_become_the_devices_of_one_document(tmp_path, kind):
    # Every process sees its own GPU as the same local device.
    paths = [
        WRITERS[kind](tmp_path / f"rank{rank}.x", rank_kernels(rank), TWO_ITERATIONS)
        for rank in range(3)
    ]
    document = parse_captures(paths)

    assert document["device_ids"] == [0, 1, 2]
    assert document["dp_rank_by_device"] == {"0": 0, "1": 0, "2": 0}
    assert document["step_alignment"]["rule"] == "iteration_index"
    assert document["step_alignment"]["unpaired_steps_by_device"] == {}
    names = owned_names(document)
    assert all(names[rank, 7, "forward"] == ["gemm", RCCL] for rank in range(3))
    sequence = document["kernel_sequences"]["forward"]["unique_sequences"]
    assert len(sequence) == 1
    assert [item["device_id"] for item in sequence[0]["occurrences"]] == [0, 1, 2]
    assert document["collectives_disjoint_across_ranks"] == {
        "compared": 2,
        "disjoint": 0,
        "largest_gap_ns": 0,
        "windows_with_unequal_counts": 0,
    }


def test_constructed_clock_offset_between_ranks_shows_in_the_collectives(tmp_path, capsys):
    late = [K(k.name, k.launch, k.start + 18, k.end + 18) for k in rank_kernels()]
    paths = [
        constructed_rocpd(tmp_path / "rank0.db", rank_kernels(), TWO_ITERATIONS),
        constructed_rocpd(tmp_path / "rank1.db", late, TWO_ITERATIONS),
    ]
    status = rocm_parse.main(
        ["--captures", *map(str, paths), "--output", str(tmp_path / "parsed.json"),
         "--sequences-output", str(tmp_path / "s.json")]
    )  # fmt: skip
    assert status == 0
    assert "WARNING: 2 of 2 collectives do not overlap across ranks" in capsys.readouterr().out


def test_constructed_ranks_on_different_clocks_are_refused(tmp_path):
    first = constructed_rocpd(tmp_path / "rank0.db", rank_kernels(), TWO_ITERATIONS)
    other_node = constructed_rocpd(
        tmp_path / "rank1.db", rank_kernels(), TWO_ITERATIONS, node={**NODE, "machine_id": "node-b"}
    )
    with pytest.raises(ValueError, match="not on one clock"):
        parse_captures([first, other_node])

    traces = [
        constructed_kineto(
            tmp_path / f"rank{rank}.json", rank_kernels(rank), TWO_ITERATIONS,
            baseTimeNanoseconds=rank,
        )
        for rank in range(2)
    ]  # fmt: skip
    with pytest.raises(ValueError, match="not on one clock"):
        parse_captures(traces)

    shifted = [K(k.name, k.launch, k.start + 9000, k.end + 9000) for k in rank_kernels()]
    apart = constructed_rocpd(tmp_path / "apart_rank1.db", shifted, TWO_ITERATIONS)
    with pytest.raises(ValueError, match="iteration 7: one rank's kernels start"):
        parse_captures([first, apart])


def test_constructed_captures_given_as_the_wrong_ranks_are_refused(tmp_path):
    make = constructed_rocpd
    ranks = [make(tmp_path / f"rank{r}.db", rank_kernels(r), TWO_ITERATIONS) for r in range(2)]
    with pytest.raises(ValueError, match="given as rank 0 but is named rank 1"):
        parse_captures(ranks[::-1])
    copy = tmp_path / "copy.db"
    copy.write_bytes(ranks[0].read_bytes())
    with pytest.raises(ValueError, match="one capture is given for more than one rank"):
        parse_captures([ranks[0], copy])
    trace = constructed_kineto(tmp_path / "t.json", rank_kernels(), TWO_ITERATIONS)
    with pytest.raises(ValueError, match="mix rocpd and Kineto"):
        parse_captures([ranks[0], trace])
    stated = constructed_kineto(
        tmp_path / "u.json", rank_kernels(), TWO_ITERATIONS, distributedInfo={"rank": 3}
    )
    with pytest.raises(ValueError, match="given as rank 0 but states rank 3"):
        parse_captures([stated])
    replicas = [
        make(tmp_path / f"dp{r}_tp0_rank{r}.db", rank_kernels(r), TWO_ITERATIONS) for r in range(2)
    ]
    with pytest.raises(ValueError, match="data-parallel ranks"):
        parse_captures(replicas)


@pytest.mark.parametrize("lacking", [0, 1])
@pytest.mark.parametrize("ranges", [TWO_ITERATIONS[:2], TWO_ITERATIONS])
def test_constructed_iteration_one_rank_lacks_is_left_out_and_named(tmp_path, lacking, ranges):
    """The rank has no marker for iteration 8, or a complete marker without kernels."""
    paths = [
        constructed_rocpd(tmp_path / f"rank{rank}.db", rank_kernels(rank)[:2], ranges)
        if rank == lacking
        else constructed_rocpd(tmp_path / f"rank{rank}.db", rank_kernels(rank), TWO_ITERATIONS)
        for rank in range(2)
    ]
    document = parse_captures(paths)

    assert document["iterations"] == [7]
    assert document["iterations_left_out"] == [
        {
            "iteration": 8,
            "ranks_without_kernels": [lacking],
            "ranks_with_other_phases": [],
            "ranks_without_next_sentinel": [],
        }
    ]
    summary = document["captures"][1 - lacking]
    assert (summary["in_iterations"], summary["in_left_out_iterations"]) == (2, 2)
    # Both ranks also have an empty preprocess range, which is no reason.
    assert "left out: iteration 8 has no kernels from ranks" in "\n".join(
        rocm_parse._report(document)
    )


def test_constructed_ranks_without_a_common_iteration_are_refused(tmp_path):
    first = constructed_kineto(tmp_path / "rank0.json", rank_kernels()[:2], TWO_ITERATIONS[:2])
    second = constructed_kineto(tmp_path / "rank1.json", rank_kernels(1)[2:], TWO_ITERATIONS[2:])
    with pytest.raises(ValueError, match="no requested iteration is complete on every rank"):
        parse_captures([first, second])


def test_constructed_iteration_with_other_phases_on_one_rank_is_left_out(tmp_path):
    other = [*TWO_ITERATIONS[:2], ("vllm_iteration(8): sample", 400, 500)]
    first = constructed_kineto(tmp_path / "rank0.json", rank_kernels(), TWO_ITERATIONS)
    second = constructed_kineto(tmp_path / "rank1.json", rank_kernels(1), other)
    document = parse_captures([first, second])
    assert document["iterations"] == [7]
    assert document["iterations_left_out"][0]["ranks_with_other_phases"] == [1]


@pytest.mark.parametrize("missing", [[0, 1], [1]])
def test_constructed_ranks_that_do_not_state_their_clock_are_refused(tmp_path, missing):
    traces, databases = [], []
    for rank in range(2):
        clock = {"baseTimeNanoseconds": None} if rank in missing else {}
        node = {**NODE, "machine_id": " " if rank in missing else "node-a"}
        kernels = rank_kernels(rank)
        traces.append(
            constructed_kineto(tmp_path / f"rank{rank}.json", kernels, TWO_ITERATIONS, **clock)
        )
        databases.append(
            constructed_rocpd(tmp_path / f"rank{rank}.db", kernels, TWO_ITERATIONS, node=node)
        )
    for paths in (traces, databases):
        with pytest.raises(ValueError, match="do not state their clock"):
            parse_captures(paths)
        parse_captures(paths[:1])  # nothing to compare


# --- the normalized format -------------------------------------------------------


def test_constructed_files_have_the_nsys_layout_and_pass_label_coverage(tmp_path):
    paths = [
        constructed_rocpd(tmp_path / f"rank{rank}.db", rank_kernels(rank), TWO_ITERATIONS)
        for rank in range(2)
    ]
    parsed, sequences = tmp_path / "parsed.json", tmp_path / "kernel_sequences.json"
    argv = ["parse-rocm", "--captures", *map(str, paths)]
    argv += ["--output", str(parsed), "--sequences-output", str(sequences)]
    assert alignment_main(argv) == 0

    on_disk = json.loads(parsed.read_text())
    assert on_disk["schema_version"] == 6
    assert on_disk["kernel_rows"]["rows"] == 8
    assert "jit_module_loads" not in on_disk
    document = read_parsed(parsed)
    assert owned_names(
        {**document, "kernel_names": {int(k): v for k, v in document["kernel_names"].items()}}
    )[1, 8, "forward"] == ["gemm", RCCL]

    # Same keys as the nsys producer, but for the compile fields ROCm has not got.
    ranges = rocm_parse._range_stats(
        rocm_parse.Window(7, "forward", 200, 300), rocm_parse.Worker(9, 9, "w", 0), "all"
    )
    (detail,) = build_iteration_details([ranges], {}, build_kernel_name_index([ranges])[0])
    compile_fields = {"jit_module_loads", "jit_stall_ns"}
    assert set(document["iteration_details"][0]) == set(detail) - compile_fields
    assert set(document["iteration_details"][0]["ranges"][0]) == (
        set(detail["ranges"][0]) - compile_fields - {"metrics"}
    )
    catalog = json.loads(sequences.read_text())
    assert (catalog["schema_version"], catalog["encoding"]) == (5, "folded-v2")


def test_constructed_schedule_parses_like_the_same_schedule_from_nsys(tmp_path):
    """One schedule, written as an nsys export and as rocpd: same kernels, same sequences."""
    kernels = [
        K("gemm", 150, 160, 170),
        K("norm", 210, 350, 380),
        K("copy", 220, 355, 360, stream=2),
        K("gemm", 310, 390, 395),
        K("norm", 410, 450, 470),
    ]
    process = 7 << 24
    connection = sqlite3.connect(tmp_path / "trace.sqlite")
    connection.executescript(
        """
        CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT);
        CREATE TABLE PROCESSES (globalPid INTEGER, pid INTEGER, name TEXT);
        CREATE TABLE NVTX_EVENTS (
            start INTEGER, end INTEGER, globalTid INTEGER, text TEXT, textId INTEGER);
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (
            start INTEGER, end INTEGER, deviceId INTEGER, streamId INTEGER, globalPid INTEGER,
            demangledName INTEGER, shortName INTEGER, correlationId INTEGER);
        CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (
            start INTEGER, end INTEGER, globalTid INTEGER, correlationId INTEGER, nameId INTEGER);
        INSERT INTO StringIds VALUES (99, 'cuLaunchKernel');
        """
    )
    connection.execute("INSERT INTO PROCESSES VALUES (?, 9, 'VLLM::Worker')", (process,))
    names = sorted({item.name for item in kernels})
    connection.executemany("INSERT INTO StringIds VALUES (?, ?)", list(enumerate(names)))
    for ordinal, item in enumerate(kernels, start=1):
        name = names.index(item.name)
        connection.execute(
            "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, 0, ?, ?, ?, ?, ?)",
            (item.start, item.end, item.stream, process, name, name, ordinal),
        )
        connection.execute(
            "INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?, ?, ?, ?, 99)",
            (item.launch, item.launch + 1, process + 9, ordinal),
        )
    connection.executemany(
        "INSERT INTO NVTX_EVENTS VALUES (?, ?, ?, ?, NULL)",
        [(start, end, process + 9, label) for label, start, end in TWO_ITERATIONS],
    )
    connection.commit()
    connection.close()

    nsys = nsys_parse_trace(tmp_path / "trace.sqlite", None)
    rocm = parse_captures([constructed_rocpd(tmp_path / "x.db", kernels, TWO_ITERATIONS)])

    assert owned_names(rocm) == owned_names(nsys)
    same = "kernel_sequences kernel_names by_phase by_stage all iterations step_alignment".split()
    for field in [*same, "scanned_kernel_rows", "device_ids", "dp_rank_by_device"]:
        assert rocm[field] == nsys[field], field
