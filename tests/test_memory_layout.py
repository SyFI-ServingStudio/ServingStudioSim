"""Static addresses from a listing (`launcher/memory_layout.py`), on listings written by hand."""

from __future__ import annotations

import random
from dataclasses import replace

import pytest

from launcher import kernel_listing
from launcher.memory_layout import (
    ALIGNMENT,
    FIXED,
    HELD,
    POOL,
    Buffer,
    LayoutError,
    buffers_of,
    check,
    lay_out,
    layout_json,
    layout_text,
    lower_bound,
    replay,
)


def _call(name: str, layer: int | None = 0, workspaces: list | None = (), **changes) -> dict:
    launch = {"input": {}, "candidate_backends": ["b"]}
    kernel = {
        "slot": name,
        "kind": "k",
        "launches": [launch],
        "workspaces": None if workspaces is None else list(workspaces),
    }
    return {
        "name": name,
        "kind": "op",
        "layer": layer,
        "ranks": [],
        "stream": None,
        "async_handle": None,
        "conditions": [],
        "launched": True,
        "not_launched_because": None,
        "kernels": [kernel],
        **changes,
    }


def _wait(handle: int, met: bool = True) -> dict:
    conditions = [{"when": "x", "met": met}]
    return _call("wait", kind="wait", async_handle=handle, conditions=conditions, kernels=[])


def _storage(name: str, calls: list[int], size: int | None = 512, **changes) -> dict:
    return {
        "storage": name,
        "id": name,
        "kind": "activation",
        "bytes": size,
        "calls": calls,
        "first_write": calls[0],
        "in_place_writes": [],
        "last_use": [{"stream": None, "call": calls[-1]}],
        "held_by": [],
        "aliases": [],
        **changes,
    }


def _run(calls: list[dict], storages: list[dict], rank: list[int] | None = None) -> dict:
    run = {"model": "m", "program": "p", "rank": rank, "gaps": []}
    return {**run, "calls": calls, "storages": storages}


def _workspace(
    name: str,
    size: int,
    kind: str = "during_launch",
    key: str | None = None,
    zeroed: bool = False,
) -> dict:
    return {
        "name": name, "bytes": size, "kind": kind, "share_key": key, "zero_on_entry": zeroed,
    }  # fmt: skip


def _spans(run: dict, **options) -> dict[str, tuple[str, int, int, int]]:
    buffers, _, _ = buffers_of(run, **options)
    return {b.name: (b.region, b.bytes, b.first, b.last) for b in buffers}


def test_lifetimes_and_regions() -> None:
    calls = [_call("a"), _call("b"), _call("c"), _call("d")]
    storages = [
        _storage("x", [0, 2]),
        _storage("weight", [1], kind="parameter", first_write=None, held_by=["parameter"]),
        _storage("in", [1], kind="input port", first_write=None, held_by=["input port"]),
        _storage("updated", [1, 2], first_write=2),
        _storage("out", [1], held_by=["output port outputs"]),
    ]
    assert _spans(_run(calls, storages)) == {
        "x": (POOL, 512, 0, 2),
        "weight": (HELD, 512, 0, 1),
        "in": (POOL, 512, 0, 1),
        "updated": (POOL, 512, 0, 2),
        "out": (POOL, 512, 1, 3),
    }


def test_a_use_on_a_stream_lasts_to_its_wait() -> None:
    """Also an earlier use whose wait comes after the last one, and a wait this batch skips."""
    side = {"stream": "side"}
    calls = [
        _call("a", async_handle=1, **side),
        _call("b", async_handle=2, **side),
        _wait(2),
        _wait(1, met=False),
        _wait(1),
        _call("c", async_handle=3, **side),
        _call("d"),
    ]
    run = _run(calls, [_storage("x", [0, 1]), _storage("y", [1]), _storage("z", [5])])
    spans = _spans(run)
    assert [spans[name][2:] for name in "xyz"] == [(0, 4), (1, 2), (5, 6)]


def test_workspaces() -> None:
    fixed = [_workspace("w", size, "fixed_address", "w") for size in (300, 700)]
    kept = _workspace("s", 40, "persistent", "s")
    calls = [
        _call("a", workspaces=[fixed[0], _workspace("tmp", 100)]),
        _call("b", workspaces=[fixed[1], kept]),
        _call("c", workspaces=None),
    ]
    run = _run(calls, [])
    assert _spans(run) == {
        "#0 a tmp": (POOL, 100, 0, 0),
        "w": (FIXED, 700, 0, 2),
        "s": (HELD, 40, 0, 2),
    }
    assert buffers_of(run)[1] == [("#2 c workspace", "k/b does not declare one")]
    lines, unknown = kernel_listing.workspace_lines(run)
    assert unknown == 1
    total = "workspace total: (1) largest launch 100 B, (2) 700 B, (3) 40 B; 1 more unknown"
    assert lines[-1] == total


def test_a_workspace_that_must_be_zero_says_so() -> None:
    shared = [_workspace("s", 40, "persistent", "s", zeroed) for zeroed in (True, False)]
    counters = _workspace("counters", 100, zeroed=True)
    calls = [_call("a", workspaces=[counters, shared[0]]), _call("b", workspaces=[shared[1]])]
    run = _run(calls, [_storage("x", [0, 1])])
    layout = lay_out(*buffers_of(run))
    zeroed = {b["name"] for b in layout_json(layout)["buffers"] if b["zero_on_entry"]}
    assert zeroed == {"#0 a counters", "s"}
    marked = [line for line in layout_text(run, layout).splitlines() if "must be zeroed" in line]
    assert len(marked) == 2
    lines, _ = kernel_listing.workspace_lines(run)
    assert "counters 100 (must be zeroed before every launch)" in lines[0]
    kept = "s  (3) contents must be kept, shared, must be zeroed before every launch"
    assert kept in lines[1]


def test_an_unknown_size_is_named_or_given() -> None:
    cache = _storage("cache", [0], None, kind="request state", first_write=None)
    run = _run([_call("a")], [cache, _storage("x", [0], None)])
    buffers, unplaced, _ = buffers_of(run)
    assert not buffers
    assert [name for name, _ in unplaced] == ["cache", "x"]
    assert "2 more unknown" in layout_text(run, lay_out(buffers, unplaced))
    assert _spans(run, sizes={"cache": 64, "x": 32}) == {
        "cache": (HELD, 64, 0, 0),
        "x": (POOL, 32, 0, 0),
    }
    with pytest.raises(LayoutError, match="named nobody"):
        buffers_of(run, sizes={"nobody": 1})


def test_layers_clip_lifetimes() -> None:
    calls = [_call("a", None), _call("b", 0), _call("c", 1), _call("d", 1), _call("e", 2)]
    storages = [_storage("stream", [0, 1, 2, 4]), _storage("x", [2, 3]), _storage("far", [1])]
    assert _spans(_run(calls, storages), layers=(1, 1)) == {
        "stream": (POOL, 512, 2, 3),
        "x": (POOL, 512, 2, 3),
    }
    with pytest.raises(LayoutError, match="no call of layers"):
        buffers_of(_run(calls, storages), layers=(7, 7))


def _idle(name: str, why: str = "the op launches nothing for this batch", **changes) -> dict:
    kernels = [{"slot": name, "kind": "k", "launches": [], "workspaces": None}]
    return _call(name, launched=False, not_launched_because=why, kernels=kernels, **changes)


def test_what_no_kernel_touches_takes_no_memory() -> None:
    """The prefill side of a decode batch. A buffer it writes first starts at the first kernel."""
    calls = [_idle("a"), _idle("b"), _call("c"), _call("d"), _idle("e")]
    storages = [
        _storage("prefill", [0, 1]),
        _storage("both", [1, 2, 3, 4], in_place_writes=[2]),
        _storage("cache", [0], kind="request state", first_write=None),
    ]
    run = _run(calls, storages)
    assert _spans(run) == {"both": (POOL, 512, 2, 3), "cache": (HELD, 512, 0, 0)}
    assert buffers_of(run)[2] == ["prefill"]


def test_an_op_that_hands_its_input_on_makes_no_buffer() -> None:
    calls = [
        _call("a"),
        _idle(
            "sigmoid",
            "the op hands its input on with this backend",
            reads=[{"storage_id": "x"}],
            writes=[{"storage_id": "y"}],
        ),
        _call("b"),
        _call("c"),
    ]
    storages = [
        _storage("x", [0, 1]),
        _storage("y", [1, 3]),
        _storage("z", [2]),
    ]
    run = _run(calls, storages)
    assert _spans(run) == {"x": (POOL, 512, 0, 3), "z": (POOL, 512, 2, 2)}
    layout = lay_out(*buffers_of(run))
    replay(run, layout)
    with pytest.raises(LayoutError, match="#3 c uses x, which z has overwritten"):
        replay(run, replace(layout, offsets={"x": 0, "z": 0}))


def test_one_name_twice_is_two_buffers() -> None:
    storages = [_storage("x", [0, 1], id=1), _storage("x", [1], id=2)]
    assert _spans(_run([_call("a"), _call("b")], storages)) == {
        "x": (POOL, 512, 0, 1),
        "x~2": (POOL, 512, 1, 1),
    }
    assert buffers_of(_run([], [])) == ([], [], [])


def test_the_replay_finds_what_is_overwritten() -> None:
    side = {"stream": "side", "async_handle": 1}
    calls = [_call("a"), _call("b", **side), _call("c"), _wait(1), _call("d")]
    storages = [
        _storage("x", [0, 1]),
        _storage("y", [2]),
        _storage("out", [4], held_by=["output port outputs"]),
    ]
    run = _run(calls, storages)
    layout = lay_out(*buffers_of(run))
    check(layout)
    replay(run, layout)
    with pytest.raises(LayoutError, match="the end of a stream, uses x, which y"):
        replay(run, replace(layout, offsets={"x": 0, "y": 0, "out": 0}))


def test_several_ranks_are_refused() -> None:
    with pytest.raises(LayoutError, match="--rank"):
        buffers_of(_run([_call("a", ranks=[0])], []))


def test_disjoint_lifetimes_share_bytes() -> None:
    chain = [Buffer(f"b{i}", POOL, 1000, i, i + 1) for i in range(6)]
    layout = lay_out([*chain, Buffer("w", HELD, 10, 0, 0), Buffer("v", HELD, 10, 5, 5)])
    check(layout)
    assert layout.peak(POOL) == 1024 + 1000
    assert lower_bound(layout) == (2000, 1)
    # Parameters stay, whenever they are used.
    assert layout.peak(HELD) == ALIGNMENT + 10


def test_the_checker_finds_each_broken_rule() -> None:
    one, two = Buffer("one", POOL, 300, 0, 2), Buffer("two", POOL, 300, 2, 3)
    good = lay_out([one, two])
    check(good)
    broken = [
        ({"one": 0, "two": 256}, "share bytes 256-300"),
        ({"one": 0, "two": 301}, "not aligned"),
        ({"one": 0}, "has no address"),
    ]
    for offsets, message in broken:
        with pytest.raises(LayoutError, match=message):
            check(replace(good, offsets=offsets))
    check(replace(good, buffers=(one, replace(two, first=3)), offsets={"one": 0, "two": 0}))
    held = (replace(one, region=HELD), replace(two, region=HELD, first=3))
    with pytest.raises(LayoutError, match="share bytes"):
        check(replace(good, buffers=held, offsets={"one": 0, "two": 0}))


def test_random_layouts_hold() -> None:
    rng = random.Random(0)
    for _ in range(50):
        buffers = []
        for index in range(40):
            first = rng.randrange(30)
            last = first + rng.randrange(8)
            region = rng.choice([POOL, POOL, POOL, HELD, FIXED])
            buffers.append(Buffer(f"b{index}", region, rng.randrange(1, 9000), first, last))
        layout = lay_out(buffers)
        check(layout)
        live = [
            sum(b.bytes for b in layout.in_region(POOL) if b.first <= at <= b.last)
            for at in range(40)
        ]
        assert lower_bound(layout) == (max(live), live.index(max(live)))
        assert layout.peak(POOL) >= max(live)
