"""Static addresses for one iteration of one rank: `python -m launcher export … --rank R --layout`.

The input is one run of `--memory --json`: every storage with the calls that touch it, and the
workspace each kernel declares. Three regions, each from address 0:

- held: parameters, request state, and workspaces whose content is kept across calls. Never shared.
- fixed: workspaces that need a fixed address but not their content, one buffer per share key.
- pool: activations, ports, and workspaces of one launch. Two buffers whose lifetimes overlap never
  share a byte.

What the listing gives no size for is returned as unplaced, with the reason; it is never dropped. A
storage that only calls without a kernel in this batch touch (the prefill side of a decode batch)
needs no memory, and is returned as untouched.
"""

from __future__ import annotations

import re
from bisect import insort
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import islice
from typing import Any

#: FlashInfer carves its workspace at 256 bytes (`TensorAllocator::kAlignment` in
#: trtllm_fused_moe_kernel_launcher.cu), and vLLM the views of its shared scratch
#: (`get_simultaneous` in v1/worker/workspace.py). Nothing read so far asks for more.
ALIGNMENT = 256

#: Said beside such a workspace wherever it is printed.
ZERO_ON_ENTRY = "must be zeroed before every launch"

HELD, FIXED, POOL = "held", "fixed", "pool"
REGIONS = (HELD, FIXED, POOL)
_HELD_KINDS = ("parameter", "parameter gradient", "optimizer state", "request state")
_WORKSPACE_REGION = {"persistent": HELD, "fixed_address": FIXED, "during_launch": POOL}


class LayoutError(Exception):
    """The listing cannot be laid out, or a layout breaks a rule."""


@dataclass(frozen=True)
class Buffer:
    """Bytes needed from the first to the last position of the recorded calls, both included."""

    name: str
    region: str
    bytes: int
    first: int
    last: int
    #: Its kernel expects zeros: clear it before every launch that uses it.
    zero_on_entry: bool = False


@dataclass(frozen=True)
class Layout:
    offsets: Mapping[str, int]
    buffers: tuple[Buffer, ...]
    #: (name, why): what is in memory but has no address here.
    unplaced: tuple[tuple[str, str], ...]
    #: No kernel of this batch touches these.
    untouched: tuple[str, ...] = ()

    def in_region(self, region: str) -> list[Buffer]:
        return [buffer for buffer in self.buffers if buffer.region == region]

    def peak(self, region: str) -> int:
        return max((self.offsets[b.name] + b.bytes for b in self.in_region(region)), default=0)


def _is_taken(call: Mapping[str, Any]) -> bool:
    return all(condition["met"] for condition in call["conditions"])


def _hands_input_on(call: Mapping[str, Any]) -> bool:
    return (call["not_launched_because"] or "").startswith("the op hands its input on")


def touching_calls(run: Mapping[str, Any], storage: Mapping[str, Any]) -> list[int]:
    """The calls that use a storage in this batch: not an op that has kernels and launches none."""
    return [
        position
        for position in storage["calls"]
        if (call := run["calls"][position])["kind"] != "op"
        or call["launched"]
        or not call["kernels"]
        or _hands_input_on(call)
    ]


def named_storages(run: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The storages, one whose name repeats called `name~2` and so on from the second one on."""
    seen: dict[str, int] = {}
    named = []
    for storage in run["storages"]:
        name = storage["storage"]
        seen[name] = seen.get(name, 0) + 1
        named.append({**storage, "storage": name if seen[name] == 1 else f"{name}~{seen[name]}"})
    return named


def _joined_storages(run: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The storages. Where an op hands its first input on, its output is that input."""
    storages = named_storages(run)
    by_id = {storage["id"]: storage for storage in storages if storage["id"] is not None}
    replaced: list[dict[str, Any]] = []
    for call in run["calls"]:
        if not (_hands_input_on(call) and _is_taken(call)):
            continue
        source, output = (by_id[call[side][0]["storage_id"]] for side in ("reads", "writes"))
        if source is output:
            continue
        source["calls"] = sorted({*source["calls"], *output["calls"]})
        source["held_by"] = [*source["held_by"], *output["held_by"]]
        by_id.update({key: source for key, storage in by_id.items() if storage is output})
        replaced.append(output)
    return [storage for storage in storages if not any(storage is one for one in replaced)]


def _stream_ends(calls: Sequence[Mapping[str, Any]]) -> dict[int, int]:
    """Position of each call on a stream → the wait that ends it, or the end of the program."""
    waits: dict[int, int] = {}
    for position, call in enumerate(calls):
        if call["kind"] == "wait" and _is_taken(call):
            waits.setdefault(call["async_handle"], position)
    return {
        position: max(position, waits.get(call["async_handle"], len(calls) - 1))
        for position, call in enumerate(calls)
        if call["stream"] is not None and _is_taken(call)
    }


def buffers_of(
    run: Mapping[str, Any],
    layers: tuple[int, int] | None = None,
    sizes: Mapping[str, int] | None = None,
) -> tuple[list[Buffer], list[tuple[str, str]], list[str]]:
    """The buffers of a listed run, what it gives no size for, and what this batch does not touch.

    `layers`: only the calls of these layers (first, last); what they read is there from their first
    call on, and what a later call still reads lasts to their last. `sizes`: bytes by storage or
    share key, in place of the listing's.
    """
    calls, sizes = run["calls"], dict(sizes or {})
    if run["rank"] is None and any(call["ranks"] for call in calls):
        raise LayoutError("the listing holds several ranks; list one with --rank")
    shown = range(len(calls))
    if layers is not None:
        inside = [
            position
            for position, call in enumerate(calls)
            if call["layer"] is not None and layers[0] <= call["layer"] <= layers[1]
        ]
        if not inside:
            raise LayoutError(f"no call of layers {layers[0]}-{layers[1]}")
        shown = range(inside[0], inside[-1] + 1)
    ends = _stream_ends(calls)
    # A call another stream still runs is not over when the layer's last call is recorded.
    start = shown[0] if shown else 0
    stop = max((ends.get(position, position) for position in shown), default=0)
    buffers: list[Buffer] = []
    unplaced: list[tuple[str, str]] = []
    untouched: list[str] = []

    def add(
        name: str,
        region: str,
        size: int | None,
        first: int,
        last: int,
        why: str,
        zeroed: bool = False,
    ) -> None:
        size = sizes.pop(name, size)
        if size is None:
            unplaced.append((name, why))
        elif size > 0:
            buffers.append(Buffer(name, region, size, first, last, zeroed))

    for storage in _joined_storages(run):
        name, uses = storage["storage"], touching_calls(run, storage)
        if not any(position in shown for position in storage["calls"]):
            continue
        in_region = HELD if storage["kind"] in _HELD_KINDS else POOL
        if not uses and in_region == POOL:
            untouched.append(name)
            continue
        written, writes = storage["first_write"], storage["in_place_writes"]
        if written is not None and written not in uses:
            # Its first writer has no kernel here: from the next write on, if nothing reads it
            # before.
            written = uses[0] if uses and uses[0] in writes else written
        from_outside = written is None or storage["calls"][0] < storage["first_write"]
        first = 0 if from_outside or storage["kind"] != "activation" else written
        # Every use, not only the last of each stream: an earlier one may wait longer.
        last = max((ends.get(position, position) for position in uses), default=first)
        if any(holder.startswith("output port") for holder in storage["held_by"]):
            last = len(calls) - 1
        why = "its rows are not known on this batch"
        if storage["kind"] == "request state":
            why = "the engine sizes this cache, not the batch"
        if first <= stop and last >= start:
            add(name, in_region, storage["bytes"], max(first, start), min(last, stop), why)

    shared: dict[str, tuple[str, int, bool]] = {}
    for position in shown:
        for kernel in calls[position]["kernels"]:
            if not kernel["launches"]:
                continue
            place = f"#{position} {kernel['slot']}"
            if kernel["workspaces"] is None:
                backends = kernel["launches"][0]["candidate_backends"] or []
                kind = f"{kernel['kind']}/{'|'.join(backends)}"
                unplaced.append((f"{place} workspace", f"{kind} does not declare one"))
                continue
            for workspace in kernel["workspaces"]:
                region, key = _WORKSPACE_REGION[workspace["kind"]], workspace["share_key"]
                zeroed = workspace["zero_on_entry"]
                if key is None:
                    # The kernels of one call may hand it on to each other, so it lasts as long as
                    # the call.
                    end = ends.get(position, position)
                    name = f"{place} {workspace['name']}"
                    add(name, region, workspace["bytes"], position, end, "", zeroed)
                else:
                    known_region, size, known_zeroed = shared.get(key, (region, 0, False))
                    if known_region != region:
                        raise LayoutError(f"workspace {key} is both {known_region} and {region}")
                    size = max(size, workspace["bytes"])
                    shared[key] = (region, size, zeroed or known_zeroed)
    for key, (region, size, zeroed) in shared.items():
        add(key, region, size, start, stop, "", zeroed)
    if sizes:
        raise LayoutError(f"no storage or workspace is named {', '.join(sorted(sizes))}")
    return buffers, unplaced, untouched


def _aligned(size: int) -> int:
    return -(-size // ALIGNMENT) * ALIGNMENT


def lay_out(
    buffers: Iterable[Buffer],
    unplaced: Iterable[tuple[str, str]] = (),
    untouched: Iterable[str] = (),
) -> Layout:
    """Largest first, each at the lowest offset free for its whole lifetime."""
    buffers = tuple(buffers)
    offsets: dict[str, int] = {}
    for region in REGIONS:
        placed: list[tuple[int, int, Buffer]] = []  # (offset, end), by offset
        own = [buffer for buffer in buffers if buffer.region == region]
        for buffer in sorted(own, key=lambda b: (-b.bytes, b.first, b.name)):
            offset = 0
            for taken, end, other in placed:
                apart = other.last < buffer.first or buffer.last < other.first
                if region == POOL and apart:
                    continue
                if offset + buffer.bytes <= taken:
                    break
                offset = max(offset, _aligned(end))
            offsets[buffer.name] = offset
            insort(placed, (offset, offset + buffer.bytes, buffer), key=lambda entry: entry[:2])
    return Layout(offsets, buffers, tuple(unplaced), tuple(untouched))


def check(layout: Layout) -> None:
    """Every pair, from buffers and offsets alone: raises `LayoutError` on the first broken rule."""
    if len({buffer.name for buffer in layout.buffers}) != len(layout.buffers):
        raise LayoutError("two buffers share a name")
    for buffer in layout.buffers:
        if buffer.name not in layout.offsets:
            raise LayoutError(f"{buffer.name} has no address")
        if layout.offsets[buffer.name] < 0 or layout.offsets[buffer.name] % ALIGNMENT:
            raise LayoutError(f"{buffer.name} is not aligned to {ALIGNMENT}")
    for region in REGIONS:
        # By start, so the buffers after one that share bytes with it come first.
        own = sorted(
            (
                (layout.offsets[buffer.name], layout.offsets[buffer.name] + buffer.bytes, buffer)
                for buffer in layout.in_region(region)
            ),
            key=lambda entry: entry[0],
        )
        for index, (_, end, one) in enumerate(own):
            for low, other_end, other in islice(own, index + 1, None):
                if low >= end:
                    break
                together = other.first <= one.last and one.first <= other.last
                high = min(end, other_end)
                if low < high and (together or region != POOL):
                    raise LayoutError(f"{one.name} and {other.name} share bytes {low}-{high}")


def replay(run: Mapping[str, Any], layout: Layout) -> None:
    """Runs the listed calls over the pool: raises `LayoutError` when one uses bytes that another
    buffer has written over.

    It takes no lifetime from the layout, so it also finds one that ends too early. A call on a
    stream runs at any time up to its wait, so what it uses must still be intact there.
    """
    pool = {b.name: (layout.offsets[b.name], b.bytes) for b in layout.in_region(POOL)}
    first = min((b.first for b in layout.buffers), default=0)
    last = max((b.last for b in layout.buffers), default=-1)
    storages = named_storages(run)
    names = {storage["id"]: storage["storage"] for storage in storages}
    # Position → its buffers. Those a call of the program writes first hold nothing before.
    uses: dict[int, list[str]] = {}
    for storage in storages:
        for position in storage["calls"]:
            uses.setdefault(position, []).append(storage["storage"])
    empty = {
        storage["storage"]
        for storage in storages
        if storage["calls"][0] == storage["first_write"] and storage["first_write"] >= first
    }
    # Position → the workspaces of its kernels, which `buffers_of` names after it.
    workspaces: dict[str, list[str]] = {}
    for name in pool:
        workspaces.setdefault(name.split(" ", 1)[0], []).append(name)
    stands_for: dict[str, str] = {}
    lost: dict[str, str] = {}  # buffer → who wrote over it
    pending: dict[int, set[str]] = {}

    def write(name: str) -> None:
        start, size = pool[name]
        lost.pop(name, None)
        for other, (other_start, other_size) in pool.items():
            if other != name and other_start < start + size and start < other_start + other_size:
                lost[other] = name

    def read(name: str, where: str) -> None:
        if name in lost:
            raise LayoutError(f"{where} uses {name}, which {lost[name]} has overwritten")

    for position, call in enumerate(run["calls"][: last + 1]):
        if position < first or any(not condition["met"] for condition in call["conditions"]):
            continue
        where = f"#{position} {call['name']}"
        if call["kind"] == "wait":
            for name in pending.pop(call["async_handle"], ()):
                read(name, f"{where}, the end of a stream,")
            continue
        if _hands_input_on(call):
            source, output = (names[call[side][0]["storage_id"]] for side in ("reads", "writes"))
            stands_for[output] = stands_for.get(source, source)
        elif call["kernels"] and not call["launched"]:
            continue
        operands = {stands_for.get(name, name) for name in uses.get(position, [])} & pool.keys()
        for name in sorted(operands - empty):
            read(name, where)
        scratch = workspaces.get(f"#{position}", [])
        for name in [*sorted(operands & empty), *scratch]:
            write(name)
        empty -= operands
        for name in sorted(operands):
            read(name, where)
        if call["stream"] is not None:
            pending.setdefault(call["async_handle"], set()).update([*scratch, *operands])
    for handle, held in pending.items():
        for name in held:
            read(name, f"stream region {handle}, never waited for,")
    for storage in storages:
        if any(holder.startswith("output port") for holder in storage["held_by"]):
            read(stands_for.get(storage["storage"], storage["storage"]), "the caller")


def lower_bound(layout: Layout) -> tuple[int, int]:
    """The most pool bytes needed at one moment, and that position: no layout has a lower peak."""
    change: dict[int, int] = {}
    for buffer in layout.in_region(POOL):
        change[buffer.first] = change.get(buffer.first, 0) + buffer.bytes
        change[buffer.last + 1] = change.get(buffer.last + 1, 0) - buffer.bytes
    live = most = where = 0
    for position in sorted(change):
        live += change[position]
        if live > most:
            most, where = live, position
    return most, where


def layout_json(layout: Layout) -> dict[str, Any]:
    bound, position = lower_bound(layout)
    return {
        "alignment": ALIGNMENT,
        "bytes": {region: layout.peak(region) for region in REGIONS},
        "pool_lower_bound": bound,
        "pool_fullest_at": position,
        "buffers": [
            {
                "name": buffer.name,
                "region": buffer.region,
                "offset": layout.offsets[buffer.name],
                "bytes": buffer.bytes,
                "first_call": buffer.first,
                "last_call": buffer.last,
                "zero_on_entry": buffer.zero_on_entry,
            }
            for buffer in layout.buffers
        ],
        "untouched": list(layout.untouched),
        "unplaced": [{"name": name, "why": why} for name, why in layout.unplaced],
    }


def layout_text(run: Mapping[str, Any], layout: Layout) -> str:
    bound, position = lower_bound(layout)
    peak = layout.peak(POOL)
    total = sum(layout.peak(region) for region in REGIONS)
    ratio = f"{peak / bound:.4f}" if bound else "-"
    rank = "" if run["rank"] is None else f" rank {'/'.join(map(str, run['rank']))}"
    lines = [
        f"== {run['model']} [{run['program']}]{rank} static addresses, aligned to {ALIGNMENT} B",
        f"long-lived {layout.peak(HELD)} B  fixed shared {layout.peak(FIXED)} B  "
        f"reusable pool {peak} B  total {total} B"
        + (f"  {len(layout.unplaced)} more unknown, not counted" if layout.unplaced else ""),
        f"lower bound of the pool {bound} B (bytes live at #{position})  peak/bound {ratio}",
        f"gaps in this rank's graph: {len(run['gaps'])}",
        f"tensors no kernel touches in this batch, using no memory: {len(layout.untouched)}",
    ]
    for region in REGIONS:
        lines.append(f"-- {region}")
        for buffer in sorted(
            layout.in_region(region), key=lambda b: (layout.offsets[b.name], b.first)
        ):
            span = f"  #{buffer.first}-#{buffer.last}" if region == POOL else ""
            zeroed = f"  {ZERO_ON_ENTRY}" if buffer.zero_on_entry else ""
            lines.append(
                f"   {layout.offsets[buffer.name]:>12} +{buffer.bytes:<12} "
                f"{buffer.name}{span}{zeroed}"
            )
    if layout.unplaced:
        lines.append(f"-- without an address: {len(layout.unplaced)}")
        folded: dict[tuple[str, str], list[str]] = {}
        for name, why in layout.unplaced:
            plain = re.sub(r"^#\d+ ", "", re.sub(r"\blayers\.\d+\.", "layers.N.", name))
            folded.setdefault((plain, why), []).append(name)
        lines += [
            f"   {plain}" + (f" ×{len(names)}" if len(names) > 1 else "") + f": {why}"
            for (plain, why), names in folded.items()
        ]
    return "\n".join(lines)
