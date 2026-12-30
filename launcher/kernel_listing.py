"""`python -m launcher export PRESET --batch CASE` — what a preset's model launches in
one iteration, call by call in the recorded order.

The preset is expanded as for a run, and one pool's arch goes to the binary's `unison-kernels`,
which builds the program through the simulator's own entry (`programs`) and evaluates
one batch. Structure only: no profile.db and no GPU, so a kernel is listed with every backend it
may run on, not the fastest one.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from . import memory_layout
from .exec import REPO_ROOT, _build_subprocess_env, binary_path, cargo_build
from .schema.loader import load_schema

#: Pool whose arch is one half of an AFD split → the binary's selector.
_AFD_POOLS = ("attn", "ffn")


class ListingError(Exception):
    """The preset, pool or batch cannot be listed; the message says why."""


def listing_config(
    candidate: Mapping[str, Any], pool: str | None, group: int = 0, *, build_type: str = "release"
) -> dict:
    """The binary's config for one pool of an expanded preset (without its batch)."""
    pools = candidate["pools"]
    if pool is None:
        if len(pools) != 1:
            raise ListingError(f"pick one pool with --pool: {', '.join(pools)}")
        (pool,) = pools
    if pool not in pools:
        raise ListingError(f"no pool {pool!r}; the preset has {', '.join(pools)}")
    chosen = pools[pool]["groups"][group]
    if "arch" not in chosen:
        raise ListingError(f"pool {pool!r} runs no model")
    selector = pool if candidate["deployment"] == "afd" and pool in _AFD_POOLS else "iter"
    arch = load_schema(build_type).prediction_arch(chosen["arch"], chosen.get("worker", {}))
    return {
        "arch": {selector: arch},
        "gpu": chosen["gpu"],
        "model_name": candidate["deployment"],
        "backends": {
            selector if selector != "iter" else "main": candidate.get("backends", {}).get(pool, {})
        },
    }


def read_batch(text: str) -> list[dict]:
    """`--batch`: a timing-predict case, as JSON or as a JSON/YAML file."""
    if not text.lstrip().startswith(("{", "[")):
        import yaml

        text = Path(text).read_text(encoding="utf-8")
        cases = yaml.safe_load(text)
    else:
        cases = json.loads(text)
    return cases if isinstance(cases, list) else [cases]


def list_kernels(
    config: dict,
    cases: list[dict],
    build_type: str,
    rank: Sequence[int] | None = None,
    moe_tile_tokens: int | None = None,
) -> dict:
    """The binary's listing of every program the batch runs; with `rank`, that rank's own calls
    joined into one graph. The fused MoE's workspace is unknown without `moe_tile_tokens`."""
    with tempfile.TemporaryDirectory(prefix="kernel-listing-") as scratch:
        cases_file = Path(scratch) / "cases.json"
        cases_file.write_text(json.dumps(cases))
        config_file = Path(scratch) / "config.json"
        config = {
            **config,
            "log_dir": scratch,
            "cases_file": str(cases_file),
            "listed_rank": rank,
            "moe_tile_tokens": moe_tile_tokens,
        }
        config_file.write_text(json.dumps(config))
        result = subprocess.run(
            [str(binary_path(build_type)), "unison-kernels", str(config_file)],
            cwd=REPO_ROOT,
            env=_build_subprocess_env(),
            capture_output=True,
            text=True,
        )
    if result.returncode != 0:
        raise ListingError(result.stderr.strip() or f"exit code {result.returncode}")
    return json.loads(result.stdout)


def selected(run: dict, call: str | None) -> list[dict]:
    """The calls whose name contains `call`."""
    return [entry for entry in run["calls"] if call is None or call in entry["name"]]


def _where(calls: Sequence[Mapping[str, Any]], position: int) -> str:
    entry = calls[position]
    layer = "" if entry["layer"] is None else f"L{entry['layer']}."
    rank = "".join(f"@r{rank}" for rank in entry["ranks"])
    return f"#{position} {layer}{entry['name']}{rank}"


def _tensor_text(tensor: Mapping[str, Any]) -> str:
    size = "×".join("?" if extent is None else str(extent) for extent in tensor["shape"])
    return f"{tensor['tensor']}[{size}] {tensor['dtype']}"


def _read_text(tensor: Mapping[str, Any], calls: Sequence[Mapping[str, Any]] | None) -> str:
    """A read; with `calls`, the listing of one rank, also the call it comes from."""
    text = _tensor_text(tensor)
    source = tensor["from_rank"]
    if calls is not None:
        if tensor["recorded_as"]:
            text += f" (this rank's own; the recording names {tensor['recorded_as']})"
        if tensor["written_by"] is not None:
            text += f" ← {_where(calls, tensor['written_by'])}"
        elif tensor["held_outside"]:
            text += f" ← {tensor['held_outside']}"
        elif source and source["stands_for"] == "named":
            text += f" ← rank {source['rank']}"
        elif not source:
            text += " ← gap: no call writes it in this batch"
    if source and source["stands_for"] != "named":
        meaning = {
            "own": "each rank reads its own",
            "representative": f"one rank stands for all: {source['reason']}",
            "undeclared": "meaning not declared",
        }[source["stands_for"]]
        text += f" (recorded: the output of rank {source['rank']}; {meaning})"
    return text


def call_lines(entry: dict, calls: Sequence[Mapping[str, Any]] | None = None) -> list[str]:
    """One call as text, without its layer; `calls` is the whole listing when it is one rank's."""
    place = "/".join(f"r{rank}" for rank in entry["ranks"])
    tags = [f"rank {place}" if place else ""]
    tags += [f"batch {entry['batch_path']}" if entry["batch_path"] else ""]
    tags += [f"stream {entry['stream']}" if entry["stream"] else ""]
    tags += ["" if entry["in_total"] else "not in the total"]
    head = " · ".join([entry["name"], *filter(None, tags)])
    why = entry["not_launched_because"]
    lines = [f"  {'+' if entry['launched'] else '-'} {head}" + (f" — {why}" if why else "")]
    if entry["internals_unknown"]:
        lines.append(
            "      internals unknown: "
            "a composite op; it does not state which of these kernels launch"
        )
    for mark in entry["approximations"]:
        what = {
            "price_only": "approximation, only the price is borrowed",
            "undefined": "undefined, do not write an engine from it",
        }[mark["kind"]]
        name = "" if mark["call"] == entry["name"] else f"{mark['call']}: "
        lines.append(f"      {what}: {name}{mark['reason']}")
    if entry["note"]:
        lines.append(f"      note: {entry['note']}")
    for condition in entry["conditions"]:
        lines.append(f"      when {condition['when']}: {'yes' if condition['met'] else 'NO'}")
    mismatches = [
        f"      row counts differ: {mismatch['tensor']} has {mismatch['tensor_rows']} rows, "
        f"the op's batch {mismatch['op_batch_rows']}"
        for mismatch in entry["row_mismatches"]
    ]
    lines += dict.fromkeys(mismatches)
    for kernel in entry["kernels"]:
        times = f" ×{kernel['repeat']}" if kernel["repeat"] > 1 else ""
        for launch in kernel["launches"]:
            backends = "|".join(launch["candidate_backends"] or [])
            lines.append(f"      {kernel['kind']}/{backends}{times} {json.dumps(launch['input'])}")
    # On one rank, also what a call without a kernel passes on: the graph goes through it.
    if entry["launched"] or (calls is not None and all(c["met"] for c in entry["conditions"])):
        lines += [f"      reads {_read_text(tensor, calls)}" for tensor in entry["reads"]]
        lines += [f"      writes {_tensor_text(tensor)}" for tensor in entry["writes"]]
    return lines


def _relative_layers(text: str, layer: int) -> str:
    """Names of this layer and its neighbours by their distance from it."""

    def relative(match: re.Match) -> str:
        distance = int(match[1]) - layer
        return f"layers.N{distance:+d}." if abs(distance) <= 1 else match[0]

    return re.sub(r"\blayers\.(\d+)\.", relative, text)


def run_text(run: dict, calls: list[dict]) -> str:
    """A program run; layers that list the same calls are printed once."""
    blocks: list[tuple[Any, list[str]]] = []
    for entry in calls:
        place = (entry["micro_batch"], entry["layer"])
        if not blocks or blocks[-1][0] != place:
            blocks.append((place, []))
        blocks[-1][1].extend(call_lines(entry, None if run["rank"] is None else run["calls"]))
    folded: dict[Any, tuple[list[Any], list[str]]] = {}
    for index, (place, lines) in enumerate(blocks):
        layer = place[1]
        key: Any = (index,)
        if layer is not None:
            key = _relative_layers("\n".join(lines), layer)
        folded.setdefault(key, ([], lines))[0].append(place)
    lines = [f"== {run['model']} [{run['program']}]"]
    if run["variants"]:
        lines.append("configuration choices")
        lines += [
            f"   {variant['segment']} = {variant['chosen']}  ({' | '.join(variant['options'])})"
            for variant in run["variants"]
        ]
    if run["launches_use_one_priced_share"]:
        rows = run["sharded_prefill_rows_by_rank"]
        lines.append(
            "   every rank is listed with one priced share of the sharded prefill rows; "
            f"the ranks' real rows: {rows or 'not sharded in this batch'}"
        )
    for places, block in folded.values():
        micro_batches = {micro_batch for micro_batch, _ in places}
        layers = [layer for _, layer in places]
        title = "outside the layers" if layers[0] is None else f"layer {_ranges(layers)}"
        if micro_batches != {None}:
            title = f"micro-batch {_ranges(sorted(micro_batches - {None}))} · {title}"
        lines.append(f"-- {title}" + (f" (×{len(places)})" if len(places) > 1 else ""))
        lines += block
    if run["rank"] is not None:
        lines.append(f"-- gaps: {len(run['gaps'])}")
        lines += [f"   {line}" for line in gap_lines(run)]
    return "\n".join(lines)


def gap_lines(run: dict) -> list[str]:
    """What the recording does not say of this rank's graph, the same gap of several layers once."""
    folded: dict[tuple, list[int | None]] = {}
    for gap in run["gaps"]:
        tensor = re.sub(r"\blayers\.\d+\.", "layers.N.", gap.get("tensor", ""))
        folded.setdefault((gap["call"], tensor, gap["why"]), []).append(gap["layer"])
    lines = []
    for (call, tensor, why), layers in folded.items():
        known = sorted({layer for layer in layers if layer is not None})
        place = f" (layer {_ranges(known)})" if known else ""
        lines.append(f"{call}{place}{' reads ' + tensor if tensor else ''}: {why}")
    return lines


def workspace_lines(run: dict) -> tuple[list[str], int]:
    """What the kernels need beside the storages, and how many of them do not say."""
    calls = run["calls"]
    per_launch: list[tuple[int, str]] = []
    shared: dict[tuple[str, str], int] = {}
    unknown: dict[str, int] = {}
    zeroed: set[str] = set()
    for position, entry in enumerate(calls):
        for kernel in filter(lambda kernel: kernel["launches"], entry["kernels"]):
            if kernel["workspaces"] is None:
                backends = "|".join(kernel["launches"][0]["candidate_backends"] or [])
                name = f"{kernel['kind']}/{backends}"
                unknown[name] = unknown.get(name, 0) + 1
            stated = kernel["workspaces"] or []
            own = [w for w in stated if w["share_key"] is None]
            zeroed |= {w["share_key"] for w in stated if w["share_key"] and w["zero_on_entry"]}
            for workspace in (w for w in stated if w["share_key"] is not None):
                key = (workspace["kind"], workspace["share_key"])
                shared[key] = max(shared.get(key, 0), workspace["bytes"])
            if own:
                names = ", ".join(
                    f"{w['name']} {w['bytes']}"
                    + (f" ({memory_layout.ZERO_ON_ENTRY})" if w["zero_on_entry"] else "")
                    for w in own
                )
                size = sum(w["bytes"] for w in own)
                per_launch.append((size, f"{_where(calls, position)} {kernel['kind']}: {names}"))
    kinds = {
        "fixed_address": "(2) fixed address, contents may be lost",
        "persistent": "(3) contents must be kept",
    }
    lines = [f"{size} B  {text}  (1) only during the launch" for size, text in per_launch]
    lines += [
        f"{size} B  {key}  {kinds[kind]}, shared"
        + (f", {memory_layout.ZERO_ON_ENTRY}" if key in zeroed else "")
        for (kind, key), size in shared.items()
    ]
    lines += [f"unknown B  {name} ×{count}" for name, count in sorted(unknown.items())]
    totals = {kind: sum(size for (k, _), size in shared.items() if k == kind) for kind in kinds}
    missing = sum(unknown.values())
    lines.append(
        "workspace total: "
        f"(1) largest launch {max((size for size, _ in per_launch), default=0)} B, "
        f"(2) {totals['fixed_address']} B, (3) {totals['persistent']} B"
        + (f"; {missing} more unknown" if missing else "")
    )
    return lines, missing


def memory_text(run: dict) -> str:
    """One line per storage the listed calls touch, then the kernels' workspaces."""
    calls = run["calls"]

    def where(position: int | None) -> str:
        return "-" if position is None else _where(calls, position)

    lines = [
        f"== {run['model']} [{run['program']}] storages of this batch",
        "   No addresses are assigned here; --layout does.",
        "   #n: the call's place in recorded order. A use on a stream ends at the wait for it.",
    ]
    for storage in run["storages"]:
        size = "unknown" if storage["bytes"] is None else str(storage["bytes"])
        uses = ", ".join(
            where(use["call"]) + (f" (stream {use['stream']})" if use["stream"] else "")
            for use in storage["last_use"]
        )
        line = f"{size} B  {storage['storage']}  write {where(storage['first_write'])}"
        line += f"  last use {uses}"
        if storage["held_by"]:
            line += f"  held outside: {', '.join(storage['held_by'])}"
        if storage["in_place_writes"]:
            line += f"  written in place by {', '.join(map(where, storage['in_place_writes']))}"
        if storage["aliases"]:
            line += f"  also named {', '.join(storage['aliases'])}"
        if not memory_layout.touching_calls(run, storage):
            line += "  no kernel touches it in this batch; not in the total"
        lines.append(line)
    # Where only calls without a kernel in this batch touch it, it needs no memory.
    sizes = [s["bytes"] for s in run["storages"] if memory_layout.touching_calls(run, s)]
    lines.append(
        f"storage total: {sum(size or 0 for size in sizes)} B"
        + (f"; {sizes.count(None)} more unknown" if None in sizes else "")
    )
    lines.append("-- workspaces inside the kernels")
    lines += workspace_lines(run)[0]
    return "\n".join(lines)


def _ranges(values: Sequence[int]) -> str:
    spans: list[list[int]] = []
    for value in values:
        if spans and value == spans[-1][1] + 1:
            spans[-1][1] = value
        elif not spans or value != spans[-1][1]:
            spans.append([value, value])
    return ", ".join(str(low) if low == high else f"{low}-{high}" for low, high in spans)


def _layouts(listing: dict, layers: str | None, sizes: Sequence[str], as_json: bool) -> str:
    """Every listed run laid out and checked."""
    first, _, last = (layers or "").partition("-")
    span = (int(first), int(last or first)) if layers else None
    given = {name: int(size) for name, _, size in (entry.rpartition("=") for entry in sizes)}
    laid_out = []
    for run in listing["runs"]:
        layout = memory_layout.lay_out(*memory_layout.buffers_of(run, span, given))
        memory_layout.check(layout)
        memory_layout.replay(run, layout)
        laid_out.append((run, layout))
    if as_json:
        return json.dumps([memory_layout.layout_json(layout) for _, layout in laid_out], indent=1)
    return "\n\n".join(memory_layout.layout_text(run, layout) for run, layout in laid_out)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="python -m launcher export", description=__doc__)
    parser.add_argument("preset", type=Path)
    parser.add_argument(
        "--batch",
        required=True,
        help="One timing-predict case, inline JSON or a file, e.g. "
        '\'{"groups": [{"prefill_chunk_pairs": [[0, 4096]], "decode_kv_lens": [900]}]}\' '
        "(one group per attention-DP rank; a speculative arch takes `decode_requests`: "
        "[[kv_len, query_len]]).",
    )
    parser.add_argument("--pool", help="Which pool of the preset (needed when it has several).")
    parser.add_argument(
        "--rank",
        help="One rank's own program as a graph; nested regions outermost first: `1`, `1/0`.",
    )
    parser.add_argument("--call", help="Only calls whose name contains this.")
    parser.add_argument(
        "--memory", action="store_true", help="The storages the batch uses, instead of the calls."
    )
    parser.add_argument(
        "--layout",
        action="store_true",
        help="A static address for every storage and workspace of one rank (memory_layout.py).",
    )
    parser.add_argument("--layers", help="With --layout, only these layers: `3` or `3-5`.")
    parser.add_argument(
        "--size",
        action="append",
        default=[],
        metavar="NAME=BYTES",
        help="With --layout, the bytes of a storage or shared workspace, replacing the listing's.",
    )
    parser.add_argument(
        "--moe-tile",
        type=int,
        help="Tokens per tile of FlashInfer's fused MoE; without it, its workspace is unknown.",
    )
    parser.add_argument("--override", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--json", action="store_true", help="The full listing as JSON.")
    parser.add_argument("--build-type", default="release")
    args = parser.parse_args(argv)

    from .__main__ import _apply_overrides, _expand_preset
    from .corpus import CorpusError, resolve_hf_references
    from .schema.loader import PresetError, _load_preset

    if not args.layout and (args.layers or args.size):
        parser.error("--layers and --size only apply with --layout")
    if not cargo_build(args.build_type, build_analyzer=False):
        return 1
    try:
        preset = _apply_overrides(resolve_hf_references(_load_preset(args.preset)), args.override)
        candidates = _expand_preset(preset, load_schema(args.build_type), str(args.preset))
        if candidates is None:
            return 2
        if len(candidates) != 1:
            raise ListingError(f"the preset expands to {len(candidates)} runs; fix its sweep")
        rank = None if args.rank is None else [int(part) for part in args.rank.split("/")]
        listing = list_kernels(
            listing_config(candidates[0], args.pool, build_type=args.build_type),
            read_batch(args.batch),
            args.build_type,
            rank,
            args.moe_tile,
        )
        if args.layout:
            print(_layouts(listing, args.layers, args.size, args.json))
            return 0
    except (
        ListingError,
        memory_layout.LayoutError,
        PresetError,
        CorpusError,
        OSError,
        ValueError,
    ) as error:
        print(f"export: {error}", file=sys.stderr)
        return 2
    if args.memory and not args.json:
        print("\n\n".join(memory_text(run) for run in listing["runs"]))
        return 0
    for run in listing["runs"]:
        for position, entry in enumerate(run["calls"]):
            entry["position"] = position  # what `written_by` and the storages count in
        run["shown"] = selected(run, args.call)
    if args.json:
        for run in listing["runs"]:
            run["calls"] = run.pop("shown")
        print(json.dumps(listing, indent=1))
        return 0
    if listing["unused_backend_overrides"]:
        print(f"preset backends no slot uses: {', '.join(listing['unused_backend_overrides'])}")
    print("\n\n".join(run_text(run, run["shown"]) for run in listing["runs"] if run["shown"]))
    return 0
