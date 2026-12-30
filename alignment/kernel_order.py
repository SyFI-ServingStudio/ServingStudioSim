"""Does an engine launch the kernels a Unison program lists, in an order the program allows?

    python -m alignment.kernel_order PRESET --parsed parsed.json [--iterations 641,695]

Compares one step of a capture, on one device, with `launcher export` of the same batch. The
engine's kernels are named by `kernel_names.yaml`, which goes by L1 kernel kind and backend, never
by model. Every step is compared by how often each name is launched. A step on one stream is also
compared in order: kernels are paired by the longest common order, those left over by name within
their layer. A step on several streams is not, because names repeat and streams interleave.
"""

from __future__ import annotations

import argparse
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from alignment.nsys.parsed_io import read_parsed
from alignment.timing_predict_input.engine_text import build_cases

NAMES = Path(__file__).with_name("kernel_names.yaml")
#: Pairing a kernel by a name of its own counts more than by one many ops share.
_OWN, _SHARED = 10, 1
_VAGUE = "any elementwise"


@dataclass(frozen=True)
class Expected:
    """One engine kernel that a listed launch stands for."""

    pattern: str
    optional: bool
    #: launched any number of times, such as once per request
    repeats: bool
    shared: bool
    #: any elementwise kernel fits, so finding one says little
    vague: bool
    call: int
    what: str


@dataclass(frozen=True)
class Launched:
    """One kernel of the capture."""

    name: str
    start: int
    end: int
    stream: int


@dataclass
class Comparison:
    calls: list[dict]
    expected: list[Expected]
    launched: list[Launched]
    #: index into expected → index into launched
    pairs: dict[int, int]
    #: kernels the table has no names for
    unnamed: Counter = field(default_factory=Counter)


def expected_kernels(calls: list[dict], names: dict) -> tuple[list[Expected], Counter]:
    expected: list[Expected] = []
    unnamed: Counter = Counter()
    for index, call in enumerate(calls):
        for kernel in call["kernels"]:
            for launch in kernel["launches"]:
                backends = launch["candidate_backends"]
                what = f"{kernel['kind']}/{'|'.join(backends)}"
                known = [names.get(kernel["kind"], {}).get(backend) for backend in backends]
                if None in known or any(entry != known[0] for entry in known):
                    unnamed[what] += kernel["repeat"]
                    continue
                for text in known[0] * kernel["repeat"]:
                    name = text.removeprefix("? ").removeprefix("* ")
                    repeats = text.startswith("* ")
                    shared = name in names["shared"]
                    pattern = names["shared"][name] if shared else name
                    expected.append(
                        Expected(
                            pattern,
                            optional=repeats or text.startswith("? "),
                            repeats=repeats,
                            shared=shared,
                            vague=name == _VAGUE,
                            call=index,
                            what=what,
                        )
                    )
    return expected, unnamed


def longest_common_order(expected: list[Expected], launched: list[Launched]) -> dict[int, int]:
    fits: dict[tuple[str, str], bool] = {}

    def gain(entry: Expected, kernel: Launched) -> int:
        key = (entry.pattern, kernel.name)
        if key not in fits:
            fits[key] = re.search(entry.pattern, kernel.name) is not None
        return (_SHARED if entry.shared else _OWN) if fits[key] else 0

    best = [[0] * (len(launched) + 1)]
    for entry in expected:
        above, row = best[-1], [0]
        for column, kernel in enumerate(launched):
            score = max(above[column + 1], row[column])
            if own := gain(entry, kernel):
                score = max(score, above[column] + own)
            row.append(score)
        best.append(row)
    pairs, row_index, column = {}, len(expected), len(launched)
    while row_index and column:
        if best[row_index][column] == best[row_index - 1][column]:
            row_index -= 1
        elif best[row_index][column] == best[row_index][column - 1]:
            column -= 1
        else:
            row_index, column = row_index - 1, column - 1
            pairs[row_index] = column
    return pairs


def _pair_within_layers(
    calls: list[dict], expected: list[Expected], launched: list[Launched], pairs: dict[int, int]
) -> None:
    """Pairs by name, within a layer, what the common order leaves out."""
    layers: dict[int, list[int]] = defaultdict(list)
    for index, entry in enumerate(expected):
        if (layer := calls[entry.call]["layer"]) is not None:
            layers[layer].append(index)
    taken = set(pairs.values())
    for members in layers.values():
        first, last = members[0], members[-1]
        start = max((match for i, match in pairs.items() if i < first), default=-1) + 1
        end = min((match for i, match in pairs.items() if i > last), default=len(launched))
        for index in members:
            entry = expected[index]
            if index in pairs or entry.optional or entry.vague:
                continue
            for match in range(start, end):
                if match not in taken and re.search(entry.pattern, launched[match].name):
                    pairs[index] = match
                    taken.add(match)
                    break


def compare(calls: list[dict], launched: list[Launched], names: dict) -> Comparison:
    expected, unnamed = expected_kernels(calls, names)
    pairs = longest_common_order(expected, launched)
    _pair_within_layers(calls, expected, launched, pairs)
    return Comparison(calls, expected, launched, pairs, unnamed)


def order_errors(result: Comparison) -> list[str]:
    """Calls that the engine starts before the one the program puts right before them."""
    starts: dict[int, list[int]] = defaultdict(list)
    for index, match in result.pairs.items():
        starts[result.expected[index].call].append(result.launched[match].start)
    order = sorted(starts)
    return [
        f"{_label(result.calls[after])} starts before {_label(result.calls[before])}"
        for before, after in zip(order, order[1:], strict=False)
        if min(starts[after]) < max(starts[before])
    ]


def count_differences(result: Comparison) -> list[str]:
    """How often each kernel name is listed and launched, where the two differ. Ops that can
    launch the same kernel are counted together: a name does not say which of them ran it."""
    listed: Counter = Counter()
    optional: Counter = Counter()
    ops: dict[str, set[str]] = defaultdict(set)
    unbounded = {entry.pattern for entry in result.expected if entry.repeats}
    for entry in result.expected:
        if not entry.vague:
            (optional if entry.optional else listed)[entry.pattern] += 1
            ops[entry.pattern].add(result.calls[entry.call]["name"])
    launched = Counter(kernel.name for kernel in result.launched)
    groups = [({pattern}, set[str]()) for pattern in ops]
    for name in launched:
        fits = [group for group in groups if any(re.search(p, name) for p in group[0])]
        if fits:
            groups = [group for group in groups if group not in fits]
            patterns = set().union(*(group[0] for group in fits))
            groups.append((patterns, {name}.union(*(group[1] for group in fits))))
    lines = []
    for patterns, kernels in groups:
        count = sum(launched[name] for name in kernels)
        least = sum(listed[pattern] for pattern in patterns)
        most = least + sum(optional[pattern] for pattern in patterns)
        if count < least or (count > most and not patterns & unbounded):
            names = ", ".join(sorted(set().union(*(ops[pattern] for pattern in patterns)))[:6])
            what = " + ".join(sorted(patterns))
            lines.append(f"{what}: listed {least}, launched {count} ({names})")
    return lines


def _label(call: dict) -> str:
    return call["name"] if call["layer"] is None else f"L{call['layer']}.{call['name']}"


def _layers(layers: Iterable[int | None]) -> str:
    known = sorted({layer for layer in layers if layer is not None})
    return f" (layers {known[0]}–{known[-1]})" if known else ""


def _short(name: str) -> str:
    return re.sub(r"\s+", " ", name)[:120]


def report(result: Comparison) -> str:
    expected, launched, pairs = result.expected, result.launched, result.pairs
    streams = Counter(kernel.stream for kernel in launched)
    lines = [f"   captured {len(launched)} kernels on {len(streams)} streams"]
    lines += [
        f"   not in kernel_names.yaml: {what} ×{count}"
        for what, count in result.unnamed.most_common()
    ]
    counts = count_differences(result)
    lines.append(f"   kernel names launched another number of times than listed: {len(counts)}")
    lines += [f"      {line}" for line in counts]
    if len(streams) > 1:
        # Names repeat, so across streams a kernel cannot be told from its like by order.
        return "\n".join([*lines, "   order: not compared, the step runs on several streams"])

    needed = [index for index, entry in enumerate(expected) if not entry.optional]
    missing = [index for index in needed if index not in pairs]
    taken = set(pairs.values())
    own = sum(not expected[index].shared for index in pairs)
    lines.append(
        f"   listed {len(needed)} engine kernels, {len(expected) - len(needed)} more optional; "
        f"paired {len(pairs)}, {own} of them by a name of their own"
    )
    groups: dict[tuple[str, str], list[int | None]] = defaultdict(list)
    for index in missing:
        call = result.calls[expected[index].call]
        what = f"{expected[index].what} → {expected[index].pattern}"
        groups[(call["name"], what)].append(call["layer"])
    lines.append(f"   listed, not in the engine: {len(missing)}")
    for (name, what), layers in groups.items():
        lines.append(f"      ×{len(layers)} {name}: {_short(what)}{_layers(layers)}")
    # An unlisted kernel is placed by the paired one before it.
    call_at = {match: result.calls[expected[index].call]["name"] for index, match in pairs.items()}
    extra: Counter = Counter()
    previous = "the start"
    for index, kernel in enumerate(launched):
        previous = call_at.get(index, previous)
        if index not in taken:
            extra[(previous, _short(kernel.name))] += 1
    lines.append(f"   in the engine, not listed: {sum(extra.values())}")
    lines += [f"      ×{count} after {name}: {what}" for (name, what), count in extra.items()]
    errors = order_errors(result)
    lines.append(f"   in another order: {len(errors)}")
    lines += [f"      {error}" for error in errors[:20]]
    return "\n".join(lines)


def captured_kernels(
    parsed: dict, iteration: int, device: int, phases: Sequence[str]
) -> list[Launched]:
    detail = next(item for item in parsed["iteration_details"] if item["iteration"] == iteration)
    names = parsed["kernel_names"]
    kernels = [
        Launched(names[str(row["name_id"])], row["start_ns"], row["end_ns"], row["stream_id"])
        for item in detail["ranges"]
        if item["device_id"] == device and item["phase"] in phases
        for row in item["kernels"]
    ]
    return sorted(kernels, key=lambda kernel: (kernel.start, kernel.end))


def pick_iterations(parsed: dict, wanted: str | None, known: Iterable[int]) -> list[int]:
    """Those named, or the middle step of each kind."""
    if wanted:
        return [int(text) for text in wanted.split(",")]
    by_stage: dict[str, list[int]] = defaultdict(list)
    for detail in parsed["iteration_details"]:
        if detail["iteration"] in known:
            by_stage[detail["stage"]].append(detail["iteration"])
    return [steps[len(steps) // 2] for steps in by_stage.values()]


def main(argv: Sequence[str] | None = None) -> int:
    from launcher import kernel_listing
    from launcher.corpus import resolve_hf_references
    from launcher.exec import cargo_build

    parser = argparse.ArgumentParser(prog="python -m alignment.kernel_order", description=__doc__)
    parser.add_argument("preset", type=Path, help="simulation preset of the captured deployment")
    parser.add_argument("--parsed", type=Path, required=True)
    parser.add_argument("--iterations", help="comma separated; default: a middle one of each kind")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--rank", help="the device's rank path in the program; default: the device")
    parser.add_argument(
        "--phases", default="forward", help="of the capture; the first one gives the batch"
    )
    parser.add_argument("--build-type", default="release")
    options = parser.parse_args(argv)
    if not cargo_build(options.build_type, False):
        return 1

    phases = options.phases.split(",")
    preset = resolve_hf_references(yaml.safe_load(options.preset.read_text(encoding="utf-8")))
    config = kernel_listing.listing_config(preset, None, build_type=options.build_type)
    (arch,) = config["arch"].values()
    parsed = read_parsed(options.parsed)
    names = yaml.safe_load(NAMES.read_text(encoding="utf-8"))
    data_parallel = len(set((parsed.get("dp_rank_by_device") or {}).values())) > 1
    cases, case_map, _ = build_cases(
        parsed,
        phases[0],
        "per_dp_rank" if data_parallel else "single",
        draft_tokens=arch.get("draft_tokens"),
    )
    case_of = {entry["measured_iteration"]: cases[entry["case_index"]] for entry in case_map}
    rank = [int(part) for part in (options.rank or str(options.device)).split("/")]
    agrees = True
    for iteration in pick_iterations(parsed, options.iterations, case_of):
        if iteration not in case_of:
            raise SystemExit(f"iteration {iteration}: the capture does not give its batch")
        listing = kernel_listing.list_kernels(
            config, [case_of[iteration]], options.build_type, rank
        )
        calls = [call for run in listing["runs"] for call in run["calls"]]
        launched = captured_kernels(parsed, iteration, options.device, phases)
        result = compare(calls, launched, names)
        print(f"== iteration {iteration}, device {options.device}: {case_of[iteration]}"[:300])
        print(report(result))
        agrees &= not result.unnamed and not count_differences(result)
    return 0 if agrees else 1


if __name__ == "__main__":
    raise SystemExit(main())
