"""Does an engine launch the kernels a Unison program lists, in an order the program allows?

    python -m alignment.kernel_order PRESET --parsed parsed.json [--iterations 641,695]

Compares one step of a capture, on one device, with `launcher export` of the same batch. The
engine's kernels are named by `kernel_names.yaml`, which goes by L1 kernel kind and backend, never
by model. Every step is compared by count: each launch goes to at most one listed kernel whose name
it fits, and what stays over on either side is a difference. A step on one stream is also compared
in order: kernels are paired by the longest common order, those left over by name within their
layer. A step on several streams is not, because names repeat and streams interleave. There, how
often a kernel ran that may run any number of times stays undecided.
"""

from __future__ import annotations

import argparse
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Sequence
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


@dataclass(frozen=True)
class Repeated:
    """Consecutive kernels of one op that it launches any number of times, in any order."""

    patterns: tuple[str, ...]
    call: int
    #: the launches between the paired kernels around it; None: that place is not known
    place: range | None

    def fits(self, name: str) -> bool:
        return any(re.search(pattern, name) for pattern in self.patterns)


@dataclass
class Counts:
    """One step by count. Each launch is in one place."""

    #: listed kernels with a launch
    matched: int = 0
    #: launches of kernels the engine may leave out, or repeat, in the place of their op
    optional: int = 0
    #: launches that fit only a repeated kernel whose place is not known, by name
    undecided: Counter = field(default_factory=Counter)
    #: listed kernels without a launch, as indices into expected
    missing: list[int] = field(default_factory=list)
    #: launches beyond the listed ones of a name that is listed
    surplus: Counter = field(default_factory=Counter)
    #: launches whose name is not listed, or only by a name that says little
    unlisted: Counter = field(default_factory=Counter)

    @property
    def differences(self) -> int:
        return len(self.missing) + self.surplus.total() + self.unlisted.total()


@dataclass
class Comparison:
    calls: list[dict]
    expected: list[Expected]
    launched: list[Launched]
    #: index into expected → index into launched
    pairs: dict[int, int]
    repeated: list[Repeated] = field(default_factory=list)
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
    """Pairs the listed kernels, without the repeated ones: those only take the launches between
    two pairs, which moves a pair where it leaves them room."""
    # A launch for a repeated kernel counts, but all of them less than any pair.
    unit = len(launched) + 1
    rows = [(entries, [expected[i].pattern for i in entries]) for entries in _rows(expected)]
    fits: dict[tuple[str, str], bool] = {}

    def fit(patterns: list[str], kernel: Launched) -> bool:
        for pattern in patterns:
            key = (pattern, kernel.name)
            if key not in fits:
                fits[key] = re.search(pattern, kernel.name) is not None
            if fits[key]:
                return True
        return False

    best = [[0] * (len(launched) + 1)]
    for entries, patterns in rows:
        entry = expected[entries[0]]
        own = unit * (_SHARED if entry.shared else _OWN)
        above, row = best[-1], [0]
        for column, kernel in enumerate(launched):
            fitting = fit(patterns, kernel)
            if entry.repeats:
                score = max(above[column + 1], row[column] + fitting)
            else:
                score = max(above[column + 1], row[column])
                if fitting:
                    score = max(score, above[column] + own)
            row.append(score)
        best.append(row)
    pairs, row_index, column = {}, len(rows), len(launched)
    while row_index and column:
        entries, _ = rows[row_index - 1]
        if best[row_index][column] == best[row_index - 1][column]:
            row_index -= 1
        elif expected[entries[0]].repeats or (
            best[row_index][column] == best[row_index][column - 1]
        ):
            column -= 1
        else:
            row_index, column = row_index - 1, column - 1
            pairs[entries[0]] = column
    return pairs


def _rows(expected: list[Expected]) -> list[list[int]]:
    """Every kernel by itself, but the repeated ones that follow each other in one op together."""
    rows: list[list[int]] = []
    for index, entry in enumerate(expected):
        last = expected[rows[-1][0]] if rows else None
        if entry.repeats and last and last.repeats and last.call == entry.call:
            rows[-1].append(index)
        else:
            rows.append([index])
    return rows


def _repeated(
    expected: list[Expected], launched: list[Launched], pairs: dict[int, int]
) -> list[Repeated]:
    one_stream = len({kernel.stream for kernel in launched}) <= 1
    needed = [index for index, entry in enumerate(expected) if not entry.optional]
    found = []
    for entries in _rows(expected):
        if not expected[entries[0]].repeats:
            continue
        before = max((index for index in needed if index < entries[0]), default=None)
        after = min((index for index in needed if index > entries[-1]), default=None)
        # The step's own ends bound the first and the last op.
        start = -1 if before is None else pairs.get(before)
        end = len(launched) if after is None else pairs.get(after)
        known = one_stream and start is not None and end is not None and start < end
        found.append(
            Repeated(
                tuple(expected[index].pattern for index in entries),
                expected[entries[0]].call,
                range(start + 1, end) if known else None,
            )
        )
    return found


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
    repeated = _repeated(expected, launched, pairs)
    return Comparison(calls, expected, launched, pairs, repeated, unnamed)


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


def count(result: Comparison) -> Counts:
    """Gives every launch to at most one listed kernel it fits, so that as many as possible of both
    have a partner. Listed kernels come before those the engine may leave out, these before the
    repeated ones. A name that says little takes no launch that a more telling one in the listing
    fits, so it cannot hide that such a kernel ran too often."""
    expected, repeated = result.expected, result.repeated
    # Launches of one name are alike, but for the repeated kernels in whose place they are.
    placed = [
        (repeat, {index for index in repeat.place if repeat.fits(result.launched[index].name)})
        for repeat in repeated
        if repeat.place is not None
    ]
    alike: Counter = Counter(
        (kernel.name, frozenset(i for i, (_, inside) in enumerate(placed) if index in inside))
        for index, kernel in enumerate(result.launched)
    )
    launches = list(alike)
    room = [alike[launch] for launch in launches]
    telling = {entry.pattern for entry in expected if not entry.vague}
    told = [any(re.search(pattern, name) for pattern in telling) for name, _ in launches]

    # What can take launches: (which of them, by index into launches; how many; what it stands for).
    takers: list[tuple[list[int], int, list[int] | str]] = []
    entries: dict[tuple, list[int]] = defaultdict(list)
    for index, entry in enumerate(expected):
        if not entry.repeats:
            entries[(entry.optional, entry.vague, entry.shared, entry.pattern)].append(index)
    for key in sorted(entries):
        fitting = [
            i
            for i, (name, _) in enumerate(launches)
            if re.search(key[-1], name) and not (key[1] and told[i])
        ]
        takers.append((fitting, len(entries[key]), "optional" if key[0] else entries[key]))
    for number in range(len(placed)):
        inside = [i for i, (_, places) in enumerate(launches) if number in places]
        takers.append((inside, len(result.launched), "optional"))
    for repeat in repeated:
        if repeat.place is None:
            fitting = [i for i, (name, _) in enumerate(launches) if repeat.fits(name)]
            takers.append((fitting, len(result.launched), "undecided"))

    given: list[Counter] = [Counter() for _ in launches]

    def place(taker: int, tried: set[int]) -> bool:
        """One more launch for `taker`, moving other takers' launches where that makes room."""
        for launch in takers[taker][0]:
            if launch not in tried and given[launch].total() < room[launch]:
                given[launch][taker] += 1
                return True
        for launch in takers[taker][0]:
            if launch in tried:
                continue
            tried.add(launch)
            for other in [other for other, number in given[launch].items() if number]:
                if other != taker and place(other, tried):
                    given[launch][other] -= 1
                    given[launch][taker] += 1
                    return True
        return False

    counts = Counts()
    for taker, (_, wanted, stands_for) in enumerate(takers):
        placed_now = 0
        while placed_now < wanted and place(taker, set()):
            placed_now += 1
        if isinstance(stands_for, list):
            counts.matched += placed_now
            counts.missing += stands_for[placed_now:]
        elif stands_for == "optional":
            counts.optional += placed_now
    for launch, (name, _) in enumerate(launches):
        for taker, number in given[launch].items():
            if number and takers[taker][2] == "undecided":
                counts.undecided[name] += number
        if over := room[launch] - given[launch].total():
            (counts.surplus if told[launch] else counts.unlisted)[name] += over
    return counts


def count_differences(result: Comparison) -> list[str]:
    """What stays over on either side when each launch goes to one listed kernel."""
    counts, lines = count(result), []
    missing: dict[str, list[int]] = defaultdict(list)
    for index in counts.missing:
        missing[result.expected[index].pattern].append(index)
    for pattern, indices in missing.items():
        # A name does not say which of the ops that share it went without.
        ops = _ops(result, lambda entry, pattern=pattern: entry.pattern == pattern)
        lines.append(f"listed, not launched ×{len(indices)}: {pattern} ({ops})")
    for name, number in counts.surplus.items():
        ops = _ops(result, lambda entry, name=name: bool(re.search(entry.pattern, name)))
        lines.append(f"launched beyond the listing ×{number}: {_short(name)} ({ops})")
    for name, number in counts.unlisted.items():
        lines.append(f"launched, not listed ×{number}: {_short(name)}")
    return lines


def _ops(result: Comparison, wanted: Callable[[Expected], bool]) -> str:
    entries = [entry for entry in result.expected if not entry.vague and wanted(entry)]
    entries = entries or [entry for entry in result.expected if wanted(entry)]
    names = sorted({result.calls[entry.call]["name"] for entry in entries})
    return ", ".join(names[:6]) + (f" and {len(names) - 6} more" if len(names) > 6 else "")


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
    counts = count(result)
    lines.append(
        f"   counts: matched {counts.matched}, optional {counts.optional}, "
        f"undecided {counts.undecided.total()}, not matched {counts.differences} "
        f"(listed without a launch {len(counts.missing)}, launched beyond the listing "
        f"{counts.surplus.total()}, launched and not listed {counts.unlisted.total()})"
    )
    lines += [f"      {line}" for line in count_differences(result)]
    lines += [
        f"      undecided ×{number}: {_short(name)}" for name, number in counts.undecided.items()
    ]
    if len(streams) > 1:
        # Names repeat, so across streams a kernel cannot be told from its like by order.
        return "\n".join([*lines, "   order: not compared, the step runs on several streams"])

    needed = [index for index, entry in enumerate(expected) if not entry.optional]
    missing = [index for index in needed if index not in pairs]
    taken = set(pairs.values())
    for repeat in result.repeated:
        taken |= {i for i in repeat.place or () if repeat.fits(launched[i].name)}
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
        counts = count(result)
        agrees &= not (result.unnamed or counts.undecided or counts.differences)
    return 0 if agrees else 1


if __name__ == "__main__":
    raise SystemExit(main())
