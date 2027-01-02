r"""Derive rules.json from a capture: which launch is which call, by name and neighbours.

`alignment.kernel_order` pairs the launches of one step per captured sequence with the program's calls. This script
turns those pairs into label rules. A rule is kept only if every position it matches, in every sequence, belongs to
its operation, so the rules do not depend on their order.

Run from the repo root, with a simulation preset of the captured deployment:
  uv run python presets/alignment/hy41_flash_nvfp4_b200_sglang_dfly/label_rules/make_rules.py \
    PRESET PROFILE_NSYS_DIR --manifest COST_MANIFEST
"""

import argparse
import dataclasses
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))  # the repo root
import alignment.kernel_order as kernel_order  # noqa: E402
from alignment.labeling.inventory import load_inventory, segment_body, segment_repeat, walk_kernels  # noqa: E402
from alignment.labeling.rules import NO_NEIGHBOUR  # noqa: E402
from alignment.nsys.parsed_io import read_parsed  # noqa: E402
from alignment.timing_predict_input.engine_text import build_cases  # noqa: E402
from launcher import kernel_listing  # noqa: E402

# Calls that torch's small copies and index kernels serve under one name: one operation each.
GROUPS = [
    (r"draft\.correction\.step\d+\.(.+)", r"draft.correction.\1"),
    (r"draft\.(inputs|token_tables|block|outputs|fusion\.slot\d\.\w+|head\.slots_first)", "draft.tensors"),
    (r"attn\.index\.(layout|key_ring|key_members|save_for_draft|weights_to_fp32)", "attn.index.tensors"),
    (r"(inputs|engram_hash|streams|commit|outputs|head\.gather_last_rows)", "step.tensors"),
    (r"head\.mix\.(?!gates)\w+", "head.mix.tensors"),
]
# A launch the program has no call of its own for is part of the call whose kernel it runs again.
REPEATS = {"_logits_rows_kernel": "attn.index.logits", "_logits_kernel": "attn.index.logits", "fast_topk": "attn.index.topk"}
COLLECTIVES = re.compile(r"all_reduce_1shot|ncclDevKernel")
SIDES = ("after", "after_name", "before", "before_name")
CONTEXTS = [(), ("after",), ("after_name",), ("before_name",), ("before",), ("after", "before_name"), ("after_name", "before_name"), ("after", "before")]


def operation(call: str) -> str:
    call = re.sub(r"^(verify|prefill)\.", "", call)
    for pattern, name in GROUPS:
        if re.fullmatch(pattern, call):
            return re.sub(pattern, name, call)
    return call


def fragments(name: str) -> list[str]:
    """What a rule may name this kernel by, from the widest."""
    for family in ("nvjet_sm100_ts", "bmm_", "ncclDevKernel_AllReduce", "moe::dev::", "sparse_attn_fwd_kernel", "splitKreduce_kernel", "RMSNormTile", "hy4_ihc_stage2",
                   "flashinfergemmkernelsdense_bf16_gemm", "TgvGemmCuteExtKernel"):
        if family in name:
            return [family, name]
    if name.startswith("kernel_cutlass"):
        return [name[: cut] for cut in (60, 90, 120) if cut < len(name)] + [name]
    plain = re.sub(r"^void ", "", name)
    function = re.match(r"[^<(]*(<unnamed>[^<(]*)?", plain)[0]
    return [function, *([] if "at::native" in name or len(plain) > 400 else [plain.split("(")[0]]), plain]


def paired_positions(preset: Path, capture: Path) -> dict[tuple, tuple[Counter, float]]:
    """(sequence, track, segment, offset) -> how often each operation launched it, and its time in all steps."""
    parsed = read_parsed(capture / "parsed.json")
    names = yaml.safe_load(kernel_order.NAMES.read_text(encoding="utf-8"))
    config = kernel_listing.listing_config(yaml.safe_load(preset.read_text(encoding="utf-8")), None, build_type="release")
    (arch,) = config["arch"].values()
    cases, case_map, _ = build_cases(parsed, "forward", "single", draft_tokens=arch["draft_tokens"])
    case_of = {entry["measured_iteration"]: cases[entry["case_index"]] for entry in case_map}
    votes: dict[tuple, Counter] = defaultdict(Counter)
    time: Counter = Counter()
    for sequence in load_inventory(capture / "kernel_sequences.json")["phases"]["forward"]["unique_sequences"]:
        steps = [step for seen in sequence["occurrences"] if seen["device_id"] == 0 for step in seen["iterations"] if step in case_of]
        if not steps:
            continue
        step = steps[len(steps) // 2]
        calls = [call for run in kernel_listing.list_kernels(config, [case_of[step]], "release", [0])["runs"] for call in run["calls"]]
        launched = kernel_order.captured_kernels(parsed, step, 0, ["forward"])
        # One order over all streams: the program is one list.
        result = kernel_order.compare(calls, [dataclasses.replace(kernel, stream=0) for kernel in launched], names)
        call_of = {match: calls[result.expected[index].call]["name"] for index, match in result.pairs.items()}
        streams: dict[int, list[int]] = defaultdict(list)
        for index, kernel in enumerate(launched):
            streams[kernel.stream].append(index)
        for track in sequence["tracks"]:
            places = [
                (segment_index, offset, kernel["name"])
                for segment_index, segment in enumerate(track["program"])
                for _ in range(segment_repeat(segment))
                for offset, kernel in enumerate(segment_body(segment))
            ]
            wanted = [place[2] for place in places]
            (stream,) = [indices for indices in streams.values() if [launched[i].name for i in indices] == wanted]
            for (segment_index, offset, name), index in zip(places, stream, strict=True):
                position = (sequence["sequence_id"], track["track_index"], segment_index, offset)
                call = call_of.get(index)
                found = operation(call) if call else next((op for part, op in REPEATS.items() if part in name), None)
                votes[position][found] += 1
                time[position] += (launched[index].end - launched[index].start) * len(steps) / 1e3
    return {position: (votes[position], time[position]) for position in votes}


def derive(capture: Path, paired: dict) -> tuple[list[dict], float]:
    """Rules as evidence, and the share of time they leave unlabeled."""
    evidence: dict[tuple, Counter] = defaultdict(Counter)
    key_of: dict[tuple, tuple] = {}
    truth = {position: votes.most_common(1)[0][0] for position, (votes, _) in paired.items()}
    for spot in walk_kernels(load_inventory(capture / "kernel_sequences.json")):
        key = (spot.sequence_id, spot.track_index, spot.segment_index, spot.offset)
        if spot.phase != "forward" or key not in truth:
            continue
        before = truth.get((*key[:3], key[3] - 1)) if spot.previous_name else NO_NEIGHBOUR
        after = truth.get((*key[:3], key[3] + 1)) if spot.next_name else NO_NEIGHBOUR
        key_of[key] = (spot.name, before, spot.previous_name or NO_NEIGHBOUR, after, spot.next_name or NO_NEIGHBOUR)
        evidence[key_of[key]][truth[key]] += paired[key][1]
    total = sum(sum(ops.values()) for ops in evidence.values())
    items = [(dict(zip(("name", *SIDES), key, strict=True)), ops) for key, ops in evidence.items()]

    def matches(rule: dict, item: dict) -> bool:
        for key, want in rule.items():
            have = item[key]
            if have is None or (want == NO_NEIGHBOUR) != (have == NO_NEIGHBOUR):
                return False
            if want != have and (key in ("after", "before") or want not in have):
                return False
        return True

    # The contexts whose label a rule on the neighbour's operation waits for.
    place = {key: index for index, key in enumerate(evidence)}
    waits = {"after": [set() for _ in items], "before": [set() for _ in items]}
    for (*track, offset), key in key_of.items():
        for side, step in (("after", -1), ("before", 1)):
            if (*track, offset + step) in key_of:
                waits[side][place[key]].add(place[key_of[*track, offset + step]])
    rules, covered = [], [False] * len(items)

    def applies(rule: dict, index: int) -> bool:
        return all(covered[i] for side in waits if side in rule for i in waits[side][index])

    hits: dict[str, list[int]] = {}
    def settle() -> None:
        """Apply the rules until no context gets a label any more."""
        settled = False
        while not settled:
            settled = True
            for key, rule in rules:
                for i in hits[key]:
                    if not covered[i] and applies(rule, i):
                        covered[i], settled = True, False

    by_time = sorted(range(len(items)), key=lambda i: -sum(items[i][1].values()))
    progress = True
    while progress:
        progress = False
        for index in by_time:
            item, ops = items[index]
            wanted = ops.most_common(1)[0][0]
            if covered[index] or wanted is None or len(ops) > 1 or sum(ops.values()) < 1e-6 * total:
                continue
            # Of the rules that hold here, the one that labels the most contexts not labeled yet; the simplest of equals.
            found, reach = None, 0
            for context in CONTEXTS:
                options = [fragments(item[side])[:1] if side.endswith("_name") and item[side] != NO_NEIGHBOUR else [item[side]] for side in context]
                if [None] in options or not applies(dict.fromkeys(context), index):
                    continue
                for name in fragments(item["name"]):
                    rule = {"name": name, **{side: option[0] for side, option in zip(context, options, strict=True)}}
                    key = json.dumps([rule, wanted])
                    if key not in hits:
                        matched = [i for i, (other, _) in enumerate(items) if matches(rule, other)]
                        hits[key] = matched if all(set(items[i][1]) == {wanted} for i in matched) else []
                    fresh = sum(not covered[i] for i in hits[key])
                    if fresh > reach:
                        found, reach = key, fresh
            if not found:
                continue
            progress = True
            rules.append((found, json.loads(found)[0]))
            settle()
    # Drop every rule the others make needless, from the narrowest.
    wanted_cover = sum(covered)
    for rule in sorted(rules, key=lambda rule: len(hits[rule[0]])):
        rules.remove(rule)
        covered[:] = [False] * len(items)
        settle()
        if sum(covered) < wanted_cover:
            rules.append(rule)
    covered[:] = [False] * len(items)
    settle()
    rules = [{"operation": json.loads(key)[1], **rule} for key, rule in rules]
    left = sum(sum(ops.values()) for (_, ops), done in zip(items, covered, strict=True) if not done)
    for (item, ops), done in sorted(zip(items, covered, strict=True), key=lambda pair: -sum(pair[0][1].values())):
        if not done and sum(ops.values()) > 1e-4 * total:
            print(f"unlabeled {100 * sum(ops.values()) / total:.3f}%: {item['name'][:90]} after {str(item['after_name'])[:60]}: {dict(ops)}")
    return rules, left / total


def slot_suffixes(wanted: str, calls: set[str]) -> list[str]:
    return sorted({re.sub(r"^(verify|prefill)\.", "", call) for call in calls if operation(call) == wanted})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("preset", type=Path)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--manifest", type=Path, required=True, help="cost manifest of a timing prediction: the slot names")
    options = parser.parse_args()
    manifest = json.loads(options.manifest.read_text(encoding="utf-8"))
    slots = {re.sub(r"^unified\.", "", slot["name"]) for section in manifest["sections"] for slot in section["slots"]}
    rules, left = derive(options.capture, paired_positions(options.preset, options.capture))
    records = []
    for rule in sorted(rules, key=lambda rule: (rule["operation"], json.dumps(rule))):
        draft = rule["operation"].startswith("draft.")
        collective = bool(COLLECTIVES.search(rule["name"]))
        records.append(
            {
                **rule,
                "type": "attention" if "attn." in rule["operation"] else "ffn" if "ffn." in rule["operation"] else "model",
                "role": rule["operation"].replace(".", " ").replace("_", " "),
                "slot_suffixes": slot_suffixes(rule["operation"], slots),
                **({} if draft else {"excluded_slot_prefixes": ["unified.draft."]}),
                "phase": "forward",
                "cross_rank": "synchronizing" if collective else "independent",
            }
        )
    out = Path(__file__).parent / "rules.json"
    out.write_text(json.dumps({"rules": records}, indent=1) + "\n", encoding="utf-8")
    print(f"{len(records)} rules for {len({r['operation'] for r in records})} operations; {100 * left:.2f}% of kernel time unlabeled -> {out}")


if __name__ == "__main__":
    main()
