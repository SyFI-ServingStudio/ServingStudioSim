"""`python -m launcher export`: the text of a listing, and every Unison model × batch."""

from __future__ import annotations

import re

import pytest

from launcher import kernel_listing, memory_layout
from tests.test_unison_simulation import CASES, _config


def _tensor(name: str) -> dict:
    source = {"written_by": None, "held_outside": None, "from_rank": None, "recorded_as": None}
    return {"tensor": name, "shape": [8, 4], "dtype": "bf16", **source}


def _call(name: str, layer: int | None = None, **changes) -> dict:
    prefix = "" if layer is None else f"layers.{layer}."
    launch = {"input": {"batch_size": 8}, "candidate_backends": ["torch"]}
    kernel = {
        "slot": name,
        "kind": "single_gemm",
        "config": {},
        "launches": [launch],
        "repeat": 1,
        "priced_input": {"batch_size": 8},
    }
    return {
        "name": name,
        "kind": "op",
        "layer": layer,
        "micro_batch": None,
        "ranks": [],
        "stream": None,
        "batch_path": "",
        "in_total": True,
        "launched": True,
        "internals_unknown": False,
        "not_launched_because": None,
        "conditions": [],
        "approximations": [],
        "note": None,
        "row_mismatches": [],
        "kernels": [kernel],
        "reads": [_tensor(f"{prefix}{name}.input")],
        "writes": [_tensor(f"{prefix}{name}.output")],
        **changes,
    }


def _run(calls: list[dict]) -> dict:
    variant = {"segment": "moe", "chosen": "a", "options": ["a", "b"], "layers": [0]}
    return {
        "model": "m",
        "program": "forward",
        "variants": [variant],
        "calls": calls,
        "rank": None,
        "gaps": [],
        "launches_use_one_priced_share": False,
        "sharded_prefill_rows_by_rank": None,
    }


def test_identical_layers_are_printed_once() -> None:
    calls = [_call("embed"), *(_call("proj", layer) for layer in range(3)), _call("mlp", 3)]
    text = kernel_listing.run_text(_run(calls), calls)
    assert text.count("+ proj") == 1
    assert "-- layer 0-2 (×3)" in text and "-- layer 3\n" in text
    assert "moe = a  (a | b)" in text


def test_a_call_that_does_not_launch_says_why() -> None:
    call = _call(
        "topk",
        launched=False,
        not_launched_because="a condition does not hold",
        conditions=[{"when": "HasPrefill", "met": False}],
        kernels=[],
    )
    assert kernel_listing.call_lines(call) == [
        "  - topk — a condition does not hold",
        "      when HasPrefill: NO",
    ]


def test_a_read_out_of_a_rank_region_says_what_it_stands_for() -> None:
    def text(stands_for: str, reason: str | None = None) -> str:
        source = {"rank": 0, "stands_for": stands_for, "reason": reason}
        call = _call("add", reads=[{**_tensor("routed"), "from_rank": source}])
        return "\n".join(kernel_listing.call_lines(call))

    assert "each rank reads its own" in text("own")
    representative = text("representative", "only one is priced")
    assert "one rank stands for all: only one is priced" in representative
    assert "meaning not declared" in text("undeclared")
    assert "rank" not in text("named")


def test_one_rank_is_a_graph_with_its_gaps() -> None:
    routed = {**_tensor("rank1.routed"), "written_by": 0, "recorded_as": "rank0.routed"}
    calls = [_call("expert", 0, ranks=[1]), _call("add", 0, reads=[routed])]
    gaps = [{"call": "add", "layer": n, "tensor": f"layers.{n}.x", "why": "lost"} for n in (0, 1)]
    text = kernel_listing.run_text({**_run(calls), "rank": [1], "gaps": gaps}, calls)
    assert (
        "rank1.routed[8×4] bf16 (this rank's own; the recording names rank0.routed) "
        "← #0 L0.expert@r1" in text
    )
    assert "gaps: 2" in text and "add (layer 0-1) reads layers.N.x: lost" in text


def test_approximations_are_printed_one_by_one() -> None:
    marks = [
        {"call": "add", "kind": "price_only", "reason": "borrowed"},
        {"call": "norm", "kind": "undefined", "reason": "no such kernel"},
    ]
    text = "\n".join(kernel_listing.call_lines(_call("add", approximations=marks)))
    assert "only the price is borrowed: borrowed" in text
    assert "do not write an engine from it: norm: no such kernel" in text


# ── every model ──

PREFILL = [[0, 1500], [2048, 700]]
BATCHES = {
    "decode": {"decode_count": 16, "average_decode_length": 3000},
    "prefill": {"prefill_chunk_pairs": PREFILL},
    "mixed": {
        "prefill_chunk_pairs": PREFILL,
        "decode_count": 16,
        "average_decode_length": 3000,
    },
}
#: One request at a time: the graph is captured for one.
ONE_REQUEST = {"minimax_m4_study/decode_official/v31_dcp8_k7.yaml"}
#: (case, batches) → why the deployment does not run them (the start of the message).
REFUSED = {
    ("minimax_m4_study/prefill/v31w300_cp2.yaml", "decode mixed"): (
        "context-parallel prefill runs prefill rows only"
    ),
    ("minimax_m4_study/prefill/v31w300_pp2dp4.yaml", "decode mixed"): (
        "MiniMax-M4 PP accepts prefill rows only"
    ),
    ("minimax_m4_study/pd/v31w300_pp2dp4_dp8_fixed.yaml/prefill", "decode mixed"): (
        "MiniMax-M4 PP accepts prefill rows only"
    ),
    ("minimax_m4_study/decode/v31_dcp8_batch_k7.yaml", "prefill mixed"): (
        "decode context parallelism runs decode rows only"
    ),
    ("minimax_m4_study/decode_official/v31_dcp8_k7.yaml", "prefill mixed"): (
        "the decode graph runs no prefill chunk"
    ),
    ("minimax_m4_study/decode_official/v31_tp7_batch_k7.yaml", "prefill mixed"): (
        "the decode graph runs no prefill chunk"
    ),
    ("deepseek_v41_pp2_folded", "prefill mixed"): (
        "a folded split runs prefill only with a deferred back pass"
    ),
}


def _refusal(name: str, pool: str, batch: str) -> str | None:
    for (case, batches), message in REFUSED.items():
        if case in (name, f"{name}/{pool}") and batch in batches.split():
            return message
    return None


def _list(config: dict, batch: dict) -> tuple[dict, dict]:
    """The listing with as many attention-DP groups as the model wants, and that case."""
    error: Exception | None = None
    for groups in (1, 2, 3, 4, 5, 6, 7, 8, 16):
        case = {"groups": [batch] * groups}
        if "ffn" in config["arch"]:
            rows = batch.get("decode_count", 0)
            rows += sum(append for _, append in batch.get("prefill_chunk_pairs", []))
            case = {"tokens_per_group": [rows] * groups}
        try:
            return kernel_listing.list_kernels(config, [case], "release"), case
        except kernel_listing.ListingError as refused:
            error = refused
            if "group" not in str(refused):
                break
    raise error


def row_mismatches(listing: dict) -> list[str]:
    """The operands recorded with other rows than the batch their call runs on. A collective or a
    gather may mean it; the rest are shapes the model records wrong."""
    found = set()
    for call in (call for run in listing["runs"] for call in run["calls"]):
        written = {tensor["tensor"] for tensor in call["writes"]}
        for mismatch in call["row_mismatches"]:
            side = "writes" if mismatch["tensor"] in written else "reads"
            rows, own = mismatch["tensor_rows"], mismatch["op_batch_rows"]
            found.add(f"{call['name']} {side} {rows} rows on a batch of {own}")
    return sorted(found)


def check_launches(listing: dict) -> dict[str, int]:
    """Every call is listed or says why not, and a kernel launched once has the Input it is priced
    at. Counts the kernels checked, and those whose one priced Input is of another form."""
    counts = {"calls": 0, "once": 0, "another form": 0, "unknown rows": 0, "undeclared": 0}
    for run in listing["runs"]:
        assert any(call["launched"] for call in run["calls"]), run["model"]
        for call in run["calls"]:
            counts["calls"] += 1
            assert call["launched"] or call["not_launched_because"]
            for tensor in [*call["reads"], *call["writes"]]:
                counts["unknown rows"] += call["launched"] and None in tensor["shape"]
            for tensor in call["reads"]:
                source = tensor["from_rank"]
                counts["undeclared"] += bool(source) and source["stands_for"] == "undeclared"
            for kernel in call["kernels"]:
                inputs = [launch["input"] for launch in kernel["launches"]]
                # A composite op logs one Input, of its own form, for all it launches.
                same_form = inputs and inputs[0].keys() == kernel["priced_input"].keys()
                if len(inputs) == 1 and kernel["repeat"] == 1 and same_form:
                    assert inputs[0] == kernel["priced_input"], kernel["slot"]
                    counts["once"] += 1
                elif inputs:
                    counts["another form"] += 1
    return counts


@pytest.mark.presets
@pytest.mark.needs_binary
@pytest.mark.parametrize("batch", BATCHES)
@pytest.mark.parametrize("name", CASES)
def test_every_unison_model_is_listed(name, batch, sim_bin, tmp_path):
    candidate = _config(CASES[name](), tmp_path)
    case = BATCHES[batch]
    if name in ONE_REQUEST and "decode_count" in case:
        case = {**case, "decode_count": 1}
    for pool, body in candidate["pools"].items():
        for group in range(len(body["groups"])):
            config = kernel_listing.listing_config(candidate, pool, group)
            refusal = _refusal(name, pool, batch)
            if refusal is not None:
                with pytest.raises(kernel_listing.ListingError, match=re.escape(refusal)):
                    _list(config, case)
                print("REFUSED", name, pool, batch, refusal)
                continue
            listing, listed = _list(config, case)
            print("LISTED", name, pool, batch, check_launches(listing))
            for mismatch in row_mismatches(listing):
                print("MISMATCH", name, pool, batch, "|", mismatch)
            rank = last_rank(listing)
            if rank:
                listing = kernel_listing.list_kernels(config, [listed], "release", rank)
                print("RANK", name, pool, batch, rank, check_graph(listing))
            for run in listing["runs"]:
                layout = memory_layout.lay_out(*memory_layout.buffers_of(run))
                memory_layout.check(layout)
                memory_layout.replay(run, layout)
                bound = memory_layout.lower_bound(layout)[0]
                unknown = len(layout.unplaced)
                print("LAYOUT", name, pool, batch, layout.peak("pool"), bound, unknown)


def last_rank(listing: dict) -> list[int]:
    """The path of the last rank of the deepest region: not the one the recording goes on with."""
    paths = [call["ranks"] for run in listing["runs"] for call in run["calls"]]
    return max(paths, key=lambda path: (len(path), path), default=[])


def check_graph(listing: dict) -> list[str]:
    """Every activation that rank reads comes from one of its calls, a port or a named rank, or is
    a gap. Returns the gaps, layers folded."""
    gaps = []
    for run in listing["runs"]:
        calls = run["calls"]
        listed = {(gap["call"], gap["layer"], gap.get("tensor")) for gap in run["gaps"]}
        assert {rank for call in calls for rank in call["ranks"][:1]} <= {run["rank"][0]}
        for position, call in enumerate(calls):
            for read in call["reads"] if all(c["met"] for c in call["conditions"]) else []:
                source, writer = read["from_rank"], read["written_by"]
                assert writer is None or writer < position
                known = writer is not None or read["held_outside"]
                known = known or (source and source["stands_for"] == "named")
                assert known or (call["name"], call["layer"], read["tensor"]) in listed
        gaps += kernel_listing.gap_lines(run)
    return gaps
