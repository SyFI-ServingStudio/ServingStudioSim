r"""Our prices against PR #128's captures of the same deployment on SGLang v0.5.23.

    uv run python doc/pr/dsv41-flash-sglang/compare_with_v0523.py \
        --kernels DIR --kernels-fabric pcie --requests DIR --requests-fabric pcie --out DIR

History, not an acceptance check: the program follows SGLang 9d547e19, the captures are of v0.5.23
with patches. `--kernels` is a case with a profiler pass (`profile_nsys/`): its steps are priced
with `timing-predict`. `--requests` is a case with a pass without the profiler
(`profile_workload/`): its requests are replayed, with the acceptance that pass measured. PR #128's
`07_balanced_anchor_c16` has both, of one host (`pcie`). Its `20_balanced_anchor_c16_p2p` has
kernels only (`pcie_p2p`): its requests waited for the profiler. `--measured-only` needs no rows and
prints the captures' side alone. Writes `comparison.md` and `comparison.json`.

Ours runs with `--no-gpu` and measures nothing. `profile.db` may lack rows for a case's fabric and
context length. The families that need them then say "N rows missing, not compared", in the steps
that launch them, and so do those steps' GPU busy time and the case's requests. The other families
use none of those rows; they are priced on the draft preset as it is.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import re
import statistics
import subprocess
import sys
from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from alignment.nsys.parsed_io import read_parsed  # noqa: E402
from alignment.timing_predict_input.engine_text import build_cases  # noqa: E402

PRESET = Path(__file__).with_name("draft_presets") / "rtxpro6000_sglang_tp4_ep4_dspark.yaml"
QUANTILES = (50, 90, 99)
#: A step with this many times its kind's median launches is not one step of serving.
OUTLIER_LAUNCHES = 2.0
#: A step this long (ms) also records CUDA graphs of the tail layers.
STALL_MS = 1000.0


ENGRAM = "Engram lookup"


@dataclass(frozen=True)
class Family:
    """Kernels compared together, because their names do not say which op launched them."""

    name: str
    #: the capture's kernels, by name; the first family that fits takes one
    pattern: str
    #: ours, by L1 kind, or `kind/backend` where one kind has two families
    kinds: tuple[str, ...]
    #: which of the four GPUs speaks for the capture
    across_gpus: Callable[[Iterable[float]], float] = statistics.fmean
    #: why the two sides cannot be compared
    incomparable: str = ""


FAMILIES = (
    Family("MoE experts", r"tensorrt_llm::kernels::|GroupProblem", ("nvfp4_fused_moe",), max),
    Family("all-reduce", r"ncclDevKernel_AllReduce", ("all_reduce",), min),
    Family("all-gather", r"ncclDevKernel_AllGather", ("fixed_collective",), min),
    Family(
        "broadcast",
        r"ncclDevKernel_Broadcast",
        (),
        min,
        "v0.5.23 broadcasts nine times a decode step; 9d547e19 only when it starts",
    ),
    Family(
        "mHC post, combine and norm",
        r"_mhc_post_split_h|mhc_post_|_hc_combine_norm|_mhc_combine_kernel",
        ("mhc_post", "mhc_combine_rms_norm", "mhc_post_combine_rms_norm"),
        incomparable="v0.5.23 launches post, then combine with norm; 9d547e19 fuses the two",
    ),
    Family("mHC mixes", r"_hc_mix_", ("mhc_mix_stats_sinkhorn",)),
    Family(
        "FP8 GEMM",
        r"per_token_group_quant_8bit|_w8a8_block_fp8_matmul|sm120_fp8_gemv",
        ("single_gemm/sglang_triton_block32_fp8",),
    ),
    Family(
        "sparse MLA attention",
        r"_page_mark_kernel|_page_split_kernel|sparse_mla_",
        ("paged_sparse_mla",),
    ),
    Family("window KV store", r"fused_k_norm_rope_flashmla", ("layered_kv_norm_rope_cache_write",)),
    Family(
        "compressed KV and index key stores",
        r"flash_c[12]_decode_kernel|c2_prefill_store_kernel|sglang::index_k_kernel",
        ("kv_compress_store", "dsa_index_cache_append"),
    ),
    Family(
        "index select",
        r"_rope_tail_fake_quant_fp4_kernel|_fp4_index_logits_kernel|(mb|sb)topk::",
        ("dense_indexer_select_decode", "dense_indexer_select_prefill"),
    ),
    Family(ENGRAM, r"_engram_gather_kernel", ("engram_lookup",)),
    Family("Engram hash and gate", r"_engram_(hash|gate)_kernel", ("engram_gate", "ple_ngram_ids")),
    Family("router top-k", r"route_warp_kernel|_router_triton_kernel", ("moe_topk_softplus_sqrt",)),
    Family("SwiGLU", r"silu_mul_clamp_kernel", ("clamped_swiglu",)),
    Family("RoPE", r"deepseek_rope_kernel", ("rope_rotate",)),
    Family("RMS norm", r"RMSNormKernel", ("rms_norm",)),
    Family(
        "stream copy and mean",
        r"_hc_broadcast_kernel|_mhc_stream_mean_kernel",
        ("residual_stream_map",),
    ),
    Family(
        "Markov select and logits cast",
        r"_markov_sample_|softcap_inplace_logits_kernel",
        ("biased_token_select",),
    ),
    Family(
        "accept",
        r"_medium_argmax_|_accept_tail_|_fused_correct_drafts|_finalize_accept_lens|"
        r"_build_out_tokens",
        ("speculative_rejection_sample",),
    ),
    Family(
        "embeddings", r"_vocab_parallel_embedding_kernel|indexSelect", ("embedding_row_gather",)
    ),
    Family(
        "BF16 GEMM",
        r"nvjet_|cutlass::Kernel2|cublasLt::|internal::gemvx|tiny_(simt|mma)_kernel|_wo_a_",
        ("single_gemm", "gemm_fp32_output", "batched_gemm"),
    ),
    # Everything else: torch's copies, fills and sorts, and SGLang's page and position lookups.
    Family("copies, fills, sorts and indices", r"", ("elementwise",)),
)

NOTES = (
    "GEMMs that score index keys in a prefill count as BF16 GEMM in the capture and as index "
    "select in ours: their names are the same.",
    "Small torch launches inside the MoE and the index select are in the last row of the capture "
    "and in their own op's row of ours.",
    "Ours leaves out the Engram history commit (2.1 us a step) and the page and position lookups.",
    "Ours has a triton cast of a prefill's last logits; the engine runs torch's `.float()`, which "
    "is in the last row of the capture (1 to 2 us).",
    "Kernels of two streams run at the same time, above all the shared expert's GEMMs beside the "
    "MoE. They slow each other in the capture; our rows are each kernel alone. So the rows add up "
    "to more than the GPU busy time, which counts every moment once and holds every row, also "
    "those that cannot be compared.",
    "Engram lookup: the capture's four GPUs read one table at the same time; ours is one GPU "
    "alone, on its own process's anonymous huge pages.",
    "MoE: the busiest GPU of the capture. Collectives: the GPU that waits least. Other rows: the "
    "mean of the four GPUs.",
)


def not_comparable(case: Path) -> dict[str, str]:
    """The families whose two sides are not the same work, and why."""
    reasons = {family.name: family.incomparable for family in FAMILIES if family.incomparable}
    (log,) = (case / "profile_nsys/sglang").glob("*_server.log")
    shares = re.findall(r"engram host table .* in huge pages \((\d+)%\)", log.read_text())
    if not shares:
        raise SystemExit(f"{log} does not say which pages hold the Engram table")
    if min(map(int, shares)) < 100:
        reasons[ENGRAM] = (
            "the capture's host kept the shared table on 4 KiB pages; our rows are on huge pages"
        )
    return reasons


def family_of_kernel(name: str) -> str:
    return next(family.name for family in FAMILIES if re.search(family.pattern, name))


def family_of_slot(kind: str, backend: str) -> str:
    for wanted in (f"{kind}/{backend}", kind):
        for family in FAMILIES:
            if wanted in family.kinds:
                return family.name
    raise SystemExit(f"{kind} ({backend}) is in no family of {Path(__file__).name}")


def complete(parsed: dict, draft_tokens: int) -> dict:
    """What the capture's older metrics leave out. A chunk is its prompt's last when no chunk of
    the next prefill step starts where it ends. Every verification has all its rows, and its
    recorded context already counts one of them."""
    prefills = [
        detail["metrics"]
        for detail in sorted(parsed["iteration_details"], key=lambda item: item["iteration"])
        if detail["metrics"].get("prefill_chunk_pairs")
    ]
    for metrics, following in zip(prefills, [*prefills[1:], {}], strict=True):
        starts = [prefix for prefix, _ in following.get("prefill_chunk_pairs", []) if prefix]
        is_last = []
        for prefix, append in metrics["prefill_chunk_pairs"]:
            is_last.append(prefix + append not in starts)
            if not is_last[-1]:
                starts.remove(prefix + append)
        metrics["prefill_chunk_is_last"] = is_last
    for detail in parsed["iteration_details"]:
        metrics = detail["metrics"]
        requests = metrics["decode_requests"]
        metrics.update(
            schema_version=3,
            decode_query_lens=[draft_tokens + 1] * requests,
            decode_tokens_scheduled=(draft_tokens + 1) * requests,
            decode_kv_lens=[length - 1 for length in metrics["decode_kv_lens"]],
        )
    return parsed


@dataclass
class Step:
    iteration: int
    kind: str
    launches: int
    #: ms by family
    measured: dict[str, float]
    #: ms with at least one kernel running
    busy: float
    case: dict
    ours: dict[str, float] | None = None
    ours_total: float | None = None
    #: families whose rows `profile.db` lacks for this case, and how many
    missing: dict[str, int] = field(default_factory=dict)


def step_kind(metrics: dict) -> str:
    if metrics["decode_requests"]:
        return f"decode, {metrics['decode_requests']} requests"
    return f"prefill, {metrics['prefill_tokens']} tokens"


def measured_steps(parsed: dict, draft_tokens: int) -> tuple[list[Step], list[Step]]:
    """The capture's steps, and those left out for their number of launches."""
    cases, case_map, _ = build_cases(parsed, "forward", "single", draft_tokens=draft_tokens)
    case_of = {entry["measured_iteration"]: cases[entry["case_index"]] for entry in case_map}
    families = {key: family_of_kernel(name) for key, name in parsed["kernel_names"].items()}
    steps = []
    for detail in parsed["iteration_details"]:
        forwards = [item for item in detail["ranges"] if item["phase"] == "forward"]
        gpus = []
        for item in forwards:
            time: dict[str, float] = defaultdict(float)
            for row in item["kernels"]:
                time[families[str(row["name_id"])]] += (row["end_ns"] - row["start_ns"]) / 1e6
            gpus.append(time)
        steps.append(
            Step(
                iteration=detail["iteration"],
                kind=step_kind(detail["metrics"]),
                launches=max(len(item["kernels"]) for item in forwards),
                measured={
                    family.name: family.across_gpus([gpu[family.name] for gpu in gpus])
                    for family in FAMILIES
                },
                busy=statistics.fmean(item["kernel_busy_union_ns"] / 1e6 for item in forwards),
                case=case_of[detail["iteration"]],
            )
        )
    usual = {
        phase: statistics.median(step.launches for step in steps if step.kind.startswith(phase))
        for phase in {step.kind.split(",")[0] for step in steps}
    }
    out = [s for s in steps if s.launches > OUTLIER_LAUNCHES * usual[s.kind.split(",")[0]]]
    return [step for step in steps if step not in out], out


def leaf_times(nodes: list[dict]) -> dict[int, float]:
    """ms by slot in one step's cost tree, given depth first: a `max` counts its longest child."""
    times: dict[int, float] = defaultdict(float)

    def children(index: int) -> list[int]:
        found = []
        for later in range(index + 1, len(nodes)):
            if nodes[later]["depth"] <= nodes[index]["depth"]:
                break
            if nodes[later]["depth"] == nodes[index]["depth"] + 1:
                found.append(later)
        return found

    def visit(index: int) -> None:
        node = nodes[index]
        if node["kind"] == "leaf":
            times[node["slot"]] += node["total_ms"]
            return
        below = children(index)
        if node["kind"] == "max":
            below = [max(below, key=lambda child: nodes[child]["total_ms"])]
        elif node["kind"] not in ("sum", "scale", "parallel"):
            raise SystemExit(f"unknown cost tree node {node['kind']!r}")
        for child in below:
            visit(child)

    visit(0)
    return times


def read_prediction(out: Path, steps: list[Step], missing: dict[str, int]) -> None:
    """Our time of each step, from a `timing-predict` run on their cases; `missing` rows by kind."""
    manifest = json.loads((out / "raw/cost_manifest/worker_predict_0.json").read_text())
    (section,) = manifest["sections"]
    kinds = [slot["kind"] for slot in section["slots"]]
    families = [
        family_of_slot(slot["kind"], slot["kernel_config"]["backends"][0])
        for slot in section["slots"]
    ]
    breakdown = json.loads((out / "payloads/iter_breakdown.json").read_text())
    if breakdown["omitted"] or len(breakdown["iterations"]) != len(steps):
        raise SystemExit(f"{out}: the prediction does not cover every step")
    for entry in breakdown["iterations"]:
        step = steps[entry["iter_id"]]
        step.ours = dict.fromkeys((family.name for family in FAMILIES), 0.0)
        for slot, time in leaf_times(entry["nodes"]).items():
            step.ours[families[slot]] += time
            if time and kinds[slot] in missing:
                step.missing[families[slot]] = missing[kinds[slot]]
        step.ours_total = entry["nodes"][0]["total_ms"]


def launcher(*arguments: str) -> None:
    command = [sys.executable, "-m", "launcher", "--no-gpu", *arguments]
    if subprocess.run(command, cwd=REPO).returncode:
        raise SystemExit(f"stopped: {' '.join(command[1:])} failed; see its message above")


def missing_rows(preset: dict, out: Path) -> dict[str, int]:
    """How many rows of each kind `profile.db` lacks for this deployment."""
    config, work = out / "deployment.yaml", out / "missing.json"
    config.write_text(yaml.safe_dump(preset, sort_keys=False))
    launcher(str(config), "--export-missing", str(work))
    missing: dict[str, int] = defaultdict(int)
    for unit in json.loads(work.read_text())["units"]:
        missing[unit["kernel_kind"]] += len(unit["specs"])
    return dict(missing)


def database_version() -> str:
    command = ["git", "log", "-1", "--format=%h of %cs", "--", "profiling/profile_db"]
    return subprocess.run(
        command, cwd=REPO, check=True, capture_output=True, text=True
    ).stdout.strip()


def context_length(case: Path, run: str) -> int:
    """The case's `--context-length`. The decode index selection works on that many columns."""
    arguments = yaml.safe_load((case / f"{run}.yaml").read_text())["server"]["extra_args"]
    return int(arguments[arguments.index("--context-length") + 1])


def our_deployment(**arch: object) -> dict:
    """The draft preset with these arch values, its paths absolute."""
    preset = yaml.safe_load(PRESET.read_text())
    preset["backends_file"] = str(PRESET.parent / preset["backends_file"])
    preset["pools"]["main"]["groups"][0]["arch"].update(arch)
    return preset


def predict(steps: list[Step], preset: dict, missing: dict[str, int], out: Path) -> None:
    (group,) = preset["pools"]["main"]["groups"]
    worker = group["worker"]
    arch = group["arch"] | {
        "max_running_requests": worker["max_num_seqs"],
        "chunked_prefill_size": worker["max_batch_tokens"],
    }
    backends = (
        yaml.safe_load(Path(preset["backends_file"]).read_text())["backends"] | preset["backends"]
    )
    config = {
        "arch": {"speculative_iter": arch},
        "gpu": group["gpu"],
        "backends": {"main": {role.split("/", 1)[1]: names for role, names in backends.items()}},
        "log_dir": str(out / "timing_predict"),
        "cases_file": str(out / "cases.json"),
    }
    (out / "cases.json").write_text(json.dumps([step.case for step in steps]))
    (out / "timing_predict.json").write_text(json.dumps(config, indent=1))
    launcher(
        "timing-predict", str(out / "timing_predict.json"), "--analyzer-essential-only", "--no-plot"
    )
    read_prediction(out / "timing_predict", steps, missing)


def accepted_lengths(steps: list[dict], draft_tokens: int) -> list[int]:
    """Tokens each verification kept: how far a request's context moves between two decode steps
    in a row. Skips a pair of steps between which a request left or joined."""
    lengths = []
    for step, following in itertools.pairwise(steps):
        contexts, later = step["decode_kv_lens"], following["decode_kv_lens"]
        if len(contexts) != len(later) or step["prefill_tokens"] or following["prefill_tokens"]:
            continue
        moved = [new - old for old, new in zip(contexts, later, strict=True)]
        if all(1 <= length <= draft_tokens + 1 for length in moved):
            lengths += moved
    return lengths


def acceptance(lengths: list[int], draft_tokens: int) -> list[float]:
    """Chance that each draft position is accepted once those before it were."""
    reached = [sum(length > position for length in lengths) for position in range(draft_tokens + 1)]
    return [round(after / before, 4) for before, after in itertools.pairwise(reached)]


@dataclass
class Served:
    """A pass of the server without the profiler."""

    #: TTFT and TPOT (ms) at the client, by request
    times: dict[str, tuple[float, float]]
    #: the requests that no graph recording touched
    clear: set[str]
    verifications: int
    accept_rate: list[float]
    concurrency: int


def served_requests(case: Path, draft_tokens: int) -> Served:
    folder = case / "profile_workload"
    (metrics_file,) = (folder / "sglang").glob("*_metrics.jsonl")
    (drive_file,) = (folder / "sglang").glob("*_drive_summary.json")
    workload = yaml.safe_load((case / "profile_workload.yaml").read_text())["workload"]
    if workload["arrival_mode"] != "saturated":
        raise SystemExit(f"{case}: only a saturated workload is replayed here")
    steps = sorted(
        map(json.loads, metrics_file.read_text().splitlines()),
        key=lambda step: step["observed_start_monotonic_ns"],
    )
    start_ns = json.loads(drive_file.read_text())["replay_start_monotonic_ns"]
    stalls = [
        tuple(
            (step[key] - start_ns) / 1e6
            for key in ("observed_start_monotonic_ns", "observed_end_monotonic_ns")
        )
        for step in steps
        if step["observed_elapsed_ms"] > STALL_MS
    ]
    records = [
        json.loads(line)
        for line in (folder / "load_generator/replay.jsonl").read_text().splitlines()
    ]
    first = min(record["outcome"]["submit_timestamp"] for record in records)
    times, clear = {}, set()
    for record in records:
        name, outcome = record["source"]["data"]["id"], record["outcome"]
        times[name] = (outcome["first_token_ms"], outcome["token_delivery_tpot_ms"])
        begin = (outcome["submit_timestamp"] - first) * 1000
        end = begin + outcome["response_complete_ms"]
        if not any(begin < stop and start < end for start, stop in stalls):
            clear.add(name)
    lengths = accepted_lengths(steps, draft_tokens)
    return Served(
        times, clear, len(lengths), acceptance(lengths, draft_tokens), workload["max_concurrency"]
    )


def simulate(preset: dict, case: Path, served: Served, out: Path) -> dict[str, tuple]:
    """TTFT and TPOT (ms) of each request when the simulator replays the pass."""
    import pyarrow.parquet as pq

    with (case / "trace.csv").open(newline="") as source:
        requests = list(csv.DictReader(source))
    trace = out / "trace.csv"
    with trace.open("w", newline="") as target:
        writer = csv.DictWriter(target, [*requests[0], "accept_rate"])
        writer.writeheader()
        for request in requests:
            writer.writerow(request | {"accept_rate": json.dumps(served.accept_rate)})
    preset["workload"] = {
        "trace_files": [str(trace)],
        "input_file_format": "text-generation-independent",
        "input_file_tags": ["speculative"],
        "arrival_mode": "saturated",
        "max_concurrency": served.concurrency,
        "run_to_end": True,
    }
    preset["io"] = {"log_dir": str(out / "simulation")}
    (out / "simulation.yaml").write_text(yaml.safe_dump(preset, sort_keys=False))
    launcher(str(out / "simulation.yaml"))
    rows = pq.read_table(out / "simulation/raw/request_slo.parquet").to_pylist()
    # The simulator numbers requests in the trace's order.
    return {
        requests[row["request_id"]]["id"]: (row["ttft_ms"], row["tpot_mean_ms"]) for row in rows
    }


def quantile(values: list[float], percent: int) -> float:
    """Linear between the two nearest ranks."""
    ordered = sorted(values)
    position = (len(ordered) - 1) * percent / 100
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def difference(measured: float, ours: float | None) -> str:
    if ours is None or not measured:
        return "—"
    return f"{100 * (ours / measured - 1):+.1f}%"


def number(value: float | None) -> str:
    return "—" if value is None else f"{value:.3f}"


def kernel_table(steps: list[Step], apart: dict[str, str]) -> list[dict]:
    """One row per step kind and family, each the median of its steps."""
    groups: dict[str, list[Step]] = defaultdict(list)
    for step in steps:
        groups[step.kind].append(step)
    rows = []
    for kind, members in sorted(
        groups.items(), key=lambda item: (item[0].split(",")[0], int(item[0].split()[1]))
    ):

        def middle(value: Callable[[Step], float | None], members=members) -> float | None:
            values = [value(step) for step in members]
            return None if None in values else statistics.median(values)

        missing = {name: rows for step in members for name, rows in step.missing.items()}
        left_out = apart | {
            name: f"{count} rows missing, not compared" for name, count in missing.items()
        }
        for family in FAMILIES:
            rows.append(
                {
                    "step": kind,
                    "steps": len(members),
                    "kernels": family.name,
                    "measured_ms": middle(lambda step: step.measured[family.name]),
                    "ours_ms": None
                    if family.name in missing
                    else middle(lambda step: step.ours and step.ours[family.name]),
                    "incomparable": left_out.get(family.name, ""),
                }
            )
        comparable = [family.name for family in FAMILIES if family.name not in left_out]
        rows.append(
            {
                "step": kind,
                "steps": len(members),
                "kernels": "all comparable rows",
                "measured_ms": middle(lambda step: sum(step.measured[name] for name in comparable)),
                "ours_ms": middle(lambda s: s.ours and sum(s.ours[name] for name in comparable)),
                "incomparable": "",
            }
        )
        rows.append(
            {
                "step": kind,
                "steps": len(members),
                "kernels": "GPU busy, every row",
                "measured_ms": middle(lambda step: step.busy),
                "ours_ms": None if missing else middle(lambda step: step.ours_total),
                "incomparable": f"{sum(missing.values())} rows missing, not compared"
                if missing
                else "",
            }
        )
    return rows


def request_table(served: Served, ours: dict | None) -> list[dict]:
    rows = []
    for scope, wanted in (("all", set(served.times)), ("after the recording", served.clear)):
        for index, metric in enumerate(("TTFT", "TPOT")):
            for percent in QUANTILES:
                measured, simulated = (
                    None
                    if times is None
                    else quantile([times[key][index] for key in wanted], percent)
                    for times in (served.times, ours)
                )
                rows.append(
                    {
                        "requests": scope,
                        "count": len(wanted),
                        "metric": metric,
                        "quantile": f"p{percent}",
                        "measured_ms": measured,
                        "ours_ms": simulated,
                    }
                )
    return rows


def render(
    kernels: list[dict],
    requests: list[dict],
    left_out: list[Step],
    served: Served,
    fabrics: tuple[str, str],
    apart: dict[str, str],
    priced_on: str,
    requests_missing: int,
) -> str:
    lines = [
        "# History: our prices against SGLang v0.5.23 on four RTX PRO 6000",
        "",
        "The captures are PR #128's, of v0.5.23 with patches. The program follows 9d547e19. The",
        "numbers show where the two versions stand; they accept or reject nothing. The kernels are",
        f"of a host with `{fabrics[0]}`, the requests of one with `{fabrics[1]}`.",
        "",
        f"Ours: {priced_on}.",
        "",
        "Rows that cannot be compared:",
        "",
        *(f"- **{name}**: {reason}." for name, reason in apart.items()),
        "",
        "How to read the others:",
        "",
        *(f"- {note}" for note in NOTES),
        *(
            f"- Step {step.iteration} ({step.kind}) is left out: {step.launches} launches. "
            "The server recorded its CUDA graphs of the tail layers in it."
            for step in left_out
        ),
    ]
    for kind in dict.fromkeys(row["step"] for row in kernels):
        rows = [row for row in kernels if row["step"] == kind]
        lines += [
            "",
            f"## {kind[0].upper()}{kind[1:]} ({rows[0]['steps']} steps, medians)",
            "",
            "| Kernels | v0.5.23, ms | Ours, ms | Difference |",
            "| --- | ---: | ---: | ---: |",
        ]
        for row in rows:
            if not row["measured_ms"] and not row["ours_ms"]:
                continue
            shown = difference(row["measured_ms"], row["ours_ms"])
            if row["incomparable"]:
                missing = "missing" in row["incomparable"]
                shown = row["incomparable"] if missing else "not comparable"
            lines.append(
                f"| {row['kernels']} | {number(row['measured_ms'])} | "
                f"{number(row['ours_ms'])} | {shown} |"
            )
    lines += [
        "",
        "## Requests",
        "",
        f"A pass without the profiler, {served.concurrency} requests at a time. TTFT and TPOT are",
        f"the client's. The server recorded graphs in its first steps (over {STALL_MS:.0f} ms),",
        "which ours does not have, so read the requests after them; with so few, p99 is close to",
        "the slowest one. Our acceptance is what this pass measured,",
        f"{served.accept_rate} by draft position over {served.verifications} verifications.",
        "",
        *(
            [f"**Ours: {requests_missing} rows missing, not compared.**", ""]
            if requests_missing
            else []
        ),
        "| Requests | Metric | v0.5.23, ms | Ours, ms | Difference |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for row in requests:
        lines.append(
            f"| {row['requests']} ({row['count']}) | {row['metric']} {row['quantile']} | "
            f"{number(row['measured_ms'])} | {number(row['ours_ms'])} | "
            f"{difference(row['measured_ms'], row['ours_ms'])} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--kernels", type=Path, required=True, help="case with profile_nsys/")
    parser.add_argument("--requests", type=Path, required=True, help="case with profile_workload/")
    parser.add_argument("--out", type=Path, required=True)
    fabrics = ("pcie_p2p", "pcie")
    parser.add_argument(
        "--kernels-fabric",
        choices=fabrics,
        required=True,
        help="of the host of --kernels",
    )
    parser.add_argument(
        "--requests-fabric",
        choices=fabrics,
        required=True,
        help="of the host of --requests",
    )
    parser.add_argument("--measured-only", action="store_true")
    options = parser.parse_args()
    out = options.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    preset = our_deployment()
    draft_tokens = preset["pools"]["main"]["groups"][0]["arch"]["draft_tokens"]
    parsed = complete(read_parsed(options.kernels / "profile_nsys/parsed.json"), draft_tokens)
    steps, left_out = measured_steps(parsed, draft_tokens)
    served = served_requests(options.requests, draft_tokens)
    ours, priced_on, requests_missing = None, "not priced (`--measured-only`)", 0
    if not options.measured_only:
        kernels_case = our_deployment(
            fabric=options.kernels_fabric,
            max_model_len=context_length(options.kernels, "profile_nsys"),
        )
        missing = missing_rows(kernels_case, out)
        predict(steps, preset if missing else kernels_case, missing, out)
        requests_case = our_deployment(
            fabric=options.requests_fabric,
            max_model_len=context_length(options.requests, "profile_workload"),
        )
        requests_missing = sum(missing_rows(requests_case, out).values())
        if not requests_missing:
            ours = simulate(requests_case, options.requests, served, out)
            if set(ours) != set(served.times):
                raise SystemExit("the replay and the pass have different requests")
        priced_on = f"priced on {date.today()} with the profile.db of commit {database_version()}"
    apart = not_comparable(options.kernels)
    kernels, requests = kernel_table(steps, apart), request_table(served, ours)
    (out / "comparison.json").write_text(
        json.dumps(
            {
                "ours": priced_on,
                "kernels": kernels,
                "requests": requests,
                "requests_rows_missing": requests_missing,
                "accept_rate": served.accept_rate,
                "left_out": [step.iteration for step in left_out],
            },
            indent=1,
        )
    )
    (out / "comparison.md").write_text(
        render(
            kernels,
            requests,
            left_out,
            served,
            (options.kernels_fabric, options.requests_fabric),
            apart,
            priced_on,
            requests_missing,
        )
    )
    print(out / "comparison.md")


if __name__ == "__main__":
    main()
