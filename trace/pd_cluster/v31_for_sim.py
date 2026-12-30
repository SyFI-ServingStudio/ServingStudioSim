"""TraceLab v3.1 session traces -> the form the GLM-5.3-Flash DFlash2 presets of this directory replay.

    uv run python trace/pd_cluster/v31_for_sim.py <src.csv> <out.csv> --accept-rate '<json>' [--prefill-only]
        [--max-tool-wait-ms W] [--repeat K --seed S]

<src.csv> is one of the user-verified TraceLab v3.1 files in data/tracelab-v3.1-pd/ (README there):
  v31pd_preserving.csv  full serving: the simulator runs decode; waits hold no decode time.
  v31pd_d150.csv        prefill-only engines: each wait already holds (output_len-1)/150 s of decode.

Sessions, rounds, arrivals (Poisson 1 session/s, seed 0), prefix/input/output and waits are copied; the
presets rescale arrivals with `workload.request_rate` (2.0 = 2 sessions/s). Four edits only:

- `accept_rate` column (the `speculative` tag), the same value on every row: the speculative worker of the colocated
  DFlash2 baseline refuses a request without a declared acceptance (worker/admission/decode_completion.rs), and the
  source files carry none. The value used is the GLM-5.3 DFlash2 per-position chain of presets/glm53_dflash2_smoke.csv,
  as in trace/glm53_flash_pd_pp_smoke.csv.
- --prefill-only (for v31pd_d150.csv): every round asks for one output token, so the server never holds the other
  output tokens; they enter the next round as fresh prompt tokens. Per round the prefix is capped at what the server
  holds (previous prompt + 1 output token) and the rest moves to input_len; every prompt keeps its length. This is the
  no-KV-hand-back rule of data/tracelab-v3.1-pd/m6/make_trace.py, applied to d150 (whose waits already hold decode
  time) without that script's rate/repeat/window steps.
- --max-tool-wait-ms W: every `tool_wait_after_ms` above W becomes W. A closed-loop session holds its concurrency slot
  through its waits (sim/frontend/release.rs CapacityLimit), and v3.1's waits are heavy-tailed (per round p50 1 s,
  p90 52 s, max 37 days; waits > 60 s are 9% of rounds but 98% of wait time), so unclipped saturated runs lose their
  in-flight load as slots park in long waits. Clipping keeps a saturated run saturated.
- --repeat K --seed S: a bigger trace for runs that would otherwise start every session before they end (a saturated
  run admits session heads in row order, sim/frontend/release.rs). Every session appears K times; copy k of session
  s is session k*N + s (N = max source session id + 1), its request ids renamed to match, so no two copies share a
  session or a prefix chain. Every per-round column (round_idx, prefix/input/output, wait, accept_rate) is the
  source's, after the edits above. The K*N sessions are shuffled with random.Random(S), each session's rows kept
  contiguous and in round order, so the trace's mix of sessions is the same early and late (the source's session
  order is not: sessions 0-4999 average far longer outputs than 5000+). Session arrivals are reassigned by position
  so they stay non-decreasing (the loader requires it): position j takes source arrival A[j mod N] shifted by
  (j div N) * (A[N-1] + mean gap), which keeps the source's ~1 session/s stream; saturated runs ignore arrivals.

Writes <out.csv> and <out>.manifest.json (source hash, edit, totals, output hash).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--accept-rate", required=True)
    ap.add_argument("--prefill-only", action="store_true")
    ap.add_argument("--max-tool-wait-ms", type=float, default=None)
    ap.add_argument("--repeat", type=int, default=None, help="K copies of every session, interleaved (needs --seed)")
    ap.add_argument("--seed", type=int, default=None, help="seed of the session interleave of --repeat")
    a = ap.parse_args()
    json.loads(a.accept_rate)   # must be a JSON number or vector
    if (a.repeat is None) != (a.seed is None) or (a.repeat is not None and a.repeat < 1):
        ap.error("--repeat K (K >= 1) and --seed S go together")

    totals = dict(sessions=0, rounds=0, prefix_tokens=0, input_tokens=0, output_tokens=0, clipped_waits=0)
    a.dst.parent.mkdir(parents=True, exist_ok=True)
    with open(a.src, newline="") as f, open(a.dst, "w", newline="") as g:
        r = csv.DictReader(f)
        w = csv.writer(g, lineterminator="\n")
        w.writerow(r.fieldnames + ["accept_rate"])
        sessions = {}   # --repeat: session id -> its edited rows, in trace order
        held, session = None, None
        for row in r:
            if row["session_id"] != session:
                session, held = row["session_id"], None
                totals["sessions"] += 1
            prefix, inp, out = int(row["prefix_len"]), int(row["input_len"]), int(row["output_len"])
            if a.prefill_only:
                new_prefix = prefix if held is None else min(prefix, held)
                inp, prefix, out = inp + prefix - new_prefix, new_prefix, 1
                held = prefix + inp + 1
            row.update(prefix_len=prefix, input_len=inp, output_len=out)
            if a.max_tool_wait_ms is not None and row["tool_wait_after_ms"] and float(row["tool_wait_after_ms"]) > a.max_tool_wait_ms:
                row["tool_wait_after_ms"] = f"{a.max_tool_wait_ms:.6f}"
                totals["clipped_waits"] += 1
            out_row = [row[c] for c in r.fieldnames] + [a.accept_rate]
            if a.repeat is None:
                w.writerow(out_row)
            else:
                sessions.setdefault(int(row["session_id"]), []).append(out_row)
            totals["rounds"] += 1
            totals["prefix_tokens"] += prefix
            totals["input_tokens"] += inp
            totals["output_tokens"] += out
        if a.repeat is not None:
            write_repeated(w, r.fieldnames, sessions, a.repeat, a.seed)
            totals = {k: v * a.repeat for k, v in totals.items()}

    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    manifest = dict(generator="trace/pd_cluster/v31_for_sim.py", source=a.src.name, source_sha256=sha(a.src),
                    accept_rate=a.accept_rate, prefill_only=a.prefill_only,
                    max_tool_wait_ms=a.max_tool_wait_ms, repeat=a.repeat, seed=a.seed, **totals, sha256=sha(a.dst))
    a.dst.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest))


def write_repeated(w, fieldnames: list[str], sessions: dict[int, list[list]], repeat: int, seed: int) -> None:
    """Write `repeat` copies of every session, shuffled by `seed`, with ids offset and arrivals kept monotone."""
    col = {c: i for i, c in enumerate(fieldnames)}
    n = max(sessions) + 1
    arrivals = sorted(float(rows[0][col["arrival_time_ms"]]) for rows in sessions.values())
    period = arrivals[-1] + (arrivals[-1] - arrivals[0]) / max(len(arrivals) - 1, 1)
    order = [(k, s) for k in range(repeat) for s in sorted(sessions)]
    random.Random(seed).shuffle(order)
    rid = re.compile(r"session_(\d+)_round_(\d+)")
    for j, (k, s) in enumerate(order):
        new_id = k * n + s
        arrival = f"{arrivals[j % len(arrivals)] + (j // len(arrivals)) * period:.6f}"
        for row in sessions[s]:
            m = rid.fullmatch(row[col["request_id"]])
            assert m and int(m[1]) == s, row[col["request_id"]]
            out = list(row)
            out[col["request_id"]] = f"session_{new_id}_round_{m[2]}"
            out[col["session_id"]] = str(new_id)
            out[col["arrival_time_ms"]] = arrival
            w.writerow(out)


if __name__ == "__main__":
    main()
