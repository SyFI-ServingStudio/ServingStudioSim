"""TraceLab v3.1 session traces -> the form the GLM-5.3-Flash DFlash2 presets of this directory replay.

    uv run python trace/pd_cluster/v31_for_sim.py <src.csv> <out.csv> --accept-rate '<json>' [--prefill-only]

<src.csv> is one of the user-verified TraceLab v3.1 files in data/tracelab-v3.1-pd/ (README there):
  v31pd_preserving.csv  full serving: the simulator runs decode; waits hold no decode time.
  v31pd_d150.csv        prefill-only engines: each wait already holds (output_len-1)/150 s of decode.

Sessions, rounds, arrivals (Poisson 1 session/s, seed 0), prefix/input/output and waits are copied unchanged; the
presets rescale arrivals with `workload.request_rate` (2.0 = 2 sessions/s). Two edits only:

- `accept_rate` column (the `speculative` tag), the same value on every row: the speculative worker of the colocated
  DFlash2 baseline refuses a request without a declared acceptance (worker/admission/decode_completion.rs), and the
  source files carry none. The value used is the GLM-5.3 DFlash2 per-position chain of presets/glm53_dflash2_smoke.csv,
  as in trace/glm53_flash_pd_pp_smoke.csv.
- --prefill-only (for v31pd_d150.csv): every round asks for one output token, so the server never holds the other
  output tokens; they enter the next round as fresh prompt tokens. Per round the prefix is capped at what the server
  holds (previous prompt + 1 output token) and the rest moves to input_len; every prompt keeps its length. This is the
  no-KV-hand-back rule of data/tracelab-v3.1-pd/m6/make_trace.py, applied to d150 (whose waits already hold decode
  time) without that script's rate/repeat/window steps.

Writes <out.csv> and <out>.manifest.json (source hash, edit, totals, output hash).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--accept-rate", required=True)
    ap.add_argument("--prefill-only", action="store_true")
    a = ap.parse_args()
    json.loads(a.accept_rate)   # must be a JSON number or vector

    totals = dict(sessions=0, rounds=0, prefix_tokens=0, input_tokens=0, output_tokens=0)
    a.dst.parent.mkdir(parents=True, exist_ok=True)
    with open(a.src, newline="") as f, open(a.dst, "w", newline="") as g:
        r = csv.DictReader(f)
        w = csv.writer(g, lineterminator="\n")
        w.writerow(r.fieldnames + ["accept_rate"])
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
            w.writerow([row[c] for c in r.fieldnames] + [a.accept_rate])
            totals["rounds"] += 1
            totals["prefix_tokens"] += prefix
            totals["input_tokens"] += inp
            totals["output_tokens"] += out

    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    manifest = dict(generator="trace/pd_cluster/v31_for_sim.py", source=a.src.name, source_sha256=sha(a.src),
                    accept_rate=a.accept_rate, prefill_only=a.prefill_only, **totals, sha256=sha(a.dst))
    a.dst.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest))


if __name__ == "__main__":
    main()
