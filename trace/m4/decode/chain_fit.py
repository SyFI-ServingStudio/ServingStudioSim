"""MiniMax-M4 DSpark per-position acceptance chain, and the decode traces that carry it.

    uv run python trace/m4/decode/chain_fit.py <trace>_full_k<K>.csv [--k K]
        -> <trace>_full_chain_k<d>.csv (+ .manifest.json) beside it, for d = 1..K

Source: the Ergo DSpark k=8 conditional chain P(accept i | accepted i-1) measured on AgentX (vLLM diverse_100
counters, mean acceptance length 4.68). Fit: every conditional rejection is scaled by one alpha,
c_i = 1 - alpha (1 - e_i), with alpha solved by bisection so that the depth-K mean acceptance length
1 + sum_{j<=K} prod_{i<=j} c_i equals M4's reported 4.50 (the mean the scalar 0.825871 of <trace>_full_k7.csv gives
at K = 7, the released DSpark block of 7 drafts). Only the first K measured positions enter the fit.
Verify depth d < K keeps the first d positions (vLLM num_speculative_tokens = d drafts the first d positions of the
block). Rows otherwise copy the source (same order, ids, lengths); only accept_rate changes.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

ERGO = [0.756326, 0.779423, 0.827596, 0.877985, 0.908643, 0.930722, 0.945605, 0.947926]
TARGET_AL = 4.50


def sha(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def mean_al(chain: list[float]) -> float:
    al, p = 1.0, 1.0
    for c in chain:
        p *= c
        al += p
    return al


def scaled(alpha: float, k: int) -> list[float]:
    return [1 - alpha * (1 - e) for e in ERGO[:k]]


def fit(k: int) -> tuple[float, list[float]]:
    lo, hi = 0.5, 2.0
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if mean_al(scaled(mid, k)) > TARGET_AL else (lo, mid)
    alpha = (lo + hi) / 2
    return alpha, [round(c, 6) for c in scaled(alpha, k)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("src", type=Path, help="<trace>_full_k<K>.csv")
    ap.add_argument("--k", type=int, default=7, choices=range(1, len(ERGO) + 1))
    a = ap.parse_args()
    stem = re.fullmatch(rf"(.+)_full_k{a.k}", a.src.stem)
    if stem is None:
        ap.error(f"expected <trace>_full_k{a.k}.csv, got {a.src.name}")
    alpha, chain = fit(a.k)
    print(f"alpha {alpha:.4f}", "chain", chain, "AL(d)", [round(mean_al(chain[:d]), 3) for d in range(1, a.k + 1)])
    with a.src.open() as f:
        rows = list(csv.reader(f))
    i = rows[0].index("accept_rate")
    for d in range(1, a.k + 1):
        vec = "[" + ", ".join(f"{c:.6f}" for c in chain[:d]) + "]"
        out = a.src.with_name(f"{stem[1]}_full_chain_k{d}.csv")
        with out.open("w") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(rows[0])
            for row in rows[1:]:
                row = row[:]
                row[i] = vec
                w.writerow(row)
        manifest = dict(generator="trace/m4/decode/chain_fit.py", source=a.src.name, source_sha256=sha(a.src),
                        k=a.k, depth=d, alpha=alpha, accept_rate=vec, mean_acceptance_length=mean_al(chain[:d]),
                        rows=len(rows) - 1, sha256=sha(out))
        out.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print(json.dumps(manifest))


if __name__ == "__main__":
    main()
