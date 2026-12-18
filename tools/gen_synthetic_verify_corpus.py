#!/usr/bin/env python3
"""Synthetic token corpus: Zipf-skewed expert popularity with verify-group correlation.

Used when no captured routing exists for a checkpoint. A group of `group` contiguous
tokens (one MTP verify block) shares a base top-k set drawn without replacement from a
Zipf(s) popularity; each token keeps each base expert with probability `keep` and
otherwise replaces it with a fresh Zipf draw. Each routed layer uses its own random
expert permutation of the popularity. Output is the `routes.u16` + `manifest.json`
pair the simulator's `routing: corpus` reads (the packer in alignment/profiler).

Parameters are fitted to the distinct-expert counts implied by the B200 T3/T6
measurements (see analysis/results/q4_35b_v5_vs_v4_vs_measured.md), not to captured
routing. Replace with a real capture when one exists.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from alignment.profiler.token_corpus import fnv1a64  # noqa: E402


def draw_set(rng, p, k):
    # Gumbel top-k == sampling k distinct without replacement proportional to p.
    g = np.log(p)[None, :] + rng.gumbel(size=(k.shape[0], p.shape[0]))
    return g


def gen_layer(rng, n_tok, group, E, k, s, keep):
    p = 1.0 / np.arange(1, E + 1) ** s
    p = p[rng.permutation(E)]
    p /= p.sum()
    ng = n_tok // group
    lp = np.log(p)
    base = np.argsort(-(lp[None, :] + rng.gumbel(size=(ng, E))), axis=1)[:, :k]
    out = np.empty((ng, group, k), dtype=np.int64)
    for t in range(group):
        tok = base.copy()
        if t > 0 or keep < 1.0:
            repl = rng.random((ng, k)) > keep
            if t == 0:
                repl[:] = False
            fresh = np.argsort(-(lp[None, :] + rng.gumbel(size=(ng, E))), axis=1)[:, :k]
            tok = np.where(repl, fresh, tok)
            # keep top-k distinct: patch duplicates with unused base-independent experts
            for i in np.nonzero(
                (np.sort(tok, axis=1)[:, 1:] == np.sort(tok, axis=1)[:, :-1]).any(axis=1)
            )[0]:
                row = list(dict.fromkeys(tok[i].tolist()))
                for e in fresh[i]:
                    if len(row) == k:
                        break
                    if e not in row:
                        row.append(int(e))
                tok[i] = row
        out[:, t] = tok
    return out.reshape(ng * group, k)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("out")
    a.add_argument("--tokens", type=int, default=16384)
    a.add_argument("--layers", type=int, default=41)
    a.add_argument("--experts", type=int, default=256)
    a.add_argument("--top-k", type=int, default=8)
    a.add_argument("--group", type=int, default=4)
    a.add_argument("--zipf", type=float, required=True)
    a.add_argument("--keep", type=float, required=True)
    a.add_argument("--seed", type=int, default=7)
    a.add_argument("--stats", action="store_true")
    a = a.parse_args()
    rng = np.random.default_rng(a.seed)
    arr = np.stack(
        [
            gen_layer(rng, a.tokens, a.group, a.experts, a.top_k, a.zipf, a.keep)
            for _ in range(a.layers)
        ],
        axis=1,
    )  # [token, layer, k]
    if a.stats:
        for ng in (1, 8, 32, 128):
            d = []
            for _ in range(200):
                i = rng.integers(0, a.tokens // a.group, ng)
                t = (i[:, None] * a.group + np.arange(a.group)).ravel()
                d.append(np.mean([len(np.unique(arr[t, lay])) for lay in range(0, a.layers, 5)]))
            print(f"M={ng * a.group} distinct={np.mean(d):.1f}")
        return
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    payload = arr.astype("<u2").tobytes()
    (out / "routes.u16").write_bytes(payload)
    (out / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "data_file": "routes.u16",
                "num_tokens": a.tokens,
                "num_layers": a.layers,
                "num_experts": a.experts,
                "top_k": a.top_k,
                "checksum_fnv1a64": fnv1a64(payload),
            },
            indent=2,
        )
        + "\n"
    )
    (out / "provenance.json").write_text(
        json.dumps(
            {"synthetic": True, "zipf": a.zipf, "keep": a.keep, "group": a.group, "seed": a.seed},
            indent=2,
        )
        + "\n"
    )


main()
