"""Check a `capture.py validate` run.

1. Decode vs teacher-forced prefill: for each leader layer and each decode
   position, the selection captured while decoding (val_decode) against the
   one captured in one prefill over prompt + generated tokens (val_prefill).
   Reports exact-match rows and the mean / min overlap |A & B| / k.
2. IndexShare reuse: validate_rank0.jsonl rows from the overlay -- every
   shared layer must start with its leader's buffer (equal_rows == rows), and
   the leader's buffer must be unchanged after its own attention.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from replay import LEADERS, load_layer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--captures", default="/scratch/kanzhu/glm53-topk/captures")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    root = Path(args.captures)
    meta = json.loads((root / "validate_meta.json").read_text())
    L = meta["prompt"]
    res = {"meta": {"transcript": meta["transcript"], "prompt": L, "generated": len(meta["generated"])}, "layers": {}}
    for layer in LEADERS:
        pd, id_ = load_layer(root / "val_decode", layer)
        pp, ip = load_layer(root / "val_prefill", layer)
        common = np.intersect1d(pd, pp)
        ov, exact = [], 0
        for p in common:
            a = id_[np.searchsorted(pd, p)]
            b = ip[np.searchsorted(pp, p)]
            a, b = a[a >= 0], b[b >= 0]
            inter = len(np.intersect1d(a, b))
            ov.append(inter / max(len(a), len(b), 1))
            exact += int(len(a) == len(b) and inter == len(a))
        ov = np.asarray(ov)
        res["layers"][layer] = {"positions": int(len(common)), "exact_rows": exact,
                                "overlap_mean": float(ov.mean()), "overlap_min": float(ov.min()),
                                "decode_rows": int((common >= L).sum())}
    allov = [v["overlap_mean"] for v in res["layers"].values()]
    res["overlap_mean_all_layers"] = float(np.mean(allov))
    res["exact_rows_all"] = int(sum(v["exact_rows"] for v in res["layers"].values()))
    res["rows_all"] = int(sum(v["positions"] for v in res["layers"].values()))
    share = defaultdict(lambda: [0, 0, 0])
    vf = root / "validate_rank0.jsonl"
    if vf.exists():
        for line in vf.open():
            r = json.loads(line)
            if r["req"] not in ("val_decode", "val_prefill"):
                continue
            k = r["phase"]
            share[k][0] += 1
            share[k][1] += r["rows"]
            share[k][2] += r["equal_rows"]
    res["index_share"] = {k: {"checks": v[0], "rows": v[1], "equal_rows": v[2]} for k, v in share.items()}
    text = json.dumps(res, indent=1)
    if args.out:
        Path(args.out).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
