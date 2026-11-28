"""Decode vs teacher-forced prefill selections: same temporal locality?

The validate run's decode and prefill selections differ near the top-k
boundary (bf16/fp4 numerics of a 1-row decode batch vs a 12k-row prefill).
What the replay needs is that the *statistics* the buffer sees match: the
overlap of consecutive positions' selections (w=1 locality) and the union of
8 consecutive rows (w=8). Prints both per layer, for decode and prefill.
"""
import json
import sys
from pathlib import Path

import numpy as np

from replay import LEADERS, load_layer

root = Path(sys.argv[1] if len(sys.argv) > 1 else "/scratch/kanzhu/glm53-topk/captures")
L = json.loads((root / "validate_meta.json").read_text())["prompt"]
out = {}
for layer in LEADERS:
    r = {}
    for kind in ("val_decode", "val_prefill"):
        pos, idx = load_layer(root / kind, layer)
        keep = pos >= L  # decode-time rows only (both captures have them)
        sets = [x[x >= 0] for x in idx[keep]]
        cons = [len(np.intersect1d(a, b)) / 2048 for a, b in zip(sets, sets[1:])]
        u8 = [len(np.unique(np.concatenate(sets[i:i + 8]))) for i in range(0, len(sets) - 7, 8)]
        r[kind] = {"consecutive_overlap": float(np.mean(cons)), "union8_over_k": float(np.mean(u8) / 2048)}
    out[layer] = r
    print(layer, {k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in r.items()})
d = np.mean([v["val_decode"]["consecutive_overlap"] for v in out.values()])
p = np.mean([v["val_prefill"]["consecutive_overlap"] for v in out.values()])
du = np.mean([v["val_decode"]["union8_over_k"] for v in out.values()])
pu = np.mean([v["val_prefill"]["union8_over_k"] for v in out.values()])
print(f"mean consecutive overlap decode {d:.4f} prefill {p:.4f}; union8/k decode {du:.3f} prefill {pu:.3f}")
(root.parent / "validate_locality.json").write_text(json.dumps(out, indent=1))
