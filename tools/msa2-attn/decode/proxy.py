"""Compare full-shape MQA timings to measured DSA rows, marking interpolation and H extrapolation.

The nearby TRTLLM FP8 profiler's 512+64 recency rows share all full-window
indices across rows. Their locality differs from the independent MQA rows.
These scaled times are comparators, never database rows or sensitivity knobs.
"""

import argparse
import bisect
import csv
import sqlite3
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--db", type=Path, default=Path("profiling/profile_db"))
p.add_argument("--input", type=Path, default=Path(__file__).parent / "evidence/b200.csv")
p.add_argument("--output", type=Path, default=Path(__file__).parent / "evidence/dsa-roofline.csv")
a = p.parse_args()
conn = sqlite3.connect(f"file:{a.db / 'dsa_sparse_mla_attention.db'}?mode=ro", uri=True)
query = """
SELECT num_queries, valid_counts, time_ms * 1000, id FROM dsa_sparse_mla_attention
WHERE gpu_name='NVIDIA B200' AND backend='flashinfer_trtllm_fp8'
  AND index_distribution='recent_contiguous' AND selected_k=2048 AND latent_dim=512
  AND rope_dim=64 AND value_dim=512 AND num_heads=? AND num_cache_tokens=? AND is_outlier=0
"""
with a.output.open("w") as output, a.input.open() as data:
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(
        "rows,ctx,H,group,flat_us,page_us,mma_us_at_3.053PF,exp_us_at_4.4T_nominal,max_flat_mma_exp_us,max_page_mma_exp_us,split_us,dsa_heads,dsa_rows_lo,dsa_rows_hi,dsa_id_lo,dsa_id_hi,dsa_raw_us,dsa_scaled_mem_576B_us,dsa_scaled_mem_656B_us,dsa_scaled_compute_us".split(
            ","
        )
    )
    for row in csv.DictReader(data):
        r, c, h, g = (int(row[k]) for k in ("rows", "context", "heads", "group"))
        h0 = min(h, 64)
        points = {
            n: (t, id_)
            for n, valid, t, id_ in conn.execute(query, (h0, c))
            if valid == f"u:2048x{n}"
        }
        xs = sorted(points)
        i = bisect.bisect_left(xs, r)
        lo, hi = (r, r) if i < len(xs) and xs[i] == r else (xs[i - 1], xs[i])
        v0, i0 = points[lo]
        v1, i1 = points[hi]
        t = v0 if hi == lo else v0 + (v1 - v0) * (r - lo) / (hi - lo)
        # Coordinates in b200.csv end at a page-aligned context >= 2K. First
        # and local pages are guaranteed; only the last page can be short.
        assert c >= 2048 and c % 16 == 0 and g <= 16 and r % g == 0
        tokens = r * 2048 - r // g * ((g - 1) * g // 2)
        mma = tokens * h * 896 / 3.053e9
        exp = tokens * h / 4.4e6
        flat = float(row["flat_us"])
        page = float(row["page_us"])
        writer.writerow(
            [
                r,
                c,
                h,
                g,
                flat,
                page,
                *map(lambda v: round(v, 3), (mma, exp, max(flat, mma, exp), max(page, mma, exp))),
                row["split_us"],
                h0,
                lo,
                hi,
                i0,
                i1,
                *map(
                    lambda v: round(v, 3),
                    (t, t * 256 / 576, t * 256 / 656, t * 896 / 2176 * h / h0),
                ),
            ]
        )
