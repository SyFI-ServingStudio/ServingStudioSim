# Page data for the KDA scheme section: kda_schemes.json (prefix 0) + CP8 affine-split model from session
# split-profile-db-by-kind (logs/20261126_kda_cp_affine there): map + correction passes ~= main pass each (cake role
# timings), so CP adds 2x the segment KDA KERNEL. The DB chunk_prefill row also holds vLLM's three strided q/k/v
# .contiguous() copies (not repeated by map/correction); kernel share of the DB call = 0.48 (H64, 1k-16k tok,
# their db_vs_mine.log, Slurm 25784: dense 63/208/399/779 vs db-exact 130/443/859/1692 us). scan comm = 34 layers x 3 rounds x 8 MiB (A,B fp32) 8-GPU broadcast.
import json, sys
sys.path.insert(0, "logs/20261126_30_dsa_schemes")
from extract_grid import bcast_us
D = "logs/20261126_35_kda_schemes"
r = json.load(open(f"{D}/kda_schemes.json")); st = 34 * 3 * bcast_us(8 << 20) / 1000
out = {}
for key, row in r.items():
    c, p = key.split("|")
    if p != "0": continue
    cp = dict(row["cp"]); cp["CP map + 修正（2 遍 KDA kernel）"] = round(2 * 0.48 * cp["KDA chunk_prefill"], 4); cp["CP 状态传递（估计）"] = round(st, 4)
    out[c] = dict(row, cp=cp)
json.dump(out, open(f"{D}/kda_page.json", "w"), ensure_ascii=False, separators=(",", ":"))
