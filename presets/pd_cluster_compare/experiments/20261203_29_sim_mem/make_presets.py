"""20261203_29: single-member, 20-min copies of AgentX/v3.1 presets for the
sim-mem bit-identity check (run once before and once after the change)."""
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
PICKS = {
    # name: (source preset, compound/sweep picks)
    "colo_hi_agentx": ("20261203_28_agentx_rerun/colo_colo_dp_hi_agentx.yaml", {"load": "c512", "mbt": 8192}),
    "pd_ep4_agentx": ("20261203_28_agentx_rerun/pd_ep4_ax_g24.yaml", {"load": "c512"}),
    "pd_dp8_agentx": ("20261203_28_agentx_rerun/pd_dp8_ax_g44.yaml", {"load": "c512"}),
    "pd_dp8_v31": ("20261128_17_rerun/pd_dp8_v31.yaml", {"shape": "p16d16", "conc_per8": 512}),
}
tag = sys.argv[1] if len(sys.argv) > 1 else "before"
duration_ms = float(sys.argv[2]) if len(sys.argv) > 2 else 1_200_000.0
for name, (source, picks) in PICKS.items():
    doc = yaml.safe_load((EXP / source).read_text())
    for key, values in (doc.get("compound") or {}).items():
        if key in picks:
            doc["compound"][key] = {picks[key]: values[picks[key]]}
    for key in list(doc.get("sweep") or {}):
        doc["sweep"][key] = [picks[key]]
    doc["workload"]["duration_ms"] = duration_ms
    doc["io"]["log_dir"] = f"logs/20261203_29_sim_mem/{tag}/{name}"
    (HERE / f"{name}_{tag}.yaml").write_text(
        f"# 20261203_29 sim-mem check: {source} {picks}, duration {duration_ms:.0f} ms\n"
        + yaml.safe_dump(doc, sort_keys=False)
    )
    print(HERE / f"{name}_{tag}.yaml")
