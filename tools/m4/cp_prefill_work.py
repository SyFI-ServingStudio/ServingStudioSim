"""Export the complete B300 CP-prefill, TP8 baseline and owner-decode profiling work list."""
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys

from tools.m4.cp_prefill_predict import ROOT, prepare, run_prediction

PRESET = Path("presets/minimax_m4/minimax_m4_b300_cp_prefill_owner_pd.yaml")


def main():
    files = []
    for budget in (8192, 32768):
        for width in (0, 1, 2, 4, 8):
            name, config = prepare("B300", width, budget)
            run_prediction(name, config, allow_missing=True)
            files.append(ROOT / "exports" / f"{name}.json")
    pd = ROOT / "exports/B300-pd.json"
    env = dict(os.environ, SERVINGSTUDIO_NO_GPU="1", CUDA_VISIBLE_DEVICES="")
    subprocess.run([sys.executable, "-m", "launcher", str(PRESET), "--export-missing", str(pd)],
                   env=env, check=True)
    files.extend([pd, ROOT / "collective/b300-work.json", ROOT / "collective/b300-large-hidden.json"])
    directory = ROOT / "b300"
    subprocess.run([sys.executable, "-m", "tools.m4.split_work", "--out", str(directory),
                    "--only-missing", "profiling/profile_db", "--gpu", "NVIDIA B300", *map(str, files)],
                   check=True)
    units = []
    for path in sorted(directory.glob("*.json")):
        units.extend(json.loads(path.read_text())["units"])
    payload = json.dumps(dict(schema_version=1, units=units), separators=(",", ":")).encode() + b"\n"
    (ROOT / "b300-work.json.gz").write_bytes(gzip.compress(payload, mtime=0))
    print(f"{sum(len(u['specs']) for u in units)} specs in {len(units)} runner units")


if __name__ == "__main__":
    main()
