"""Rebuild one GPU's disjoint work files from the checked-out M4 simulator and measured DB.

From the repository root, after a release build:
    uv run python -m logs.20261204_integrate.regenerate_work --gpu B300 --out /tmp/m4-b300
"""
import argparse
import gzip
import json
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile

from launcher.exec import _build_subprocess_env

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--gpu", choices=["B200", "B300"], required=True)
parser.add_argument("--out", type=Path, required=True, help="New or empty output directory")
args = parser.parse_args()
if args.out.exists() and any(args.out.iterdir()):
    parser.error("select an empty output directory")
root = Path(__file__).resolve().parent
gpu = "NVIDIA " + args.gpu
attention_kind = "sparse_shared_kv_mqa_attention"
phases = runpy.run_module("tools.m4.attention_backends")["phases"]

with tempfile.TemporaryDirectory() as tmp:
    directory = Path(tmp)
    inputs = []
    for path in sorted((root / "resolved").glob("predict-*.json")):
        for mode in ("mega_moe", "ag_rs"):
            config = json.loads(path.read_text())
            config.pop("backends", None)
            arch = config["arch"]["speculative_iter"]
            arch.pop("draft_nccl_all_reduce", None)
            arch["moe_path"] = mode
            config["gpu"] = gpu
            config["cases_file"] = str(path.parent / config["cases_file"])
            config["log_dir"] = str(directory / "timing")
            config_path = directory / "config.json"
            config_path.write_text(json.dumps(config))
            missing = directory / f"{path.stem}-{mode}.json"
            env = {**_build_subprocess_env(), "SERVINGSTUDIO_NO_GPU": "1",
                   "CUDA_VISIBLE_DEVICES": "", "VIBESIM_COLLECT_EXPORT": str(missing)}
            run = subprocess.run(["target/release/simulator", "timing-predict", str(config_path)],
                                 env=env, capture_output=True, text=True)
            if run.returncode and (not missing.exists() or "missing profile entry" not in run.stderr + run.stdout):
                raise RuntimeError(run.stderr + run.stdout)
            if missing.exists():
                inputs.append(missing)

    specs = {}
    for path in sorted(Path("tools/msa2-attn/decode/work").glob("b300*")):
        with (gzip.open if path.suffix == ".gz" else open)(path, "rt") as f:
            for unit in json.load(f)["units"]:
                assert unit["kernel_kind"] == attention_kind
                for spec in unit["specs"]:
                    assert spec["rows_per_request"] > 0
                    specs[json.dumps(spec, sort_keys=True)] = spec
    qualification = directory / "decode-qualification.json"
    qualification.write_text(json.dumps({"schema_version": 1, "units": [
        {"kernel_kind": attention_kind, "backend": backend, "gpu_name": gpu,
         "specs": list(specs.values())} for backend in phases["decode"]]}))
    inputs.extend([qualification, Path("tools/m4-indexer/work_fused_b300.json")])
    subprocess.run([sys.executable, "-m", "tools.m4.split_work", "--gpu", gpu,
                    "--retarget", "--only-missing", "profiling/profile_db",
                    "--out", str(args.out), *map(str, inputs)], check=True)
