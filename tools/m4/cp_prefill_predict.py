"""Generate or run full-target MiniMax-M4 context-parallel prefill predictions."""
import argparse
import json
from pathlib import Path
import subprocess

from launcher.exec import _build_subprocess_env

ROOT = Path("logs/20261204_cp_prefill")
LENGTHS = tuple(65536 * i for i in range(1, 8))
PREFIXES = (0, 65536, 131072, 262144, 458752)


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")


def prepare(gpu, width, budget):
    label = f"cp-g{width}" if width else "tp8"
    arch = {
        "type": "minimax_m4_cp_prefill_ep_moe" if width else "minimax_m4_tp_attn_ep_moe_dspark",
        "model_config": "model/config/minimax_m4.json",
        "fp8": True,
        "tp_size": width or 8,
        "max_batch_tokens": budget,
        "max_model_len": 1048576,
    }
    if not width:
        arch["draft_tokens"] = 0
    cases = []
    metadata = []
    for prefix in range(0, max(LENGTHS), budget):
        cases.append({"groups": [{"prefill_chunk_pairs": [[prefix, budget]]}]})
        metadata.append({"mode": "lone", "rows": budget, "prefix": prefix})
    # Backlogged pool with eight equal-sized, independent append chunks. Their
    # prefixes already reside on P, as in steady-state continuation iterations.
    for requests in (2, 8):
        for prefix in PREFIXES:
            chunks = [[prefix, budget // requests]] * requests
            cases.append({"groups": [{"prefill_chunk_pairs": chunks}]})
            metadata.append({"mode": f"loaded_{requests}", "rows": budget, "prefix": prefix})
    if width:
        cases.append({"groups": [{"prefill_chunk_pairs": [[131072, budget]]}],
                      "cp_prefix_broadcast_tokens": [131072]})
        metadata.append({"mode": "first_cached_chunk", "rows": budget, "prefix": 131072})
    name = f"{gpu}-{label}-c{budget}"
    directory = ROOT / "configs"
    cases_path = directory / f"{name}-cases.json"
    write(cases_path, cases)
    write(directory / f"{name}-inputs.json", metadata)
    config = {"arch": {"iter" if width else "speculative_iter": arch},
              "gpu": f"NVIDIA {gpu}", "log_dir": str(ROOT / "timing" / name),
              "cases_file": cases_path.name}
    path = directory / f"{name}.json"
    write(path, config)
    return name, path


def run_prediction(name, path, *, allow_missing=False):
    exports = ROOT / "exports"
    exports.mkdir(parents=True, exist_ok=True)
    # The bridge appends each collector's results to the file, even on a
    # cache hit. Start each export from an empty file name.
    work = exports / f"{name}.json"
    work.unlink(missing_ok=True)
    env = {**_build_subprocess_env(), "SERVINGSTUDIO_NO_GPU": "1",
           "CUDA_VISIBLE_DEVICES": "", "VIBESIM_COLLECT_EXPORT": str(work)}
    with (exports / f"{name}.log").open("w") as log:
        result = subprocess.run(["target/release/simulator", "timing-predict", str(path)],
                                env=env, stdout=log, stderr=subprocess.STDOUT)
    print(f"{name} exit={result.returncode}", flush=True)
    if result.returncode:
        if not allow_missing or not work.exists() or "missing profile entry" not in (exports / f"{name}.log").read_text():
            result.check_returncode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", choices=["B200", "B300"], default="B200")
    parser.add_argument("--width", nargs="+", type=int, choices=[0, 1, 2, 4, 8],
                        default=[0, 1, 2, 4, 8], help="0 selects the TP8 baseline")
    parser.add_argument("--chunk", type=int, choices=[4096, 8192, 32768], default=8192)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--allow-missing", action="store_true",
                        help="Collect missing profile specs instead of failing the timing run")
    args = parser.parse_args()
    for width in args.width:
        name, path = prepare(args.gpu, width, args.chunk)
        if not args.run:
            continue
        run_prediction(name, path, allow_missing=args.allow_missing)


if __name__ == "__main__":
    main()
