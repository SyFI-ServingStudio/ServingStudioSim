"""Replay MiniMax-M4 work on the frozen B200 single-rank cost tree."""

import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
STEP1 = HERE.parent / "step1"
STEP2 = HERE.parent / "step2"
RUNTIME = STEP1 / "runtime_pp"
WORK = HERE / "work"
sys.path.insert(0, str(RUNTIME))
from launcher.exec import _build_subprocess_env


def predict(folder, cases, k, capacity):
    folder.mkdir(parents=True, exist_ok=True)
    arch = dict(
        type="minimax_m4_tp_attn_ep_moe_dspark",
        model_config=str(RUNTIME / "model/config/minimax_m4.json"),
        fp8=True,
        tp_size=1,
        max_model_len=1048576,
        max_batch_tokens=capacity,
        draft_tokens=k,
        routing="uniform",
        moe_path="mega_moe",
    )
    config = dict(
        arch={"speculative_iter": arch}, gpu="NVIDIA B200", log_dir=str(folder), cases_file="cases.json"
    )
    (folder / "cases.json").write_text(json.dumps(cases, separators=(",", ":")))
    (folder / "config.json").write_text(json.dumps(config, indent=2))
    env = _build_subprocess_env()
    env.update(
        SERVINGSTUDIO_NO_GPU="1",
        PYTHONDONTWRITEBYTECODE="1",
        RAYON_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        VIBESIM_PROFILE_DB=str(WORK / "db"),
    )
    while int(Path("/proc/meminfo").read_text().split("MemFree:")[1].split()[0]) < 215 * 1024**2:
        time.sleep(5)
    with (folder / "predict.log").open("w") as log:
        subprocess.run(
            [WORK / "build-pricer/release/simulator", "timing-predict", folder / "config.json"],
            check=True,
            cwd=WORK,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
