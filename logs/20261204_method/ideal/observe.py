"""Re-run only selected decode endpoints with the passive window-time observer."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import subprocess
import time

import numpy as np
import pyarrow.parquet as pq
import yaml
from predict import WORK, STEP2, HERE, _build_subprocess_env, pricing_env
from select_points import read

R = WORK / "observer"


def run(name):
    old = STEP2 / "runs" / name
    out = WORK / "decode" / name
    out.mkdir(exist_ok=True, parents=True)
    usage = out / "usage.json"
    if (out / "verified").exists() and "geom" in json.loads(usage.read_text()):
        return
    (out / "verified").unlink(missing_ok=True)
    cfg = yaml.safe_load((old / "raw/run_config.yaml").read_text())
    cfg["io"].update(log_dir=str(out), log_output_token_times=False, log_level="warn")
    cfg["pools"]["main"]["groups"][0]["arch"]["model_config"] = str(R / "model/config/minimax_m4.json")
    (out / "replay.yaml").write_text(yaml.safe_dump(cfg))
    env = _build_subprocess_env()
    env.update(
        PYTHONPATH=str(R) + ":" + env["PYTHONPATH"],
        M4_USAGE=str(usage),
        PYTHONDONTWRITEBYTECODE="1",
        SERVINGSTUDIO_NO_GPU="1",
        OPENBLAS_NUM_THREADS="1",
        RAYON_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        TOKIO_WORKER_THREADS="1",
    )
    # Same pricing DB as the Step 2 source run, so the replay matches its events.
    pricing_env(env, STEP2 / "runtime")
    while int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0]) < 225 * 1024**2:
        time.sleep(3)
    with (out / "run.log").open("w") as log:
        subprocess.run(
            [R / "target/release/simulator", "run", out / "replay.yaml"],
            cwd=R,
            env=env,
            check=True,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    # Raw run_config may have the launcher's raw subdir layout; support both.
    before = json.loads((old / "summary.json").read_text())
    after = json.loads((out / "summary.json").read_text())
    for key in ["cause", "requests_finished", "requests_total", "decode_tokens", "prefill_tokens", "sim_ms"]:
        assert before[key] == after[key], (name, key, before[key], after[key])
    for key in ["iter_id", "wall_start_ms", "total_time_ms"]:

        def column(folder):
            return pq.read_table(next((folder / "raw/cost_log").glob("*.parquet")), columns=[key])[
                0
            ].to_numpy()

        np.testing.assert_array_equal(column(old), column(out))
    assert json.loads(usage.read_text())["busy_ms"] > 0
    (out / "verified").write_text("window observer matched source events\n")
    print(name, flush=True)


if __name__ == "__main__":
    names = {
        r[k]
        for r in read(HERE / "selection.csv")
        if r["stage"] == "decode" and r["run_lo"]
        for k in ("run_lo", "run_hi")
    }
    with ThreadPoolExecutor(7) as pool:
        list(
            pool.map(
                run,
                sorted(names, key=lambda n: -(STEP2 / "runs" / n / "raw/request_slo.parquet").stat().st_size),
            )
        )
