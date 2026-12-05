"""Full-window passive replay of the corrected EP64 engine (this tree's scale rerun), using cx-ideal's observer."""

import contextlib
import json
import os
from pathlib import Path
import subprocess
import time
import yaml
import pyarrow.parquet as pq
import numpy as np
from threading import Lock
from concurrent.futures import ThreadPoolExecutor
from common import *

R = WORK / "observer"
launch = Lock()
active = {}


def free():
    return int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0]) / 1024**2


def start(cmd, env, log):
    while True:
        with launch:
            reserve = 0.0
            for pid in active:
                try:
                    rss = (
                        int(Path(f"/proc/{pid}/status").read_text().split("VmRSS:")[1].split()[0])
                        / 1024**2
                    )
                except (OSError, IndexError):
                    continue
                reserve += max(0, 8 - rss)
            if free() > 207 + 8 + reserve:
                child = subprocess.Popen(cmd, cwd=R, env=env, stdout=log, stderr=subprocess.STDOUT)
                active[child.pid] = True
                return child
        time.sleep(3)


def run(r):
    src = runpath(r)
    out = path_for(r)
    out.mkdir(exist_ok=True, parents=True)
    fingerprint = sha(src / "metrics.json")
    verify = out / "verified.json"
    if verify.exists() and json.loads(verify.read_text())["source_sha256"] == fingerprint:
        return
    cfg = yaml.safe_load((src / "raw/run_config.yaml").read_text())
    cfg["io"].update(log_dir=str(out), log_output_token_times=False, log_level="warn", quiet=True)
    cfg["pools"]["main"]["groups"][0]["arch"]["model_config"] = str(
        R / "model/config/minimax_m4.json"
    )
    (out / "replay.yaml").write_text(yaml.safe_dump(cfg))
    env = environment()
    env.update(
        M4_USAGE=str(out / "usage.json"),
        M4_INPUTS=str(out / "inputs.zst"),
        SERVINGSTUDIO_RELEASE_TERMINAL_TIMES="1",
        PYTHONPATH=str(R) + ":" + env["PYTHONPATH"],
    )
    # Same pricing DB as the scale source run (this tree's), so the replay matches its events.
    pricing_env(env, ROOT)
    with (out / "replay.log").open("w") as log:
        child = start([R / "target/release/simulator", "run", out / "replay.yaml"], env, log)
        try:
            if child.wait():
                raise RuntimeError(str(out / "replay.log"))
        finally:
            with launch:
                active.pop(child.pid)
    verify_existing(r)


def verify_existing(r):
    src = runpath(r)
    out = path_for(r)
    fingerprint = sha(src / "metrics.json")
    verify = out / "verified.json"
    if verify.exists() and json.loads(verify.read_text())["source_sha256"] == fingerprint:
        return
    before, after = [json.loads((p / "summary.json").read_text()) for p in (src, out)]
    for key in (
        "cause",
        "requests_total",
        "requests_finished",
        "decode_tokens",
        "prefill_tokens",
        "sim_ms",
    ):
        assert before[key] == after[key], (src, key, before[key], after[key])
    cols = ["iter_id", "wall_start_ms", "total_time_ms"]

    def ticks(d):
        file = next((d / "raw/cost_log").glob("*.parquet"))
        return pq.read_table(file, columns=cols)

    assert ticks(src).equals(ticks(out)), src
    meta = dict(
        source_sha256=fingerprint,
        match_columns=cols,
        summary=after,
        input_bytes=(out / "inputs.zst").stat().st_size,
    )
    verify.write_text(json.dumps(meta))
    print("verified", out.relative_to(WORK), flush=True)
    for path in (out / "raw").rglob("*.parquet"):
        with path.open("rb") as f:
            os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        path.unlink()
    with (out / "inputs.zst").open("rb") as f:
        os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)


def attempt(r):
    try:
        run(r)
    except Exception as e:
        print("ERROR", runpath(r), repr(e), flush=True)


if __name__ == "__main__":
    rows = source_rows()
    if "--verify-existing" in sys.argv:
        for r in rows:
            if (path_for(r) / "summary.json").exists():
                verify_existing(r)
        sys.exit(0)
    selected = {runpath(r) for x in selections(rows) for r in x[5:7] if r}
    jobs = sorted(
        (
            r
            for r in rows
            if r["exact_window_output_tokens"] and int(r["exact_window_output_tokens"]) > 0
        ),
        key=lambda r: (
            runpath(r) not in selected,
            r["layout"] != "owner_g8",
            -int(r["k"]),
            -int(r["concurrency"]),
        ),
    )
    if "--selected" in sys.argv:
        jobs = [r for r in jobs if runpath(r) in selected]
    with ThreadPoolExecutor(int(os.environ.get("OBS_WORKERS", 6))) as pool:
        list(pool.map(attempt, jobs))
