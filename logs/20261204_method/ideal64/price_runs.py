"""EP1 single-GPU replay of the EP64 steps, priced by the simulator from the pricing DB (tools/m4-pricing)."""

import argparse
import statistics
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import subprocess
import time
from common import *


def price(task):
    r, copies = task
    src = path_for(r)
    out = src / f"price{copies}"
    out.mkdir(exist_ok=True)
    assert (src / "verified.json").exists()
    marker = out / "done"
    fingerprint = pricing_fingerprint(r)
    if marker.exists() and marker.read_text() == fingerprint:
        return
    config = json.loads((OLD / f"work/probe{r['k']}/config.json").read_text())
    (arch,) = config["arch"].values()
    routed(arch)
    (out / "empty.json").write_text("[]")
    env = environment()
    env.update(IDEAL_STREAM=str(src / "inputs.zst"), IDEAL_COPIES=str(copies))
    assert str(SOURCE) not in env["PYTHONPATH"]
    while int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0]) < 202 * 1024**2:
        time.sleep(2)

    def run(log_dir, extra):
        config.update(log_dir=str(log_dir), cases_file=str(out / "empty.json"))
        (log_dir / "config.json").write_text(json.dumps(config))
        with (log_dir / "price.log").open("w") as f:
            subprocess.run(
                [WORK / "pricer/target/release/simulator", "timing-predict", log_dir / "config.json"],
                cwd=RUNTIME,
                env={**env, **extra},
                stdout=f,
                stderr=subprocess.STDOUT,
                check=True,
            )

    # The grid bound (max_batch_tokens, which also sets MegaMoE's
    # max_tokens_per_rank) must cover the largest replayed step, so every step
    # prices on grid; a missing grid row then fails instead of being estimated.
    scan = out / "scan"
    scan.mkdir(exist_ok=True)
    run(scan, {"IDEAL_SCAN_ONLY": "1"})
    arch["max_batch_tokens"] = max(int(arch["max_batch_tokens"]), json.loads((scan / "scan.json").read_text())["max_rows"])
    run(out, {})
    result = json.loads((out / "usage.json").read_text())
    assert (
        result["nsteps"] == result["read"] > 0
        and abs(result["sum_req"] / result["base_req_sum"] - copies) < 1e-8
    )
    manifest = json.loads((out / "manifest.json").read_text())["sections"][0]
    (moe,) = [s for s in manifest["slots"] if s["kind"] == "mega_moe"]
    assert moe["kernel_config"]["ep_size"] == 1 and moe["kernel_config"]["num_experts"] == 384
    marker.write_text(fingerprint)
    print("price", r["trace"], runpath(r).name, copies, result["nsteps"], flush=True)


def jobs(rows):
    work = [(r, 1) for r in rows if (path_for(r) / "verified.json").exists()]
    for tr in ("agentx", "v31"):
        for k in ("0", "8"):
            candidates = [
                r
                for r in rows
                if r["trace"] == tr
                and r["k"] == k
                and r["layout"] == "owner_g8"
                and eligible(r)
                and int(r["concurrency"]) <= 2048
            ]
            if candidates:
                r = max(candidates, key=lambda r: int(r["concurrency"]))
                if (path_for(r) / "verified.json").exists():
                    work.extend([(r, 2), (r, 4)])
    return work


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--checkpoint", action="store_true", help="只归约已有重放及已执行的扩批")
    ap.add_argument("--test", action="store_true")
    args = ap.parse_args()
    if args.test:
        price(jobs(source_rows())[0])
    else:
        while True:
            tasks = jobs(source_rows())
            if args.checkpoint:
                tasks = [
                    (r, c)
                    for r, c in tasks
                    if c == 1 or (path_for(r) / f"price{c}/usage.json").is_file()
                ]
            with ThreadPoolExecutor(int(os.environ.get("PRICE_WORKERS", "2"))) as pool:
                list(pool.map(price, tasks))
            if args.once or args.checkpoint or (WORK / "observe.exit").exists():
                break
            time.sleep(10)
