"""EP1-only pricing in an isolated process, no EP64 bridge or proxy DB."""

import argparse
import statistics
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import subprocess
import time
from common import *


def anchors():
    out = []
    for r in records(HERE / "ep1_moe_large.csv") if (HERE / "ep1_moe_large.csv").exists() else []:
        out.append(
            dict(
                kind="mega_moe",
                backend="deepgemm_sm100",
                params={"ep_size": 1, "num_experts": 384},
                coords=[int(r["num_tokens"])],
                ms=float(r["time_ms"]),
                repetitions=int(r["repetitions"]),
                min_ms=float(r["min_ms"]),
                max_ms=float(r["max_ms"]),
            )
        )
    for filename in ["attention", "index", "draft", "gemm"]:
        p = HERE / (filename + "_measurements.csv")
        if not p.exists():
            continue
        grouped = defaultdict(list)
        for r in records(p):
            if filename == "gemm":
                kind, backend, params, coord = (
                    "single_gemm",
                    r["backend"],
                    {"n": int(r["n"]), "k": int(r["k"]), "dtype": r["dtype"]},
                    [int(r["m"])],
                )
            else:
                n, c, w = (int(r[x]) for x in ("batch_or_rows", "context", "width"))
                if filename == "index":
                    kind, backend, params, coord = (
                        "fused_block_indexer_decode",
                        "split_context",
                        {"next_n": w},
                        [n, c],
                    )
                if filename == "attention":
                    kind, backend, params, coord = (
                        "sparse_shared_kv_mqa_attention",
                        "cute_paged_decode",
                        {"rows_per_request": w},
                        [n, c],
                    )
                if filename == "draft":
                    kind, backend, params, coord = (
                        "flashinfer_attn_rect",
                        "vllm_fa4_split32",
                        {"num_qo_heads": 56},
                        [n, w, c],
                    )
            grouped[json.dumps([kind, backend, params, coord])].append(float(r["ms"]))
        for key, v in grouped.items():
            if len(v) < 3:
                continue
            kind, backend, params, coord = json.loads(key)
            out.append(
                dict(
                    kind=kind,
                    backend=backend,
                    params=params,
                    coords=coord,
                    ms=statistics.median(v),
                    repetitions=len(v),
                    min_ms=min(v),
                    max_ms=max(v),
                )
            )
    dest = HERE / "ep1_anchors.json"
    dest.write_text(json.dumps(out, indent=2) + "\n")
    return dest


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
    config.update(log_dir=str(out), cases_file="empty.json")
    (out / "config.json").write_text(json.dumps(config))
    (out / "empty.json").write_text("[]")
    env = environment()
    env.update(
        VIBESIM_PROFILE_DB=str(OLD / "work/db"),
        IDEAL_STREAM=str(src / "inputs.zst"),
        IDEAL_COPIES=str(copies),
        IDEAL_ANCHORS=str(HERE / "ep1_anchors.json"),
    )
    assert "M4_SCALE_CURVES" not in env and str(SOURCE) not in env["PYTHONPATH"]
    while int(Path("/proc/meminfo").read_text().split("MemFree:")[1].split()[0]) < 202 * 1024**2:
        time.sleep(2)
    with (out / "price.log").open("w") as f:
        subprocess.run(
            [WORK / "pricer/target/release/simulator", "timing-predict", out / "config.json"],
            cwd=WORK,
            env=env,
            stdout=f,
            stderr=subprocess.STDOUT,
            check=True,
        )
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
    anchors()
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
