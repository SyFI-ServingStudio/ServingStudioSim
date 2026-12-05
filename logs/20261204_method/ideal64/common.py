import csv
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
# The NVL72 scale lane rerun in this tree (borrowed routing, pricing DB, rig-key
# MegaMoE); its runs are written in place by replay.py --in-place.
SCALE = ROOT
SOURCE = SCALE / "logs/20261204_scale"
OLD = HERE.parent / "ideal"
WORK = HERE / "work"
RUNTIME = HERE.parent / "step1/runtime_pp"
sys.path.insert(0, str(RUNTIME))
from launcher.exec import _build_subprocess_env

sys.path.insert(0, str(ROOT / "tools/m4-pricing"))
from m4_pricing import routed, pricing_env, profile_db_key


def records(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(path, rows):
    if not rows:
        path.write_text("")
        return
    with path.with_suffix(".tmp").open("w") as f:
        w = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n"
        )
        w.writeheader()
        w.writerows(rows)
    path.with_suffix(".tmp").replace(path)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@lru_cache
def pricer_binary_sha():
    return sha(WORK / "pricer/target/release/simulator")


def pricing_fingerprint(r):
    return ":".join(
        (
            pricer_binary_sha(),
            hashlib.sha256(profile_db_key(RUNTIME)).hexdigest(),
            sha(path_for(r) / "verified.json"),
            sha(OLD / f"work/probe{r['k']}/config.json"),
        )
    )


def runpath(r):
    return (
        SOURCE
        / r["raw_family"]
        / r["trace"]
        / f"{r['layout']}_ep64_full_k{r['k']}_c{r['concurrency']}"
    )


def path_for(r):
    p = runpath(r)
    return WORK / "endpoints" / p.relative_to(SOURCE)


def environment():
    env = _build_subprocess_env()
    env.update(
        PYTHONDONTWRITEBYTECODE="1",
        SERVINGSTUDIO_NO_GPU="1",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        RAYON_NUM_THREADS="1",
        TOKIO_WORKER_THREADS="1",
    )
    return pricing_env(env, RUNTIME)


def source_rows():
    source = (
        HERE / "source_points.csv"
        if os.environ.get("IDEAL64_FROZEN") == "1"
        else SOURCE / "points.csv"
    )
    rows = [r for r in records(source) if r["ep"] == "64" and r["cohort"] == "full"]
    assert all(r["raw_family"].startswith("corrected") for r in rows)
    return rows


def eligible(r):
    return (
        r["supply_ok"] == "True"
        and r["draft_fits"] == "True"
        and bool(r["user_tok_s"])
        and float(r["out_tok_s_gpu"]) > 0
    )


def selections(rows):
    out = []
    for tr in ("agentx", "v31"):
        for k in ("8", "0"):
            for ly in ("owner_g8", "owner_g4", "dp8", "tp8"):
                items = [
                    r
                    for r in rows
                    if (r["trace"], r["k"], r["layout"]) == (tr, k, ly) and eligible(r)
                ]
                front = []
                for r in sorted(
                    items, key=lambda r: (-float(r["user_tok_s"]), -float(r["out_tok_s_gpu"]))
                ):
                    if not front or float(r["out_tok_s_gpu"]) > float(front[-1]["out_tok_s_gpu"]):
                        front.append(r)
                for t in ("100", "85", "140", "knee"):
                    a = b = None
                    w = 0.0
                    state = "未达到" if front else "无合格测点"
                    if front:
                        if t == "knee":
                            cost = min(float(r["usd_1k_req"]) for r in items)
                            a = b = max(
                                (r for r in items if float(r["usd_1k_req"]) <= cost * 1.1),
                                key=lambda r: float(r["user_tok_s"]),
                            )
                            state = "源运行坐标"
                        elif float(front[-1]["user_tok_s"]) >= float(t):
                            a = b = front[-1]
                            state = "超过门槛"
                        else:
                            for fast, slow in zip(front, front[1:]):
                                f, s = (float(x["user_tok_s"]) for x in (fast, slow))
                                if f >= float(t) >= s:
                                    a, b = fast, slow
                                    w = (f - float(t)) / (f - s)
                                    state = "前沿插值"
                                    break
                    out.append((tr, k, ly, t, state, a, b, w))
    return out
