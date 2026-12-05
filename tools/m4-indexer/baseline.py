"""Price the incumbent selection boundary using this checkout's B200 database."""

import json
import subprocess

from work import DECODE_TARGETS as SHAPES
from work import configs

from launcher.exec import _build_subprocess_env


def eval_points(kind, config, inputs, db_dir=None):
    q = dict(op="eval", kind=kind, config=config, query_points=inputs)
    env = _build_subprocess_env()
    if db_dir is not None:
        env["VIBESIM_PROFILE_DB"] = str(db_dir.resolve())
    p = subprocess.run(
        ["target/debug/simulator", "kernel-query"],
        input=json.dumps(q),
        capture_output=True,
        text=True,
        env=env,
    )
    if p.returncode:
        raise RuntimeError(p.stderr)
    return [round(r["time_ms"] * 1000, 4) for r in json.loads(p.stdout)["results"]]


def main():
    cfgs = dict(configs("NVIDIA B200"))
    cost = {}
    for kind, inputs in [
        (
            "dsa_paged_mqa_logits_decode",
            [dict(batch_size=b, context_len=c // 4) for b, c in SHAPES],
        ),
        ("candidate_block_max", [dict(num_queries=b * 9, context_len=c) for b, c in SHAPES]),
        ("deep_select_topk", [dict(num_rows=b * 9, row_len=(c // 4 + 3) // 4) for b, c in SHAPES]),
    ]:
        cost[kind] = eval_points(kind, cfgs[kind], inputs)
    result = [
        dict(batch=b, context=c, **{k: v[i] for k, v in cost.items()})
        for i, (b, c) in enumerate(SHAPES)
    ]
    ctx = [94000, 166000]
    pre = {}
    for k in ["mqa_logits_prefill_chunk", "candidate_block_max", "deep_select_topk"]:
        q = [
            dict(num_rows=8192, row_len=((c - 4095) // 4 + 3) // 4)
            if k == "deep_select_topk"
            else dict(num_queries=8192, context_len=c)
            for c in ctx
        ]
        pre[k] = eval_points(k, cfgs[k], q)
    print(json.dumps(dict(decode=result, prefill=dict(context=ctx, **pre)), indent=2))


if __name__ == "__main__":
    main()
