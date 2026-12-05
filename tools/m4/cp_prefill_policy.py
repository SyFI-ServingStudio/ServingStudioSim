"""Compare idle-node times for routing one uncached append through P or locally on D."""
import csv

import pyarrow.parquet as pq

from tools.m4.cp_prefill_predict import ROOT, run_prediction, write

APPENDS = (64, 256, 512, 1024, 2048, 4096, 8192)
PREFIXES = (0, 131072, 458752)


def prepare(owner):
    name = "B200-policy-" + ("owner" if owner else "cp-g8")
    arch = {"type": "minimax_m4_owner_attn_ep_moe_dspark" if owner else "minimax_m4_cp_prefill_ep_moe",
            "model_config": "model/config/minimax_m4.json", "tp_size": 8, "fp8": True,
            "max_model_len": 1048576, "max_batch_tokens": 8192}
    if owner:
        arch.update(dp_size=1, draft_tokens=0)
    cases = []
    for prefix in PREFIXES:
        for append in APPENDS:
            group = {"prefill_chunk_pairs": [[prefix, append]]}
            case = {"groups": [group, *([{}] * 7 if owner else [])]}
            if prefix and not owner:
                case["cp_prefix_broadcast_tokens"] = [prefix]
            cases.append(case)
    path = ROOT / "configs" / (name + ".json")
    cases_path = path.with_name(name + "-cases.json")
    write(cases_path, cases)
    write(path, {"arch": {"speculative_iter" if owner else "iter": arch}, "gpu": "NVIDIA B200",
                 "log_dir": str(ROOT / "timing" / name), "cases_file": cases_path.name})
    return name, path


def run():
    times = []
    for owner in (True, False):
        name, path = prepare(owner)
        run_prediction(name, path)
        raw = ROOT / "timing" / name / "raw/cost_log/worker_predict_0.parquet"
        if not raw.exists():
            return
        times.append(pq.read_table(raw, columns=["total_time_ms"])["total_time_ms"].to_pylist())
    # Match the simulator's 1 KiB..256 MiB piecewise-linear cached B200 P2P
    # curve, including last-segment extrapolation for very large handoffs.
    from profiling.runners.comm.p2p_inter import modeled_p2p_metrics

    def transfer_ms(size):
        last = 1 << 28
        if size <= last:
            return modeled_p2p_metrics(size, "NVIDIA B200").time_ms
        hi = modeled_p2p_metrics(last, "NVIDIA B200").time_ms
        lo = modeled_p2p_metrics(last // 2, "NVIDIA B200").time_ms
        return hi + (hi - lo) * (size - last) / (last // 2)

    rows = []
    sizes = [(p, a) for p in PREFIXES for a in APPENDS]
    for (prefix, append), direct, prefill in zip(sizes, *times, strict=True):
        # All the synthetic contexts are divisible by the cache page size.
        payload = (prefix + append) * 18564
        nic = transfer_ms(payload)
        rows.append(dict(prefix=prefix, append=append, direct_D_ms=direct,
                         P_first_token_ms=prefill, KV_bytes=payload, NIC_ms=nic,
                         P_ready_on_D_ms=prefill + nic))
    path = ROOT / "results/policy.csv"
    path.parent.mkdir(exist_ok=True)
    with path.open("w") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    run()
