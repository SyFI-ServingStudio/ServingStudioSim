from pathlib import Path
import yaml

base = Path(__file__).parent
folder = base / "presets"
folder.mkdir(exist_ok=True)
trace_dir = Path("../wt-m4-workload/trace/m4_workload").resolve()
for layout in ["tp8", "dp8", "owner_g8", "owner_g4"]:
    for trace, loads in [("agentx", [8, 16, 32, 64]), ("v31", [10, 25, 50])]:
        cfg = yaml.safe_load(next(Path("presets/minimax_m4").glob(f"*_{layout}_ep8_dspark.yaml")).read_text())
        workload = cfg["workload"]
        w = cfg["pools"]["main"]["groups"][0]
        w["gpu"] = "NVIDIA B200"
        w["worker"]["dp_placement"] = "vllm-least-loaded"
        if layout == "owner_g4":
            w["arch"]["draft_nccl_all_reduce"] = True
        workload.update(input_file_format="text-generation-session-execution-v2", max_concurrency="${conc}", duration_ms=10800000, run_to_end=False)
        if trace == "agentx":
            workload.update(trace_files=["trace/m4_full_trace/agentx_uncapped_m4al45.csv"], arrival_mode="saturated", input_file_tags=["dependency","speculative"], tree_idle_cap_s=300, system_idle_cap_s=10)
        else:
            workload.update(trace_files=[str(trace_dir / "v31pd_preserving_m4al45.csv")], arrival_mode="trace_timed", request_rate=2.0)
        cfg["sweep"] = {"conc": loads}
        if layout in ("tp8", "owner_g8"):
            cfg["sweep"]["kv"] = {"base": w["worker"]["attn_gpu_memory_gb"], "1000GB": 1000}
            w["worker"]["attn_gpu_memory_gb"] = "${kv}"
        cfg["io"] = {"log_dir": str(base / "runs" / trace / (layout + ("_{kv}" if "kv" in cfg["sweep"] else "_base") + "_c{conc}")), "cost_log_mode": "full", "kv_log_stride": 1}
        cfg["analyze_subjects"] = ["slo-general", "throughput", "kv-occupancy", "kernel-time-share"]
        out = folder / f"{trace}_{layout}.yaml"
        out.write_text(yaml.safe_dump(cfg,sort_keys=False))
