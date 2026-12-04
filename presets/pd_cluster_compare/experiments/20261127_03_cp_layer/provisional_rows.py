# PROVISIONAL kda_cp_state_exchange rows so the whole-layer CP sims can start before Slurm 25820 profiles the kernel.
# H=64: 160.7 us = the same tree scan (scan_push.py body_tree, 8 B200, CUDA graph, N=20) measured in alloc 25812
# (logs/20261126_41_kda_state_scan/kda-scan-tree.25812.out). H=8/16/32: ESTIMATE 160.7 x H/64 (grid fill; the
# GLM-5.3-Flash layer CP scans all 64 heads). verified=0, backend_version "provisional-25812". Job 25820 re-profiles
# with --force, which overwrites these rows.
import sys; sys.path.insert(0, ".")
from profiling.db.registry import _REGISTRY
from profiling.db.table import Table, ProfileRow
from profiling.runners.metrics import CommMetrics
from profiling.kernels.kda_cp_state_exchange import KdaCpStateExchangeArgs, busiest_rank_bytes
from profiling.db.args import DType
import profiling.kernels  # noqa: F401  (registers kernels)
spec = next(s for s in _REGISTRY if getattr(s, "kind", None) == "kda_cp_state_exchange" or getattr(s, "table_name", None) == "kda_cp_state_exchange")
tab = Table(spec, "profiling/profile.db")
rows = []
for h in (8, 16, 32, 64):
    us = 160.7 * h / 64
    b = busiest_rank_bytes(8, h, 128, DType.FP32)
    gbps = b / (us * 1e-6) / 1e9
    rows.append(ProfileRow(args=KdaCpStateExchangeArgs(num_gpus=8, num_heads=h, head_dim=128, dtype=DType.FP32),
                           metrics=CommMetrics(time_ms=us / 1000, algbw_gbps=gbps, busbw_gbps=gbps),
                           gpu_name="NVIDIA B200", backend="symm_mem_tree", backend_version="provisional-25812",
                           profiler_git_hash="provisional", verified=False))
tab.insert(rows)
print("inserted", [(r.args.num_heads, round(r.metrics.time_ms * 1000, 1)) for r in rows])
