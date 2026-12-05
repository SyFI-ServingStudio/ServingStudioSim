"""Materialize the simulator's existing analytical NIC curves for the M4 PD preset."""
import argparse
from pathlib import Path
import subprocess

from profiling.db.args import DType
from profiling.db.registry import find_kernel_profiler_spec
from profiling.db.table import MissingEntry, ProfileRow, Table
from profiling.kernels.p2p_inter import P2pInterArgs
from profiling.runners.comm.p2p_inter import modeled_p2p_metrics


def populate(db):
    table = Table(find_kernel_profiler_spec("p2p_inter", "nccl"), db)
    specs = [P2pInterArgs(message_size_bytes=1 << exp, dtype=DType.BF16, fabric="infiniband")
             for exp in range(10, 29)]
    model_version = subprocess.check_output(
        ["git", "log", "-1", "--format=%H", "--", "profiling/runners/comm/p2p_inter.py"], text=True
    ).strip()
    for gpu in ("NVIDIA B200", "NVIDIA B300"):
        rows = []
        for spec, previous in zip(specs, table.query(specs, backend="nccl", gpu_name=gpu), strict=True):
            metrics = modeled_p2p_metrics(spec.message_size_bytes, gpu)
            if isinstance(previous, MissingEntry):
                rows.append(ProfileRow(args=spec, metrics=metrics, gpu_name=gpu, backend="nccl",
                                       profiler_git_hash=model_version,
                                       backend_version="analytical inter-device p2p model"))
            elif abs(previous.time_ms - metrics.time_ms) > 1e-7:
                raise ValueError(f"Existing {gpu} row at {spec.message_size_bytes} differs from NIC model")
        table.insert(rows)
        print(f"{gpu}: inserted {len(rows)} analytical rows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path("profiling/profile_db"))
    populate(parser.parse_args().db)
