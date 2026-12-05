"""Emit schema-v1 collective work for one eight-GPU node."""
import argparse
import json
from pathlib import Path


def fixed_unit(gpu, operation, ranks):
    last = 35 if operation == "broadcast" else 28
    sizes = {1, 1 << last}
    for exp in range(8, last):
        sizes.update((1 << exp, 3 << (exp - 1)))
    if operation == "broadcast":
        sizes.update(tokens * 1024 * 18564 for tokens in (64, 128, 256, 448))
    elif operation == "all_gather":
        sizes.update(273 * rows for rows in (64, 128, 256, 512, 1024, 2048, 4096))
    specs = [
        dict(num_gpus=ranks, operation=operation, bytes_per_peer=n, fabric="nvlink")
        for n in sorted(sizes)
    ]
    return dict(kernel_kind="fixed_collective", gpu_name=gpu, backend="nccl", specs=specs)


def hidden_unit(gpu, kind):
    # For two ranks the canonical ragged points of this grid are the
    # single-sender cases. Every positive even total also has an equal split.
    counts = []
    for total in (1, 4, 16, 64, 256, 1024, 4096, 8192):
        counts.append([total, 0])
        if total % 2 == 0:
            counts.append([total // 2] * 2)
    specs = [
        dict(num_gpus=2, hidden_size=7168, dtype="bf16", per_rank_tokens=rows, fabric="nvlink")
        for rows in counts
    ]
    return dict(kernel_kind=kind, gpu_name=gpu, backend="mnnvl_lamport", specs=specs)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    units = [fixed_unit(args.gpu, "all_to_all", g) for g in (2, 4, 8)]
    units += [fixed_unit(args.gpu, op, 8) for op in ("all_gather", "broadcast")]
    units += [hidden_unit(args.gpu, k) for k in ("row_all_gather", "moe_ep_reduce_scatter")]
    args.out.write_text(json.dumps(dict(schema_version=1, units=units), indent=2) + "\n")


if __name__ == "__main__":
    main()
