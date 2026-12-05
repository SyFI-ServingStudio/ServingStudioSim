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
    counts.append([1024, 1024])  # Exact 8192-token CP chunk, in a two-rank group.
    specs = [
        dict(num_gpus=2, hidden_size=7168, dtype="bf16", per_rank_tokens=rows, fabric="nvlink")
        for rows in counts
    ]
    return dict(kernel_kind=kind, gpu_name=gpu, backend="mnnvl_lamport", specs=specs)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--large-hidden-from", type=Path, nargs="+", metavar="ARCH_EXPORT",
        help="Extract the additional g4/g8 hidden-state cache grid from arch dry-run exports.",
    )
    args = parser.parse_args()
    if args.large_hidden_from:
        selected = {}
        for source in args.large_hidden_from:
            for unit in json.loads(source.read_text())["units"]:
                kind, backend = unit["kernel_kind"], unit["backend"]
                if kind not in ("row_all_gather", "moe_ep_reduce_scatter") or backend != "mnnvl_lamport":
                    continue
                for spec in unit["specs"]:
                    ranks = spec["num_gpus"]
                    if spec["hidden_size"] != 7168 or ranks not in (4, 8):
                        continue
                    if ranks == 8 and kind != "row_all_gather":
                        continue
                    # The short-chunk architecture work already covers totals through 8192.
                    if sum(spec["per_rank_tokens"]) <= 8192:
                        continue
                    group = selected.setdefault((kind, ranks), {})
                    group[tuple(spec["per_rank_tokens"])] = spec
        units = [
            dict(kernel_kind=kind, gpu_name=args.gpu, backend="mnnvl_lamport", specs=list(shapes.values()))
            for (kind, _), shapes in sorted(selected.items())
        ]
        args.out.write_text(json.dumps(dict(schema_version=1, units=units), indent=2) + "\n")
        return
    units = [fixed_unit(args.gpu, "all_to_all", g) for g in (2, 4, 8)]
    units += [fixed_unit(args.gpu, op, 8) for op in ("all_gather", "broadcast")]
    units += [hidden_unit(args.gpu, k) for k in ("row_all_gather", "moe_ep_reduce_scatter")]
    args.out.write_text(json.dumps(dict(schema_version=1, units=units), indent=2) + "\n")


if __name__ == "__main__":
    main()
