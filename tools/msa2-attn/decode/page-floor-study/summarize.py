"""Summarize held-out cold captures from study.py, keeping checksum modes separate."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median


def summarize(paths):
    captures = defaultdict(dict)
    byte_counts = {}
    for path in paths:
        with path.open() as source:
            for row in csv.DictReader(source):
                if row["phase"] != "confirm":
                    continue
                case = (row["case"], int(row["seed"]))
                config = (
                    row["family"],
                    int(row["check"]),
                    *(int(row[k]) for k in ("u", "gshape", "ctas")),
                )
                key = (case, row["order"], int(row["mode"]), config)
                burst = int(row["burst"])
                if burst in captures[key]:
                    raise ValueError(f"Duplicate capture {key}, burst {burst}")
                captures[key][burst] = float(row["mean_us"])
                byte_counts[case] = int(row["read_B"])
    rows = []
    for case, size in byte_counts.items():
        for family, check in (("ldg", 1), ("ldg", 2), ("tma", 0), ("tma", 1)):

            def fastest(order, mode):
                options = [
                    (median(times.values()), config)
                    for (shape, access, addressing, config), times in captures.items()
                    if (shape, access, addressing, config[:2])
                    == (case, order, mode, (family, check))
                    and set(times) == {0, 1, 2}
                ]
                return min(options)

            random_us, config = fastest("global_random", 1)
            flat_us, flat_config = fastest("flat", 0)

            def matched(order, mode):
                sample = captures[case, order, mode, config]
                if set(sample) != {0, 1, 2}:
                    raise ValueError(f"Incomplete paired control {case}, {order}, {config}")
                return median(sample.values())

            times = captures[case, "global_random", 1, config].values()
            rows.append(
                [
                    *case,
                    size,
                    family,
                    check,
                    *config[2:],
                    random_us,
                    size / (1e6 * random_us),
                    flat_us,
                    matched("flat", 0),
                    matched("flat", 1),
                    matched("global_random", 2),
                    matched("global_sorted", 1),
                    min(times),
                    max(times),
                    *flat_config[2:],
                ]
            )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("captures", nargs="+", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    with args.out.open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(
            "case seed read_bytes family check random_u random_shape random_ctas random_us "
            "random_TBps flat_best_us matched_flat_us matched_sequential_ids_us table_random_us "
            "sorted_ids_us random_min_us random_max_us flat_u flat_shape flat_ctas".split()
        )
        for row in summarize(args.captures):
            writer.writerow([round(v, 5) if isinstance(v, float) else v for v in row])
