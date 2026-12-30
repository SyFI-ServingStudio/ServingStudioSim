"""Rebuild ``past_grid_configs.json.zst`` from the recorded deployments.

Per kernel and backend that a deployment runs, up to eight of the configs it runs with, spread
over the sorted list; those already in the file go first. A kernel that no deployment runs keeps
what it has.
"""

import collections
import glob
import json
import re
import subprocess

HERE = __file__.rsplit("/", 1)[0] + "/"
FILE = HERE + "past_grid_configs.json.zst"
PER_BACKEND = 8


def read(path):
    return json.loads(subprocess.run(["zstd", "-dc", path], capture_output=True, check=True).stdout)


def key(config):
    return json.dumps(config, sort_keys=True)


def run_configs():
    """(kind, backend) -> the configs whose rows a deployment read."""
    live = collections.defaultdict(dict)
    for path in glob.glob(HERE + "deployments/*.zst"):
        golden = read(path)
        for evaluation in golden["evaluations"].values():
            for _, kernel, _, result in evaluation["runs"]:
                backend = re.search(r"backend=(\S+)", result)
                if not backend or "no_coverage" in result:
                    continue
                kind, config = golden["kernels"][kernel].split(" ", 1)
                config = json.loads(config)
                # A kernel that switches variant by batch size lists each variant's own config.
                variants = [v["kernel_config"] for v in config.get("batch_dispatch") or []]
                for variant in variants or [config]:
                    single = dict(variant, backends=[backend[1]])
                    live[kind, backend[1]][key(single)] = single
    return live


def main():
    live, have = run_configs(), collections.defaultdict(list)
    for kind, configs in read(FILE).items():
        for config in configs:
            have[kind, config["backends"][0]].append(config)
    out = collections.defaultdict(list)
    for pair in sorted(live.keys() | have.keys()):
        kept = [c for c in have[pair] if pair not in live or key(c) in live[pair]]
        known = {key(c) for c in kept}
        new = [live[pair][name] for name in sorted(live.get(pair, {})) if name not in known]
        room = max(0, min(PER_BACKEND - len(kept), len(new)))
        out[pair[0]] += kept + [new[i * len(new) // room] for i in range(room)]
    text = json.dumps(dict(sorted(out.items())), separators=(",", ":"))
    subprocess.run(["zstd", "-19", "-q", "-f", "-o", FILE], input=text.encode(), check=True)
    print(sum(map(len, out.values())), "configs")


if __name__ == "__main__":
    main()
