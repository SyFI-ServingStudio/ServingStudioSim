"""Verify an explorer's H16 release before copying it into the registered backend."""

import argparse
import csv
import hashlib
import math
import re
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(directory, registered=None):
    root = directory.resolve()
    ready = (root / "READY").read_text()
    for name in ("SHA256SUMS", "kernel.py"):
        expected = re.findall(rf"^SHA256\({re.escape(name)}\) = ([a-f0-9]{{64}})$", ready, re.M)
        if expected != [digest(root / name)]:
            raise ValueError(f"{name} differs from READY or has an ambiguous digest")
    seen = set()
    for line in (root / "SHA256SUMS").read_text().splitlines():
        match = re.fullmatch(r"([0-9a-f]{64})  (.+)", line)
        if match is None:
            raise ValueError(f"Invalid manifest line {line!r}")
        sha, name = match.groups()
        path = (root / name).resolve()
        if not path.is_relative_to(root) or path in seen:
            raise ValueError(f"Duplicate or out-of-release manifest path {name!r}")
        seen.add(path)
        if digest(path) != sha:
            raise ValueError(f"{name} differs from SHA256SUMS")
    if not {root / "kernel.py", root / "table.csv"} <= seen:
        raise ValueError("The manifest must cover the kernel and the timing table")
    with (root / "table.csv").open() as f:
        table = list(csv.DictReader(f))
    if not table or any(not (0 < float(r["kernel_us"]) < math.inf) for r in table):
        raise ValueError("Missing or invalid complete-call latency in table.csv")
    if registered and digest(registered) != digest(root / "kernel.py"):
        raise ValueError(f"{registered} differs from the frozen kernel")
    print(
        f"{directory.name}  {digest(root / 'kernel.py')}  {len(seen)} files  {len(table)} timings"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--registered", type=Path, help="Also compare a vendored kernel file")
    args = parser.parse_args()
    verify(args.directory, args.registered)
