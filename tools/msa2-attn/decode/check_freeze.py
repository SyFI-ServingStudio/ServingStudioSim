"""Verify an explorer's H16 release before copying it into the registered backend."""

import argparse
import csv
import hashlib
import importlib.util
import math
import re
import sys
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(directory, registered=None, *, audit_only=False):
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
    hold = re.search(r"^HOLD\b[^\n]*", ready, re.I | re.M)
    if hold and not audit_only:
        raise ValueError(f"Explorer suspended release: {hold.group()}")
    status = "  HOLD" if hold else ""
    print(
        f"{directory.name}  {digest(root / 'kernel.py')}  {len(seen)} files  {len(table)} timings{status}"
    )


def check_frozen_cancellation(directory):
    import torch
    from check import check_small_score_cancellation

    spec = importlib.util.spec_from_file_location("frozen_h16_runner", directory / "kernel.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    torch.backends.cuda.matmul.allow_tf32 = False
    check_small_score_cancellation(9, 16, module.make_launch)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--registered", type=Path, help="Also compare a vendored kernel file")
    parser.add_argument(
        "--audit-only", action="store_true", help="Verify historical bytes even on explorer HOLD"
    )
    parser.add_argument(
        "--cancellation", action="store_true", help="Run the B200 signed and padded H16 oracle"
    )
    args = parser.parse_args()
    verify(args.directory, args.registered, audit_only=args.audit_only)
    if args.cancellation:
        check_frozen_cancellation(args.directory.resolve())
