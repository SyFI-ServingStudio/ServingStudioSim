"""Compile the two CuTe specializations for both deployment architectures."""

import argparse
from pathlib import Path
from kernel import PagedAttention, cutlass, cute, cuda, make_ptr

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    a = p.parse_args()
    ptr = make_ptr(cutlass.Uint8, 4096, cute.AddressSpace.gmem, assumed_align=4)
    for target in ("sm_100a", "sm_103a"):
        for rows, splits in ((9, 16), (18, 8)):
            d = a.output.resolve() / target / f"split{splits}"
            d.mkdir(parents=True, exist_ok=True)
            cute.compile(
                PagedAttention(rows, splits, 12000),
                (ptr,) * 8,
                cuda.CUstream(0),
                options=f"--gpu-arch={target} --keep-ptx --keep-cubin --dump-dir={d}",
            )
            bins = list(d.glob("*.cubin"))
            assert bins, (target, rows, d)
            print("COMPILED", target, splits, bins[0].stat().st_size, flush=True)
