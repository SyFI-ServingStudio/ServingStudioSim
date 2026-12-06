"""Compile both CuTe ring geometries for SM100a and SM103a."""
import argparse
from pathlib import Path
from kernel import RingAttention, cutlass, cute, cuda, make_ptr

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    target = parser.parse_args().output.resolve()
    ptr = make_ptr(cutlass.Uint8, 4096, cute.AddressSpace.gmem, assumed_align=4)
    for arch in ("sm_100a", "sm_103a"):
        for rows, splits in ((45, 2), (90, 1)):
            dest = target / arch / f"split{splits}"
            dest.mkdir(parents=True, exist_ok=True)
            cute.compile(
                RingAttention(rows, splits, 12000, 128),
                (ptr,) * 7,
                cuda.CUstream(0),
                options=f"--gpu-arch={arch} --keep-ptx --keep-cubin --dump-dir={dest}",
            )
            assert list(dest.glob("*.cubin"))
