"""Unsharded GEMMs at the last synthetic sweep point."""

import csv
from pathlib import Path
import torch
import deep_gemm
from deep_gemm.utils import per_token_cast_to_fp8, per_block_cast_to_fp8
from bench_aux import timed


def bench(m, n, k, fp8):
    # Bounded integer operands are exactly representable before FP8 casts.
    def operand(nrows):
        return torch.randint(-2, 3, (nrows, k), device="cuda", dtype=torch.int8).bfloat16()

    a, b = operand(m), operand(n)
    want = a[:8].float() @ b[:8].float().T
    if fp8:
        aa = per_token_cast_to_fp8(a, use_ue8m0=True)
        bb = per_block_cast_to_fp8(b, use_ue8m0=True)
        aa = (
            aa[0],
            deep_gemm.transform_sf_into_required_layout(aa[1], m, k, (1, 128, 128), is_sfa=True),
        )
        bb = (
            bb[0],
            deep_gemm.transform_sf_into_required_layout(bb[1], n, k, (1, 128, 128), is_sfa=False),
        )
        out = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)

        def f():
            deep_gemm.fp8_gemm_nt(aa, bb, out)
            return out
    else:

        def f():
            return torch.nn.functional.linear(a, b)

    result = f()
    torch.testing.assert_close(want.bfloat16(), result[:8, :8], rtol=0.01, atol=1.0)
    del result
    return timed(f)


if __name__ == "__main__":
    assert torch.cuda.get_device_name().endswith("B200")
    dest = Path("gemm_measurements.csv")
    for fp8, dims in [
        (True, [(35200, 7168), (7168, 24576), (36864, 7168), (7168, 18432)]),
        (False, [(200064, 7168), (7168, 35840), (2048, 7168)]),
    ]:
        for n, k in dims:
            if dest.exists() and f"73728,{n},{k}," in dest.read_text():
                continue
            ts = bench(73728, n, k, fp8)
            header = not dest.exists()
            with dest.open("a") as f:
                w = csv.writer(f)
                if header:
                    w.writerow(["m", "n", "k", "dtype", "backend", "rep", "ms"])
                for i, t in enumerate(ts):
                    w.writerow(
                        [
                            73728,
                            n,
                            k,
                            "fp8_e4m3" if fp8 else "bf16",
                            "deepgemm" if fp8 else "torch_linear_vllm",
                            i,
                            t,
                        ]
                    )
            print(n, k, ts, flush=True)
            torch.cuda.empty_cache()
