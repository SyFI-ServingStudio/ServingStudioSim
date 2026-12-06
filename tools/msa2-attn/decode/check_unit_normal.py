"""Exercise the registrar's unit-normal decode fixtures, including sparse large queries."""

import torch

from profiling.runners.attention.sparse_shared_kv_inputs import make_inputs
from profiling.runners.attention.sparse_shared_kv_oracle import check_output, reference_rows


def check_unit_normal(
    rows, heads, build, assess=None, *, probability_schedule=None, scales=(1, 16)
):
    a = make_inputs(rows, 8193, heads, 256, 192, 16, 128, 9)
    q, kv, blocks, _, _, pos, out = a
    blocks[:] = torch.arange(128, device=q.device)
    pos.fill_(2047)
    gen = torch.Generator(device=q.device).manual_seed(42931)
    for tensor in (q, kv):
        for chunk in tensor.split(2048):
            chunk.copy_(
                torch.randn(chunk.shape, device=q.device, dtype=torch.bfloat16, generator=gen)
            )
    launch = build(a, 16)
    model = probability_schedule(a) if probability_schedule else None
    for scale in scales:
        if scale != 1:
            q[::9].copy_((q[::9].float() * scale).to(q.dtype))
        out.fill_(float("nan"))
        launch()
        ref = reference_rows(a, 16)
        if assess is None:
            check_output(out, ref, require_signal=True)
        else:
            case = f"unit-normal/{rows}/q{scale}"
            assess(case, out, ref, require_signal=True)
            if model is not None:
                probes = sorted({0, rows // 2, rows - 1})
                encoded = reference_rows(a, 16, probes, p_model=model)
                assess(f"{case}/tile-p", out[probes], encoded, require_signal=True)
