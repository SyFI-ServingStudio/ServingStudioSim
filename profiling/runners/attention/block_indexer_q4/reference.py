"""PyTorch reference of the official Q4KV4 selection contract, for the runner's check.

A port of the vendor oracle (MiniMax-AI/MSA nv_dev 8d4b5a1,
tests/inference/msa_v2/unified/{caches,indexer_oracle}.py), which the profiler image
of this backend does not ship:

- Q: sglang's NVFP4 quantization (global scale 1) of the BF16 index Q;
- scores: FP32 (TF32 off) max over 16 heads and a block's 4 keys of q . k with exact
  NVFP4 values, times fp32(sm_scale) * fp32(log2 e);
- selection: the first block, the last 9 visible blocks and the best of the rest up to
  128, ties to the smaller ID; a kernel may differ from that exact set only within the
  oracle's score tolerance (atol = rtol = 1e-4 per score), the official kernel's own
  acceptance (``check_selection_against_reference``).
"""

from __future__ import annotations

import math

SCORE_ATOL = 1e-4
SCORE_RTOL = 1e-4
_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_MIDPOINTS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)


def _lut(device):
    import torch

    return torch.tensor(_E2M1 + tuple(-v for v in _E2M1), dtype=torch.float32, device=device)


def decode_nvfp4(packed, scale_bytes):
    """Exact FP32 values: E2M1 nibble (low = even element) times its E4M3 group scale."""
    import torch

    nib = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(-2).long()
    values = _lut(packed.device)[nib].unflatten(-1, (-1, 16))
    scale = scale_bytes.view(torch.float8_e4m3fn).float()
    return (values * scale.unsqueeze(-1)).flatten(-2)


def quantize_q(q):
    """sglang's NVFP4 index-Q quantization: ``(packed [..., 64] uint8, scale [..., 8] uint8)``."""
    import torch

    x = q.float().unflatten(-1, (-1, 16))
    peak = x.abs().amax(-1)
    rcp6 = torch.tensor(1.0 / 6.0, dtype=torch.float64).float().item()
    scale = (peak * rcp6).clamp(max=448.0).to(torch.float8_e4m3fn)
    inverse = torch.where(peak != 0, (1.0 / scale.double()).float(), torch.zeros_like(peak))
    y = x * inverse.unsqueeze(-1)
    mag = y.abs()
    mid = torch.tensor(_MIDPOINTS, dtype=torch.float32, device=q.device)
    code = torch.bucketize(mag, mid, right=False)
    tie = (code < len(_MIDPOINTS)) & (mag == mid[code.clamp(max=len(_MIDPOINTS) - 1)])
    code = code + (tie & (code % 2 == 1)).long()
    code = torch.where(torch.isnan(y), 7, code)
    sign = torch.signbit(y) & ~torch.isnan(y)
    codes = (code | sign.long() * 8).to(torch.uint8).flatten(-2)
    return codes[..., 0::2] | (codes[..., 1::2] << 4), scale.view(torch.uint8)


def block_scores(q_values, keys, blocks, scale):
    """FP32 ``[rows, blocks]`` scores of the first ``blocks`` blocks (4 keys each)."""
    import torch

    prior = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        dot = torch.einsum("rhd,cd->rhc", q_values, keys[: 4 * blocks])
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prior
    return dot.unflatten(-1, (-1, 4)).amax(-1).amax(1) * scale


def check_rows(q, k_cache, k_scale, pages, ends, ids, scale, *, init_blocks=1, local_blocks=9):
    """Check the selected IDs of rows of one request against the reference.

    ``q`` [rows, 16, 128] BF16, ``pages`` the request's page IDs, ``ends`` [rows] the
    inclusive original-token length of each row, ``ids`` [rows, 128] the kernel's output.
    Raises on a structural error or a selection outside the score tolerance; returns the
    number of rows whose set differs from the exact FP32 selection.
    """
    import torch

    rows = ends.numel()
    visible = (ends.long() + 15) // 16
    vmax = int(visible.max())
    keys_needed = 4 * vmax
    page_ids = pages[: (keys_needed + 31) // 32].long()
    keys = decode_nvfp4(k_cache[page_ids].reshape(-1, 64), k_scale[page_ids].permute(0, 2, 1, 3).reshape(-1, 8))
    q_values = decode_nvfp4(*quantize_q(q))
    differing = 0
    for r in range(rows):
        v = int(visible[r])
        got = ids[r].long()
        live = got[: min(v, 128)]
        if not bool((got[min(v, 128):] == -1).all()):
            raise ValueError(f"row {r}: padding must be -1")
        if v <= 128:
            if not torch.equal(live, torch.arange(v, device=got.device)):
                raise ValueError(f"row {r}: a row with {v} visible blocks takes them all")
            continue
        if not bool((live[1:] > live[:-1]).all()) or int(live[-1]) != v - 1 or int(live.min()) < 0:
            raise ValueError(f"row {r}: IDs must ascend within [0, {v}) with the frontier last")
        frontier = v - 1
        score = block_scores(q_values[r : r + 1], keys, frontier, scale)[0]
        cols = torch.arange(frontier, device=got.device)
        forced = (cols < init_blocks) | (cols >= frontier + 1 - local_blocks)
        chosen = torch.zeros(frontier + 1, dtype=torch.bool, device=got.device)
        chosen[live] = True
        chosen = chosen[:frontier]
        if not bool((chosen | ~forced).all()):
            raise ValueError(f"row {r}: a forced block is missing")
        competitor = ~forced
        history = chosen & competitor
        worst = score.masked_fill(~history, math.inf).amin()
        best_missing = score.masked_fill(chosen | ~competitor, -math.inf).amax()
        allowance = 2 * SCORE_ATOL + SCORE_RTOL * (worst.abs() + best_missing.abs())
        if bool(best_missing > worst + allowance):
            raise ValueError(
                f"row {r}: unselected block scores {float(best_missing)} above selected {float(worst)}"
            )
        # The exact selection: forced, then by score (stable: ties to the smaller ID).
        quota = min(frontier, 127) - int(forced.sum())
        order = torch.sort(-score.masked_fill(forced, math.inf), stable=True).indices
        order = order[~forced[order]][:quota]
        exact = torch.zeros(frontier, dtype=torch.bool, device=got.device)
        exact[order] = True
        exact |= forced
        differing += int(not torch.equal(exact, chosen))
    return differing
