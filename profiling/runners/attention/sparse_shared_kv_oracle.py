"""Qualification against FP32 sparse attention and a separate FP8-P arithmetic control."""

import math
from dataclasses import dataclass

import torch

# Two BF16 roundings (split output and final store) after a normal E4M3 cast.
# 1.0625 * (1 + 2**-8)**2 - 1 < 5/64. See the decode README for subnormals.
RTOL = 5 / 64
ATOL = 2.0**-6  # Independent E4M3 subnormal calibration, see calibrate_tolerance.py.
HEAD_CONDITION = 0.1
HEAD_RTOL = 0.06


@dataclass
class Reference:
    exact: torch.Tensor
    magnitude: torch.Tensor
    fp8: torch.Tensor

    def __getitem__(self, index):
        return Reference(self.exact[index], self.magnitude[index], self.fp8[index])


def quantize_weight(weight, encoding):
    """Quantize unnormalized softmax weights before the FP32 PV product."""
    high = weight.clamp(-448, 448).to(torch.float8_e4m3fn).float()
    if encoding == "e4m3":
        return high
    if encoding == "gluon-pair":
        low = ((weight - high) * 32).clamp(-448, 448).to(torch.float8_e4m3fn).float()
        return high + low / 32
    if encoding == "cute-pair":
        low = (weight.half() - high.half()).to(torch.float8_e4m3fn).float()
        return high + low
    raise ValueError(f"Unknown P encoding {encoding!r}")


def reference_rows(args, page, rows=None, *, p_model=None, score_mode="default"):
    """Compact valid tokens in slot order, keeping duplicates and causal tails.

    p_model can emulate the caller's tile order, scale, and probability planes.
    The default is one max-shifted E4M3 plane with an unrounded denominator.
    """
    if args[0].is_cuda and torch.get_float32_matmul_precision() != "highest":
        raise RuntimeError(
            "Sparse attention qualification requires IEEE FP32 matmul (TF32 disabled)"
        )
    q, kv, blocks, tables, req, pos, out = args
    rows = range(len(q)) if rows is None else rows
    shape = (len(rows), *out.shape[1:])
    result = Reference(
        *(torch.zeros(shape, device=q.device, dtype=torch.float32) for _ in range(3))
    )
    offsets = torch.arange(page, device=q.device)
    for i, row in enumerate(rows):
        ids = blocks[row].long()
        logical = ids[:, None] * page + offsets
        valid = (ids[:, None] >= 0) & (logical <= pos[row])
        tokens = logical[valid]
        if not tokens.numel():
            continue
        physical = tables[req[row].long(), tokens // page].long() * page + tokens % page
        key = kv.view(torch.uint8)[physical].view(kv.dtype).float()
        value = key[:, -out.shape[-1] :]
        query = q[row].float()
        if score_mode == "centered":
            score = query @ (key - key[:1]).T
        elif score_mode == "ordered":
            score = torch.zeros((len(query), len(key)), device=query.device)
            for channel in range(key.shape[1]):
                score.addcmul_(query[:, channel, None], key[:, channel])
        elif score_mode == "default":
            score = query @ key.T
        else:
            raise ValueError(score_mode)
        score /= math.sqrt(key.shape[-1])
        p = score.softmax(-1)
        result.exact[i] = p @ value
        result.magnitude[i] = p @ value.abs()
        if p_model is None:
            weight = (score - score.amax(-1, keepdim=True)).exp()
            result.fp8[i] = (quantize_weight(weight, "e4m3") @ value) / weight.sum(-1, keepdim=True)
        else:
            result.fp8[i] = p_model(score, value, valid.flatten(), row)
    return result


def normalized_error(diff, scale):
    """Define 0/0 as zero and nonzero/0 as infinity, without flooring small S."""
    return torch.where(diff == 0, 0.0, diff / scale)


def evaluate(actual, expected, *, require_signal=False):
    if actual.shape != expected.exact.shape:
        raise ValueError(f"Output {actual.shape} differs from reference {expected.exact.shape}")
    actual = actual.float()
    ref, mag, fp8 = expected.exact, expected.magnitude, expected.fp8
    diff = (actual - ref).abs()
    finite = (
        torch.isfinite(actual) & torch.isfinite(ref) & torch.isfinite(mag) & torch.isfinite(fp8)
    )
    primary = finite & (diff <= ATOL + RTOL * mag) & ((mag != 0) | (actual == 0))
    scale = ref.norm(dim=-1)
    eligible = (scale > 0) & (scale >= HEAD_CONDITION * mag.norm(dim=-1))
    head_error = normalized_error((actual - ref).norm(dim=-1), scale)
    tested = torch.where(eligible, head_error, 0.0)
    # Random workload controls contain many independent channels and have a
    # known nonzero signal. Cancellation fixtures can legitimately round to zero.
    resolved = (scale > 0) if require_signal else eligible
    missing = (actual == 0).all(-1) & resolved
    return {
        "elements": actual.numel(),
        "heads": eligible.numel(),
        "eligible": int(eligible.sum()),
        "primary_fail": int((~primary).sum()),
        "secondary_fail": int((eligible & ~(head_error <= HEAD_RTOL)).sum()),
        "zeroed_heads": int(missing.sum()),
        "max_abs": float(diff.max()),
        "max_abs_s": float(normalized_error(diff, mag).max()),
        "max_fp8_s": float(normalized_error((actual - fp8).abs(), mag).max()),
        "max_format_s": float(normalized_error((fp8.bfloat16().float() - ref).abs(), mag).max()),
        "max_secondary": float(tested.max()),
    }


def check_output(actual, expected, *, require_signal=False):
    metrics = evaluate(actual, expected, require_signal=require_signal)
    if any(metrics[k] for k in ("primary_fail", "secondary_fail", "zeroed_heads")):
        raise AssertionError(f"Sparse attention qualification failed: {metrics}")
    return metrics
