"""Independent FP32 PV using the probability encoding and tile order of each decode path."""

import math
import sys
from dataclasses import dataclass, replace

import torch

from profiling.runners.attention.sparse_shared_kv_oracle import quantize_weight

LOG2E = math.log2(math.e)


@dataclass(frozen=True)
class Schedule:
    tile: int = 128
    splits: int = 1
    striped: bool = False
    # Maximum update threshold in log2 units. head_group=1 updates per head.
    threshold: float = 0.0
    head_group: int = 1
    shift: float = 0.0
    encoding: str = "e4m3"
    fixed: bool = False
    approximate_exp: bool = False


def _weights(scores, plan):
    """Return rounded and unrounded weights on a common row-wide scale."""
    heads, slots = scores.shape
    block = plan.tile * plan.splits
    padded = torch.nn.functional.pad(scores, (0, -slots % block), value=-torch.inf)
    if plan.striped:
        tiles = padded.reshape(heads, -1, plan.splits, plan.tile).transpose(1, 2)
    else:
        tiles = padded.reshape(heads, plan.splits, -1, plan.tile)
    global_max = scores.amax(-1)[:, None, None]
    # Finite initial sentinel also permits leading empty tiles.
    anchor = torch.full_like(tiles[:, :, 0, :1], -1e30)
    rounded = torch.empty_like(tiles)
    unrounded = torch.empty_like(tiles)
    for i in range(tiles.shape[2]):
        tile = tiles[:, :, i]
        peak = tile.amax(-1, keepdim=True)
        if plan.fixed:
            anchor = torch.zeros_like(anchor)
        else:
            change = peak > anchor + plan.threshold
            if plan.head_group > 1:
                change = (
                    change.reshape(-1, plan.head_group, plan.splits, 1)
                    .any(1, keepdim=True)
                    .expand(-1, plan.head_group, -1, -1)
                    .reshape_as(anchor)
                )
            anchor = torch.where(change, torch.maximum(peak, anchor), anchor)
        exponent = tile - anchor + plan.shift
        if plan.approximate_exp:
            # FA4 adds a binary32 rounding bias to the negated anchor
            # before fusing in the score. Reproduce both roundings for its
            # 32-entry exponent LUT. The other two lanes use hardware exp2.
            bias = ((2**23 + (127 + plan.shift) * 32) - 32 * anchor.double()).float()
            index = (bias.double() + 32 * tile.double()).float().clamp_min(2**23)
            lut_exponent = (index - 2**23 - 127 * 32) / 32
            exponent = torch.where(
                torch.arange(plan.tile, device=scores.device) % 4 < 2,
                lut_exponent,
                exponent,
            )
        weight = exponent.exp2()
        lift = (anchor - global_max - plan.shift).exp2()
        if plan.encoding == "fp16":
            encoded = weight.half().float()
        else:
            encoded = quantize_weight(weight, plan.encoding)
        rounded[:, :, i] = encoded * lift
        unrounded[:, :, i] = weight * lift

    def unpack(x):
        return (x.transpose(1, 2) if plan.striped else x).reshape(heads, -1)[:, :slots]

    return unpack(rounded), unpack(unrounded)


def _pow2(n):
    return 1 << (max(1, n) - 1).bit_length()


def probability_model(name, build, args):
    """Construct the on-path P encoding for the captured sparse workload.

    TRTLLM-gen's installed interface exposes a binary, without its internal
    probability schedule. Its common single-plane comparison is reported separately.
    """
    q, _, blocks, tables, *_ = args
    rows, heads, _ = q.shape
    width = blocks.shape[1]
    slots = width * 16
    sms = torch.cuda.get_device_properties(q.device).multi_processor_count
    module = sys.modules[build.__module__]
    plan = Schedule()
    tail = None
    compensated = name.startswith("h16_compensated_")
    if name == "trtllm_selected_pages":
        return None
    if name == "triton" or (name == "split_decode" and slots <= 128):
        groups = math.ceil(heads / 32)
        splits = min(_pow2(math.ceil(slots / 64)), _pow2(math.ceil(sms / (rows * groups))))
        plan = Schedule(64, splits, True)
    elif name == "split_decode":
        if rows <= 2:
            plan = Schedule(64, _pow2(math.ceil(slots / 64)), True)
        else:
            tile = 128 if heads == 16 or rows < sms else 64
            group = min(64, heads)
            splits = min(
                _pow2(math.ceil(slots / tile)), _pow2(math.ceil(sms / (rows * heads // group)))
            )
            plan = Schedule(
                tile, 1 if heads == 128 and rows * 4 >= sms else splits, True, 4.0, group
            )
    elif name.startswith("gluon_decode") or compensated:
        _, group, tile, splits = module.shape_config(rows, heads, width, sms)
        plan = Schedule(tile, splits, threshold=4.0, head_group=group)
        if compensated:
            plan = replace(plan, fixed=True, shift=-1.0, encoding="gluon-pair")
    elif name == "cute_paged_decode" and rows <= 18:
        if heads == 128:
            splits = 16 if rows <= 9 else 8
        else:
            splits = 8 if rows <= 9 else 16
        # Every split covers the same number of virtual padded page slots.
        plan = Schedule(tile=2048 // splits, splits=splits, shift=8.0)
    elif name == "cute_paged_decode" and heads == 16 and rows <= sms:
        def ring_reference(score, value, valid, row):
            encoded = score.clamp(max=55.0).exp().clamp(2**-9, 448).to(torch.float8_e4m3fn).float()
            return (encoded @ value) / encoded.sum(-1, keepdim=True)

        return ring_reference
    elif name == "cute_paged_decode" and heads == 16:
        if rows >= 32 and width >= 64:
            plan = Schedule(threshold=4.0, shift=3.0)
        else:
            plan = Schedule(tile=32, splits=math.ceil(width / 2))
    elif name == "cute_paged_decode":
        from profiling.runners.attention.sparse_shared_kv_cute_stream import geometry, tail_geometry

        tail = tail_geometry(rows, tables.shape[1], sms)
        splits = 1 if tail else geometry(rows, tables.shape[1], sms).splits
        plan = Schedule(splits=splits, threshold=2 * LOG2E, shift=5.0, encoding="cute-pair")
    elif name == "flashmla_port":
        mode, span = module.selection(rows, heads, width)
        plan = Schedule(
            splits=math.ceil(slots / (span * 128)),
            threshold=4.0 if mode in (1, 3) else 0.0,
            head_group=16 if mode == 1 and heads == 16 else 1,
        )
    elif name == "sm100_paged_umma":
        plan = Schedule(threshold=4.0)
    elif name == "fa4_paged_prefill":
        plan = Schedule(threshold=2 * LOG2E, shift=5.0, approximate_exp=True)
    else:
        raise ValueError(name)

    def model(score, value, valid, row):
        layout = replace(plan, splits=tail[1].splits) if tail and row >= tail[0].rows else plan
        logits = score.new_full((heads, len(valid)), -torch.inf)
        logits[:, valid] = score * LOG2E
        if compensated:
            # The production fallback uses 32-token FP16 probability tiles.
            # In its usual bounded path each split first attempts a fixed P
            # scale. Only that split falls back when its range or mask requires it.
            span = math.ceil(len(valid) / (layout.tile * layout.splits)) * layout.tile
            wide = (
                name.endswith(("adaptive", "replay"))
                and float(q[row, 0, :32].float().abs().max()) >= 8
            )
            # Wide-Q online path uses a common warpgroup decision and rebases
            # to peak-1, equivalent to a +1 power-of-two exponent shift.
            for_sp = replace(layout, splits=1)
            if wide:
                for_sp = replace(for_sp, fixed=False, threshold=6.0, shift=1.0)
            joint = []
            maximum = logits.amax(-1, keepdim=True)
            for start in range(0, len(valid), span):
                part = logits[:, start : start + span]
                mask = valid[start : start + span]
                if not bool(mask.any()):
                    joint.append((torch.zeros_like(part), torch.zeros_like(part)))
                    continue
                fallback = (
                    span == layout.tile
                    or (layout.splits > 1 and width < 128)
                    or not bool(mask.reshape(-1, 16).all(-1).any())
                    or (not wide and bool((part[:, mask].abs() >= 9.0).any()))
                )
                policy = Schedule(tile=32, encoding="fp16") if fallback else for_sp
                rw, uw = _weights(part, policy)
                factor = (part.amax(-1, keepdim=True) - maximum).exp2()
                joint.append((rw * factor, uw * factor))
            rounded, unrounded = (torch.cat(v, dim=1) for v in zip(*joint, strict=True))
        else:
            rounded, unrounded = _weights(logits, layout)
        out = (rounded[:, valid] @ value) / unrounded.sum(-1, keepdim=True)
        if name == "h16_compensated_replay":
            replay = out.bfloat16().float().abs().amax(-1, keepdim=True) <= 0.002
            out = torch.where(replay, score.softmax(-1) @ value, out)
        return out

    return model
