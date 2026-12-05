"""Separate score rounding from MXFP4 quantization on seeded, pre-quantization FP32 inputs."""

import torch

from profiling.runners.attention.block_indexer_native import PreparedIndexer
from profiling.runners.attention.fused_block_indexer_decode import check, dequant, operands


def quant(x):
    groups = x.unflatten(-1, (4, 32))
    exponent = torch.ceil(torch.log2(groups.abs().amax(-1).clamp_min(2.0**-100) / 6))
    sx = groups * torch.exp2(-exponent).unsqueeze(-1)
    mag = sx.abs()
    # E2M1 adjacent midpoints, ties to the even code.
    boundaries = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5]
    code = sum(((mag >= v) if i % 2 else (mag > v)).byte() for i, v in enumerate(boundaries))
    code = (code + 8 * (sx < 0).byte()).flatten(-2)
    return code[..., ::2] | (code[..., 1::2] << 4), (exponent + 127).byte()


def main():
    torch.set_float32_matmul_precision("highest")
    for ctx in (104000, 163000, 302000):
        b, n = 2, 9
        data = operands(b, ctx, n)
        q, qs, cache, table, ends, out = data
        g = torch.Generator(device="cuda").manual_seed(917)
        rawq = torch.randn(b, n, 16, 128, device="cuda", generator=g)
        q[:], qs[:] = quant(rawq)
        rawkeys = torch.randn(b, table.shape[1] * 64, 128, device="cuda", generator=g)
        packed, sf = quant(rawkeys)
        cache[table.long()] = torch.cat((packed.reshape(b, -1, 4096), sf.reshape(b, -1, 256)), -1)
        PreparedIndexer(q, qs, cache, table, ends, out, ctx)()
        recall_half = check(data, range(b))
        common = 0
        for i in range(b):
            for r, end in enumerate(ends[i].tolist()):
                count = (end + 15) // 16
                scores = torch.full((count * 4,), -torch.inf, device="cuda")
                scores[: end // 4] = (rawq[i, r] @ rawkeys[i, : end // 4].T).amax(0)
                scores = scores.reshape(-1, 4).amax(-1)
                scores[0] = scores[-1] = torch.inf
                selected = torch.argsort(scores, descending=True, stable=True)[:128]
                common += torch.isin(out[i, r], selected).sum().item()
        print(
            ctx,
            "checked",
            b * n,
            "FP16 vs dequantized FP32",
            recall_half,
            "MXFP4+FP16 vs original FP32",
            common / (b * n * 128),
            flush=True,
        )


def saturation():
    # Same seeded stress case as validate_decode. Count eligible, non-mandatory
    # scores which become infinity, so that the threshold ties can be interpreted.
    q, qs, cache, table, ends, _ = operands(3, 104003, 9)
    g = torch.Generator(device=q.device).manual_seed(3)
    qs.random_(119, 136, generator=g)
    cache[:, 4096:].random_(119, 136, generator=g)
    counts = []
    for b in range(3):
        pages = cache[table[b].long()]
        keys = dequant(pages[:, :4096].reshape(-1, 64), pages[:, 4096:].reshape(-1, 4))
        for r, end in enumerate(ends[b].tolist()):
            scores = torch.full(((end + 15) // 16 * 4,), -torch.inf, device=q.device)
            scores[: end // 4] = (dequant(q[b, r], qs[b, r]) @ keys[: end // 4].T).amax(0)
            scores = scores.view(-1, 4).amax(1)[1:-1] * (128**-0.5)
            counts.append(int(torch.isposinf(scores.half()).sum()))
    print("Wide-scale FP16 +infinity counts per row among non-mandatory blocks:", counts)


if __name__ == "__main__":
    main()
    saturation()
