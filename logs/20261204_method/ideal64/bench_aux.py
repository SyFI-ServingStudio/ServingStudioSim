"""Cold single-B200 CUDA graph replays. MSA2 and indexer use their production runners."""

import csv
import sys
import traceback
from pathlib import Path
import torch


def timed(func):
    func()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        func()
    flush = torch.empty(256 << 20, device="cuda", dtype=torch.uint8)
    times = []
    for i in range(7):
        flush.fill_(i)
        a, b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        a.record()
        g.replay()
        b.record()
        b.synchronize()
        times.append(a.elapsed_time(b))
    return times


def index(n, ctx, q):
    from profiling.runners.attention.fused_block_indexer_decode import operands, check
    from profiling.runners.attention.block_indexer_native import PreparedIndexer

    data = operands(n, ctx, q)
    run = PreparedIndexer(*data, ctx, mode="split")
    run()
    check(data, [0, n // 2, n - 1])
    return timed(run)


def attention(m, ctx, width):
    from profiling.runners.attention.sparse_shared_kv_inputs import make_inputs
    from profiling.runners.attention.sparse_shared_kv_cute_decode import make_launch
    from profiling.runners.attention.sparse_shared_kv_oracle import reference_rows, check_output

    args = make_inputs(m, ctx, 128, 256, 192, 16, 128, width)
    run = make_launch(args, 16)
    run()
    ids = [0, m // 2, m - 1]
    want = reference_rows(args, 16, ids)
    check_output(args[-1][ids].float(), want)
    return timed(run)


def draft(n, ctx, q):
    # 1024 distinct BF16 DSpark KV windows occupy 137.4 GB even for one layer.
    # Build directly in BF16; the stock init stages the full cache in FP32.
    from vllm.v1.attention.backends.fa_utils import flash_attn_varlen_func
    from profiling.runners.attention.fa4_block_rect import _reference

    d, h, hkv = 128, 56, 8
    pages = (ctx + 15) // 16
    raw = torch.empty(
        (n * pages + 1, hkv, 16, 2 * d), device="cuda", dtype=torch.bfloat16
    ).normal_()
    kc, vc = raw.transpose(1, 2).split(d, dim=-1)
    query = torch.randn((n * q, h, d), device="cuda", dtype=torch.bfloat16)
    out = torch.empty_like(query)
    table = (torch.randperm(n * pages, device="cuda", dtype=torch.int32) + 1).view(n, pages)
    cu = torch.arange(n + 1, device="cuda", dtype=torch.int32) * q
    used = torch.full((n,), ctx, dtype=torch.int32, device="cuda")

    def f():
        return flash_attn_varlen_func(
            q=query,
            k=kc,
            v=vc,
            out=out,
            cu_seqlens_q=cu,
            max_seqlen_q=q,
            seqused_k=used,
            max_seqlen_k=ctx,
            softmax_scale=d**-0.5,
            causal=False,
            window_size=[-1, -1],
            block_table=table,
            softcap=0.0,
            fa_version=4,
            num_splits=32,
        )

    f()
    for i in (0, n - 1):
        want = _reference(torch, query, kc, vc, table, i, q, ctx)
        got = out[i * q : (i + 1) * q].float()
        assert ((want - got).norm(dim=-1) / want.norm(dim=-1).clamp_min(1e-6)).max() < 0.06
    return timed(f)


def main():
    kind = sys.argv[1]
    configs = {
        "index": [
            (n, c, q) for q in (9, 1) for n in (1024, 2048, 4096, 8192) for c in (196608, 262144)
        ],
        "attention": [(m, 229376, 9) for m in (18432, 36864, 73728)],
        "draft": [(n, 32776, 8) for n in (256, 512, 1024)],
    }
    fn = globals()[kind]
    assert torch.cuda.get_device_name().endswith("B200")
    print(torch.cuda.get_device_name(), flush=True)
    for x in configs[kind]:
        dest = Path(f"{kind}_measurements.csv")
        key = ",".join(map(str, x))
        if dest.exists() and any(s.startswith(key + ",6,") for s in dest.read_text().splitlines()):
            continue
        try:
            ts = fn(*x)
            header = not dest.exists()
            with dest.open("a") as f:
                w = csv.writer(f)
                if header:
                    w.writerow(["batch_or_rows", "context", "width", "rep", "ms"])
                for i, t in enumerate(ts):
                    w.writerow([*x, i, t])
            print(kind, x, ts, flush=True)
        except Exception:
            traceback.print_exc()
            if not dest.exists():
                raise
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
