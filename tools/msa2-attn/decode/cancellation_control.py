"""Compare fixed-width and exact-length per-row FP32 CUDA Graphs with the decode oracle."""

import argparse
import csv
from pathlib import Path

import torch

from profiling.runners.attention.sparse_shared_kv_inputs import make_inputs, reference


def capture(args, lengths=None):
    q, kv, blocks, table, req, pos, out = args

    def launch():
        offset = torch.arange(16, device=q.device)
        slot = torch.arange(2048, device=q.device)
        block = blocks[0].long()
        logical = block[:, None] * 16 + offset
        valid = ((block >= 0)[:, None] & (logical <= pos[0])).flatten()
        index = req[0].long() * table.shape[1] + block.clamp_min(0)
        physical = table.flatten()[index].long()[:, None] * 16 + offset
        k = kv.view(torch.uint8)[physical.flatten()].view(kv.dtype).float()

        def reduce(keys, mask):
            scores = ((q[0].float() @ keys.T) / 16).masked_fill(~mask, -torch.inf)
            probability = torch.where(mask.any(), scores.softmax(-1), 0.0)
            return probability @ keys[:, 64:]

        if lengths is None:
            out[0].copy_(reduce(k, valid))
            return
        # Each sort key is unique. Valid tokens keep their original slot order.
        order = torch.argsort(slot + (~valid).int() * 2048)
        token_count = valid.sum()
        for length in lengths:
            ix = order[: max(length, 1)]
            result = reduce(k[ix], valid[ix])
            if len(lengths) == 1:
                out[0].copy_(result)
            else:
                out[0].copy_(torch.where(token_count == length, result, out[0]))

    launch()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        launch()
    return graph


def run(heads, writer):
    args = make_inputs(9, 8193, heads, 256, 192, 16, 128, 9)
    q, kv, blocks, table, _, pos, out = args
    pages = torch.arange(128, device=q.device)
    offsets = torch.arange(16, device=q.device)
    blocks[:] = pages
    pos.fill_(2047)
    q.zero_()
    physical = table[:, :128].long().flatten()[:, None] * 16 + offsets
    counts = {"full": 2048, "alternate_pages": 1024, "causal": 2032, "empty": 0}
    padded = capture(args)
    graphs = {layout: capture(args, [size]) for layout, size in counts.items()}
    device_selected = capture(args, tuple(counts.values()))
    for ordering in ("alternating", "grouped"):
        positive = (
            (pages[:, None] < 64).expand(-1, 16)
            if ordering == "grouped"
            else (offsets % 2 == 1).expand(128, -1)
        )
        val = torch.zeros(128, 16, 256, device=q.device)
        val[:, :, 64:] = torch.where(positive, 1.0, -1.0)[:, :, None]
        val[:, :, 0] = torch.where(positive, 2**-9, 0.0)
        kv.view(torch.uint8)[physical] = val.to(kv.dtype).view(torch.uint8)
        for layout, count in counts.items():
            blocks[:] = pages
            pos.fill_(2031 if layout == "causal" else 2047)
            if layout == "alternate_pages":
                blocks[:, 1::2] = -1
            if layout == "empty":
                blocks.fill_(-1)
            for amp in (0.5, 2**-5, 2**-9):
                q[:, :, 0].fill_(amp)
                expected = reference(args, 16, 0).float()
                for mode, graph in (
                    ("padded", padded),
                    ("compact", graphs[layout]),
                    ("device_selected", device_selected),
                ):
                    graph.replay()
                    got = out[0].float()
                    error = (got - expected).norm(dim=-1) / expected.norm(dim=-1).clamp_min(1e-30)
                    writer.writerow(
                        (
                            heads,
                            ordering,
                            layout,
                            count,
                            amp,
                            mode,
                            got[0, 0].item(),
                            expected[0, 0].item(),
                            error.max().item(),
                        )
                    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    options = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    with options.out.open("w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(
            (
                "heads",
                "ordering",
                "layout",
                "valid_tokens",
                "q_amplitude",
                "graph",
                "first_output",
                "first_reference",
                "max_head_relative_error",
            )
        )
        for heads in (16, 128):
            run(heads, writer)
