"""IKET-trace the H16 CuTe split and merge. Run under cutlass-dsl 4.9's run-iket.

Example: run-iket -o trace profile --enabled-cluster 0,0,0 --postprocess all \
    -- python trace_final.py --kernel h16_cute.py --rows 9 --context 32768
Straight-line ranges bracket the original source; no installed files are modified.
"""

import argparse
import importlib.util
import sys
import tempfile
from pathlib import Path

import torch

from profiling.runners.attention.sparse_shared_kv_inputs import check_output, make_inputs, reference


def scope(lines, start, end, name):
    """Wrap a contiguous lexical scope. Require unique anchors to fail on source drift."""
    starts = [i for i, line in enumerate(lines) if line.strip().startswith(start)]
    if len(starts) > 1:
        starts = [i for i in starts if lines[i].strip() == start]
    if len(starts) != 1:
        raise ValueError(f"Expected one {start!r} in {name}; got {len(starts)}")
    first = starts[0]
    last = next(i for i in range(first, len(lines)) if lines[i].strip().startswith(end))
    pad = lines[first][: len(lines[first]) - len(lines[first].lstrip())]
    lines.insert(last + 1, pad + "iket.range_pop()")
    lines.insert(first, pad + f"iket.range_push({name!r})")


def instrument(path):
    lines = path.read_text().splitlines()
    for start, end, label in [
        ("pos = POS[", "tok = ph", "gather.page_address"),
        ("a = (", "y = KV[", "gather.QK"),
        ("s = mma(a,", "s = mma(a,", "QK.mma"),
        ("sc = cute.make_rmem_tensor", "M[row, g + 8 * h, sp] =", "softmax"),
        ("ptr = v.iterator", "b = ldt(ptr)", "V.transpose"),
        ("o = mma(a,", "o = mma(a,", "PV.mma"),
        ("Y[row, g + i * 8", "Y[row, g + i * 8", "split.epilogue"),
        ("mx = Float32(-", "mx = cute.arch.fmax(mx, cute.arch.shuffle_sync_bfly", "merge.max"),
        ("vals = cute.make_rmem_tensor", "vals[i] += cute.arch.shuffle_sync_bfly", "merge.reduce"),
        ("if g == 0:", "out[r, h, tile", "merge.epilogue"),
    ]:
        scope(lines, start, end, label)
    return "from cutlass.cute.experimental import iket\n" + "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--kernel",
        type=Path,
        default=Path("profiling/runners/attention/sparse_shared_kv_cute_warp.py"),
    )
    p.add_argument("--rows", type=int, default=9)
    p.add_argument("--context", type=int, default=32768)
    cfg = p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "h16_trace_source.py"
        source.write_text(instrument(cfg.kernel))
        spec = importlib.util.spec_from_file_location("h16_trace_source", source)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        args = make_inputs(cfg.rows, cfg.context, 16, 256, 192, 16, 128, 9)
        expected = torch.stack([reference(args, 16, i) for i in range(cfg.rows)])
        mod.make_launch(args, 16)()
        torch.cuda.synchronize()
        check_output(args[-1], expected)
        print("H16 CuTe IKET oracle passed", flush=True)


if __name__ == "__main__":
    main()
