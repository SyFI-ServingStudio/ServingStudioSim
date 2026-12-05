"""Two selected tokens distinguish channel-ordered and centered FP32 QK."""

import argparse
import importlib
import json

import torch

from profiling.runners.attention.sparse_shared_kv_inputs import make_inputs
from profiling.runners.attention.sparse_shared_kv_oracle import evaluate, reference_rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("modules", nargs="+")
    opts = p.parse_args()
    torch.set_float32_matmul_precision("highest")
    args = make_inputs(4, 128, 128, 256, 192, 16, 8, 0)
    q, kv, ids, table, _, pos, out = args
    q.fill_(1)
    q[:, :, :64].fill_(448)
    kv.zero_()
    kv[:, :64].fill_(448)
    kv[1, 64:].fill_(0.25)
    ids.fill_(-1)
    ids[:, -1] = 0
    table[0] = torch.arange(table.shape[1], device=q.device)
    pos.fill_(1)
    refs = {mode: reference_rows(args, 16, score_mode=mode) for mode in ("ordered", "centered")}
    for name in opts.modules:
        importlib.import_module(name).make_launch(args, 16)()
        for mode, ref in refs.items():
            print(
                json.dumps(
                    dict(
                        module=name,
                        mode=mode,
                        output=float(out[0, 0, 0]),
                        reference=float(ref.exact[0, 0, 0]),
                        **evaluate(out, ref),
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
