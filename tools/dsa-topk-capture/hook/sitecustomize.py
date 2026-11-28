"""DSA top-k capture overlay for the vLLM reference image (GLM-5.x / DeepSeek-V3.2
on the NVIDIA `models/deepseek_v32` path).

Loaded through PYTHONPATH in every vLLM process (driver and spawned workers);
does nothing unless TOPK_CAPTURE_DIR is set. When `vllm.models.deepseek_v32.attention`
is imported it wraps:

* `sparse_attn_indexer` (the indexer custom-op call in
  `DeepseekV32Attention._sparse_indexer_and_attn`): right after the kernel
  filled `topk_indices_buffer`, the rows whose absolute position the driver
  asked for are sorted and written to disk -- the exact selection the sparse
  MLA kernel of that layer then consumes;
* `DeepseekV32Attention.forward`: records the batch positions, and with
  TOPK_VALIDATE=1 checks that an IndexShare ("shared") layer starts with the
  buffer its leader produced, and that the buffer is unchanged after the
  leader's own attention (no in-place logical->physical rewrite).

Control: the driver writes $TOPK_CAPTURE_DIR/ctl.json = {"req": name,
"ranges": [[start, end), ...]} before each request (one request at a time,
prefix caching off, so positions are request-local). Output, global rank 0
only: $TOPK_CAPTURE_DIR/<req>/L<layer>_<seq>.npz with `pos` (int32 [n]) and
`idx` (int32 [n, top_k], ascending, -1 = no token, first).
"""

from __future__ import annotations

import importlib.abc
import importlib.util
import json
import os
import sys

_DIR = os.environ.get("TOPK_CAPTURE_DIR")
_TARGET = "vllm.models.deepseek_v32.attention"


class _State:
    ctl_mtime = None
    req = None
    want = None  # GPU bool mask over positions
    want_len = 0
    seq = 0
    positions = None
    leader_sum = {}  # leader layer -> checksum tensor
    rank = None
    val_log = None


S = _State()


def _rank() -> int:
    if S.rank is None:
        import torch.distributed as dist

        S.rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
    return S.rank


def _refresh_ctl(device):
    import torch

    path = os.path.join(_DIR, "ctl.json")
    try:
        mt = os.stat(path).st_mtime_ns
    except FileNotFoundError:
        S.req = None
        return
    if mt == S.ctl_mtime:
        return
    S.ctl_mtime = mt
    ctl = json.load(open(path))
    S.req = ctl["req"]
    hi = max([e for _, e in ctl["ranges"]] + [1])
    want = torch.zeros(hi + 1, dtype=torch.bool)
    for s, e in ctl["ranges"]:
        want[s:e] = True
    S.want = want.to(device)
    S.want_len = hi + 1
    S.seq = 0
    os.makedirs(os.path.join(_DIR, S.req), exist_ok=True)


def _layer_of(name: str) -> int:
    parts = name.split(".")
    return int(parts[parts.index("layers") + 1])


def _checksum(buf, n, k):
    import torch

    g = torch.Generator(device="cpu").manual_seed(1234)
    w = torch.randint(1, 1 << 20, (k,), generator=g, dtype=torch.int64).to(buf.device)
    return (buf[:n, :k].to(torch.int64) * w).sum(1)


def _capture(layer: int, buf, top_k: int):
    import numpy as np
    import torch

    pos = S.positions
    if pos is None:
        return
    _refresh_ctl(pos.device)
    if S.req is None:
        return
    n = pos.shape[0]
    p = pos.to(torch.int64)
    ok = p < S.want_len
    m = torch.zeros_like(ok)
    m[ok] = S.want[p[ok]]
    rows = torch.nonzero(m).squeeze(1)
    if rows.numel() == 0:
        return
    idx = torch.sort(buf[:n][rows, :top_k], dim=1).values.cpu().numpy()
    out = os.path.join(_DIR, S.req, f"L{layer:02d}_{S.seq:05d}.npz")
    np.savez(out, pos=p[rows].to(torch.int32).cpu().numpy(), idx=idx.astype(np.int32))
    S.seq += 1


def _vlog(msg: dict):
    if S.val_log is None:
        S.val_log = open(os.path.join(_DIR, f"validate_rank{_rank()}.jsonl"), "a")
    S.val_log.write(json.dumps(msg) + "\n")
    S.val_log.flush()


def _patch(mod):
    Attn = mod.DeepseekV32Attention
    orig_forward = Attn.forward
    orig_sai = mod.sparse_attn_indexer
    validate = os.environ.get("TOPK_VALIDATE") == "1"

    def sai(*args, **kwargs):
        res = orig_sai(*args, **kwargs)
        prefix = args[1]
        buf = args[13] if len(args) > 13 else kwargs["topk_indices_buffer"]
        top_k = args[9] if len(args) > 9 else kwargs["topk_tokens"]
        layer = _layer_of(prefix)
        if _rank() == 0:
            _capture(layer, buf, top_k)
            if validate and S.positions is not None:
                S.leader_sum = {"layer": layer, "sum": _checksum(buf, S.positions.shape[0], top_k), "k": top_k}
        return res

    def forward(self, positions, hidden_states):
        S.positions = positions
        layer = _layer_of(self.layer_name)
        has_idx = self.indexer is not None and not self.skip_topk
        if validate and _rank() == 0 and not has_idx and S.leader_sum:
            n = positions.shape[0]
            s = _checksum(self.topk_indices_buffer, n, S.leader_sum["k"])
            eq = int((s == S.leader_sum["sum"][:n]).sum())
            _vlog({"req": S.req, "layer": layer, "leader": S.leader_sum["layer"], "rows": n, "equal_rows": eq, "phase": "shared_start"})
        out = orig_forward(self, positions, hidden_states)
        if validate and _rank() == 0 and has_idx and S.leader_sum and S.leader_sum["layer"] == layer:
            n = positions.shape[0]
            s = _checksum(self.topk_indices_buffer, n, S.leader_sum["k"])
            eq = int((s == S.leader_sum["sum"]).sum())
            _vlog({"req": S.req, "layer": layer, "rows": n, "equal_rows": eq, "phase": "leader_end"})
        return out

    mod.sparse_attn_indexer = sai
    Attn.forward = forward
    print(f"[topk-capture] patched {_TARGET} (pid {os.getpid()})", file=sys.stderr, flush=True)


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name != _TARGET:
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec(name)
        sys.meta_path.insert(0, self)
        if spec is None or spec.loader is None:
            return spec
        loader = spec.loader
        orig_exec = loader.exec_module

        def exec_module(module):
            orig_exec(module)
            _patch(module)

        loader.exec_module = exec_module
        return spec


if _DIR:
    sys.meta_path.insert(0, _Finder())
