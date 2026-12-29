"""Offline HiSparse buffer replay over captured DSA top-k selections (CPU).

For each captured transcript and each indexer ("leader") layer, the decode
rounds (assistant spans) are replayed as decode steps of width w: a step
queries w consecutive positions [t, t+w) and needs the union U of their
top-k selections. The per-request device buffer of B latent slots per layer
is simulated; a selected position not in the buffer is a miss (one
host->device row copy for this layer). Replacement: the ring of our
`host_row_cache_admit` kernel (profiling/runners/attention/host_row_cache_vendor):
a hand moves forward over the slots, skips those holding a row this step
selected, and takes the others for the missing rows. A hit does not protect a
row in later steps, so this is first in, first out, and misses more than LRU.

What the step sees:
* keys at positions >= t (the step's own rows, written this step) are on the
  GPU and never miss;
* everything older, including tokens decoded earlier in the same round, goes
  through the buffer (no extra "resident recent pages" credit; that credit
  is the --resident-tail variant);
* a request whose context fits the buffer (ctx <= B) takes the no-miss fast
  path, as in the simulator and in vLLM.

Round start (each round is a new request in AgentX):
  cold   empty buffer (vLLM: a new request gets fresh hot state);
  warm   buffer pre-filled with the B most recent context positions;
  carry  the buffer as the previous round left it (a session-sticky buffer).

IndexShare layers reuse their leader's selection and, in vLLM, the leader's
residency state; their misses equal the leader's and are known one layer (or
more) ahead, i.e. prefetchable. Layer weights: layers 0 and 1 stand alone,
every other leader serves itself plus 3 followers (78 layers).

Output: <out>/<name>.npz with, per config key "B{B}_w{w}_{init}[_s{stride}]":
step arrays `ctx` (int32, context length at the step = t), `round`,
`union` [steps, n_leaders], `miss` [steps, n_leaders].
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

LEADERS = [0, 1, 2] + list(range(6, 78, 4))


def leader_weights(num_layers: int = 78) -> np.ndarray:
    w = []
    for i, l in enumerate(LEADERS):
        nxt = LEADERS[i + 1] if i + 1 < len(LEADERS) else num_layers
        w.append(nxt - l)
    assert sum(w) == num_layers
    return np.asarray(w)


def load_layer(cdir: Path, layer: int):
    files = sorted(cdir.glob(f"L{layer:02d}_*.npz"))
    pos, idx = [], []
    for f in files:
        z = np.load(f)
        pos.append(z["pos"])
        idx.append(z["idx"])
    pos = np.concatenate(pos)
    idx = np.concatenate(idx)
    order = np.argsort(pos, kind="stable")
    pos, idx = pos[order], idx[order]
    # A position captured twice (should not happen) keeps the first copy.
    keep = np.ones(len(pos), bool)
    keep[1:] = pos[1:] != pos[:-1]
    return pos[keep], idx[keep]


class Ring:
    """The admission kernel's buffer: slots in a ring, rows replaced in the order they came in."""

    def __init__(self, slots: int, positions: int):
        self.slots = slots
        self.hand = 0
        self.slot_of = np.full(positions, -1, dtype=np.int32)
        self.row_in = np.full(slots, -1, dtype=np.int32)
        self.selected_at = np.full(slots, -1, dtype=np.int32)

    def preload(self, positions: np.ndarray):
        """Fill an empty buffer with the last `slots` of `positions`, the oldest first."""
        positions = positions[-self.slots :]
        self.slot_of[positions] = np.arange(len(positions))
        self.row_in[: len(positions)] = positions
        self.hand = len(positions) % self.slots

    def access(self, selected: np.ndarray, step: int) -> int:
        """Admit one step's distinct selections; returns how many were missing."""
        slot = self.slot_of[selected]
        self.selected_at[slot[slot >= 0]] = step
        missing = selected[slot < 0]
        if len(selected) > self.slots:
            raise RuntimeError(f"buffer {self.slots} smaller than one step's union {len(selected)}")
        admitted = 0
        while admitted < len(missing):
            left = len(missing) - admitted
            window = (self.hand + np.arange(min(self.slots, max(512, 2 * left)))) % self.slots
            free = window[self.selected_at[window] != step][:left]
            replaced = self.row_in[free]
            self.slot_of[replaced[replaced >= 0]] = -1
            rows = missing[admitted : admitted + len(free)]
            self.row_in[free] = rows
            self.slot_of[rows] = free
            self.selected_at[free] = step
            admitted += len(free)
            last = free[-1] if admitted == len(missing) else window[-1]
            self.hand = int(last + 1) % self.slots
        return len(missing)


def step_unions(pos, idx, rounds, w, stride, resident_tail):
    """Per decode step: (round, t, union of the step's selections), computed
    once per layer / width / stride and shared by every buffer and init."""
    lookup = np.full(int(pos.max()) + 2 if len(pos) else 1, -1, dtype=np.int64)
    lookup[pos] = np.arange(len(pos))
    steps = []
    for r, (a, b) in enumerate(rounds):
        for t in range(a, b, stride):
            q = np.arange(t, min(t + w, b))
            q = q[q < len(lookup)]
            rows = lookup[q]
            rows = rows[rows >= 0]
            if len(rows) == 0:
                steps.append((r, t, None))
                continue
            sel = idx[rows]
            limit = t - resident_tail
            if len(rows) == 1:
                u = sel[0]
                u = u[(u >= 0) & (u < limit)]  # rows are stored sorted and unique
            else:
                u = sel.ravel()
                u = np.unique(u[(u >= 0) & (u < limit)])
            steps.append((r, t, u))
    return steps


def replay_steps(steps, rounds, B, init, length):
    """Return (ctx, round, union, miss) arrays for one leader layer."""
    ring = None
    out_ctx, out_round, out_u, out_m = [], [], [], []
    step = 0
    cur = -1
    for r, t, u in steps:
        if r != cur:
            cur = r
            if init != "carry" or ring is None:
                ring = Ring(B, length + 8)
                if init == "warm":
                    a = rounds[r][0]
                    ring.preload(np.arange(max(0, a - B), a))
        if u is not None:
            if t <= B:
                miss = 0
                if init == "carry":
                    ring.access(u, step)
            else:
                miss = ring.access(u, step)
            out_ctx.append(t)
            out_round.append(r)
            out_u.append(len(u))
            out_m.append(miss)
        step += 1
    return (
        np.asarray(out_ctx, np.int32),
        np.asarray(out_round, np.int32),
        np.asarray(out_u, np.int32),
        np.asarray(out_m, np.int32),
    )


def config_key(B, w, init, stride, tail):
    return f"B{B}_w{w}_{init}" + (f"_s{stride}" if stride != w else "") + (f"_t{tail}" if tail else "")


def run_layer(job):
    """All configs for one (transcript, leader layer)."""
    name, layer, cap_root, tr_root, configs = job
    meta = json.loads((Path(tr_root) / name / "meta.json").read_text())
    rounds = [(max(s - 1, 0), e - 1) for s, e in meta["assistant_spans"]]
    pos, idx = load_layer(Path(cap_root) / name, layer)
    cache = {}
    res = {}
    for B, w, init, stride, tail in configs:
        if (w, stride, tail) not in cache:
            cache[(w, stride, tail)] = step_unions(pos, idx, rounds, w, stride, tail)
        res[config_key(B, w, init, stride, tail)] = replay_steps(cache[(w, stride, tail)], rounds, B, init, meta["length"])
    return name, layer, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--captures", required=True, help="<work>/captures")
    ap.add_argument("--transcripts", required=True, help="<work>/transcripts")
    ap.add_argument("--out", required=True, help="<work>/replay")
    ap.add_argument("--buffers", type=int, nargs="+", default=[16384, 24576, 32768, 49152, 65536, 98304])
    # width:stride -- stride = tokens committed per verify step. 1, 1.75, 2.64
    # and 3.52 tokens/step are the expected accepted + 1 at k = 0/1/3/7 under
    # the AgentX trace's DFlash2 per-position acceptance
    # [0.754, 0.689, 0.703, 0.762, 0.822, 0.864, 0.909], rounded.
    ap.add_argument("--widths", nargs="+", default=["1:1", "2:2", "4:3", "8:4"])
    ap.add_argument("--inits", nargs="+", default=["cold", "warm", "carry"])
    ap.add_argument("--extra", nargs="*", default=[],
                    help="further configs, B:w:init:stride:resident_tail, e.g. 49152:8:cold:4:256")
    ap.add_argument("--jobs", type=int, default=64)
    ap.add_argument("--only", nargs="*")
    args = ap.parse_args()
    ws = [tuple(int(x) for x in w.split(":")) for w in args.widths]
    configs = [(B, w, i, s, 0) for B in args.buffers for w, s in ws for i in args.inits]
    configs += [tuple(int(x) if x.isdigit() else x for x in e.split(":")) for e in args.extra]
    Path(args.out).mkdir(parents=True, exist_ok=True)
    names = args.only or sorted(p.name for p in Path(args.captures).iterdir() if (p / "DONE").exists())
    names = [n for n in names if not (Path(args.out) / f"{n}.npz").exists()]
    jobs = [(n, l, args.captures, args.transcripts, configs) for n in names for l in LEADERS]
    pending: dict = {n: {} for n in names}
    with ProcessPoolExecutor(args.jobs) as ex:
        for name, layer, res in ex.map(run_layer, jobs, chunksize=1):
            pending[name][layer] = res
            if len(pending[name]) < len(LEADERS):
                continue
            per = pending.pop(name)
            out = {}
            for key in per[LEADERS[0]]:
                out[f"{key}/ctx"] = per[LEADERS[0]][key][0]
                out[f"{key}/round"] = per[LEADERS[0]][key][1]
                out[f"{key}/union"] = np.stack([per[l][key][2] for l in LEADERS], 1)
                out[f"{key}/miss"] = np.stack([per[l][key][3] for l in LEADERS], 1)
            dst = Path(args.out) / f"{name}.npz"
            tmp = dst.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, **out)
            os.replace(tmp, dst)
            print(name, "ok", flush=True)


if __name__ == "__main__":
    main()
