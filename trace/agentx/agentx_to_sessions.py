"""Stage 2 of the AgentX -> ServingStudio Sim conversion: a closed-loop session-execution-v2 trace with the
`dependency` tag (spawn / join / replay-barrier edges), replaying the `agentx` scenario of agentx-harness the way
our release benchmark ran it (pp-impl/lanes/release/benchmarks/agentx.py).

    uv run python trace/agentx/agentx_to_sessions.py <graph.json.gz> <traces.jsonl> <out.csv> \
        --concurrency 128 --mode prefill-only [--warmup-per-lane 10] [--seed 20260707] [--accept-rate JSON]

<graph.json.gz> is stage 1 (`aiperf_graph.py`, AIPerf's own conversation graph of the corpus); <traces.jsonl> is the
same corpus file (hash ids, input/output lengths). Writes <out.csv>, <out>.requests.csv (one row per request: lane,
tree, phase, source identity; the run's measurement window is read from it) and <out>.manifest.json.

Run in the Sim with `input_file_format: text-generation-session-execution-v2`, `input_file_tags: [dependency]` (plus
`speculative` when --accept-rate is given), `arrival_mode: saturated`, `max_concurrency: <concurrency>`: every row has
arrival 0, a lane is one session *tree*, and a tree's slot frees when its whole tree drains, so the next tree in file
order takes the lane (AgentX's recycle from the sequential sampler).

How each replay rule maps (AIPerf code read: aiperf/dataset/loader/weka_trace.py, timing/trajectory_source.py,
timing/strategies/agentic_replay.py, timing/branch_orchestrator.py, timing/replay_dependencies.py):

- Corpus, 256k drop, conversation split: stage 1 is AIPerf's loader, so roots, subagent chains, flattened-agent
  chains, SPAWN branches and joins are AIPerf's.
- Lanes: lane i takes root `roots[i % len(roots)]` (SequentialSampler over the roots in dataset order) and a wall-clock
  t* = Uniform(lo, hi) from numpy default_rng(sha256(f"{seed}:{root}:{i}")[:8]) over [start_min, start_max] of the
  tree's recorded span (TrajectorySource._build_timestamped_trajectory; the agentx scenario's 0.25-0.75).
- Snapshot at t*: which streams are live, which branches are already spawned, which joins are pending
  (TrajectorySource._snapshot_for). Every live stream that had started before t* replays its last request before t*
  as a full-history warm-up request (prefix 0, the whole prompt computed: ConversationState.warmup_turn_index).
- Recycle: when a tree drains its lane takes the next root in sampler order, from turn 0 (--recycles trees appended
  after the lanes' snapshot trees).
- Delays: each turn's AIPerf delay is end-to-start (t_k - t_{k-1} - api_{k-1}); here it is the previous row's
  tool_wait_after_ms. A spawned child starts its recorded offset (child turn-0 t - branch start) after the spawning
  turn completes (BranchOrchestrator._child_dispatch_offset_ms). A join turn waits for its own delay and for the last
  round of every child of the branch (two-condition join: `depends_on`). Cross-stream replay barriers
  (Turn.replay_predecessors) are `depends_on` too; predecessors completed before t* are dropped
  (ReplayBarrierCoordinator.seed_completed_prefixes).
- Idle caps (APPROXIMATED): AIPerf caps a tree's idle time at 300 s only while nothing of that tree is in flight
  (trace_idle_gap_cap_seconds) and global idle time at 10 s only while nothing at all is in flight
  (system_idle_gap_cap_seconds). A trace row cannot see runtime in-flight state, so every wait (tool wait and spawn
  offset) is capped at --tree-idle-cap-s; the global 10 s cap is not modeled (at c >= 64 something is nearly always
  in flight).
- Accelerated warm-up (APPROXIMATED): AIPerf sends --warmup-per-lane more requests per lane with recorded delays
  removed and max_tokens 1, then hands over to profiling at one global barrier. Here the first --warmup-per-lane
  requests of each snapshot lane after its warm-up primers (in recorded-time order) get a zero incoming wait and one
  output token; there is no global barrier.
- Prompt and prefix: input = recorded `in` (AIPerf synthesizes exactly the trace's tokens). prefix_len = the 64-token
  hash blocks this request shares as a leading prefix with the same stream's previous request, capped at that request's
  realized context (its prompt + the output tokens it generated); a stream's first replayed request has prefix 0.
  Sharing across streams (a subagent's turn 0 reusing its parent's prefix, AIPerf's hash_id_scope=local) cannot be
  declared by prefix_len (round 0 has no previous context). With --cross-stream-prefix (default) every stream head
  but the tree's first row instead names, in the Sim-only columns `prefix_from` / `prefix_from_len`, the earlier
  request of the same tree whose prompt shares the longest leading block prefix with it (hash_ids, 64-token blocks,
  matched by (position, id): ids are chained within a root trace), among the requests that must have completed
  before the head is released (its spawner, the spawner's earlier rounds, everything they wait on via spawned_by /
  depends_on, transitively); ties go to the latest such request. prefix_from_len is capped at both prompts. The row
  itself is unchanged (prefix_len 0, input_len = the whole prompt), so dropping the two columns gives exactly the
  trace --no-cross-stream-prefix writes. With --cross-stream-breaks (default) a later round whose best such source
  shares more than its own prefix_len (a "prefix break") names it too; its prefix_len/input_len stay as they are. --global-prefix-tokens N (default 0) additionally lets each tree's first
  row share min(N, prompt) tokens with the previous tree's first row: a system prompt common to every root trace,
  which the local hash scope cannot show (an assumption, off by default). A cache-bust marker per replay means no
  reuse between replays of one trace; here every replay is its own sessions, so none exists either.
- Output: prefill-only = 1 token per request (`max_completion_tokens:1`, as the release runs); full = the recorded
  `out` (at least 1), which ignore_eos makes the exact output length. Warm-up requests (primers and the accelerated
  substage) ask for 1 token in both modes, as AIPerf's warm-up does.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

BLOCK = 64


def _seed(base: int, root: str, lane: int) -> int:
    return int.from_bytes(hashlib.sha256(f"{base}:{root}:{lane}".encode()).digest()[:8], "big")


def _lcp(a: list[int], b: list[int]) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


@dataclass
class Row:
    sid: str
    k: int
    conv: str
    turn: int
    prefix: int
    inp: int
    out: int
    wait: float = 0.0
    spawned_by: str = ""
    spawn_wait: float | None = None
    depends_on: list[str] = field(default_factory=list)
    phase: str = "profiling"
    kind: str = ""
    prefix_from: str = ""      # cross-stream source request id ("" = none)
    prefix_from_len: int = 0   # leading prompt tokens shared with that source's prompt

    @property
    def rid(self) -> str:
        return f"session_{self.sid}_round_{self.k:06d}"


class Corpus:
    def __init__(self, graph: dict, traces_path: Path):
        self.convs = {c["session_id"]: c for c in graph["conversations"]}
        self.roots = graph["roots"]
        self.children: dict[str, list[str]] = {}
        for c in graph["conversations"]:
            if not c["is_root"]:
                self.children.setdefault(c["parent"], []).append(c["session_id"])
        self.traces: dict[str, dict] = {}
        with open(traces_path) as f:
            for line in f:
                if line.strip():
                    t = json.loads(line)
                    self.traces[t["id"]] = t

    def request(self, conv: str, turn: int) -> dict:
        t = self.convs[conv]["turns"][turn]
        root = self.convs[conv]["parent"] or conv
        req = self.traces[root]["requests"][t["outer"]]
        return req["requests"][t["inner"]] if t["inner"] is not None else req


class Converter:
    def __init__(self, corpus: Corpus, a):
        self.c = corpus
        self.a = a
        self.rows: list[Row] = []
        self.meta: list[dict] = []
        self.stats = {"cross_stream_prefix_tokens_lost": 0, "waits_capped": 0, "trees": 0,
                      "snapshot_trees": 0, "rootless_snapshot_trees": 0}
        if a.cross_stream_prefix:
            self.stats.update({"cross_stream_heads": 0, "cross_stream_prefix_rows": 0,
                               "cross_stream_prefix_tokens": 0,
                               # the subset the lost count covers (non-root streams starting at turn 0)
                               "cross_stream_prefix_tokens_turn0": 0,
                               "cross_stream_head_fresh_before": 0,
                               "cross_stream_break_rows": 0, "cross_stream_break_tokens": 0})
        if a.global_prefix_tokens:
            self.stats.update({"global_prefix_rows": 0, "global_prefix_tokens": 0})
        self.prev_tree_head: Row | None = None
        self.cross_cache: dict[str, dict] = {}
        self._stream_memo: dict = {}

    # --- one stream (a conversation) as one session -------------------------------------------------------------
    def _emit_stream(self, tree: int, lane: int, conv: str, first_turn: int, primer: bool) -> list[Row]:
        """Rows for turns first_turn.. of `conv`; with `primer`, first_turn is the warm-up (last turn before t*).

        Memoized on (conv, first_turn, primer): recycled trees replay the same ~2k roots many times, and the per-turn
        prefix (a Python longest-common-prefix over block-hash lists) dominated generation. A hit rebuilds the Rows
        with this tree's session id and replays the wait-cap count, so output and manifest are unchanged."""
        sid = f"{tree}_{conv.split('::', 1)[1].replace(':', '.') if '::' in conv else 'root'}"
        key = (conv, first_turn, primer)
        hit = self._stream_memo.get(key)
        if hit is None:
            capped0 = self.stats["waits_capped"]
            rows = self._emit_stream_uncached(sid, conv, first_turn, primer)
            hit = ([(r.k, r.turn, r.prefix, r.inp, r.out, r.wait, r.phase, r.kind) for r in rows],
                   self.stats["waits_capped"] - capped0)
            self._stream_memo[key] = hit
            return rows
        self.stats["waits_capped"] += hit[1]
        return [Row(sid=sid, k=k, conv=conv, turn=t, prefix=pf, inp=i, out=o, wait=w, phase=ph, kind=kd)
                for k, t, pf, i, o, w, ph, kd in hit[0]]

    def _emit_stream_uncached(self, sid: str, conv: str, first_turn: int, primer: bool) -> list[Row]:
        turns = self.c.convs[conv]["turns"]
        rows: list[Row] = []
        prev_req = None
        prev_out = 0
        for k, ti in enumerate(range(first_turn, len(turns))):
            req = self.c.request(conv, ti)
            n_in = req["in"]
            is_primer = primer and k == 0
            # warm-up primers ask for one token in every mode (agentic_replay._WARMUP_MAX_TOKENS)
            out = 1 if (self.a.mode == "prefill-only" or is_primer) else max(int(req["out"]), 1)
            if prev_req is None:
                prefix = 0   # a stream's first replayed request computes its whole prompt
            else:
                held = prev_req["in"] + prev_out
                prefix = min(_lcp(req["hash_ids"], prev_req["hash_ids"]) * BLOCK, n_in, held)
            rows.append(Row(sid=sid, k=k, conv=conv, turn=ti, prefix=prefix, inp=n_in - prefix, out=out,
                            phase="warmup" if (primer and k == 0) else "profiling", kind=turns[ti]["kind"]))
            prev_req, prev_out = req, out
        # waits: row k's tool_wait = delay of the next turn (end-to-start), capped
        for k in range(len(rows) - 1):
            d = turns[rows[k + 1].turn]["delay_ms"] or 0.0
            rows[k].wait = self._cap(d)
        return rows

    def _cap(self, ms: float) -> float:
        cap = self.a.tree_idle_cap_s * 1000.0
        if ms > cap:
            self.stats["waits_capped"] += 1
            return cap
        return max(ms, 0.0)

    # --- one tree (a root trace replayed on a lane) --------------------------------------------------------------
    def tree(self, tree: int, lane: int, root: str, t_star: float | None) -> None:
        c = self.c
        rconv = c.convs[root]
        rturns = rconv["turns"]
        spawn_turn: dict[str, int] = {}
        join_turn: dict[str, int] = {}
        for i, t in enumerate(rturns):
            for b in t["branch_ids"]:
                spawn_turn.setdefault(b, i)
            for b in t["joins"]:
                join_turn.setdefault(b, i)

        def next_at(conv: str, ts: float) -> int | None:
            for i, t in enumerate(c.convs[conv]["turns"]):
                if t["t_ms"] is not None and t["t_ms"] >= ts:
                    return i
            return None

        streams: dict[str, tuple[int, bool]] = {}      # conv -> (first emitted turn, primer?)
        offsets: dict[str, float] = {}                 # snapshot children not started at t*: offset from t*
        live_branches = []                             # (branch, children) spawned during replay
        if t_star is None:
            streams[root] = (0, False)
            live_branches = [(b, b["children"]) for b in rconv["branches"]]
        else:
            root_next = next_at(root, t_star)
            for b in rconv["branches"]:
                start = b["start_ms"]
                if start is None:
                    firsts = [c.convs[ch]["turns"][0]["t_ms"] for ch in b["children"]]
                    start = min(x for x in firsts if x is not None) if any(x is not None for x in firsts) else None
                si = spawn_turn.get(b["branch_id"])
                if start is not None and t_star < start:
                    spawn_ts = rturns[si]["t_ms"] if si is not None else None
                    not_done = si is None or spawn_ts is None or t_star < spawn_ts or (
                        root_next is not None and root_next <= si)
                    if not_done:
                        live_branches.append((b, b["children"]))
                        continue
                for ch in b["children"]:
                    nxt = next_at(ch, t_star)
                    if nxt is None:
                        continue
                    if b["start_ms"] is None and t_star < (c.convs[ch]["turns"][0]["t_ms"] or 0):
                        continue
                    if nxt > 0:
                        streams[ch] = (nxt - 1, True)
                    else:
                        streams[ch] = (0, False)
                        offsets[ch] = max(0.0, c.convs[ch]["turns"][0]["t_ms"] - t_star)
            if root_next is not None:
                streams[root] = (root_next - 1, True) if root_next > 0 else (0, False)
            if not streams:
                return
        # emit: root (or the first primer stream) first, so every spawn names an earlier row
        order = ([root] if root in streams else []) + [s for s in streams if s != root]
        # a lane with no root stream left: its first primer stream heads the tree
        head_conv = order[0]
        if head_conv != root:
            self.stats["rootless_snapshot_trees"] += 1
        emitted: dict[str, list[Row]] = {}
        for conv in order:
            first, primer = streams[conv]
            emitted[conv] = self._emit_stream(tree, lane, conv, first, primer)
        head_row = emitted[head_conv][0]
        for conv in order[1:]:
            r0 = emitted[conv][0]
            r0.spawned_by = head_row.rid
            r0.spawn_wait = self._cap(offsets.get(conv, 0.0))
        # children spawned during replay
        child_rows: dict[str, list[Row]] = {}
        for b, children in live_branches:
            si = spawn_turn.get(b["branch_id"])
            if si is None or root not in emitted:
                continue
            spawner = next((r for r in emitted[root] if r.turn == si), None)
            if spawner is None:
                continue
            start = b["start_ms"]
            if start is None:
                start = min(c.convs[ch]["turns"][0]["t_ms"] for ch in children)
            for ch in children:
                rows = self._emit_stream(tree, lane, ch, 0, False)
                rows[0].spawned_by = spawner.rid
                rows[0].spawn_wait = self._cap(max(0.0, c.convs[ch]["turns"][0]["t_ms"] - start))
                child_rows[ch] = rows
        emitted.update(child_rows)
        # joins: the join turn waits for the last round of each child of the branch that is replayed
        by_turn = {(r.conv, r.turn): r for rows in emitted.values() for r in rows}
        for b in rconv["branches"]:
            ji = join_turn.get(b["branch_id"])
            if ji is None or b["is_background"]:
                continue
            target = by_turn.get((root, ji))
            if target is None or target.phase == "warmup":
                continue
            for ch in b["children"]:
                if ch in emitted:
                    target.depends_on.append(emitted[ch][-1].rid)
        # replay barriers (recorded cross-stream predecessors), dropping history (< the stream's resume turn)
        for rows in emitted.values():
            for r in rows:
                if r.phase == "warmup":
                    continue
                for pconv, pturn in c.convs[r.conv]["turns"][r.turn]["preds"]:
                    p = by_turn.get((pconv, pturn))
                    if p is None or p.phase == "warmup":
                        continue          # completed before t* (or not part of this replay)
                    if p.rid not in r.depends_on:
                        r.depends_on.append(p.rid)
                # a spawned head is released by its spawn; a top-level head cannot carry depends_on
                if r.k == 0 and not r.spawned_by and r.depends_on:
                    r.depends_on = []
        # accelerated warm-up: the first W profiling-eligible requests of a snapshot lane lose their incoming wait
        if t_star is not None and self.a.warmup_per_lane > 0:
            cand = sorted((r for rows in emitted.values() for r in rows if r.phase == "profiling"),
                          key=lambda r: (c.convs[r.conv]["turns"][r.turn]["t_ms"] or 0.0, r.rid))
            prev_of = {(r.sid, r.k): r for rows in emitted.values() for r in rows}
            for r in cand[: self.a.warmup_per_lane]:
                r.phase = "warmup"
                if r.k > 0:
                    prev_of[(r.sid, r.k - 1)].wait = 0.0
                elif r.spawn_wait is not None:
                    r.spawn_wait = 0.0
                # the accelerated substage asks for one token too (credit_issuer.set_max_tokens_override(
                # _WARMUP_MAX_TOKENS)); the next request's cached prefix then ends at this prompt + 1 token
                if r.out > 1:
                    r.out = 1
                    nxt = prev_of.get((r.sid, r.k + 1))
                    if nxt is not None and nxt.prefix > r.prefix + r.inp + 1:
                        n_in = nxt.prefix + nxt.inp
                        nxt.prefix = r.prefix + r.inp + 1
                        nxt.inp = n_in - nxt.prefix
        # cross-stream prefix the Sim cannot declare: blocks of each stream's first replayed request that appear
        # in earlier requests of the trace
        for conv, rows in emitted.items():
            r0 = rows[0]
            if self.c.convs[conv]["is_root"] or r0.turn != 0:
                continue      # a root's turn 0 has no earlier request; a primer recomputes history by design
            t = self.c.convs[conv]["turns"][r0.turn]
            self.stats["cross_stream_prefix_tokens_lost"] += min((t["hit_blocks"] or 0) * BLOCK,
                                                                 self.c.request(conv, r0.turn)["in"])
        ordered = [emitted[head_conv]] + [emitted[s] for s in emitted if s != head_conv]
        if self.a.cross_stream_prefix:
            self._cross_stream_sources([r for rows in ordered for r in rows], root if t_star is None else None)
        if self.a.global_prefix_tokens:
            first = ordered[0][0]
            prev = self.prev_tree_head
            if prev is not None:
                n = min(self.a.global_prefix_tokens, first.inp, prev.prefix + prev.inp)
                if n > 0:
                    first.prefix_from, first.prefix_from_len = prev.rid, n
                    self.stats["global_prefix_rows"] += 1
                    self.stats["global_prefix_tokens"] += n
            self.prev_tree_head = first
        for rows in ordered:
            for r in rows:
                self.rows.append(r)
                self.meta.append({"request_id": r.rid, "lane": lane, "tree": tree, "root": root,
                                  "snapshot": t_star is not None, "phase": r.phase, "conversation_id": r.conv,
                                  "turn_index": r.turn, "kind": r.kind})
        self.stats["trees"] += 1
        self.stats["snapshot_trees"] += t_star is not None

    def _cross_stream_sources(self, rows: list[Row], root: str | None) -> None:
        """Give every stream head but the tree's first row its best earlier source (module docs). A recycled
        tree (`root` given) replays its root identically every time, so its choices are cached per root."""
        by_turn = {(r.conv, r.turn): r for r in rows}
        choice = self.cross_cache.get(root) if root is not None else None
        if choice is None:
            choice = self._choose_sources(rows)
            if root is not None:
                self.cross_cache[root] = choice
        for r in rows:
            head = r.k == 0 and bool(r.spawned_by)
            if head:
                self.stats["cross_stream_heads"] += 1
                self.stats["cross_stream_head_fresh_before"] += r.inp
            got = choice.get((r.conv, r.turn))
            if got is None:
                continue
            src, n = got
            r.prefix_from, r.prefix_from_len = by_turn[src].rid, n
            if head:
                self.stats["cross_stream_prefix_rows"] += 1
                self.stats["cross_stream_prefix_tokens"] += n
                if r.turn == 0 and not self.c.convs[r.conv]["is_root"]:
                    self.stats["cross_stream_prefix_tokens_turn0"] += n
            else:   # a prefix break: what it adds past its own prefix
                self.stats["cross_stream_break_rows"] += 1
                self.stats["cross_stream_break_tokens"] += n - r.prefix

    def _choose_sources(self, rows: list[Row]) -> dict[tuple[str, int], tuple[tuple[str, int], int]]:
        """(conv, turn) of each stream head -> ((conv, turn) of its source, shared tokens)."""
        pos = {r.rid: i for i, r in enumerate(rows)}
        heads = [i for i, r in enumerate(rows)
                 if (r.k == 0 and r.spawned_by) or (r.k > 0 and self.a.cross_stream_breaks)]
        if not heads:
            return {}
        hashes = [self.c.request(r.conv, r.turn)["hash_ids"] or [] for r in rows]

        def preds(i: int) -> list[int]:
            r = rows[i]
            p = [pos[x] for x in r.depends_on if x in pos]
            if r.k > 0:
                p.append(i - 1)          # a stream's rows are contiguous
            elif r.spawned_by in pos:
                p.append(pos[r.spawned_by])
            return p

        # ancestors (rows that complete before row i is released) as bitsets
        anc: list[int | None] = [None] * len(rows)
        for start in range(len(rows)):
            stack = [start]
            while stack:
                i = stack[-1]
                if anc[i] is not None:
                    stack.pop()
                    continue
                todo = [p for p in preds(i) if anc[p] is None]
                if todo:
                    stack.extend(todo)
                    continue
                m = 0
                for p in preds(i):
                    m |= anc[p] | (1 << p)
                anc[i] = m
                stack.pop()
        # (position, id) -> bitset of rows holding it, up to the longest head prompt
        depth = max(len(hashes[i]) for i in heads)
        index: dict[tuple[int, int], int] = {}
        for j, h in enumerate(hashes):
            bit = 1 << j
            for k, x in enumerate(h[:depth]):
                index[(k, x)] = index.get((k, x), 0) | bit
        own: dict[str, int] = {}             # a session's rows (never its own source)
        for j, r in enumerate(rows):
            own[r.sid] = own.get(r.sid, 0) | (1 << j)
        out = {}
        for i in heads:
            done, h = anc[i] & ~own[rows[i].sid], hashes[i]

            def sharers(k: int) -> int:   # completed rows sharing the first k blocks (chained ids)
                return index.get((k - 1, h[k - 1]), 0) & done

            lo, hi = 0, len(h)
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if sharers(mid):
                    lo = mid
                else:
                    hi = mid - 1
            if lo == 0:
                continue
            src = sharers(lo).bit_length() - 1           # ties: the latest such row
            assert _lcp(h, hashes[src]) >= lo
            r, s = rows[i], rows[src]
            n = min(lo * BLOCK, r.prefix + r.inp, s.prefix + s.inp)
            if n > r.prefix:                 # a later round: only past what its own context shares
                out[(r.conv, r.turn)] = ((s.conv, s.turn), n)
        return out

    def run(self) -> None:
        roots = self.c.roots
        tree = 0
        for lane in range(self.a.concurrency):
            root = roots[lane % len(roots)]
            span = [t["t_ms"] for cid in [root] + self.c.children.get(root, [])
                    for t in self.c.convs[cid]["turns"] if t["t_ms"] is not None]
            lo_t, hi_t = min(span), max(span)
            lo = lo_t + self.a.start_min * (hi_t - lo_t)
            hi = lo_t + self.a.start_max * (hi_t - lo_t)
            rng = np.random.default_rng(_seed(self.a.seed, root, lane))
            t_star = float(lo if hi <= lo else rng.uniform(lo, hi))
            self.tree(tree, lane, root, t_star)
            tree += 1
        for j in range(self.a.recycles):
            root = roots[(self.a.concurrency + j) % len(roots)]
            self.tree(tree, -1, root, None)
            tree += 1


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("graph", type=Path)
    ap.add_argument("traces", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--concurrency", type=int, required=True)
    ap.add_argument("--mode", choices=("prefill-only", "full"), required=True)
    ap.add_argument("--seed", type=int, default=20260707, help="the release runs' --random-seed")
    ap.add_argument("--start-min", type=float, default=0.25)
    ap.add_argument("--start-max", type=float, default=0.75)
    ap.add_argument("--warmup-per-lane", type=int, default=10, help="release runs: 10 at c<=128, 1 at c>=256")
    ap.add_argument("--tree-idle-cap-s", type=float, default=300.0)
    ap.add_argument("--recycles", type=int, default=393, help="recycled trees appended after the lanes")
    ap.add_argument("--accept-rate", help="add the speculative tag's accept_rate column with this value")
    ap.add_argument("--cross-stream-prefix", action=argparse.BooleanOptionalAction, default=True,
                    help="declare stream heads' prefix shared with earlier streams (prefix_from/prefix_from_len)")
    ap.add_argument("--cross-stream-breaks", action=argparse.BooleanOptionalAction, default=True,
                    help="with --cross-stream-prefix, also declare later rounds that share more with an earlier "
                         "stream than with their own previous request (prefix breaks)")
    ap.add_argument("--global-prefix-tokens", type=int, default=0,
                    help="assumed system prompt shared by every root trace's first row (0 = off)")
    a = ap.parse_args()

    graph = json.load(gzip.open(a.graph))
    conv = Converter(Corpus(graph, a.traces), a)
    conv.run()

    cols = ["request_id", "session_id", "round_idx", "arrival_time_ms", "prefix_len", "input_len", "output_len",
            "tool_wait_after_ms", "spawned_by", "spawn_wait_ms", "depends_on"]
    if a.accept_rate:
        cols.append("accept_rate")
    xcols = a.cross_stream_prefix or a.global_prefix_tokens > 0
    if xcols:
        cols += ["prefix_from", "prefix_from_len"]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in conv.rows:
            row = [r.rid, r.sid, r.k, "0.000000", r.prefix, r.inp, r.out, f"{r.wait:.6f}", r.spawned_by,
                   "" if r.spawn_wait is None else f"{r.spawn_wait:.6f}", ";".join(r.depends_on)]
            if a.accept_rate:
                row.append(a.accept_rate)
            if xcols:
                row += [r.prefix_from, r.prefix_from_len if r.prefix_from else ""]
            w.writerow(row)
    side = a.out.with_suffix(".requests.csv")
    with open(side, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(conv.meta[0]))
        w.writeheader()
        w.writerows(conv.meta)
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    manifest = {
        "generator": "trace/agentx/agentx_to_sessions.py",
        "graph": a.graph.name, "graph_sha256": sha(a.graph),
        "traces": str(a.traces), "traces_sha256": graph["source_sha256"],
        "agentx_harness_version": graph.get("agentx_harness_version"),
        "params": {k: v for k, v in vars(a).items() if k not in ("graph", "traces", "out")},
        "rows": len(conv.rows), "sessions": len({r.sid for r in conv.rows}),
        "prompt_tokens": sum(r.prefix + r.inp for r in conv.rows),
        "prefix_tokens": sum(r.prefix for r in conv.rows),
        "output_tokens": sum(r.out for r in conv.rows),
        "warmup_rows": sum(r.phase == "warmup" for r in conv.rows),
        "spawned_sessions": sum(bool(r.spawned_by) for r in conv.rows),
        "depends_on_edges": sum(len(r.depends_on) for r in conv.rows),
        **conv.stats,
        "sha256": sha(a.out),
        "requests_sha256": sha(side),
    }
    a.out.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest))


if __name__ == "__main__":
    main()
