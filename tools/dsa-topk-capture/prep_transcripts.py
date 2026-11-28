"""Render real agentic coding trajectories as GLM-5.3 sees them and mark the
decode-relevant positions.

Source: nebius/SWE-rebench-openhands-trajectories (OpenHands v0.54 driving
Qwen3-Coder-480B on real GitHub issues; tool calls and full tool outputs).
Each trajectory is rendered with the GLM-5.3 chat template (its tools in the
system prompt, tool calls as <tool_call> XML, tool results as
<|observation|>), tokenized with the GLM-5.3 tokenizer, and every assistant
message's span -- the tokens the model would have generated in that round --
is recorded as a token range.

Two sets:
  natural   the longest single trajectories (their contexts top out near 150k);
  stitched  two trajectories of the same repository run back to back in one
            conversation (the second issue arrives as a new user turn), to
            reach the 150k-250k contexts AgentX decode also sees. Flagged in
            the metadata; only used for the long-context buckets.

Output per transcript <out>/<id>/: tokens.npy (int32), meta.json with
  length, assistant_spans [[start, end), ...] (token positions of each
  assistant message's generated tokens, i.e. the decode rounds),
  message_spans (role, start, end) for every message, source ids.

Runs in the vLLM reference image (transformers + pyarrow), CPU only.
"""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
from transformers import AutoTokenizer


def load_rows(path: str, want: set[str]) -> dict[str, dict]:
    f = pq.ParquetFile(path)
    out = {}
    for g in range(f.metadata.num_row_groups):
        t = f.read_row_group(g, columns=["trajectory_id", "repo", "trajectory", "tools"])
        ids = t.column("trajectory_id").to_pylist()
        hit = [i for i, x in enumerate(ids) if x in want]
        for i in hit:
            out[ids[i]] = t.slice(i, 1).to_pylist()[0]
    return out


def char_lengths(path: str) -> list[tuple[str, str, int]]:
    f = pq.ParquetFile(path)
    res = []
    for g in range(f.metadata.num_row_groups):
        t = f.read_row_group(g, columns=["trajectory_id", "repo", "trajectory"])
        col = t.column("trajectory").combine_chunks()
        offs = col.offsets.to_numpy()
        flat = pc.list_flatten(col)
        c = np.asarray(pc.utf8_length(pc.fill_null(pc.struct_field(flat, [0]), "")))
        s = np.add.reduceat(c, offs[:-1])
        for tid, repo, n in zip(t.column("trajectory_id").to_pylist(), t.column("repo").to_pylist(), s):
            res.append((tid, repo, int(n)))
    return res


def clean_messages(traj: list[dict]) -> list[dict]:
    msgs = []
    for m in traj:
        role = m["role"]
        out = {"role": role, "content": m["content"] or ""}
        if role == "assistant" and m.get("tool_calls"):
            calls = []
            for tc in m["tool_calls"]:
                fn = tc["function"]
                args = fn["arguments"]
                try:
                    args = json.loads(args) if isinstance(args, str) else args
                except json.JSONDecodeError:
                    args = {"raw": args}
                if not isinstance(args, dict):
                    args = {"value": args}
                calls.append({"id": tc.get("id"), "type": "function", "function": {"name": fn["name"], "arguments": args}})
            out["tool_calls"] = calls
        if role == "tool":
            out["tool_call_id"] = m.get("tool_call_id")
            out["name"] = m.get("name")
        msgs.append(out)
    return msgs


def tools_of(row: dict) -> list[dict]:
    def strip(x):
        if isinstance(x, dict):
            return {k: strip(v) for k, v in x.items() if v is not None}
        if isinstance(x, list):
            return [strip(v) for v in x]
        return x

    return strip(row["tools"])


def render(tok, msgs, tools, gen: bool) -> str:
    return tok.apply_chat_template(msgs, tools=tools, tokenize=False, add_generation_prompt=gen)


def build(tok, msgs: list[dict], tools: list[dict]) -> dict:
    full = render(tok, msgs, tools, False)
    # Character span of each message: [len(render(msgs[:i])), len(render(msgs[:i+1]))).
    # For an assistant message the generated part starts after the generation
    # prompt (<|assistant|><think>), i.e. at len(render(msgs[:i], gen=True)).
    bounds = []
    prev = 0
    char_spans = []
    for i, m in enumerate(msgs):
        end = len(render(tok, msgs[: i + 1], tools, False))
        if m["role"] == "assistant":
            gp = render(tok, msgs[:i], tools, True)
            assert full.startswith(gp), f"generation prompt not a prefix at message {i}"
            start = len(gp)
        else:
            start = prev
        char_spans.append((m["role"], start, end))
        prev = end
    enc = tok(full, add_special_tokens=False, return_offsets_mapping=True)
    ids = np.asarray(enc["input_ids"], dtype=np.int32)
    starts = np.asarray([o[0] for o in enc["offset_mapping"]])

    def tok_at(c):  # first token whose text starts at or after char c
        return int(np.searchsorted(starts, c, side="left"))

    spans = [(r, tok_at(s), tok_at(e)) for r, s, e in char_spans]
    return {
        "tokens": ids,
        "message_spans": spans,
        "assistant_spans": [[s, e] for r, s, e in spans if r == "assistant" and e > s],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", default="/w/data/trajectories.parquet")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", default="/w/transcripts")
    ap.add_argument("--natural", type=int, default=60)
    ap.add_argument("--stitched", type=int, default=24)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    tok = AutoTokenizer.from_pretrained(args.model)
    lens = char_lengths(args.parquet)
    lens.sort(key=lambda x: -x[2])
    # natural: the longest trajectories, one per repository so no repo dominates.
    natural, seen = [], set()
    for tid, repo, n in lens:
        if repo in seen:
            continue
        seen.add(repo)
        natural.append((tid, repo, n))
        if len(natural) >= args.natural:
            break
    # stitched: pairs of long trajectories of one repository, not already used.
    by_repo: dict[str, list[tuple[str, int]]] = {}
    used = {t for t, _, _ in natural}
    for tid, repo, n in lens[:20000]:
        if tid not in used and n > 250_000:
            by_repo.setdefault(repo, []).append((tid, n))
    pairs = []
    for repo, xs in by_repo.items():
        if len(xs) >= 2:
            a, b = xs[0], xs[1]
            pairs.append((repo, a[0], b[0], a[1] + b[1]))
    rng.shuffle(pairs)
    # target ~200k tokens (~660k chars at 3.3 chars/token) and spread 150k-250k
    pairs = [p for p in pairs if 500_000 <= p[3] <= 800_000][: args.stitched]
    want = used | {p[1] for p in pairs} | {p[2] for p in pairs}
    rows = load_rows(args.parquet, want)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    index = []

    def emit(name, msgs, tools, meta):
        b = build(tok, msgs, tools)
        d = out / name
        d.mkdir(exist_ok=True)
        np.save(d / "tokens.npy", b["tokens"])
        meta = meta | {
            "id": name,
            "length": int(len(b["tokens"])),
            "assistant_spans": b["assistant_spans"],
            "message_spans": b["message_spans"],
            "assistant_tokens": int(sum(e - s for s, e in b["assistant_spans"])),
        }
        (d / "meta.json").write_text(json.dumps(meta))
        index.append({k: meta[k] for k in ("id", "kind", "length", "assistant_tokens")} | {"rounds": len(b["assistant_spans"])})
        print(name, meta["length"], meta["assistant_tokens"], len(b["assistant_spans"]), flush=True)

    for i, (tid, repo, _) in enumerate(natural):
        r = rows[tid]
        emit(f"n{i:03d}", clean_messages(r["trajectory"]), tools_of(r), {"kind": "natural", "sources": [tid], "repo": repo})
    for i, (repo, a, b, _) in enumerate(pairs):
        ma = clean_messages(rows[a]["trajectory"])
        mb = clean_messages(rows[b]["trajectory"])
        # Drop b's system prompt; its first user message becomes a new task.
        mb = [m for m in mb if m["role"] != "system"]
        emit(f"s{i:03d}", ma + mb, tools_of(rows[a]), {"kind": "stitched", "sources": [a, b], "repo": repo})
    (out / "index.json").write_text(json.dumps(index, indent=1))
    L = np.array([x["length"] for x in index])
    print("lengths p50/p90/max/mean", np.percentile(L, 50), np.percentile(L, 90), L.max(), L.mean())


if __name__ == "__main__":
    main()
