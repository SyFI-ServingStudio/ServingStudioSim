"""Teacher-forced DSA top-k capture driver (runs in the vLLM reference image).

One prefill per transcript (max_tokens=1, prefix caching off, one request at
a time): with causal attention the indexer top-k of the query at position t
depends only on tokens <= t, so this gives, for every captured position and
every indexer layer, exactly the selection decode would make there.

Modes:
  capture   for each transcript under --transcripts (meta.json + tokens.npy),
            capture the positions of its assistant spans (the decode rounds).
            Resumable: a transcript with DONE is skipped.
  validate  on one transcript prefix: (a) greedy-decode N tokens, capturing the
            decode-time selections; (b) teacher-force prompt + those tokens in
            one prefill, capturing the same positions; and record whether
            IndexShare layers start with their leader's buffer (TOPK_VALIDATE).

The overlay (hook/sitecustomize.py) must be on PYTHONPATH with
TOPK_CAPTURE_DIR set; this script sets both for its workers.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np


def write_ctl(out: Path, req: str, ranges):
    tmp = out / "ctl.json.tmp"
    tmp.write_text(json.dumps({"req": req, "ranges": [[int(s), int(e)] for s, e in ranges]}))
    os.replace(tmp, out / "ctl.json")
    time.sleep(0.01)


def make_llm(args):
    from vllm import LLM

    return LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        enable_expert_parallel=True,
        kv_cache_dtype="fp8_e4m3",
        max_model_len=args.max_model_len,
        max_num_seqs=1,
        max_num_batched_tokens=args.chunk,
        enable_prefix_caching=False,
        enforce_eager=True,
        # No torch.compile: the overlay's host copies must run as plain Python.
        compilation_config={"mode": 0},
        gpu_memory_utilization=args.gpu_mem,
        # force_mqa: else prefills <= top_k take the dense-MHA path and the
        # indexer leaves the buffer untouched. shard_q off: ShardQ splits the
        # indexer's query rows across TP ranks, so rank 0's buffer (the one the
        # overlay reads) would hold only its share of the rows.
        attention_config={"sparse_mla_force_mqa": True, "sparse_mla_shard_q": False},
        trust_remote_code=False,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["capture", "validate", "all"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--transcripts", default="/w/transcripts")
    ap.add_argument("--out", default="/w/captures")
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--chunk", type=int, default=16384)
    ap.add_argument("--max-model-len", type=int, default=262144)
    ap.add_argument("--gpu-mem", type=float, default=0.88)
    ap.add_argument("--deadline-s", type=float, default=1e9, help="stop starting new transcripts after this many seconds")
    ap.add_argument("--val-transcript", default=None)
    ap.add_argument("--val-prompt", type=int, default=12000)
    ap.add_argument("--val-decode", type=int, default=48)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    assert os.environ.get("TOPK_CAPTURE_DIR") == str(out), "set TOPK_CAPTURE_DIR to --out"
    (out / "ctl.json").unlink(missing_ok=True)
    t0 = time.time()
    from vllm import SamplingParams, TokensPrompt

    llm = make_llm(args)
    print(f"[capture] engine up in {time.time() - t0:.0f}s", flush=True)
    log = open(out / "capture_log.jsonl", "a")
    tdir = Path(args.transcripts)

    if args.mode in ("validate", "all"):
        name = args.val_transcript or sorted(p.name for p in tdir.iterdir() if p.is_dir())[0]
        toks = np.load(tdir / name / "tokens.npy")[: args.val_prompt].tolist()
        L, N = len(toks), args.val_decode
        # Positions L-1 .. L+N-2 are the decode queries (the query at p produces token p+1).
        rng = [[L - 1, L + N]]
        write_ctl(out, "val_decode", rng)
        res = llm.generate([TokensPrompt(prompt_token_ids=toks)], SamplingParams(max_tokens=N, temperature=0.0, ignore_eos=True))
        gen = list(res[0].outputs[0].token_ids)
        write_ctl(out, "val_prefill", rng)
        llm.generate([TokensPrompt(prompt_token_ids=toks + gen)], SamplingParams(max_tokens=1, temperature=0.0))
        json.dump({"transcript": name, "prompt": L, "generated": gen}, open(out / "validate_meta.json", "w"))
        (out / "ctl.json").unlink(missing_ok=True)
        print(f"[capture] validate done at {time.time() - t0:.0f}s", flush=True)
        if args.mode == "validate":
            return

    names = args.only or sorted(p.name for p in tdir.iterdir() if p.is_dir())
    for name in names:
        if (out / name / "DONE").exists():
            continue
        if time.time() - t0 > args.deadline_s:
            print(f"[capture] deadline reached before {name}", flush=True)
            break
        meta = json.loads((tdir / name / "meta.json").read_text())
        toks = np.load(tdir / name / "tokens.npy").tolist()
        if len(toks) + 2 > args.max_model_len:
            print(f"[capture] skip {name}: {len(toks)} tokens", flush=True)
            continue
        # Decode query of an assistant span [s, e): positions s-1 .. e-2 produce its tokens.
        ranges = [[max(s - 1, 0), e - 1] for s, e in meta["assistant_spans"]]
        d = out / name
        if d.exists():
            for f in d.glob("L*.npz"):
                f.unlink()
        write_ctl(out, name, ranges)
        t1 = time.time()
        llm.generate([TokensPrompt(prompt_token_ids=toks)], SamplingParams(max_tokens=1, temperature=0.0))
        dt = time.time() - t1
        (d / "DONE").write_text(json.dumps({"seconds": dt}))
        rec = {"name": name, "tokens": len(toks), "captured": sum(e - s for s, e in ranges), "seconds": round(dt, 1)}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print("[capture]", rec, flush=True)
    (out / "ctl.json").unlink(missing_ok=True)


if __name__ == "__main__":
    sys.exit(main())
