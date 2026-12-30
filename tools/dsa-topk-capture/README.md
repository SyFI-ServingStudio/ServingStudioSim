# DSA top-k capture and HiSparse miss replay

Measures how many latent rows a HiSparse device buffer misses per decode step
for GLM-5.3 (non-Flash, DSA, index_topk 2048), from real indexer selections,
and turns that into the simulator's `hisparse_miss_table`.

Key idea: with causal attention the indexer top-k of the query at position
`t` depends only on tokens `<= t`, so one teacher-forced prefill over a real
transcript gives, for every position and indexer layer, exactly what decode
would select there. A verify step of width `w` is `w` consecutive positions
(rejected drafts are ignored).

| File | Runs where | What |
| --- | --- | --- |
| `prep_transcripts.py` | vLLM image, CPU | Render nebius/SWE-rebench-openhands-trajectories with the GLM-5.3 chat template + tools, tokenize, record assistant spans (decode rounds). `n*` = single trajectories, `s*` = two same-repo trajectories back to back (to reach 150-230k). |
| `hook/sitecustomize.py` | vLLM image, every process | Overlay: wraps `sparse_attn_indexer` in `vllm.models.deepseek_v32.attention` and dumps the sorted top-k rows the sparse MLA kernel consumes, for the positions in `ctl.json`; with `TOPK_VALIDATE=1` checks IndexShare layers start from their leader's buffer. |
| `capture.py` | vLLM image, 4x B200 | Driver: TP4 + EP, fp8 KV, eager, no prefix cache, one request at a time, `sparse_mla_force_mqa` (else short prefills take the dense-MHA path and fill no top-k). `validate`: decode N tokens, then teacher-force the same tokens, capture both. `capture`: every transcript, resumable. |
| `run_capture.sbatch` | Slurm | Podman run of the reference image (`vibesim-profiler-vllm:7985875755474f91`, vLLM 5629b26) with the overlay mounted. |
| `validate_report.py` | CPU | Decode-vs-prefill selection overlap per layer; IndexShare reuse counts. |
| `replay.py` | CPU | Step-granular ring replacement per request and leader layer; buffers 16k/24k/32k/48k/64k/96k, widths 1/2/4/8, round start cold / warm (last B tokens) / carry (previous round's buffer). |
| `miss_table.py` | CPU | Aggregates to misses per layer per request-step by context bucket, the prefetchable (IndexShare follower) share, and the JSON table the simulator reads. |

Data lives under one work dir (`DSA_TOPK_WORK`: `transcripts/`, `captures/`,
`replay/`), passed to every script. Capture format: `captures/<id>/L<layer>_<seq>.npz` with `pos`
(int32) and `idx` (int32 `[n, 2048]`, ascending, `-1` = none) for the 21
indexer layers (0, 1, 2, 6, 10, ..., 74); IndexShare layers reuse the
previous indexer layer's selection.

Replay semantics (see `replay.py` docstring): misses are counted per leader
layer; each follower layer has the same selections and, as in vLLM's
`HiSparseIndexGroup`, the same residency state, so the same misses, known
when the leader runs (prefetchable). The step's own rows (positions `>= t`)
never miss; a context `<= B` takes the no-miss fast path, as in the simulator.
The buffer replaces rows in ring order, as the `cuda_cluster_ring` backend of
`host_row_cache_admit` does: a hand goes round the slots and skips only those
this step selects, so a row that keeps hitting is still replaced when the hand
comes to it.

```bash
# prep (CPU, in the image), capture (GPU), replay + table (CPU)
W=$DSA_TOPK_WORK
DSA_TOPK_WORK=$W MODEL=<snapshot> sbatch --partition=main --time=00:58:00 --output=$W/slurm-%j.out \
  tools/dsa-topk-capture/run_capture.sbatch all captures --deadline-s 2700
uv run python tools/dsa-topk-capture/replay.py --captures $W/captures --transcripts $W/transcripts --out $W/replay --jobs 128
uv run python tools/dsa-topk-capture/miss_table.py --replay $W/replay --transcripts $W/transcripts \
  --trace trace/pd_cluster/agentx_decode_k7.csv --init cold \
  --table model/hisparse/glm53_swe_rebench_ring_cold.json --summary $W/summary.json
```

The shipped tables `model/hisparse/glm53_swe_rebench_ring_{cold,warm,carry}.json`
are this pipeline's output with `--init cold|warm|carry` and the defaults (widths
1, 2, 4, 8, buffers 16384-98304); each table's `source` field records the replay
policy, widths:strides and the trace it is reweighted to. The trace is generated:
`trace/pd_cluster/make_all.sh agentx_decode_k7`. The captures are not tracked
(358 GB); `run_capture.sbatch` makes them again. `replay.py` reads plain `.npz`
files, so decompress captures kept as `.npz.zst` first.
