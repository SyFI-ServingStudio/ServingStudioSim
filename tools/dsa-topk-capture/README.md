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
| `replay.py` | CPU | Step-granular LRU per request and leader layer; buffers 16k/24k/49k/96k (+ the paper's 2k/4k/8k at w=1), widths 1/2/4/8, round start cold / warm (last B tokens) / carry (previous round's buffer). |
| `miss_table.py` | CPU | Aggregates to misses per layer per request-step by context bucket, the prefetchable (IndexShare follower) share, and the JSON table the simulator reads. |

Data lives under `/scratch/kanzhu/glm53-topk/` (`transcripts/`, `captures/`,
`replay/`). Capture format: `captures/<id>/L<layer>_<seq>.npz` with `pos`
(int32) and `idx` (int32 `[n, 2048]`, ascending, `-1` = none) for the 21
indexer layers (0, 1, 2, 6, 10, ..., 74); IndexShare layers reuse the
previous indexer layer's selection.

Replay semantics (see `replay.py` docstring): misses are counted per leader
layer; each follower layer has the same selections and, as in vLLM's
`HiSparseIndexGroup`, the same residency state, so the same misses, known
when the leader runs (prefetchable). The step's own rows (positions `>= t`)
never miss; a context `<= B` takes the no-miss fast path, as in the simulator.

```bash
# prep (CPU, in the image), capture (GPU), replay + table (CPU)
sbatch --partition=main --time=00:58:00 tools/dsa-topk-capture/run_capture.sbatch all captures --deadline-s 2700
uv run python tools/dsa-topk-capture/replay.py --jobs 128
uv run python tools/dsa-topk-capture/miss_table.py --table model/hisparse/glm53_swe_rebench_lru_cold.json --summary <out>/summary.json
```
