# Shared-vector sparse MQA

This profiler implements a speculative attention boundary, not an existing inference engine. The QK dot uses all 256 E4M3 components; the weighted values are the nonrotary 192-component suffix of the **same vector**. Neither backend times an indexer or a cache write. `triton` splits selected pages among CTAs when otherwise underfilled and counts the merge. `tilelang` is the row-outer reference. `benchmark.csv` is B200 kernel-only, cold-L2 CUPTI time; `floor` is a gather-only microbenchmark with a checksum, not a theoretical lower bound. It can itself be inefficient.

Inside an allocated GPU runtime with Torch, Triton, TileLang 0.1.12, CUDA toolkit and CUPTI:

```sh
PYTHONPATH=. python tools/msa2-attn/check.py
PYTHONPATH=. python tools/msa2-attn/bench.py --sweep --backends floor,tilelang,triton
```

Generate B300 work on the CPU host with a built simulator, then copy that work file and this checkout to the B300 vLLM profiler runtime. The grid comes from Rust (physical context is prefix plus rows for one prefill chunk). Pass `--smoke` first for a short check. Kernel compilation is JIT on the visible GPU; do not reuse a B200 binary or copy B200 times.

```sh
uv run python tools/msa2-attn/work.py tmp/attn-b300.json --backend triton
VIBESIM_PROFILE_RUNTIME=in-image python -m profiling fill --work tmp/attn-b300.json --db profiling/profile_db --output-dir tmp/attn-fill
```

See `docs/draft.md` for contracts and `candidates.jsonl` for measured promotion decisions. Synthetic inputs preserve page sharing within a request with independently selected blocks per query. The prefill timing key is one chunk, not an arbitrary multi-request prefill blend.
