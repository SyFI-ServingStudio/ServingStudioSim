# Shared-vector sparse MQA

This profiler implements a speculative attention boundary, not an existing inference engine. The QK dot uses all 256 E4M3 components; the weighted values are the nonrotary 192-component suffix of the **same vector**. None of the backends times an indexer or a cache write. `triton` splits the pages on underfilled shapes and counts the merge; `tilelang` is the row-outer reference. `sm100_paged_umma` uses a three-stage page-TMA ring: for H16, gather tokens on M and the 16 real heads on N (no padding); for H128 use the heads on M and retain P in TMEM. `trtllm_selected_pages` instead remaps each row into a virtual request, runs ordinary paged 256/256 TRTLLM-generation attention with the physical input aliased as both K and V, and writes only the 192 nonrotary outputs. Its remap and suffix-copy launches count. This does **not** run a padded 576/512 MLA proxy. `benchmark.csv` is B200 kernel-only, cold-L2 CUPTI time; `floor` is a gather-only microbenchmark with a checksum, not a theoretical lower bound. It can itself be inefficient.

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

See `docs/draft.md` for the operation, sources and design changes, `candidates.jsonl` for A/B results, `prefill_comparison.csv` for matched timings and roofline estimates, `fidelity.csv` for the off-grid cache check, and `profile/README.md` for instrumented warp-role timelines. `tools/msa2-attn/compile_sm.py --per-page --heads 16 --swiz 128 --width 256 --lookup 2 --soft 3 --arch 103` and `--ping --normal --heads 128 --arch 103` are **compile-only**, not B300 timing or correctness checks. Generate the prefill-only work separately with `--group 0 --backend sm100_paged_umma` and `--group 0 --backend trtllm_selected_pages`; profile both alongside `triton` and use the minimum on the actual target GPU. The decode lane owns `split_decode` and `cute_paged_decode`. Synthetic inputs preserve page sharing within a request with independently selected blocks per query. The prefill timing key is one chunk, not an arbitrary multi-request prefill blend.

## Cold timings and fidelity

The standalone headline sweep uses a 256 MiB GPU read displacement before **every** timed logical call and excludes that displacement from CUPTI kernel time (`cold_time.py`). For the standard profiler, `profiling/profilers/cupti_kernel_profiler.py::default_l2_flush_bytes` chooses max(64 MiB, twice Torch's `L2_cache_size`), not a fixed 64 MiB. Intra-call reuse is permitted; no warm-loop CUDA-graph measurements enter the table or DB.

The physical query is `(rows, final context)`. A one-request prefill is fitted over `(rows, cached prefix)`, so even the no-prefix grid row is a legal causal chunk. On 30 diagnostic B200 shapes the original grid could smooth over a split-count change or one additional SM wave, underestimating the H128 latency by 24%. The refined grid brackets those changes. `fidelity_fresh.csv` is **independent**: each of 32 new shapes was timed directly on all three backends, while the Rust evaluator only read the previously measured grid. Best-of-three estimates were within 15% on all 32; median estimate/measured was 0.986 at H16 and 0.999 at H128. Run `cache_probe.py --work tmp/fidelity.json` then `kernel-profile fill --work tmp/fidelity.json --db tmp/holdouts`, and use `cache_probe.py --sim target/release/simulator --measured-db tmp/holdouts --csv tmp/fidelity.csv`.
