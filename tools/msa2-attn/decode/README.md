# Shared-vector FP8 MQA decode and verify

`split_decode` is a native SM10x backend of `sparse_shared_kv_mqa_attention`. It changes neither the logical arguments nor the indexer/cache-write boundary. Each row gathers *its own* sorted or unsorted logical block IDs, looks up physical pages and masks each token against its row's causal position. An all-padding row returns zeros. The accumulation and normalization use FP32; the PV probabilities are rounded to E4M3, and final output is BF16. Normalized split outputs use BF16 with FP32 log-normalizers. A second kernel merges the splits and is included in the time.

## Routing and measurements

For decode/verify request groups 1 and 9, the final candidates are `triton`, `split_decode`, `cute_paged_decode` and `gluon_paged_tcgen05`. Use the minimum *measured on the target GPU*. CuTe switches between register MMA at tiny H16, guarded split-free H16 swapAB at batch, and FlashInfer's persistent 2-CTA 192+64 MLA with an in-bounds merge at H128. The standalone Gluon explorer overlaps H16 TMA and UMMA issue and has a warp-per-head split merge. The simulator needs no fitted overhead. The table below documents the first `split_decode` baseline; the independent long-context study and complete ledgers supersede its initial bottleneck diagnosis. See [the ledger](LEDGER.md) and the worktree-root `HANDOFF.md` for the frozen sources, row coverage, wider shape matrix and limitations.

For one- and nine-row request groups, use the simulator's **best of `split_decode` and `triton`**. Don't replace prefill's backend list. Of 666 matched B200 grid points, 586 favor `split_decode`; it is over 10% slower on 16 (mostly short contexts or two-row wide-head batches). Keep both measured caches. Raw hardware- and implementation-dependent times must be remeasured on B300.

Within `split_decode`, a tiny head tile uses warp `mma.sync.m16n8k32` with E4M3 operands, bypassing the baseline's FP16-expanded MMA. On larger TP tiles, QK swaps operands: the M dimension is 128 selected tokens and the N dimension is 16 real heads; transposed PV has 64+128 nonrotary lanes on M. The wide-head path splits the 128 heads into 64-head tiles. When enough CTAs are available it separates a TMA page producer, a QK/PV MMA issuer and a softmax warpgroup. This pipelines the next QK and tile load with the current PV. Its PV accumulator stays in TMEM unless the max increases enough to require rescaling. Splits address underfilled shapes, not the semantic identity of a request. No two verify rows are assumed to select the same pages.

**B200 isolated native calls, cold-L2 CUPTI, microseconds.** `flat` is the B200 measured read/write surface evaluated at the exact deduplicated input bytes and required BF16 output. `page` is the best *measured* loads-first LDG versus staged 4-KiB TMA gather (1, 2, 4 or 8 pages/CTA) including both metadata lookups, Q and O; not a strict bound on a differently organized kernel. Padding and causal tails reduce bytes. The percentage uses the page comparator. Data, exact bytes, jobs and percentages of both comparators are in `evidence/b200.csv`.

| rows (requests × width) | end context | H | flat | page | Triton | split | split/page |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 (1×1) | 2K | 16 | 2.59 | 3.33 | 8.60 | 8.14 | 244% |
| 1 (1×1) | 32K | 128 | 2.60 | 3.45 | 10.86 | 10.37 | 300% |
| 9 (1×9) | 32K | 16 | 3.00 | 3.93 | 10.44 | 10.22 | 260% |
| 9 (1×9) | 32K | 128 | 3.15 | 4.04 | 32.90 | 21.93 | 543% |
| 72 (8×9) | 32K | 16 | 6.70 | 9.57 | 44.54 | 26.10 | 273% |
| 72 (8×9) | 32K | 128 | 7.05 | 10.18 | 161.88 | 44.87 | 441% |
| 512 (512×1) | 256K | 16 | 34.09 | 49.53 | 287.68 | 82.17 | 166% |
| 512 (512×1) | 256K | 128 | 36.25 | 55.26 | 1217.11 | 207.34 | 375% |
| 4608 (512×9) | 1M | 16 | 133.11 | 400.51 | 2218.68 | 601.83 | 150% |
| 4608 (512×9) | 1M | 128 | 181.57 | 464.22 | 10672.59 | 1566.58 | 337% |

These are synthetic shuffled page tables and independent selections conditional on first/current/local blocks. The existing input allocator caps the synthetic cache at 1 GiB and cycles request tables; flat-floor accounting deduplicates *actual physical* keys, not nominal request contexts. At 512 requests × 9 rows and 1M tokens, for instance, 3.73M physical tokens contribute ~955 MB while the kernel issues ~2.4 GB of logical KV reads. Do not interpret these results as measured M4 service locality.

## Where time goes

The original native kernel and both new candidates have separate ordered ablation ladders. [The ledger](LEDGER.md) reports the cumulative times, signed marginal costs and NCU cross-checks for each request geometry. The four study shapes have independent physical pools, context 131072 and nine query rows per request. Headline benchmarks displace 256 MiB before every **logical call**, never between a split and its merge. The installed B200 timer in the original profile database actually displaced 265,289,728 bytes (twice the 132,644,864-byte L2), not the 64 MiB suggested by its stale docstring. This was checked against an explicit 268,435,456-byte displacement. The earlier `evidence/b200.csv` uses the capped profiler allocation; the uncapped production-shape study is separate.

For role-level timing, open the `*.pftrace.gz` CuTe IKET captures and `*.cta0.json.gz` Gluon Proton captures in `evidence/`. H128 uses separate K/Q loader, V loader, MMA issuer, softmax and correction groups; the underfilled capture includes the page map and output merge. The H16 fast trace records all 16 tiles in the selected CTA. Instrumented warp intervals overlap and are not CUPTI wall time.

## Reproduce

In the repo's allocated GPU environment with PyTorch, Triton and CUPTI, from the repository root:

```sh
export PYTHONPATH="$PWD"
python tools/msa2-attn/decode/check.py
python tools/msa2-attn/decode/bench.py --shape 1:2048:16:1 9:32768:128:9 72:32768:128:9 --cfg auto triton auto
python tools/msa2-attn/decode/ledger.py
python tools/msa2-attn/decode/trace_gluon.py tmp/ws-trace --role ws
python tools/msa2-attn/decode/compile_sm.py --arch 100 103 # compile only, no GPU needed
nvcc -std=c++17 -arch=sm_100 -O3 --shared -Xcompiler=-fPIC tools/msa2-attn/decode/gather_floor.cu -o tmp/floor.so
python tools/msa2-attn/decode/floors.py --lib tmp/floor.so --surface /raid/kanzhu/membound-floor --shape 1:2048:16:1 9:32768:128:9
```

`floors.py` checks a 64-bit sum of every selected 32-bit word and every output byte before timing an instrument-light variant. The calibrated flat lookup is optional external data (`floor_lookup.py` and `floor_surface.json` from B200); don't substitute either B200 comparator for B300.

For B300, generate the work file from the simulator's *actual* grid on the CPU host; pass `--smoke` to generate a 12-point pilot. Copy the generated JSON and checkout to the vLLM profiler runtime, then run the fill there. No copied B200 cubins, timings or extra register flags.

```sh
python tools/msa2-attn/decode/work.py tmp/decode-b300-smoke.json --sim target/release/simulator --smoke
python tools/msa2-attn/decode/work.py tmp/decode-b300.json --sim target/release/simulator
VIBESIM_PROFILE_RUNTIME=in-image python -m profiling fill --work tmp/decode-b300-smoke.json --db tmp/decode-b300-pilot-db --output-dir tmp/decode-b300-pilot
VIBESIM_PROFILE_RUNTIME=in-image python -m profiling fill --work tmp/decode-b300.json --db profiling/profile_db --output-dir tmp/decode-b300-fill
```

## CuTe correctness and dependencies

`cute_paged_decode` is registered on SM10x. The implementation was run with FlashInfer 0.6.11.post3/CUTLASS DSL 4.5.1 on the host and FlashInfer 0.7.3/DSL 4.8 in the vLLM profiler image. Genuine IKET capture used CUTLASS DSL 4.9. The 192-lane reducer bounds the final 64-element tail and ignores empty splits. A virtual sequence has only one partial page. If a generic caller repeats a partial page, the mapper detects it and evaluates that exceptional row directly rather than reading future tokens; normal block top-k never takes that path. Adversarial full-oracle checks cover normal, ragged, repeated-partial, extreme, singleton and empty rows.

`python tools/msa2-attn/decode/trace_cute.py --help` documents the trace entry point. For a B300 work file pass `--backend cute_paged_decode` or `--backend gluon_paged_tcgen05` to `work.py`. B300 has **not** been run.
