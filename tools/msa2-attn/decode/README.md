# Shared-vector FP8 MQA decode and verify

`split_decode` is a native SM10x backend of `sparse_shared_kv_mqa_attention`. It changes neither the logical arguments nor the indexer/cache-write boundary. Each row gathers *its own* sorted or unsorted logical block IDs, looks up physical pages and masks each token against its row's causal position. An all-padding row returns zeros. The accumulation and normalization use FP32; the PV probabilities are rounded to E4M3, and final output is BF16. Normalized split outputs use BF16 with FP32 log-normalizers. A second kernel merges the splits and is included in the time.

## Routing and measurements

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

`evidence/stage.csv` filters CUPTI records from the same complete launch, so merge inputs retain their actual cache state. `evidence/ncu.csv` comes from the NCU Python API (full/SourceCounters/PM capture); replay times are **not** used as absolute runtimes.

- H16, one row, 2K: **5.25 µs** warp attention + **2.40 µs** merge. Against the 3.33 µs paged read/write comparator, ~1.92 µs of first-stage work remains unattributed among MMA, softmax and partial writes. A single-launch cluster/shared-memory reduction was correct but took 8.24–10.46 µs and did not beat native warp MMA.
- H128, nine rows, 32K: **11.55 µs** attention + **10.57 µs** merge. Six 32-value CTAs per head produce 6912 merge CTAs across 16 splits. NCU saw 7.16 MB DRAM reads and 22.30 MB L2 traffic during the replayed merge; it used 80.1% active warps and zero tensor-pipe activity. That merge is a measured cost, not intrinsic to attention. Widening its values-per-CTA to 64/128/256 did **not** help: 23.78/24.91/24.32 µs end-to-end versus 21.94 µs. Remaining first-stage gap vs `page` is ~7.51 µs; not fully attributed.
- H128, 72 rows, 32K: no merge. Pipelined attention took 45.40 µs vs 75.19 µs for synchronous 128-token tiles with the default split rule. These variants differ in both split policy and role scheduling; do not assign the entire delta to warp specialization. NCU saw 31.54 MB DRAM reads, 72.99 MB L2 traffic, 18.56% tensor-pipe activity across elapsed cycles, no local-memory spill sectors. This isn't a DRAM-saturated kernel. The gap to `page` is ~35 µs; it is not fully explained. In the instrumented CTA0 example, the issue warp spent 61.26 µs inside `ready` waits, whereas fetch spent 1.34 µs in free-stage waits. This is evidence about relative stage pressure only: annotating **every** page issue slows the producer. It cannot be subtracted from uninstrumented latency.
- H128, 512 rows, 256K: NCU read 267.50 MB from DRAM and saw 713.48 MB at L2, 29.97% tensor-pipe activity, no local spill sectors. End-to-end remains 3.75× the paged comparator. No fitted constants or DB scaling were used.

Open `evidence/{warp,umma,ws}.cta0.json.gz` (decompress if needed) in Perfetto for Proton per-warp timelines of the native warp kernel, synchronous swapAB and role-specialized pipeline. These are real CTA0 events, **not IKET**. Each trace was collected separately; 20, 36 and 490 events respectively. The external Triton merge has no independent warp roles and was measured with CUPTI/NCU instead. `trace_gluon.py` instruments temporary source copies; uninstrumented code produced all timings and DB rows.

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

## Separate CuTe candidate (not in `split_decode`)

`cute_probe.py` specializes FlashInfer's existing FP8 2-CTA MLA to QK K-tiles of 64 and PV N-tiles of 64. Its two latent views use the nonrotary suffix; RoPE views point at the prefix. `split_kv=1` is mandatory: the stock 512-dimension partial-output reduction has no guard for the final 64 lanes of V=192. The probe instead compacts each row's physical pages, moves its partial local page to the tail, then calls the unsplit CuTe pipeline. Both the compaction and attention are inside the timed boundary. It zeroes all-padding outputs in the compactor. Only H128 and unique selected logical blocks are supported.

With `flashinfer-python 0.6.11.post3`, `nvidia-cutlass-dsl 4.5.1` and a B200, the unsplit specialization passed the original FP32 oracle (job 26678: max per-head relative error 1.98%; supported 512+64 control 1.87%, zero-query control exact). Job 26724 passed shuffled IDs, padding-only rows, causal tails and a single valid token, including a 19-token context. At 72 verify rows/32K it took 24.30 µs vs Gluon's 44.87; at 512 rows/256K, nine-row groups took 137.84 µs; the Gluon 207.34 µs table entry has independent requests and is **not** a matched-locality comparison. These are experimental results, not production rows or B300 claims. Promotion needs a separate backend and runtime/version check. The IKET 4.9 environment cannot import this FlashInfer revision unchanged (`cutlass.cute.core.ThrMma` moved); no IKET trace is claimed for it.

```sh
PYTHONPATH=. python tools/msa2-attn/decode/cute_probe.py --rows 9 72 --context 32768 --stress
PYTHONPATH=. python tools/msa2-attn/decode/cute_probe.py --rows 72 512 --context 262144
```
