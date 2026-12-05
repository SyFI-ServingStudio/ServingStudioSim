# Shared-vector FP8 MQA decode and verify

`split_decode` is a native SM10x backend of `sparse_shared_kv_mqa_attention`. It changes neither the logical arguments nor the indexer/cache-write boundary. Each row gathers *its own* sorted or unsorted logical block IDs, looks up physical pages and masks each token against its row's causal position. An all-padding row returns zeros. The accumulation and normalization use FP32; the PV probabilities are rounded to E4M3, and final output is BF16. Normalized split outputs use BF16 with FP32 log-normalizers. A second kernel merges the splits and is included in the time.

The H16 Gluon registration uses the single-pass split/merge freeze with source digest `c79ee4b7`. At both head counts, CuTe routes up to 18 rows to the frozen small-batch kernel. Above that cutoff H128 runs persistent single-plane FP8 attention. H16 uses the online TCGen05 kernel for wide selections with at least 32 rows and the warp-MMA kernel for other shapes. The dispatch uses tensor geometry and layout. Cancellation and saturation fixtures are diagnostic. [Release results](../../../FINAL.md)

## Numerical qualification

The reference gathers only the selected, causally visible tokens, in slot order, including multiplicities. It computes FP32 QK, softmax probabilities \(p\), output \(r=\sum_j p_j v_j\), and contribution magnitude \(S=\sum_j p_j |v_j|\) with TF32 disabled. Both reference arrays retain FP32 precision through comparison with the stored BF16 output. Section 2.4.2 of the MiniMax-M4 report describes FP8 QKV and the forward probability rounding reproduced during training.

* **Primary.** Every output component must satisfy `abs(out - r) <= 1/64 + (5/64) * S`. A zero contribution magnitude requires an exact zero. Nonfinite outputs or references fail.
* **Secondary.** For each nonzero head with `norm(r) >= 0.1 * norm(S)`, require `norm(out - r) <= 0.06 * norm(r)`. Norms are over the 192 value channels of a single row and head.
* **Structural controls.** Empty and singleton selections have exact expected outputs. Shuffled physical pages, distinct requests, duplicates, causal tails, padding and changed graph inputs have explicit fixtures. The random workload fixtures also require a nonzero output from each head with a nonzero reference. A nearly cancelling synthetic head can legitimately return zero even when its contributions are large. CPU fault injections cover a dropped page, an incorrect physical page or request, padding and a causal overread. A B200 regression runs the Triton kernel first on two equal-weight pages with values 1 and 7 and then with the second page dropped. The latter result must fail the primary gate in all 3,072 components.

**Rounding budget.** Round-to-nearest E4M3 has unit roundoff \(2^{-4}\) for normal weights. The FP32 denominator is computed from the unrounded weights, so the triangle inequality bounds the PV numerator error after normalization by \(2^{-4} S\). BF16 has unit roundoff \(2^{-8}\). Allowing a BF16 split partial and a BF16 final store gives a combined coefficient of `(1 + 2**-4) * (1 + 2**-8)**2 - 1 = 0.07081699`. We chose a binary fraction above that allowance, **5/64 = 0.078125**, before candidate measurements. E4M3 subnormal weights have a fixed spacing of 2⁻⁹. Writing the unnormalized weight as w and the denominator as D, each subnormal contributes at most min(w, 2⁻¹⁰)|v|/D to the absolute error. The sum depends on the input. A single absolute tolerance therefore needs an explicit calibration domain.

**Absolute tolerance.** We fixed the rule before measuring candidate errors in output units. Using FP32 QK, a single E4M3 P plane, FP32 PV and a BF16 store, we measured the largest positive excess of absolute format error over (5/64)S. The calibration covers all 34 captured decode shapes with bounded and unit-normal KV at seed 6343, and 16 unit-normal fixtures with every ninth query scaled by 16 at seeds 7219 and 8167. The largest excess was 0.0041649. We doubled it for margin, applied a minimum of 2⁻¹⁰ and rounded upward to a power of two, giving **atol = 1/64** in output units. Qualification uses independent seeds. This empirical allowance covers the measured low-weight tail. When S is small, a passing component can have an error/S ratio above 5/64. [Calibration measurements](evidence/requalification/calibration.csv)

**FP8-P comparison.** A second FP32 PV calculation rounds the *unnormalized* weights to E4M3, and retains the unrounded denominator. Casting the final normalized softmax to E4M3 would change the arithmetic of a 2,048-token reduction. Each full workload or unit-normal record reports the error against this common single-plane control and against FP32, both divided by the same S. The periodic probe and records marked `/tile-p` use the path-specific P calculation. The workload and unit-normal audits also reproduce the backend's split order, tile anchors and probability scale for the first, middle and last rows of each fixture. The registered H128 persistent stream uses a single E4M3 plane with a probability scale of 32. The reference retains the historical compensated encodings to reproduce earlier measurements. The current H16 Gluon backend uses fixed-work split/merge. The TRTLLM-gen wrapper exposes a vendor binary, so its results identify the common control separately. The periodic encoding probe uses identical maxima in every tile and split. These diagnostics isolate probability rounding from the QK and PV reduction order.

From the repo root in the profiling environment, `PYTHONPATH=. python tools/msa2-attn/decode/check_campaign.py decode OUT.jsonl` verifies all nine frozen artifacts against the withdrawal hashes and runs the signed, causal, mapping and graph cases. The other suite names are `decode-normal` for the unit-normal and amplified-query regressions, `decode-workload` for captured rank-steps, and `prefill` or `prefill-workload` for the read-only prefill audit. Use `--prefill CHECKOUT` to select the prefill sources. Run `calibrate_tolerance.py OUT.csv` to reproduce the independent format calibration. Each record identifies the backend, fixture, coverage, errors and counts for each gate. `check_freeze.py RELEASE --qualify` also checks the manifest before running the frozen module. Run GPU checks through the shared pool.

Run `check_decode_domain.py OUT.jsonl` for the registered CuTe paths, or add `--backend gluon --heads 16` for H16 Gluon. The suite compares all output elements after unit-RMS normalization, an isolated high-amplitude channel, causal and page-table changes, and a shared score offset. It also records the FP32 reference and actual output for the alternating signed witness. The CuTe check captures noncontiguous inputs and output for a seven-page selection and changes the page table before graph execution.

## Routing and measurements

For one to nine rows per request, compare the measured B200 rows for `triton`, `split_decode`, `cute_paged_decode` and `gluon_paged_tcgen05`. Physical page IDs and causal masks can differ between any two rows. The separate prefill path uses its own backend list. [The ledger](LEDGER.md) records the ordered kernel ablations. The [unique-page study](page-floor-study/RESULTS.md) measures the cost of random physical placement independently of the row-gather pipeline.

The final B200 campaign covers all 34 observed verify buckets, using full independent request caches, with uniform S1–S4 controls retained for comparison. H128 CuTe uses a single SW64 KV stream and can split the final partial SM wave. H16 Gluon uses the verified v4 fixed-work split/merge source. The historical adaptive and compensated measurements remain in their release directories. The registrar checks a new release with `python3 tools/msa2-attn/decode/check_freeze.py <frozen-directory>`; add `--registered <vendored-file>` after copying it. Pass `--cancellation` on a pooled B200 to test the frozen module directly. Use `--audit-only` to verify the bytes of a historical freeze marked HOLD. Run `check.py --backend cute_paged_decode --signed-heads 128` to include the padded cancellation tests. [Final report](../../../FINAL.md) · [Current H128 workload timings](evidence/single-pass/drain/dp8-medians.csv) · [Current H16 workload timings](evidence/single-pass/tp8-registered-medians.csv)

The table below records the initial comparison between `split_decode` and Triton. Across its 666 matched B200 grid points at widths one and nine, `split_decode` won 586 and was over 10% slower on 16. The full comparisons use all registered backends and the measurements on the target GPU.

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

## Workload rank-steps

The primary inputs are the small and large AgentX/TraceLab v3.1 verify buckets from the workload lane. The replay uses one captured rank-step for each of its 34 representative shapes. Each step has the published request count. Among steps within 0.3% of the published mean context, selection minimizes the sum of relative deviations in mean context and in the maximum-to-mean context ratio. The largest realized mean deviation is below 0.25%. The workload's “K” denotes 1,024 tokens. The fixture records the source run, step and per-request lengths. [Rank-step inputs](evidence/workload-step-inputs.json)

Each request receives nine independent selections, one per causal query row. KV pages are physically disjoint between requests, globally shuffled and allocated in proportion to each request's real length. The cache values, selections and placements are synthetic. The comparison checks all rows and heads against FP32 on the same data before timing. Per-bucket time shares come from the workload simulator's B200 scheduling proxy. Per-launch time and effective bandwidth come from the kernel benchmark.

From an allocated B200 environment, run `workload_bench.py --deployment dp8 --backends cute cute_2cta split triton gluon --out dp8.csv` or `--deployment tp8 --backends cute split triton gluon --out tp8.csv`. Use the same fixture on B300 for physical-cache measurements. The ordinary L1 profiler uses a rectangular context and its existing 1 GiB synthetic cache cap. The separate [B300 workload work file](work/b300-workload.json) contains those representative profiler coordinates.

## Where time goes

The original native kernel and both new candidates have separate ordered ablation ladders. [The ledger](LEDGER.md) reports the cumulative times, signed marginal costs and NCU cross-checks for each request geometry. The four study shapes have independent physical pools, context 131072 and nine query rows per request. Headline benchmarks displace 256 MiB before every **logical call**, never between a split and its merge. The installed B200 timer in the original profile database actually displaced 265,289,728 bytes (twice the 132,644,864-byte L2), not the 64 MiB suggested by its stale docstring. This was checked against an explicit 268,435,456-byte displacement. The earlier `evidence/b200.csv` uses the capped profiler allocation; the uncapped production-shape study is separate.

For role-level timing, open the `*.pftrace.gz` CuTe IKET captures and `*.cta0.json.gz` Gluon Proton captures in `evidence/`. The historical two-CTA H128 trace has separate K/Q loader, V loader, MMA issuer, softmax and correction groups; the underfilled capture includes the page map and output merge. The H16 fast trace records all 16 tiles in the selected CTA. Instrumented warp intervals overlap and are not CUPTI wall time.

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

For B300, generate the work file from the simulator's *actual* grid on the CPU host; pass `--smoke --group 1 9` to generate a 12-point pilot per backend. The full work file defaults to verifier widths one through nine. Copy the generated JSON and checkout to the vLLM profiler runtime, then run the fill there. No copied B200 cubins, timings or extra register flags.

```sh
python tools/msa2-attn/decode/work.py tmp/decode-b300-smoke.json --sim target/release/simulator --smoke --group 1 9
python tools/msa2-attn/decode/work.py tmp/decode-b300.json --sim target/release/simulator
VIBESIM_PROFILE_RUNTIME=in-image python -m profiling fill --work tmp/decode-b300-smoke.json --db tmp/decode-b300-pilot-db --output-dir tmp/decode-b300-pilot
VIBESIM_PROFILE_RUNTIME=in-image python -m profiling fill --work tmp/decode-b300.json --db profiling/profile_db --output-dir tmp/decode-b300-fill
```

## CuTe correctness and dependencies

`cute_paged_decode` is registered on SM10x. The implementation was run with FlashInfer 0.6.11.post3/CUTLASS DSL 4.5.1 on the host and FlashInfer 0.7.3/DSL 4.8 in the vLLM profiler image. Genuine IKET capture used CUTLASS DSL 4.9. The 192-lane reducer bounds the final 64-element tail and ignores empty splits. A virtual sequence has only one partial page. If a generic caller repeats a partial page, the mapper detects it and evaluates that exceptional row directly rather than reading future tokens; normal block top-k never takes that path. Adversarial full-oracle checks cover normal, ragged, repeated-partial, extreme, singleton and empty rows.

`python tools/msa2-attn/decode/trace_cute.py --help` documents the trace entry point. For a B300 work file pass `--backend cute_paged_decode` or `--backend gluon_paged_tcgen05` to `work.py`. B300 has **not** been run.
