# MSA2 block indexer on B200

The two-launch indexer beat the previous three-kernel selection chain at all 27 small-batch target points, with speedups of **1.18–1.91×**. The incumbent won all four large-batch comparisons. Each request supplied nine verify rows and all 16 replicated index heads. These are per-layer selection times. Query preparation, key compression, cache append, and main attention have separate costs.

| Requests per rank | Final context | Existing chain, µs | Fused, one launch, µs | Fused, two launches, µs | Chain / two launches |
|---:|---:|---:|---:|---:|---:|
| 1 | 50K | 17.04 | 10.79 | 9.26 | 1.84× |
| 1 | 185K | 19.81 | 13.45 | 11.88 | 1.67× |
| 1 | 302K | 25.35 | 16.01 | 13.25 | 1.91× |
| 2 | 104K | 18.08 | 13.39 | 12.06 | 1.50× |
| 2 | 168K | 19.98 | 15.31 | 13.73 | 1.46× |
| 2 | 302K | 26.80 | 19.66 | 16.24 | 1.65× |
| 5 | 163K | 25.91 | 20.76 | 17.98 | 1.44× |
| 10 | 154K | 29.54 | 30.41 | 24.10 | 1.23× |
| 100 | 120K | 108.89 | 241.51 | 129.14 | 0.84× |
| 270 | 160K | 321.82 | 599.09 | 410.34 | 0.78× |

Both fused paths use the same paged MXFP4 inputs. A CTA reads each tile of 128 compressed keys for all nine query rows and issues two native FP4 MMA instructions. Its consumer warps take the maximum over 16 heads and four keys per block, normalize by √128, then round to FP16. The resulting bit planes occupy two bytes per candidate block per row. Eight radix passes select the top 128. Smaller block IDs win ties, output IDs are sorted, and the first and current block always have reserved places. A context of at most 2,048 tokens needs one enumeration launch.

The cooperative grid scores, synchronizes and selects in one launch. The split scorer launches one final selection CTA per row. Removing the tail predicate for full three-row groups reduced the split scorer from 82 to 60 registers per thread in the official image, allowing two 512-thread CTAs per SM. At 5 requests and 163K tokens the split scorer took 12.98 µs and the merge took 5.05 µs.

The paired measurement uses the same query and key bytes, scattered page table and row ends for all three paths. CUPTI counts GPU-active time. A 256 MiB read displaces L2 before each invocation, so consecutive kernels can reuse their intermediates. The incumbent uses DeepGEMM weighted positive logits, TileLang block max and DeepSelect. Its head reduction and forced-block behavior differ from the MSA2 equations. It supplies the existing timing proxy. Its shared schedule takes another 3.5–3.7 µs at the four headline small points, once per step across layers. [Paired measurements](tools/m4-indexer/results/paired.jsonl)

Three additional runs used unequal lengths within each batch. At mean contexts of 168K, 163K and 154K, respectively, the fused/chain times were 13.84/20.83 µs (2 requests), 21.25/33.84 µs (5), and 30.73/38.65 µs (10). The longest request was 1.4×, 1.7× and 1.95× the mean. Relative to uniform input, the fused time rose 0.8%, 18.2% and 27.5%. The simulator uses the mean final context across requests, so it does not capture this skew penalty. [Length vectors and timings](tools/m4-indexer/results/ragged.jsonl)

## Floors and phase costs

The logical cache contains 68 bytes per four original tokens, including four scale bytes. TMA fetches whole 64-key pages. The library floor uses the measured B200 read surface, and the independent flat-read probe retains the fastest of three validated read-and-reduce tile sizes. Repeating the actual FP4 MMA pair 64 and 128 times per key tile at 10×9/154K took 139.79 and 267.85 µs. The difference gives 7.10 PFLOP/s. The compute floor divides the causal dot-product count by that rate.

| Requests / context | Logical key MB | Library / local flat read, µs | MMA floor, µs | Paged loads and synchronization | + MMA | + TMEM readout | + head max | + bit planes | + selection | Full diagnostic, µs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 / 185K | 3.15 | 2.88 / 2.73 | 0.24 | 5.37 | 0.57 | 0.74 | 0.29 | 0.34 | 4.60 | 11.91 |
| 2 / 168K | 5.71 | 3.30 / 2.91 | 0.44 | 6.08 | 0.94 | 0.71 | 0.45 | 0.47 | 5.11 | 13.77 |
| 5 / 163K | 13.86 | 4.56 / 5.15 | 1.06 | 7.50 | 2.45 | 0.91 | 1.06 | 1.03 | 4.95 | 17.89 |
| 10 / 154K | 26.18 | 6.24 / 7.86 | 2.00 | 9.51 | 4.51 | 1.13 | 1.97 | 1.92 | 5.03 | 24.07 |
| 100 / 120K | 204.00 | 29.83 / 29.81 | 15.58 | 38.82 | 39.42 | 7.99 | 16.37 | 18.41 | 8.66 | 129.66 |

The phase columns give consecutive differences between six CUDA specializations of the same launch schedule. They include overlap and can be negative. The memory and compute floors are independent reference times. At 5/163K the empty scoring grid took 3.25 µs. Running its load and barrier loop against one shared page per request took 8.29 µs, versus 7.44 µs with distinct contiguous pages and 7.50 µs with scattered pages. Distinct-page order explained 0.05 µs at this point. Per-warp globaltimer samples from eight scoring CTAs gave a median 2.43 µs from setup to the consumers' first result and 4.05 µs from there through the last tile. In the selection CTA the eight radix passes occupied 2.98 µs. Warp intervals run concurrently. At 270/160K, the two physical kernels measured 387.08 µs for scoring and 28.16 µs for selection. [Full ledger](tools/m4-indexer/results/ledger.csv) · [CUPTI runs](tools/m4-indexer/results/ledger.jsonl) · [Warp timestamps in ns](tools/m4-indexer/results/globaltimer.json.gz)

## Correctness and precision

The 40 validation cases compared every returned ID and padding slot with an independent PyTorch reference using FP32 dots and FP16 ranking. Both backends matched exactly. Cases included widths 1–9, 1M context, page and block boundaries, forced blocks, all ties, positive and negative overflow, ragged invalid pages, multiple waves of requests, and CUDA Graph replay with changed queries and poisoned outputs. Every canonical measurement also checked all rows for the first, middle and final request. [Validation cases](tools/m4-indexer/results/native-validation.jsonl)

Against ranking the same dequantized inputs entirely in FP32, recall was 99.70–100% across the 31 workload points. A deliberately wide scale distribution dropped recall to **4.77%**. Between 2,656 and 5,667 eligible blocks per row rounded to positive infinity, making ID order decide the cutoff. For seeded Gaussian inputs measured before FP4 quantization, recall was 74.83%, 73.83% and 73.78% at 104K, 163K and 302K. FP16 ranking alone retained 100% on those Gaussian samples. These synthetic tests measure selection agreement. [Precision results](tools/m4-indexer/results/rounding.txt)

## Simulator, prefill and reproduction

The simulator registers `fused_block_indexer_decode` with `split_context` and `cooperative_grid`. At each input, `CompressedBlockIndexerOp` compares the faster cached fused time against the sum of the incumbent's three leaves. Only the winning path contributes time and energy. The incumbent builds one shared schedule when it wins. Earlier databases can still price the old path. [Rust cost grid](simulator/src/timing/kernels/fused_block_indexer_decode.rs) · [Op wiring](simulator/src/op/attention/compressed_block_indexer.rs)

The simulator chose the hardware winner at **31/31** uniform targets. Across the 30 off-grid targets, median absolute error of the fused cache estimate against a direct canonical measurement was 3.00%, p90 was 5.75%, and maximum was 6.99%. The remaining target, 128×9/131072, was on the grid. Six Rust op tests passed, and a separate test with the shipped database checked per-leaf costs and schedule accounting. The timer suite passed 21 tests and skipped two. [Per-point estimates and decisions](tools/m4-indexer/results/ledger.csv)

At 8,192 prefill rows, the exact grouped logits-and-block-max prototype took 1,360.1 µs at 94K and 2,372.3 µs at 166K. The existing logits and block-max leaves total 346.0 and 628.6 µs, including logits alone at 263.9 and 496.8 µs. The simulator retains its existing prefill path. [Prefill probe](tools/m4-indexer/prefill.py) · [Incumbent costs](tools/m4-indexer/results/baseline.json)

**Frozen artifacts.** CUDA source `35196151`, canonical profiler stamp `d1f62594`, and data commit `0ccee48c` on `m4-indexer`. Each backend has 120 B200 rows for one query row per request and 150 for nine. SQLite integrity and the complete set of 540 keys were checked. The database SHA-256 is `5a25b903f513567b617b73c1d172f5f2f2ee19115e62531b491d0f7dfedc3a25`. [B200 database](profiling/profile_db/fused_block_indexer_decode.db) · [CUDA scorer and dispatch](profiling/runners/attention/block_indexer_native/indexer.cu)

The DeepInfer image `vibesim-profiler-deepinfer:2c7a71d2b5a109a7` used nvcc 13.3.73. The sm_100a and sm_103a release libraries have SHA-256 hashes `01747cb41959c9218ce486bf218c6a271a772ef449ff0dd9ce46b6d7031f2a5e` and `e427ae4862932eb74faa360ea8793ccbc49bc00eb3d353d762e17e68bff74366`, respectively. B300 has compile coverage. The coordinator can collect its 540 hardware rows from the same revision using the following command on B300. [B300 work file](tools/m4-indexer/work_fused_b300.json)

```bash
uv run python -m profiling fill --work tools/m4-indexer/work_fused_b300.json \
  --db profiling/profile_db --output-dir logs/fused_block_indexer_b300
```

## Round 2 — large-batch verify and prefill

On B200, the persistent paged scorer beat the materialized three-kernel chain at all 12 measured decode points (4–2000 requests, nine verify rows each) and all ten prefill points (one request, 2048 or 8192 rows, 64K–448K final context). Each comparison uses the same FP4 query, scattered key cache and causal row ends. The incumbent prefill receives its contiguous copy of K and scales before timing. CUPTI measures the complete GPU-active selection boundary after a 256 MiB L2 displacement. The chain uses its existing weighted-ReLU logits proxy. The persistent path implements the MSA2 max over heads and compressed keys. Shared decode schedule setup and query/key preparation are outside these times. [Decode measurements](tools/m4-indexer/results/round2/decode.jsonl) · [Prefill measurements](tools/m4-indexer/results/round2/prefill.jsonl)

| B200 verify, requests × 9 | Final context | Chain, µs | Persistent, µs | Speedup |
|---|---:|---:|---:|---:|
| 4 | 160000 | 22.47 | 14.10 | 1.59× |
| 10 | 154000 | 29.14 | 19.47 | 1.50× |
| 16 | 131072 | 32.76 | 20.92 | 1.57× |
| 31 | 150000 | 52.41 | 37.06 | 1.41× |
| 64 | 131072 | 78.03 | 54.52 | 1.43× |
| 100 | 120000 | 109.45 | 73.21 | 1.49× |
| 128 | 131072 | 138.73 | 98.42 | 1.41× |
| 200 | 150000 | 240.85 | 173.36 | 1.39× |
| 270 | 160000 | 326.25 | 247.72 | 1.32× |
| 512 | 131072 | 490.13 | 342.56 | 1.43× |
| 1024 | 131072 | 944.48 | 654.25 | 1.44× |
| 2000 | 131072 | 1819.12 | 1243.28 | 1.46× |

| B200 prefill final context | 2048 rows chain, µs | 2048 persistent, µs | 8192 rows chain, µs | 8192 persistent, µs |
|---:|---:|---:|---:|---:|
| 64000 | 111.99 | 94.07 | 380.23 | 297.34 |
| 94000 | 162.92 | 126.62 | 535.22 | 407.51 |
| 166000 | 247.20 | 208.04 | 805.13 | 716.75 |
| 262144 | 354.71 | 300.25 | 1181.46 | 1062.92 |
| 448000 | 579.22 | 510.86 | 1964.99 | 1877.11 |

The scorer assigns one persistent CTA per SM. A verify query tile holds all nine rows of one request. The scorer loads the keys and scales of each page once for those nine rows. Prefill uses eight-row tiles. The native MXFP4 MMA pipeline rotates three 128-key accumulators, reads four rows at a time from tensor memory and computes the head and four-key maxima in registers. It writes two bytes per candidate block per row. The second launch transposes those ranks into bit planes in registers, takes eight radix steps, then emits the selected IDs in ascending order with a fixed-depth search. Contexts with at most 128 blocks require one enumeration launch. Equal scores favor the smaller ID, and the first and local blocks have reserved ranks. The row ends and context dimensions determine task counts. The ranking algorithm has fixed work for each geometry. [CUDA scorer](profiling/runners/attention/block_indexer_stream/mainloop.cuh) · [Selection](profiling/runners/attention/block_indexer_stream/dense_select.cuh)

At 10 requests and 154K context, the original partition assigned 150 tasks to 148 SMs. Two CTAs had to drain their pipelines and process a second task. Giving each task eight context tiles instead of seven reduced this same-input run from 24.08 to 19.64 µs. At 16 requests and 131072 context, ten tiles per task reduced 26.10 to 20.99 µs. The final dispatcher uses the available SM count and active query tiles to fit this case in one wave. [Partition trial](tools/m4-indexer/results/round2/partition-trial.jsonl)

### Floors and phase accounting

The first three time columns below are independent lower-bound references. The key floor covers one logical read of the compressed cache per request. The select floor uses the memory-bound library surface for reading the compact ranks and writing the IDs. The MMA floor divides the causal FP4 dot count by **7.258 PFLOP/s**, measured on this B200 by adding 64 native MMA pairs per tile at 10 requests and 154K context. The timed kernel then adds the paged loader, MMA, TMEM readout, maxima, encoding/stores and merge in order. The six phase columns begin with the measured loader time, then give the successive differences. They sum to the diagnostic boundary. Their values include overlap and occupancy changes. All times are µs. [Raw runs](tools/m4-indexer/results/round2/ledger.jsonl) · [Complete ledger with loader controls and warp medians](tools/m4-indexer/results/round2/phase-ledger.csv)

| Input | Key read | MMA | Select I/O | Loader | + MMA | + TMEM | + max | + encode/store | + merge | Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 × 9 / 154K | 6.24 | 1.96 | 2.72 | 9.07 | 0.43 | 0.23 | 0.68 | 2.77 | 6.22 | 19.41 |
| 31 × 9 / 150K | 13.29 | 5.90 | 3.29 | 18.84 | 0.48 | 0.49 | 1.41 | 8.47 | 7.60 | 37.30 |
| 100 × 9 / 120K | 29.83 | 15.24 | 4.54 | 38.79 | 0.56 | 1.11 | 2.17 | 19.87 | 10.53 | 73.03 |
| 270 × 9 / 160K | 99.83 | 54.85 | 9.28 | 118.91 | 4.82 | 3.11 | 12.51 | 74.08 | 34.08 | 247.52 |
| 2000 × 9 / 131072 | 594.35* | 332.87 | 41.97 | 680.82 | 21.27 | 19.71 | 58.27 | 340.33 | 122.59 | 1242.99 |
| 2048 / 64K | 2.65 | 18.20 | 5.03 | 33.15 | 3.98 | 2.10 | 9.12 | 28.20 | 17.03 | 93.59 |
| 2048 / 448K | 3.58 | 129.16 | 18.05 | 167.83 | 27.05 | 16.19 | 54.13 | 177.97 | 66.26 | 509.43 |
| 8192 / 94K | 2.70 | 103.91 | 15.72 | 122.76 | 21.92 | 14.37 | 51.55 | 141.21 | 55.97 | 407.78 |
| 8192 / 166K | 2.83 | 187.13 | 25.49 | 208.19 | 39.17 | 25.92 | 87.49 | 248.67 | 105.34 | 714.78 |
| 8192 / 448K | 3.58 | 513.08 | 63.53 | 562.67 | 67.91 | 62.42 | 228.14 | 689.93 | 263.53 | 1874.59 |

\* At 2000 requests, 4.46 GB exceeds the measured library surface. The table uses the fastest validated local flat-read probe at that size. At 100/120K, the local flat read took 29.6 µs. Paged transfer and synchronization took 36.99 µs with contiguous pages and 38.82 µs with scattered pages. Once the loads and MMA overlapped, producing the compact ranks added 19.87 µs and their selection added another 10.53 µs.

Prefill reuses each request's small K cache in L2 across query tiles. At 8192/448K, one logical K read is 7.62 MB. The CTA schedule requests 7.73 GB of page transfers over the chunk, calculated from the page ranges and ring reuse. This is traffic requested by the program, with cache hits included. The loader took 542.52 µs on contiguous pages and 562.99 µs on scattered pages. Encoding and storing ranks added 689.93 µs, and the merge added 263.53 µs. Per-warp globaltimer medians from the traced selection grid were 2.91 µs to load/transpose, 3.55 µs for the radix passes, 0.42 µs for prefix counts and 0.54 µs to emit. Multiple waves of CTAs process the 8192 rows. The uninstrumented binary supplies all performance measurements. [Warp timestamp samples](tools/m4-indexer/results/round2/traces)

### Correctness and precision

The frozen implementation passed the original 20 structural inputs at both schedules, including deterministic ties and forced first/local IDs. The suite checked every ID, padding slot, and graph replay where specified. At the 22 paired points, sampled recall against ranking the supplied MXFP4 operands with FP32 scores was 99.80–100%. On three normalized Gaussian fixtures, **104,990** sampled natural block scores matched FP32 accumulation rounded to FP16 exactly. Their relative L2 error against FP32 scores was 0.0217%, and the largest elementwise error used 0.30% of the tolerance. Compared with the original Gaussian inputs before FP4 quantization, top-128 recall was 72.27–77.34%, and score relative L2 was 6.53–6.54%. The earlier overflow fixture also applies to this FP16 ranking contract. [Validation and numeric results](tools/m4-indexer/results/round2/validation.jsonl)

### Simulator decisions and registration

The op compares the full selection boundary at each input. Decode evaluates both existing fused backends, the new persistent backend, and the materialized chain. Prefill sums one persistent launch pair for each distinct request piece in a packed chunk and compares this sum with the three packed incumbent leaves. Only the winning leaves contribute latency and energy. In the real-DB test, a two-chunk prefill selected the persistent path. For 128 requests contributing four rows each, the op selected the packed incumbent. [Op wiring and integration test](simulator/src/op/attention/compressed_block_indexer.rs)

The simulator selected the measured hardware winner for **all 12 round-2 decode and all ten prefill points**. Across all 38 decode shapes from both rounds it matched 31. On the other seven, all at one or two requests, the selected older split kernel cost 0.09–0.57 µs more in the direct comparison. The persistent cache's median/max absolute timing error against direct canonical rows was 1.23%/5.43% across the 38 decode shapes and 0.14%/4.46% across ten prefill shapes, including grid points. Large-batch costs use the mean final context. Within-batch length skew remains a source of prediction error. [Decode decisions](tools/m4-indexer/results/round2/decode-decisions.csv) · [Prefill decisions](tools/m4-indexer/results/round2/prefill-decisions.csv) · [All three decode schedules on matched inputs](tools/m4-indexer/results/round2/decode-schedules.jsonl)

B200 has **507 new unique measurements** under `persistent_tiles`. Decode has 144 single-row and 177 nine-row measurements. Prefill has 186 measurements. Commit `03259e7e` adds the initial 507 at source `d45a7f59`. The final partition policy is `2b15fb85`. Exactly 20 of the 507 work items changed launch partition on B200, and data commit `956222a3` replaces those 20 measurements. The other 487 execute the original partition and retain its provenance. All 540 existing fused decode rows were preserved. The refresh verified every expected key, SQLite integrity, and zero flagged outliers. Six unit tests and the live-DB integration test passed. [Decode DB](profiling/profile_db/fused_block_indexer_decode.db) · [Prefill DB](profiling/profile_db/fused_block_indexer_prefill.db)

The CUDA body built for sm_100a and sm_103a in the pinned DeepInfer image. B300 has offline compilation coverage and a 507-spec work list. The frozen source, build hashes, qualification measurements and profiler registration are in the READY manifest. [READY](tools/m4-indexer/frozen/persistent_tiles/READY) · [SHA256 manifest](tools/m4-indexer/frozen/persistent_tiles/SHA256SUMS) · [B300 work](tools/m4-indexer/work_stream_b300.json)

On a B300 profiling host, collect the hardware rows with the following command.

```bash
uv run python -m profiling fill --work tools/m4-indexer/work_stream_b300.json \
  --db profiling/profile_db --output-dir logs/persistent_block_indexer_b300
```

Regenerate the cost comparisons and the ablation ledger from the shipped B200 evidence with the matching simulator binary.

```bash
cargo build -p simulator --bin simulator
PYTHONPATH="$PWD" uv run --no-sync python tools/m4-indexer/report_stream.py
```
