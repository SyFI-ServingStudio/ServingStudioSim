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
