# B200 MSA2 main-attention decode and verify

The five-slot H128 CuTe kernel takes **134.11 µs at S4** (128 requests, nine rows per request, 128 Ki tokens per request). The four-slot independent-issue kernel took 143.32 µs, the preceding two-plane kernel took 189.67 µs, and the original dual-stream kernel took 229.79 µs. S4 remains 14.11 µs above the 120 µs upper target. On captured DP8 rank steps, launch-weighted latency fell from 13.64 to 11.75 µs in the small regime and from 84.82 to 63.53 µs in the large regime against the paired two-plane baseline. [Paired workload measurements](tools/msa2-attn/decode/evidence/single-pass/five/dp8-medians.csv) · [S4 ladder](tools/msa2-attn/decode/evidence/single-pass/five/ledger.csv)

## Captured workload

Each request contributes nine causal rows. Within each rank step the benchmark uses the individual request lengths captured by the workload lane. Physical KV pages are disjoint across requests. Page placement, sparse selections and tensor values are synthetic. The comparisons use seed 3945 and alternate the order of the two kernels across three cold CUPTI measurements. Each logical call, including any split merge, starts after at least 256 MiB of L2 displacement. K denotes 1,024 tokens. The table gives the median in microseconds. [Rank steps and lengths](tools/msa2-attn/decode/evidence/workload-step-inputs.json) · [Raw timings](tools/msa2-attn/decode/evidence/single-pass/five/dp8.csv)

| DP8 requests @ mean context | Share of regime time | Previous H128 | Released H128 | Released, unit-normal KV |
|---|---:|---:|---:|---:|
| 1 @ 186K | 38.4% | 13.56 | 11.52 | 11.52 |
| 1 @ 96K | 23.2% | 13.34 | 11.56 | 11.55 |
| 2 @ 162K | 14.1% | 14.96 | 12.95 | 12.92 |
| 81 @ 118K | 28.4% | 121.25 | 86.75 | 87.48 |
| 99 @ 147K | 25.5% | 153.21 | 111.84 | 112.92 |
| 34 @ 150K | 18.6% | 63.31 | 49.71 | 50.37 |
| 29 @ 161K | 15.6% | 52.23 | 40.18 | 40.55 |

The first three buckets account for 75.7% of small DP8 verify time. The last four account for 88.1% of large DP8 verify time using the published rounded shares. Across all 16 replayed rank steps, the unit-normal launch-weighted means were 11.73 and 64.18 µs. For uniform 256K contexts, H128 at 32, 64, 128 and 256 requests took 39.58, 70.50, 134.91 and 277.97 µs respectively. [All unit-normal buckets](tools/msa2-attn/decode/evidence/single-pass/five/dp8-normal-medians.csv) · [256K repeats](tools/msa2-attn/decode/evidence/single-pass/five/256k.csv)

On H16, CuTe took 7.70 µs at 1 @ 185K and 9.04 µs at 2 @ 168K. Gluon took 15.77 µs at 5 @ 163K, compared with 19.89 µs for CuTe. At 10 @ 154K CuTe took 20.44 µs and Gluon took 24.52 µs. At 200 @ 161K, 196 @ 123K and 273 @ 151K, Gluon took 160.19, 147.48 and 210.52 µs. At the two 128K H16 continuity points, CuTe/Gluon took 21.32/25.82 µs for S1 and 152.17/103.39 µs for S3. [All 18 TP8 steps](tools/msa2-attn/decode/evidence/single-pass/tp8-registered-medians.csv) · [Continuity measurements](tools/msa2-attn/decode/evidence/single-pass/continuity-ca92e9b8.csv)

## Where the time goes

At S4 the measured flat read/write floor is 84.09 µs. The one-plane QK and PV multiply 270.58 GFLOP, or 65.0 µs at the measured 4.16 PF/s tensor-core rate. The exponential throughput estimate is 68.5 µs. These resources can work concurrently. The ladder gives cumulative wall time with shared-memory staging, score and P credits, the five-slot KV ring and the real persistent schedule. Small negative increments reflect how the consumer changes the timing of the producer. [Flat control](tools/msa2-attn/decode/evidence/stream-controls/continuity-flat.csv) · [Resident MMA control](tools/msa2-attn/decode/evidence/stream-controls/resident-mma.txt) · [Measured S4 stages](tools/msa2-attn/decode/evidence/single-pass/five/ledger.csv)

| Cumulative operation | S2, 4 requests (µs) | S4, 128 requests (µs) |
|---|---:|---:|
| Setup and query/page-map staging | 4.12 | 41.32 |
| Read and check the KV ring | 7.76 | 98.46 |
| Stream with producer/consumer handshakes | 8.48 | 98.76 |
| QK | 9.21 | 98.55 |
| Softmax and publish P | 11.01 | 116.90 |
| PV and local O rescale | 11.44 | 128.16 |
| Normalize and store | 13.12 | 134.11 |
| Complete logical call | 17.28 | 134.11 |

Dropping the residual P plane alone reduced S4 to 168.71 µs. Letting the page producer continue across query rows reduced it to 161.72 µs. Double-buffered queries and maps, vector normalization and 32-byte output stores brought the release to 153.11 µs. In 361ec483 separate warps issue QK and PV. In fcd8238b, packing each physical page ID with its valid-token count and sharing the final denominator buffer made room for a fifth 32 KiB KV slot while preserving both 32 KiB queries. Each pair of softmax warpgroups alternates over 128-token tiles, and the correction warpgroup handles a local rescale when the running maximum crosses its threshold. P stays in two private 32-column TMEM banks. The first tile of each new row waits for the preceding row's final PV before reusing the online state. [One-plane control](tools/msa2-attn/decode/experiments/one-plane.patch) · [Intermediate ladders](tools/msa2-attn/decode/evidence/single-pass/ledger.csv) · [Registered kernel](profiling/runners/attention/sparse_shared_kv_cute_stream/ptx.py)

In the S4 IKET capture of the registered kernel, CTA zero's KV loader spent 0.51 µs waiting for the eight page maps and 62.66 µs waiting for 123 reusable KV slots. The prep warp spent 61.31 µs staging seven subsequent rows. The PV issuer spent 82.43 µs waiting for P across 128 visits. Softmax warp zero spent 61.82 µs computing exp, summing and publishing P across 64 visits. These instrumented intervals overlap. The cold ladder measures 18.35 µs of exposed softmax work after QK, 11.25 µs for PV/rescale and 5.95 µs for the epilogue. [Per-warp ranges](tools/msa2-attn/decode/evidence/single-pass/iket.csv) · [Perfetto capture](tools/msa2-attn/decode/evidence/single-pass/five-s4.pftrace.gz)

Random placement alone had a smaller cost. A checksum over every word of 1,048,576 distinct, randomly ordered 4 KiB pages took 593.22 µs (7.24 TB/s). Sequential IDs through the same loader took 572.26 µs and flat reads took 569.49 µs. On the S3 page union, the corresponding measurements were 80.54, 77.54 and 76.04 µs. Placement added 3.9% over matched sequential addressing on that shape. [Probe, second seed and NCU evidence](tools/msa2-attn/decode/page-floor-study/RESULTS.md)

NCU recorded 601.33 MB of DRAM reads on the ring-only rung and 600.10 MB on the full kernel. Full-kernel tensor activity was 48.2% of elapsed peak, compared with 44.4% for the four-slot independent-issue kernel. The profiled full call took 146.34 µs, versus 134.11 µs under the cold CUPTI harness. [Release counters](tools/msa2-attn/decode/evidence/single-pass/five/counters-s4.csv) · [Previous counters](tools/msa2-attn/decode/evidence/single-pass/issue/counters-s4.csv)

## Numerical qualification and registration

All 32 captured H128 workload/distribution combinations and their 32 tile-P comparisons passed. The B200 host and pinned vLLM profiler image each ran 147 gated structural and numerical comparisons across H16/H128 CuTe and H16 Gluon, plus 23 gated H128 domain cases. All passed. The worst eligible-head relative L2 on the H128 structural suite was 5.31%, and on the full captured workload it was 2.54% or less. The image assembled all four split counts for SM100a and SM103a. The ten regression tests passed on B200, including the deliberately dropped page. [Per-suite counts](tools/msa2-attn/decode/evidence/single-pass/five/qualification.csv) · [Test result](tools/msa2-attn/decode/evidence/single-pass/five/pytest.txt)

The componentwise limit is 1/64 + (5/64)S, with exact zero when S is zero, where S is the FP32 sum of absolute value contributions. Heads with reference norm at least one tenth of the contribution norm must also meet 6% relative L2. Report-only signed cancellation at 9, 36 and 1,152 rows produced zero for the FP32 value 0.000030517578125 on all three registered paths tested. On the H128 +448 saturation fixtures, maximum absolute error reached 0.976. These observations are retained in the records. The production kernels use one fixed pass over the selection, with geometry-based dispatch and local rescaling. [Domain diagnostics](tools/msa2-attn/decode/evidence/single-pass/five/domain.jsonl.gz) · [Numerical standard](profiling/runners/attention/sparse_shared_kv_oracle.py)

H128 CuTe uses the five-slot persistent stream at fcd8238b. CuTe uses the checksum-verified small explorer freezes through 18 verify rows, committed in df47f48a. The H128 kernel SHA-256 is `1c322976900445a961b165a717caa3ffd982fd0ad38cdcf769edc9483fbe3572`, and H16 is `57e091e49289cc23af3856277b2f33acb1d1262b631d1ab3fa75c5baa2e03cdf`. H16 then uses online softmax on the larger supported shapes. Its frozen medium path exceeded 6% relative L2 on the isolated +8 channel at 5 and 10 requests. H16 Gluon uses the fixed-work v4 split/merge source `c79ee4b7890ec7b5fb327b2f992ebe3cc0d92a74e73d62bd49504d9171a24df8`. The previously qualified compensated replay was retired in 29141ff8 under the fixed-work decision. [Registered small sources](profiling/runners/attention/sparse_shared_kv_small) · [H16 domain comparison](tools/msa2-attn/decode/evidence/single-pass/domain-online.jsonl.gz)

The simulator contains all 12,024 B200 decode keys across four backends. The H128 CuTe refresh in edee2acd replaced exactly 1,503 measurements and retained all 10,845 other records, including 324 prefill rows. The Rust cost lookup covered all 34 captured rank steps. The H16 Gluon refresh is in c88a23b7 and H16 CuTe is in a5e8b915. The B300 work files contain 48 pilot, 12,024 full-grid and 136 workload specs. B300 execution count is zero. [Row provenance](tools/msa2-attn/decode/evidence/single-pass/profile-fills.csv) · [Simulator coverage](tools/msa2-attn/decode/evidence/single-pass/sim-coverage.csv) · [B300 work files](tools/msa2-attn/decode/work)
