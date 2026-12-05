# Bandwidth for distinct 4 KiB pages on B200

A random permutation of 4 GiB of pages sustained **7.24 TB/s**, including address loads and an additive checksum over every 32-bit word. On the S3 physical page union, the same method sustained **6.91 TB/s**. Random physical placement added 3.9% at S3 relative to sequential IDs in the same indexed kernel. The larger gap in the attention gather comparator includes repeated per-row work and its pipeline.

| Selected bytes | Unique pages | Pool | Fastest flat (µs) | Sequential IDs (µs) | Random IDs (µs) | Random TB/s |
|---|---:|---:|---:|---:|---:|---:|
| S1, 69,578,752 B | 16,987 | 512 MiB | 11.79 | 12.58 | 13.20 | 5.27 |
| S3, 556,466,176 B | 135,856 | 4 GiB | 76.04 | 77.54 | 80.54 | 6.91 |
| 512 MiB | 131,072 | 4 GiB | 73.56 | 75.00 | 78.01 | 6.88 |
| 4 GiB | 1,048,576 | 4 GiB | 569.50 | 572.26 | 593.22 | 7.24 |

S1 and S3 used 16 and 128 independent request tables, respectively, nine rows per request and a 131,072-token context. We deduplicated and reordered the physical page IDs before timing. The numerator counts each selected page once. Both flat controls read the same number of bytes from the same allocation. The sequential-ID column retains the random winner's launch geometry and indirect addressing. The fastest flat column allows a separate launch geometry and computes addresses directly.

Each CUPTI sample displaced 256 MiB before the launch. We screened LDG and TMA implementations and compared the median of three confirmation captures. The first seed was 43117. With a second random order (seed 1729), random/flat times were 13.17/11.79 µs for S1, 80.48/76.04 µs for S3 and 591.72/569.58 µs for a dense 4 GiB permutation. Across the five dense synthetic sizes from 256 MiB to 4 GiB, least-squares fits of time against bytes gave 7.29 TB/s with a 3.25 µs intercept for random IDs and 7.58 TB/s with a 2.61 µs intercept for flat loads.

On the first S3 run, TMA transport with a sampled consumer took 81.17 µs. TMA with a complete additive checksum took 83.97 µs. NCU independently counted 4,295,212,800 DRAM read bytes for the 4 GiB flat control and 4,299,220,736 for the random control, consistent with reading the payload and an additional 4 MiB index array. These isolated read timings omit the attention computation, Q loads, output stores and the cost of constructing the page union.

The bundled raw CSV contains the screen and confirmations. Decompress it and run `summarize.py --out summary.csv captures.csv` to reproduce all families and matched configurations. [Summary](../evidence/unique-pages.csv) · [Raw captures](../evidence/unique-pages-captures.csv.gz) · [NCU counters](../evidence/unique-pages-ncu.csv)
