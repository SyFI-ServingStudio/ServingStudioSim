# B200 MSA2 decode requalification

**H16 Gluon replay is registered, and H128 CuTe is released from its numerical hold.** All nine frozen Gluon H16 artifacts, H128 CuTe, split decode, Triton and the FlashMLA port passed both gates on B200. The active profiler database now contains 12,024 decode/verify measurements. Prefill exposed one independent selection defect in the registered TRTLLM wrapper on both head counts. [Per-case records and summary](tools/msa2-attn/decode/evidence/requalification)

## Numerical standard

For every output component, the FP32 oracle computes the exact-reference sum $r=\sum_j p_jv_j$ and the contribution magnitude $S=\sum_j p_j|v_j|$ over the same causally visible selection, preserving repeated pages. The primary gate requires $|o-r|\leq 1/64+(5/64)S$. At $S=0$ the output must be exactly zero. For each nonzero row/head with $\|r\|_2\geq0.1\|S\|_2$, relative L2 must also be at most 6%. Nonfinite values fail. Empty/singleton cases, changed graph inputs, shuffled selections and known nonzero random heads have additional checks. A negative control drops one of two equal-weight pages with values 1 and 7 from the native Triton call. The result changes from 4 to 1 and fails the primary check on all 3,072 components. [Oracle](profiling/runners/attention/sparse_shared_kv_oracle.py) · [Regression tests](tests/test_sparse_shared_kv_qualification.py)

For normal weights, the E4M3 rounding error contributes at most $2^{-4}S$. Allowing a BF16 split partial and a BF16 output gives a combined coefficient of $(1+2^{-4})(1+2^{-8})^2-1=0.070817$. The relative tolerance of 0.078125 includes margin. For a subnormal unnormalized weight, half a weight step is $2^{-10}$, and its absolute contribution depends on the value and denominator. A BF16 underflow floor alone rejected an honest single-plane E4M3 calculation when every ninth query was amplified by 16. We calibrated the absolute term from that FP8 calculation with independent seeds and a fixed rule. The largest positive excess over the relative allowance was 0.004164897. A twofold margin followed by upward binary rounding gave 0.015625 in output units. This is an empirical absolute allowance for the tested input range. [Derivation and reproduction](tools/msa2-attn/decode/README.md) · [84 calibration cases](tools/msa2-attn/decode/evidence/requalification/calibration.csv)

| Independent format calibration | Cases | Worst per-case p50 | Worst p95 | Worst p99 | Global max error/S | Max absolute excess |
|---|---:|---:|---:|---:|---:|---:|
| Captured shapes, bounded KV | 34 | 0.000799 | 0.002322 | 0.003066 | 0.006685 | 0 |
| Captured shapes, unit-normal KV | 34 | 0.000800 | 0.002339 | 0.003131 | 0.014164 | 0 |
| Unit-normal Q/KV, every ninth Q ×16 | 16 | 0.000863 | 0.003501 | 0.017402 | 1.000000 | 0.004165 |

Percentiles use up to 65,536 evenly spaced output components per fixture. Maxima and gate decisions use every evaluated component. In the first two rows, bounded and unit-normal KV share the captured request lengths, page placement and queries. The FP8 format calculation uses seed 6343 for those shapes and seeds 7219 and 8167 for the amplified-query fixtures. Candidate checks use seeds 1729 and 42931 respectively. Values and indices in these replays are synthetic. [Captured decode lengths](tools/msa2-attn/decode/evidence/workload-step-inputs.json)

## Decode results

Each H16 entry covers 68 structural and numerical fixtures, eight unit-normal or amplified-query fixtures and 36 workload replays (18 TP8 steps with each KV distribution). Each H128 entry covers the same 76 fixtures and 32 workload replays (16 DP8 steps with each distribution). A case checks every row, head and value channel. All 1,776 host backend/case combinations passed. The pinned vLLM profiler image independently passed 76 cases each for H16 replay, H16 adaptive and H128 CuTe.

| Backend | H | Cases | Max error/S | Workload max error/S | Workload max vs encoded P/S¹ | Primary | Secondary (peak relative L2) |
|---|---:|---:|---:|---:|---:|---|---|
| `gluon_decode` | 16 | 112 | 0.99686 | 0.010927 | 0.0015459 | pass | pass, 5.600% |
| `gluon_decode_h16_overlap` | 16 | 112 | 0.99686 | 0.010927 | 0.0015459 | pass | pass, 5.600% |
| `gluon_decode_splitmerge` | 16 | 112 | 0.99686 | 0.010927 | 0.0015459 | pass | pass, 5.600% |
| `gluon_decode_v1` | 16 | 112 | 0.99686 | 0.010203 | 0.0015459 | pass | pass, 5.600% |
| `h16_compensated_adaptive` | 16 | 112 | 0.995885 | 0.0013441 | 0.0011723 | pass | pass, 0.238% |
| `h16_compensated_balanced` | 16 | 112 | 0.22959 | 0.0013441 | 0.0011723 | pass | pass, 0.230% |
| `h16_compensated_page_mask` | 16 | 112 | 0.22959 | 0.0013441 | 0.0011723 | pass | pass, 0.230% |
| `h16_compensated_replay` | 16 | 112 | 0.995885 | 0.0013441 | 0.0011723 | pass | pass, 0.238% |
| `h16_compensated_single_buffer` | 16 | 112 | 0.22959 | 0.0013441 | 0.0011723 | pass | pass, 0.230% |
| `cute_paged_decode` | 128 | 108 | 0.989792 | 0.0013292 | 0.0012309 | pass | pass, 0.265% |
| `split_decode` | 16 | 112 | 0.99686 | 0.010927 | 0.0013682 | pass | pass, 5.600% |
| `split_decode` | 128 | 108 | 0.999997 | 0.011398 | 0.0015888 | pass | pass, 5.809% |
| `triton` | 16 | 112 | 0.99686 | 0.0095514 | 0.0011571 | pass | pass, 3.405% |
| `triton` | 128 | 108 | 0.999997 | 0.010584 | 0.0012157 | pass | pass, 3.663% |
| `flashmla_port` | 16 | 112 | 0.99686 | 0.010927 | 0.0014976 | pass | pass, 5.600% |
| `flashmla_port` | 128 | 108 | 0.999997 | 0.015637 | 0.0015888 | pass | pass, 5.809% |

¹ Both “error/S” columns compare the BF16 output to FP32 QK/softmax/PV. The encoded-P column gives $|o-r_{P8}|/S$. It uses the first, middle and last rows of each workload and recomputes PV in FP32 after reproducing the path's probability encoding, scales and tile/split schedule. Its denominator uses weights before the E4M3 cast. QK accumulation order and SFU approximations can differ from the hardware. The records also report the full-workload comparison to a common max-shifted single E4M3 plane and a separate periodic-logit probe. These extra evaluations use existing cases and do not increase the counts. [Both reference comparisons](tools/msa2-attn/decode/evidence/requalification/summary.csv) · [Encoding implementation](tools/msa2-attn/decode/probability_reference.py)

On the original alternating-sign input ($Q=0.5$, key difference $2^{-9}$, values ±1), $r=3.0517578125\times10^{-5}$ and $S=1$. H128 CuTe and eight H16 freezes returned zero. H16 replay reproduced the FP32 result exactly. In replay’s former failure with grouped signs, alternating padding and $Q=2^{-5}$, host absolute error/S was $3.5763\times10^{-7}$ and image absolute error/S was $9.5367\times10^{-7}$. These nearly cancelling heads pass the primary gate and fall below the secondary gate’s conditioning cutoff. [Host fixtures](tools/msa2-attn/decode/evidence/requalification/decode.jsonl.gz) · [Image fixtures](tools/msa2-attn/decode/evidence/requalification/image-decode.jsonl.gz)

The largest normalized errors occur on the amplified-query controls when S itself is tiny. At H16 replay’s worst component, absolute error was $1.7974\times10^{-5}$ and S was $1.8048\times10^{-5}$. At H128 CuTe’s worst component they were $2.1490\times10^{-6}$ and $2.1712\times10^{-6}$. On the captured steps, the worst per-case p99 error/S was 0.000539 for H16 replay and 0.000540 for H128 CuTe. [Amplified-query results](tools/msa2-attn/decode/evidence/requalification/decode-normal.jsonl.gz) · [Workload results](tools/msa2-attn/decode/evidence/requalification/decode-workload.jsonl.gz)

## Registration, measured timings and simulator coverage

H16 dispatch uses the byte-identical `h16_compensated_replay/kernel.py` under `../m4-explore/x-gluon-dec/frozen/`. Its SHA-256 is `827d696ff4dc6a52b6d8370deacceb1f2750f753335f2b0713c2f6b0fbc31642`. All 11 entries in manifest `4307f8459e1ad88c1db5291820e2ff2495ac9229a9e929e40970ac817a80430e` verified. H128 retains the CuTe final-wave implementation from `d5c78147`. Its PTX template SHA-256 is `b3738c3ba5469c426445c1f3a7105bb441f36de3c82bcf8a0edcfb563fdf79df`. The FlashMLA port passed as the existing external comparator. Its frozen library at `../m4-explore/x-flashmla-dec/frozen_final/msa2.so` has SHA-256 `a14e81b33e49025d56626a401e4eb95187af73934a4b57ccb9407b4b109f1a7d`. [Nine audited freeze paths and SHA-256 digests](tools/msa2-attn/decode/evidence/stream-final/h16-withdrawal.txt) · [CuTe and Gluon release records](tools/msa2-attn/decode/evidence/stream-final/qualification.json) · [External comparator and registered backend history](HANDOFF.md)

| TP8 B200, µs per complete call | H16 replay | H16 adaptive |
|---|---:|---:|
| Small, 10 captured steps | **12.05** | 12.12 |
| Large, 8 captured steps | 157.01 | **155.78** |

The comparison used four interleaved cold-L2 CUPTI measurements per backend per step, bounded KV at seed 1729 and at least 256 MiB of displacement before each timed call. We took the median at each step and renormalized the captured launch counts within each regime. Replay was 0.07 µs faster at small batch and 1.23 µs slower at large batch. We selected replay under the requested freeze preference. The earlier CuTe ablation ledger measured 3.98 µs for setup and page mapping at DP8 one request/186K and 13.51 µs for the completed split call. No kernel body changed in this requalification. [Paired H16 timings](tools/msa2-attn/decode/evidence/requalification/paired.csv) · [Measured stage costs and floors](tools/msa2-attn/decode/LEDGER.md)

Registration commit `815f86e2` supplied the source for the fresh 1,503-row H16 fill in `vibesim-profiler-vllm:7985875755474f91`, B200 pool allocation 26948. The fill used the earlier, stricter absolute floor on the sampled profiler rows and completed with zero failures. Code commits `5247e377` and `9ad6d76e` implement and calibrate the two gates. The final path-specific P comparisons and native dropped-page regression are in `02299cd6`. Data commit `6dc70999` uses `launcher kernel-profile merge-db`. All 10,845 pre-existing semantic rows and their run provenance matched after the merge. The database has 3,006 B200 decode/verify rows per registered backend and 324 prefill rows. The full grids include widths one through nine. Rust confirmed in-grid coverage on all 34 representative workload coordinates and reproduced exact 9-row/32K DB controls. The B300 work files cover 48 pilot, 12,024 full-grid and 136 workload specs. B300 execution is unmeasured. [Fill receipt](tools/msa2-attn/decode/evidence/b200-stamped-fills.json) · [Simulator checks](tools/msa2-attn/decode/evidence/requalification/sim-coverage.csv) · [B300 work](tools/msa2-attn/decode/work)

## Prefill results for integration

The audit reads the registered prefill implementations at `wt-m4-attn@08b85fcf`. Each of the seven backend/head combinations ran 62 numerical and structural cases and 30 captured workload shapes with unit-normal queries and bounded synthetic KV. All 210 backend/workload combinations passed both gates. The TRTLLM wrapper failed four structural cases per head count, including multi-request ragged inputs, an outlier variant, changed graph metadata, and a duplicated causal tail. [Prefill fixtures](tools/msa2-attn/decode/evidence/requalification/prefill.jsonl.gz) · [Prefill workload results](tools/msa2-attn/decode/evidence/requalification/prefill-workload.jsonl.gz)

| Backend | H | Cases | Max error/S | Workload max error/S | Workload max vs encoded P/S¹ | Primary | Secondary (peak relative L2) |
|---|---:|---:|---:|---:|---:|---|---|
| `sm100_paged_umma` | 16 | 92 | 0.996925 | 0.054727 | 0.0038835 | pass | pass, 5.303% |
| `sm100_paged_umma` | 128 | 92 | 0.997995 | 0.059798 | 0.0036222 | pass | pass, 5.505% |
| `triton` | 16 | 92 | 0.243949 | 0.054727 | 0.0038835 | pass | pass, 3.663% |
| `triton` | 128 | 92 | 0.997031 | 0.059798 | 0.0036222 | pass | pass, 3.851% |
| `trtllm_selected_pages` | 16 | 92 | 7 | 0.056747 | opaque | FAIL (4 cases) | FAIL (4 cases), 700.000% |
| `trtllm_selected_pages` | 128 | 92 | 7 | 0.058249 | opaque | FAIL (4 cases) | FAIL (4 cases), 700.000% |
| `fa4_paged_prefill` | 128 | 92 | 0.994652 | 0.066754 | 0.0034769 | pass | pass, 5.367% |

In the smallest failing case, the only visible token in logical page 1 maps to physical page 2 and has value 1. Every other physical page contains 8. With Q zero and one copy selected, TRTLLM returns 1. With two copies selected it returns 8, although both FP32 references and S are still 1. In `sparse_shared_kv_trtllm._remap`, the local-tail branch sums the physical page IDs before storing a single ID. Two copies of ID 2 emit ID 4. All 3,072 H16 components and all 24,576 H128 components fail. The vendor binary exposes no internal P schedule. Its full-workload comparison to the common E4M3-P control reached 0.08767 at H16 and 0.09243 at H128. For the duplicate-page witness the full FP32 and E4M3-P references both give exactly 1. The integrator should gate this prefill path on duplicate causal tails until its remap preserves multiplicity. [Reproducer](tools/msa2-attn/decode/check.py) · [Prefill wrapper](../wt-m4-attn/profiling/runners/attention/sparse_shared_kv_trtllm.py)

All GPU execution in this audit used the shared `run1.sh` pool. The direct freeze qualification passed, all ten oracle regression tests passed on B200, and all six CUPTI integration tests passed. The archives include case identities, both references’ error summaries, eligible-head counts and failing component counts. [Qualification commands](tools/msa2-attn/decode/README.md) · [Status history](STATUS.md)
