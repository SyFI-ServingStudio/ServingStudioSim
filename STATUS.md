# m4-attn status

- 2026-12-05 01:21 PST — x-fa4 默认入口与原 fast=256 入口均已在 B200 上通过含重复选页的九行 FP32 复核。冻结清单 SHA-256 为 4b7458fa9e75418dfc00c532d79f8ba61baeaae97e0c3323946b933bfee7dd29。完整 B200 数据和证据提交为 ec0c262a、2c545c80。

- 2026-12-05 01:19 PST — 完成。H16/H128 的 293/377 个数值场景全部通过（最大条件相对 L2 为 3.663%/5.746%）。R2048/128Ki 正常输入 115.38/257.16 µs；1.75 倍增益、逐 tile 强制校正 113.30/248.08 µs。全形状最高增幅 0.10%/3.33%。B200 315+306 条最终回填在 9d15ad2d、ec0c262a，保留其他 2,214 条及其来源。Gluon 的两个 TMA warp、CuTe 的 IKET 轨迹、独立 gather、全部消融、双架构构建和 B300 工作项均在 FINAL.md。x-fa4 冻结清单已验证，TRTLLM 集成提交保留为 059aac87。

- 2026-12-05 01:04 PST — H128 四种带掩码实现均通过结构门限。9369b945 在 30 个 DP8 桶的 small/large/thrash 组及 R2048 主点上均为同址五窗口加权比较中最快者（d0e20992）。H16 的 1.25/1.75 倍增益全矩阵已在 cfacc824。最终 H128 的 306 点已开始回填。完整 Python CPU 测试 6,350 项通过、38 项跳过，Rust 库 1,976 项通过、9 项忽略。

- 2026-12-05 00:51 PST — 1.75 倍零均值增益让新版阈值在每个 tile 实际触发。R2048 的旧 TMEM 读改写为 282.50 µs，0 行组 245.58 µs；9369b945 用一次带行掩码的 MMA 同时重置指定头，测得 247.16/245.84 µs（+0.54%）。这两种实现对跨阈值头使用相同的 FP32 FTZ 零因子。H16 的两个加载 warp 已分别在 Proton 中验证为 warp 4 和 5，SM100a/103a 再编译通过，提交 10a9479f。

- 2026-12-05 00:46 PST — H128 在 1.25 倍增益、逐 tile 轮换头时，原 MXFP8 版为 279.15 µs，正常为 259.91 µs。c90d92d5 将质量与 PV 合并为 N256 MMA，并为累加器保留 64 个指数单位，同组为 245.75/257.08 µs。三候选同址比较完成（1 个主点及 30 个 DP8 trace 桶）；新版的 64 场景已通过，正在验证真正跨过新版阈值的有界增益输入。

- 2026-12-05 00:38 PST — H128 MXFP8 版本的 306 条 B200 记录已提交 c175fc98。已核对全部 621 个 native 坐标、SQLite 完整性，以及与 08b85fcf 相比其余 2,214 条的全部测量和来源字段。正在同址比较更强 1.25 倍增益下的局部重缩放候选。

- 2026-12-05 00:18 PST — 两张 B200 的后继池仍在等待同机八卡分配退出。新源码和 128 个压力场景、120 个 trace 分布的原始结果已在 02358114；H16 最终数据库在 9d15ad2d。H128 尾项保持排队。

- 2026-12-04 23:57 PST — 结构资格复用 decode 的逐元素与逐头门限，并在 prefill 中关闭额外的逐位相等断言。新增零均值、单位 RMS 经 1.25 倍增益的符号输入。CPU 复核确认它能使 64 位指数阈值在一个 tile 分别由 0/1/10%/全部行触发，或让每个后续 tile 轮流由不同头触发。已将这组验证与其余诊断合并在同一次 run1.sh 租约内。

- 2026-12-04 23:41 PST — 最终候选的 H128 代码已提交 0b660160，固定地址的 64+60+51 项验证全部通过。普通 CPU 测试层 6,350 项通过、38 项跳过。源码与当前证据已冻结于 x-fa4/frozen/msa2_fa4_local_rescale。两张 B200 的 Slurm 池已到时限，后继池 26951 在队列中；最终 H128 回填、双架构构建、IKET/消融和配对已通过 run1.sh 等候。

- 2026-12-04 23:36 PST — H16 最终 315 条 B200 数据在 9d15ad2d，零冲突，保留其余 2,520 条。H128 新候选将同一组 E4M3 P 同时送入 PV 和 P·1，均在张量核内按逐头逐 tile 比例累加。R2048 正常/单行/逐 tile 交替头分别为 258.59/254.70/250.22 µs；8 个形状的 64 个场景中，最大相对正常增幅为 0.83%。51 个结构用例、60 个 trace 分布也已通过。

- 2026-12-04 23:27 PST — H16 最终固定次数版 64072172 在 R2048/128Ki 为 115.38 µs，单行 114.03 µs，交替头 113.62 µs。64 个时延场景、60 个 trace 分布、51 个结构用例和 22 个长度/重复页检查全部通过。Proton 已采到两个加载 warp 中一个及其余各角色的轨迹；另一个加载 warp 执行相同指令。H128 以 MXFP8 的逐头逐 tile 比例替代频繁的 TMEM 重缩放；部分近似指数版本只在小样本上通过，全量检查已剔除。

- 2026-12-04 23:07 PST — B200 数据 9b87f11c 已回填 315+306 条，合并时零冲突，表共 2,835 条。逐 tile 交替头触发使 e9241ea1 在 R2048 增加 11.9%/10.1%。H16 将两个 PV 面板拼入连续 TMEM 并用两个 warp 分摊页读取，固定次数版在同一组输入上为 120.81/119.16/119.28 µs（正常/单调/轮流触发）。H128 硬件块缩放候选在三组输入为 272.16/262.41/262.93 µs，完整门限验证中。

- 2026-12-04 22:43 PST — 注册源码 e9241ea1 删除 H16/H128 所有行重算。R2048/128Ki 前缀正常输入为 113.15/262.96 µs，逐 tile 最大值增长为 116.68/273.08 µs。每种部署的 56 个时延场景、60 个工作负载分布、51 个结构检查全部通过实用数值门限。另测在每个 tile 强制不同头触发校正的输入。两种架构均已编译，B200 正在回填。TRTLLM 保留为比较项，集成提交 059aac87。

- 22:35 后的选型采用协调方最终确认的实用门限。以下是此前版本的历史记录。


- 2026-12-04 22:25 PST — Coordinator clarified RMSNorm/unit-normal/structural/8-sigma gating; saturation is a reported stress. H16 single-pass unconditional packed TMEM correction recovers 150.5 → 124.1 µs at R2048 on post-RMSNorm inputs. H128 panel64 fixed correction improves 314.8 → 295 µs; threshold-only wins normal but costs 12–14% on sustained moderate growth. Testing hardware block scales.

- 2026-12-04 22:15 PST — H16 four-group QK and local register PV passed all 40 fixed-image cases and both SM builds. R512/64K 45.60 µs normal vs 45.54 one; R2048/128Ki prefix 150.52 vs 150.47. Canonical B200 refill started. H128 fast candidate actually passes 37/40 under both new gates: 1, 4 and 2 conditioned heads fail at the short-context 8K targets. Two-token witness also misses the ordered reference on every component (0.238281 vs 0.125); strict-only passes.

- 2026-12-04 22:07 PST — Full H128 40-case trace matrix passes the frozen contribution and conditioned-head gates for both no-replay candidates. H128 fast fails those same gates on short high-offset selections, so it is not eligible. Strict single-pass ordered FA4 matches the original oracle but takes 18.82 ms at R2048 even on normal data. A separate pinned SGEMM + FA4 control reduces this to 6.46 ms (5.10 ms pure FP32 QK); local correction alone cannot resolve historical H128 ordered-dot rounding. H16 reversed QK additionally failed interleaved ±448 channels; four independent, centered 64-channel panels passed all 25 mixed layouts/short selections. Optimizing and validating these before registration. TRTLLM companion commit remains 059aac87.

- 2026-12-04 21:55 PST — Integration companion commit **059aac87** (branch m4-prefill-eligibility, parent minimax-m4) removes TRTLLM from the architecture prefill default, its default generator, and workload pricing. Apply this small commit to integration; it is isolated from the coordinator checkout. Repeated partial selections require repacking or a weighted merge to preserve multiplicity. Existing comparator measurements remain available explicitly. H16 fixed-work kernel passed all 40 trace/stress cases (every row and head), pinned extreme gates, SM100a/103a.

- 2026-12-04 21:46 PST — H16 fixed-work register correction passes the initial centered/native checks; R2048/128K 130.86 µs normal, 130.51 µs one extreme, 130.47 µs all extreme and 130.38 µs all-tile growth. H128 reordered tensor-core QK passes the new gate on dense 2048-token selections but fails the **original ordered FP32 reference even with the new gate** on short visible selections at ±448 (32 tokens: 1152/1152 eligible heads fail). The same candidate matches mathematically centered FP32 to ~2%. This is a QK accumulation-order conflict, independent of O rescaling. Investigating strict options. Historical registrations remain intact.

- 2026-12-04 21:38 PST — New robustness campaign. Both registered kernels already rescale TMEM O locally. The costly row replay repairs QK rounding at large common offsets. H16 split rotary/content QK at R512 passed centered FP32 on ±448, 43.05 µs normal and 42.85 µs all-exception. Testing register accumulation on every tile. H128 reordered QK reached 2.3% against centered FP32, 14.4% against its legacy ordered FP32. Testing the new decode gates with the original reference. No measured rows replaced yet.

- 2026-12-04 20:37 PST — Final B200 H16 R2048/131072 prefix: host 144.57 → 121.93 µs, fixed profiler image 141.97 → 119.67 µs. Measured time reductions over each workload top ten (small/large/thrash): TP8 18.06%/17.75%/17.71%, DP8 9.56%/9.65%/9.95%. 60/60 buckets improved; exact signed ladders, profiler coverage, remaining exceptional latency and B300 work paths are in FINAL.md.

- 2026-12-04 20:37 PST — All five inherited prefill comparator rectangles now use at least 256 MiB displacement. Refreshed 1,548 B200 rows in a81229e8, verified the 1,287 remaining measures and SQLite integrity via canonical merges.

- 2026-12-04 20:30 PST — Canonical H16 data refresh complete at 68f8e936. All 315 measured rows passed, zero outliers or conflicts; 2,520 other measurements preserved.

- 2026-12-04 20:27 PST — The H16 tile mask summary plus cancellation-resistant replay passed the original pinned cuBLAS oracle and the independent centered FP32 oracle on ±448, exact empty/singleton and all widths. Both SM builds passed; all 30 workload and 24 continuity A/B pairs beat the handoff. Source 2da3ef2b.

- 2026-12-04 20:25 PST — The per-row tile mask summary passed all 30 exact pinned-image comparisons against 01653ec2. It lowers count-weighted time by a further 3.05% small, 2.86% large, and 2.60% thrash. The headline pair is 122.90 → 119.36 µs. One small continuity point (512/459264 end) rose 41.01 → 41.14 µs against that intermediate source. Full original-handoff comparison, expanded future-page check, ledgers and canonical 315-row refresh are next.

- 2026-12-04 20:23 PST — Canonical H16 data refresh complete at 52c2faf6. All 315 measured rows passed, zero outliers or conflicts; 2,520 other measurements preserved.

- 2026-12-04 20:20 PST — The H16 cancellation-resistant path passed the original pinned cuBLAS oracle and the independent centered FP32 oracle on ±448, exact empty/singleton and all widths. Both SM builds passed; all 30 workload and 24 continuity A/B pairs beat the handoff. Source 01653ec2.

- 2026-12-04 20:17 PST — H128 final-anchor panel8 refresh completed: all 306 B200 specs, zero outliers or canonical merge conflicts, and all 2,529 other measurements verified. Data a6ebe5b1. All 30 workload medians independently measured in the vLLM image.

- 2026-12-04 20:13 PST — Selected the H16 exceptional path that bounds actual selected K magnitudes when the cheap query bound is inconclusive. The replay accumulates QK and centers in FP64 before FP32 softmax/PV. On the same ±448 fixture its worst head is 0.002% from centered FP64, 4.19% from pinned default cuBLAS, 14.48% from the cancellation-sensitive host default. At Q×2 on 512/65536 the actual-page bound costs 119–120 µs versus ~6 ms for unconditional ordered replay; pinned ordinary 8093/96240 is 456.97 µs. Both SM builds passed. Panel8 source 5082c403 passes independent image validation; all 30 DP8 buckets improved over the handoff (small/large/thrash -9.56/-9.65/-9.95%).

- 2026-12-04 20:10 PST — H128 final-anchor panel8 passed our fixed image oracle, original default-cuBLAS and ordered maximum finite checks, exact empty/single output, both SM builds and public short/long CLI smoke. All 33 copied files match. Registered source 5082c403; B200 rows are staged separately.

- 2026-12-04 20:10 PST — Published all 306 warp-exp replay B200 rows in c44bbafe, zero conflicts and zero outliers. Independently checked the 2,529 preserved entries and database integrity.

- 2026-12-04 20:05 PST — New H128 READY msa2_fa4_final_anchor_panel8 detected. Independently verified its manifest 176047619f525170dab46cd67f5afa1db59b407926262168731360ea9f82d92c and all 33 payloads; READY SHA256 4ae1912a0f348009715a611479c5dd5ed5d0d50c85e0d7ee9d8fb71d158c7ef9. The registrar will finish the previous release's last 76 rows before switching its source, then independently repeat pinned oracle, two-point CLI smoke, all 30 workloads and full B200 grid.

- 2026-12-04 19:55 PST — H128 refill completed the first 230/306 measured B200 rows before the shared step's time limit. The staged DB is intact (zero outliers). One continuation is waiting through run1 for the remaining 76 rows, followed by same-GPU comparisons of a cancellation-resistant H16 exceptional path.

- 2026-12-04 19:51 PST — Pinned-image, all-row A/B on the 30 DP8 workload medians: elected → warp-exp replay, 30/30 faster. For the selected ten buckets the count-weighted means (µs) are 953.83 → 868.82 small, 753.47 → 685.69 large, and 1112.35 → 1014.61 thrash. Both signed maximum-offset checks pass the default H128 cuBLAS reference at 2.14%. Full four-shard DB refresh is running through the pool.

- 2026-12-04 19:48 PST — Accepted msa2_fa4_warp_exp_replay after independent pinned-vLLM oracle, SM100a/SM103a compilation, and two public CLI smoke specs. All 27 payload hashes match. Source 9964e792. The full 306-row B200 fill is staged separately.

- 2026-12-04 19:48 PST — Published all 315 guarded H16 B200 rows in 18de780e with canonical merge-db (0 conflicts, 2,520 other rows preserved). Paired host headline 144.46 → 126.28 µs, pinned vLLM 141.60 → 123.03 µs. Small/large/thrash aggregate reductions 15.50%/15.31%/15.55%. No rows in the 30 synthetic workload medians triggered replay.

- 2026-12-04 19:46 PST — Final guarded H16 kernel passed the pinned-image oracle, both SM builds, 30/30 workload and 24/24 continuity pairs. All pairs beat e9c4aa9c. Source 66e4d88d, staged refresh of the 315 H16 B200 rows follows.

- 2026-12-04 19:45 PST — The H128 warp-exp replay package passed both the original default-cuBLAS and ordered FP32 oracle in CuTe 4.8.0/Torch 2.14.0, including ±448 (2.14% max per-head error), exact singleton/empty outputs and seven context widths; both architecture builds passed. The first in-image public CLI attempt encountered its idle-device selector in the UUID-only container, so retrying with the pool device explicitly selected using the standard host CLI + pinned image.

- 2026-12-04 19:42 PST — Final CPU regression gate passed 6,298 tests, with 79 skipped. The conservative H16 guard builds on sm_100a and sm_103a. The public cache probe can now regenerate the 210-spec workload B300 work file directly from the published exact coordinates; its parsed configurations match the prepared work file.

- 2026-12-04 19:35 PST — On the identical +448 H16 fixture and GPU, the two cuBLAS FP32 references select different SGEMMs and differ by 15.28%; explicit sequential FP32 and both kernel binaries agree across environments. The ordered repair matches host cuBLAS within 0.067%, pinned cuBLAS differs from centered FP64 by 4.19%. The extreme-fixture gate now specifies the FP32 FMA order; ordinary workloads retain independent GEMM references and the same 6% per-head tolerance. Retrying H128 in the pinned image with a service scoped to this pool step; the allocation-wide service exited with another step.

- 2026-12-04 19:26 PST — The first H16 ordered-FMA repair reduces the ±448 host-oracle error to 0.067% and preserves exact singleton and empty rows. It still shows 15.3% error in the pinned image. A same-input comparison of PyTorch FP32, explicit sequential FP32, centered FP64 and both kernel outputs is queued to isolate the discrepancy. The H128 image check also needs a retry after a container EOF before it emitted an oracle result; the previous FA4 DB remains live.

- 2026-12-04 19:21 PST — Detected H128 msa2_fa4_warp_exp_replay/READY and independently verified SHA256SUMS digest e5f5b77f60daabea227cca1c5f5b3a51ee6bf73bcc729323865571cac230be50 plus all 27 payloads. Staged its third PTX template alongside the long and short templates. Oracle, public CLI smoke and workload checks will use the pinned vLLM image.

- 2026-12-04 19:17 PST — Independently reproduced the FA4 owner’s extreme common-offset case at ±448 in the first 64 E4M3 channels. H16 handoff and 1616eb29 both reach 13.6% per-head error versus the contracted FP32 oracle; H128 early-Q reaches 15.0% and misses exact singleton output. All 60 ordinary workload checks passed. Implemented an H16 exceptional-row fallback with ordered FP32 FMAs, compiled it and queued correctness/performance gates. Treat 1616eb29/357b89fc as provisional. Awaiting the H128 owner’s validated READY.

- 2026-12-04 19:11 PST — Refreshed all 315 H16 native B200 rows in data-only commit 357b89fc. The canonical merge inserted 315 rows with zero conflicts; the remaining 2,520 measurements and SQLite integrity check passed. The host continuity headline is 144.41 → 123.65 µs. H128 early-Q remains registered from b23c007d/7cf81007. No subsequent READY yet.

- 2026-12-04 19:09 PST — Committed H16 kernel and matching ablation code at 1616eb29; benchmark harness is 228536f2. Same-image R2048/128Ki prefix 141.69 → 120.81 µs, 24/24 continuity wins. In the pinned image the QK-to-FP8-P increment fell 46.40 → 25.97 µs at that headline and 181.97 → 100.75 µs at 8093/96240. The exact gather envelopes were 80.7 and 301.87 µs, respectively.

- 2026-12-04 19:08 PST — Final H16 source in the profiler image: all 30 exact workload buckets faster than e9c4aa9c, with both outputs checked for every head and row. Top-ten count-weighted means (µs): small 501.20 → 416.33 (−16.93%), large 349.42 → 290.89 (−16.75%), thrash 518.16 → 429.78 (−17.06%). The primary 8093/96240 cell fell from 544.41 to 450.77. Host SASS changed from 24 to 2 static reciprocal instructions; both versions have 18 static exponent instructions.

- 2026-12-04 19:02 PST — Selected the early cross-warp decision and one reciprocal per head after paired checks in both runtimes. In the fixed profiler image it took 450.03 µs at 8093/96240, 357.14 µs at 6365/92668 and 120.78 µs at 2048 rows on a 131072 prefix. Each of the six candidates in the comparison passed signed-offset and all-row/head tests. The 30 exact workload medians, both 12-point continuity grids and additive image ladders are being repeated for the selected source.

- 2026-12-04 19:00 PST — On the top TP8 bucket the host build exposed 86.7 µs between P publication and the runtime-gated PV output. Computing the shared rescale decision before the exponentials restored overlap; that interval fell to about 37 µs. Hoisting the shared reciprocal then lowered the full kernel to 457.40 µs, against 496.90 µs for the previous host integration. Pinned-image A/B is running. The H128 owner is investigating an adversarial extreme-offset case and has held the next freeze.

- 2026-12-04 18:54 PST — All 30 exact TP8 workload medians improved in the pinned profiler image. Count-weighted B200 timing over each top ten: small 501.16 → 441.03 µs (−12.00%), large 349.65 → 307.91 (−11.94%), thrash 518.46 → 457.04 (−11.84%). Small 8093/96240: 543.70 → 475.29 µs; large 6365/92668: 430.97 → 376.79 µs. Both revisions passed every head of every row.

- 2026-12-04 18:53 PST — Pool 26889 resumed. In the pinned vLLM profiler image, the paired H16 R2048/131072-prefix median fell from 142.03 to 124.48 µs (12.36%). Both revisions passed the FP32 oracle for every row/head (maximum relative error 2.03%). The new kernel also passed both signed common-offset cases, all seven context widths and both architecture builds. The 30 workload medians are next in the same single-GPU batch.

- 2026-12-04 18:11 PST — Compared the e9c4aa9c and 7cf81007 DBs on the exact workload medians with the Rust best-backend selector. For the ten representative DP8 buckets, the count-weighted mean fell from 1002.21 to 982.18 µs in small (2.00%), 784.17 to 768.29 µs in large (2.03%), and 1171.11 to 1148.76 µs in thrash (1.91%). These are simulator interpolations on the B200 grids, weighted only over those ten buckets. Direct paired timings follow through the pool.

- 2026-12-04 18:00 PST — Checked all 210 applicable backend × workload-median combinations through the Rust cost cache; each has interpolated or exact B200 coverage. The 60 medians comprise 10 each for small/large/thrash TP8 and DP8. Also prepared the corresponding 210-spec B300 work file, alongside the existing canonical grids. The paired B200 harness now checks both outputs against FP32 on every row and head.

- 2026-12-04 17:51 PST — Re-ranked from the workload lane. Small TP8 first four buckets (80.4% of prefill attention time) are 8,093 rows at end contexts 96,240, 170,148, 48,936 and 24,549. Large TP8 leads with 6,365/92,668 (20.8%), 6,311/47,683 (17.2%) and 6,455/169,560 (13.1%). Recovered exact token medians from the original Parquet with the workload bucketing SQL. Acceptance now measures all ten prefill buckets in each deployment/regime (including thrash as an appendix) and adds a ladder at 8,093/96,240. Keeping the original 12-point grids and R2048/131072-prefix headline. S1–S4 remain the decode lane’s continuity series (17.09, 21.55, 103–104, 229.79 µs in its original handoff).

- 2026-12-04 17:30 PST — The single-GPU pool renewal is queued while the coordinator’s eight-GPU allocation runs. H16 validation is already waiting through run1. Both Triton versions compiled the selected Gluon source for both architectures. All 684 Rust timing tests passed (4 ignored); the all-row batched oracle reproduces the scalar FP32 oracle on CPU (largest per-head discrepancy 1.4e-6).

- 2026-12-04 17:08 PST — H128 early-Q data committed at 7cf81007. The merge replaced all 306 H128 FA4 rows, verified zero outliers/conflicts and preserved all 2,529 other measurements. CPU regressions: 653 passed, 2 skipped, 6 deselected. Final H16 image check is waiting for the renewed pool.

- 2026-12-04 17:05 PST — Coordinator pool-only rule received. Checked squeue and sacct. My sole standalone job 26921 had already completed in 33 s. No cancelled or pending m4-attn jobs. H128 early-Q READY/manifest and all 11 payloads verified. Image oracle passed seven widths, short/long CLI smoke passed, and both architectures compiled. Code b23c007d. The 306 B200 rows are being regenerated in restartable pieces through run1. H16 async Q, shared PV-completion/page-free barrier and 16x64b score loads reached 124.94 µs against 144.27 µs; final two-runtime validation in progress.

- 2026-12-04 16:54 PST — B200 at R2048/131072 prefix: cold exact gather 80.78 µs, original production 144.34 µs. A per-head reference with register-local partial denominators and one end reduction took 130.77 µs against 144.44 µs in the paired run. Eight softmax warps took 244.53 µs. Splitting QK/PV issuers took 148.87–228.21 µs across 2–4 stages. The four B300 prefill work files match the simulator grid. No FA4 READY.

- 2026-12-04 16:48 PST — Took over clean e9c4aa9c. No new FA4 READY. Reproducing the cold B200 H16 exact-prefix floor and baseline before changing the P publication schedule.
