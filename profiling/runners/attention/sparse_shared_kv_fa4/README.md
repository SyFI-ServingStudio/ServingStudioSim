# Sparse shared-KV prefill for SM100a / SM103a

Use this backend for **128-head MSA2 prefill on B200**. It takes the original FP8 tensors and logical page IDs: it does not require a remap kernel, pre-expanded token IDs or a second V tensor. H16 is correct but slower than the measured vendor backend. No B300 hardware run is claimed.

Copy the directory as a package, including `full.ptx.in` and `short.ptx.in`. Production requires PyTorch, `cuda.bindings`, CuTe DSL and the CUDA driver. The production kernel builds with CuTe DSL 4.5.1 and 4.9.0. The optional tracer requires 4.9.0 with the IKET tools.

```python
from msa2_fa4_final_anchor_panel8 import make_launch
launch = make_launch((q, kv, selected_blocks, block_table, request_id, position, out), 16)
launch()  # one kernel; `out` is also returned
```

Inputs must be contiguous on one GPU: `q[R,H,256]`, `kv[physical_tokens,256]` are E4M3; `selected_blocks[R,K]` (`1 <= K <= 128`), `block_table[num_requests,num_logical_pages]`, `request_id[R]`, `position[R]` are int32; `out[R,H,192]` is BF16. `physical_tokens` is divisible by 16. `-1` is padding; every nonnegative block ID must be within the request's table. Position is an inclusive logical token position, so future pages and the suffix of the current page are masked. An empty selection returns zero. The launcher binds the tensor addresses and the KV tensor-map descriptor. Reuse the launcher when only tensor contents change; create a new one for a different allocation or shape. Each launch uses the current CUDA stream. Build it before CUDA Graph capture.

## What the GPU does

One 512-thread CTA handles each query token, with the 128 heads as MMA M. Each TMA instruction fetches one selected 4 KiB page from the shared cache. Its 4-D map has box `[64 bytes, 8 tokens, 4 channel strips, 2 token groups]`; the resulting SW64 layout supports K-major QK and MN-major PV without a transpose or a second read. A view at byte offset 512 skips the first 64 channels of each eight-token group.

Warps 0–3 and 4–7 alternate 128-token score tiles and store packed FP8 P into their TMEM score slots. The online maximum changes only when it needs more E4M3 headroom. Warps 8–11 apply the corresponding rescale to TMEM O and coalesce the final BF16 writes; warp 12 issues QK and PV; warp 13 issues the page gathers. Slot reuse waits on the PV completion. The short-context specialization checks the last valid selected slot, so only wholly invalid trailing tiles are skipped. Internal padding and shuffled pages still work.

`full.ptx.in` and `short.ptx.in` are the literal CuTe inline-assembly bodies of the frozen specialization, with shape constants rendered by `ptxbody.py`. They avoid importing any of the exploratory variants. This FA4 adaptation is based on [Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention/tree/cee706055392ec091d41f43a03000dfd965e1709/flash_attn/cute), in particular the SM100 forward role split, TMEM S/P alias, descriptors and software-exp2 coefficients. Its page gather, masking, shared K/V views and phase protocol are specific to MSA2. Upstream license: `LICENSE.FA4`.

## Build, validation and tracing

- From the package's parent, run `python -m msa2_fa4_final_anchor_panel8.compile_sm` to compile the production kernel offline for `sm_100a` and `sm_103a`.
- The explorer's `frozen_check.py` runs the FP32 oracle on empty, padded, shuffled, partial and multi-request rows. Larger Q/K values exercise max corrections that ordinary bounded random inputs rarely take. Its single-token and empty-row checks require exact equality.
- `make_launch(args,16,trace=True)` inserts CuTe IKET ranges around each tile's gather, QK, softmax, correction, PV and epilogue. Do not use the traced kernel for timings. In the explorer directory `./gpu.sh ./final_trace.sh` generates NCU and Perfetto files for 2,048 rows at 256Ki context.
- The performance harness `cold_grid.py` explicitly constructs a CUPTI profiler with a read-displacement buffer of at least 256 MiB, outside the measured interval. It compares against TRT-LLM-gen on the same allocations and includes that backend's page remap and compact-output kernel.

## 本次交接

每个 CTA 处理一行。warp 4–11 先发出 Q 的异步拷贝，warp 0–3 同时读取稀疏页元数据。两个 softmax warp group 交替处理 128 个 token。每两对分值中有一对将以 2 为底的指数取整到 1/32 网格，通过 warp shuffle 读取尾数，另一对使用原生 FP32 exp2。分母在 FP32 中累加，PV 使用 E4M3 权重，最终写回 BF16。

沿每个头的有效 tile 处理完毕后，校正 warp 检查最后一个在线 softmax 锚点。锚点为初始化哨兵值时该头没有有效分值；任一有效头的锚点绝对值超过 2¹⁶ 时，CTA 在退出前重算该行。重算复用 TMEM，在有限 tile 最大分值绝对值超过 2¹⁷ 时按通道顺序执行 FP32 FMA，并以中心化分值计算概率。一次并行计算八个相邻 token 的独立点积，复用每个 Q 装载；每个 token 内的累加次序保持一致。

当页表容量不超过追加行数加 2048 个 token，或页表本身至多容纳 2048 个 token 时，CTA 检查最后一个有效页槽并缩短循环。该判断在任意合法的请求映射下均按实际槽位裁剪。选择顺序、内部空槽和因果掩码保持有效。

workload.csv 给出 small、large 和 thrash 每组十个桶的精确行数、追加后的上下文、项目 FP32 参考误差与 B200 冷缓存配对中位数。grid.csv 给出旧 12 个前缀形状和 13 个补充形状。ledger.csv、top-ledger.csv 和对应 IKET 摘要记录旧主形状与 small 最高权重形状的测量。

极值压力输入在宿主和固定 vLLM 镜像上均按逐通道 FP32 FMA 校验。普通数据也与两种环境的独立 FP32 GEMM 核对。冷缓存极值时延另见 latency.log，复杂偏移样本见 shifts.log。

此包的直接基线是 9964e792 注册的 warp-exp replay。workload.csv 与 grid.csv 合并两轮全部目标的独立冷测，每个实现每点共 20 个样本（首轮 8 个，复测 12 个）。单轮有少量小幅回退，详情保存在 first-workload.csv、repeat-workload.csv 和 first-grid.csv。S1–S4 的 continuity.csv 使用首轮 8 个样本。主形状与 small 首桶均重跑完整消融和 IKET，并另测实际触发异常重算的 CTA。

