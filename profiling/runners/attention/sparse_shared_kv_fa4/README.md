# Sparse shared-KV prefill for SM100a / SM103a

Use this backend for **128-head MSA2 prefill on B200**. It takes the original FP8 tensors and logical page IDs: it does not require a remap kernel, pre-expanded token IDs or a second V tensor. H16 is correct but slower than the measured vendor backend. No B300 hardware run is claimed.

Copy the directory as a package, including `full.ptx.in` and `short.ptx.in`. Production requires PyTorch, `cuda.bindings`, CuTe DSL and the CUDA driver. The production kernel builds with CuTe DSL 4.5.1 and 4.9.0. The optional tracer requires 4.9.0 with the IKET tools.

```python
from msa2_fa4_early_q import make_launch
launch = make_launch((q, kv, selected_blocks, block_table, request_id, position, out), 16)
launch()  # one kernel; `out` is also returned
```

Inputs must be contiguous on one GPU: `q[R,H,256]`, `kv[physical_tokens,256]` are E4M3; `selected_blocks[R,K]` (`1 <= K <= 128`), `block_table[num_requests,num_logical_pages]`, `request_id[R]`, `position[R]` are int32; `out[R,H,192]` is BF16. `physical_tokens` is divisible by 16. `-1` is padding; every nonnegative block ID must be within the request's table. Position is an inclusive logical token position, so future pages and the suffix of the current page are masked. An empty selection returns zero. The launcher binds the tensor addresses and the KV tensor-map descriptor. Reuse the launcher when only tensor contents change; create a new one for a different allocation or shape. Each launch uses the current CUDA stream. Build it before CUDA Graph capture.

## What the GPU does

One 512-thread CTA handles each query token, with the 128 heads as MMA M. Each TMA instruction fetches one selected 4 KiB page from the shared cache. Its 4-D map has box `[64 bytes, 8 tokens, 4 channel strips, 2 token groups]`; the resulting SW64 layout supports K-major QK and MN-major PV without a transpose or a second read. A view at byte offset 512 skips the first 64 channels of each eight-token group.

Warps 0–3 and 4–7 alternate 128-token score tiles and store packed FP8 P into their TMEM score slots. P uses an FP32 tile denominator, with one out of every sixteen pairs of exponents evaluated by a packed polynomial. The online maximum changes only when it needs more E4M3 headroom. Warps 8–11 apply the corresponding rescale to TMEM O and coalesce the final BF16 writes; warp 12 issues QK and PV; warp 13 issues the page gathers. Slot reuse waits on the PV completion. The short-context specialization checks the last valid selected slot, so only wholly invalid trailing tiles are skipped. Internal padding and shuffled pages still work.

`full.ptx.in` and `short.ptx.in` are the literal CuTe inline-assembly bodies of the frozen specialization, with shape constants rendered by `ptxbody.py`. They avoid importing any of the exploratory variants. This FA4 adaptation is based on [Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention/tree/cee706055392ec091d41f43a03000dfd965e1709/flash_attn/cute), in particular the SM100 forward role split, TMEM S/P alias, descriptors and software-exp2 coefficients. Its page gather, masking, shared K/V views and phase protocol are specific to MSA2. Upstream license: `LICENSE.FA4`.

## Build, validation and tracing

- From the package's parent, run `python -m msa2_fa4_early_q.compile_sm` to compile the production kernel offline for `sm_100a` and `sm_103a`.
- The explorer's `frozen_check.py` runs the FP32 oracle on empty, padded, shuffled, partial and multi-request rows. Larger Q/K values exercise max corrections that ordinary bounded random inputs rarely take. Its single-token and empty-row checks require exact equality.
- `make_launch(args,16,trace=True)` inserts CuTe IKET ranges around each tile's gather, QK, softmax, correction, PV and epilogue. Do not use the traced kernel for timings. In the explorer directory `./gpu.sh ./final_trace.sh` generates NCU and Perfetto files for 2,048 rows at 256Ki context.
- The performance harness `cold_grid.py` explicitly constructs a CUPTI profiler with a read-displacement buffer of at least 256 MiB, outside the measured interval. It compares against TRT-LLM-gen on the same allocations and includes that backend's page remap and compact-output kernel.

## 本次交接

长上下文路径先发出 Q 的异步拷贝，再读取稀疏页元数据并分配 TMEM。原有 CTA 同步点等候三项工作完成。数值指令、输入布局和 API 沿用 elected 版本。B200 上的全部 25 个比较点及逐行 FP32 检查见 grid.csv。运行时只需 Python 源文件、两个 PTX 模板和原始许可证。

