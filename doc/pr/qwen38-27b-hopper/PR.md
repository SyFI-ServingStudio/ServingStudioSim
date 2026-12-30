# feat(qwen38): Qwen3.8-27B-NVFP4 on H100 and H200, vLLM TP1

Ports PR #111 (author IKACE) to main's present structure.

## Purpose

Model `nvidia/Qwen3.8-27B-NVFP4` as vLLM serves it on one H100 or one H200. Hopper has no FP4 tensor cores, so vLLM runs other
kernels there than on the B200.

**Kept from PR #111**

- The kernel path by GPU: Marlin W4A16 for the NVFP4 linears, CUTLASS SM90 for the FP8 ones, FlashAttention 3 over the FP8
  cache.
- The two GEMM runners, `single_gemm` / `vllm_marlin_nvfp4` and `vllm_cutlass_fp8_tensor`.
- The int32 mask of `gdn_prefill_post_conv`.
- The two alignment packs and their label rules, and the captures as evidence.

**Changed**

- Attention is one new kind, `fa3_varlen_attention` / `vllm_fa3`, over the step's prefill and decode requests together. It
  replaces PR #111's `vllm_fa3` backend of `paged_attn_batch_decode` and `paged_attn_batch_prefill`, whose key could not
  tell one long request from eight and read the attention of decode-only steps up to 25% low.
- The KV append is priced on the engine's packed 1,568-token page, by a new backend `kv_cache_append` / `vllm_cuda_packed_kv`.
- The GPU's compute capability in `gpu/spec.json` picks the path. PR #111 listed GPU names.

**Dropped**

- PR #111's profile rows. They came from an uncommitted tree and an engine other than the profiler image. All rows are new.
- Its campaign metrics and matrix, and the declared `gpu_time_multiplier` of each pack: they were derived from those rows.

**Changes that reach other models**

- `fa4_varlen_projection` is now `varlen_projection`, shared by the FA4, relative-bias and FA3 kinds. FA4 and relative-bias
  results do not move (arch goldens).
- `op::gemm_quantizing_input` is renamed `gemm_with_quantized_weight` (Kimi K3.1 calls it). Same kernels.
- `gdn_prefill_post_conv` masks cells past 2^31 on every GPU.
- `qk_rms_norm_rope_gate`, `multi_add_rms_norm`, `static_fp8_quant` and `silu_and_mul` runners compare their correctness check in
  blocks, so that the largest shapes fit in 80 GB. The timed launches are the same.
- `gpu/spec.json` gives the H100 SXM5 and H200 L2 size, 50 MB.

**Presets.** Two alignment packs, `qwen38_27b_nvfp4_{h100,h200}_tp1`. No public preset is added, and none of the existing ones
changes.

**Profile data.** 2,464 H100 and 2,353 H200 rows in 15 kinds, in a commit of their own. No row of another GPU changes.

[`README.md`](README.md) has the model, the measurements and what is open.

## Test Plan

```bash
just test-cpu
just test-presets
just test-arch-golden
```

- `--export-missing` for an H100, an H200 and a B200 preset of this model.
- `fa3_varlen_attention` against 102 measured batches per GPU that are not on the grid.
- Kernel time against PR #111's captures, all four cases on both GPUs, at multiplier 1.0.

## Test Result

- **Python, CPU tier:** 7,558 passed, 1 failed. **Preset tier:** 304 passed, 1 failed. Both failures are
  `test_every_preset_deployment_is_listed`: `tests/golden/arch/deployments.json` waits for the goldens below.
- **Rust:** kernel 852 passed; the other tested crates pass.
- **Arch goldens:** 686 tests, 4 fail, the same four that fail on main at the branch point (three of `kimi_k31`, one of
  `fused_fp8_qkv_kv_cache`). **To record:** the H100 and H200 deployments of this model, and new keys for its three B200 ones.
- **Missing rows:** 0 for all three presets.
- **Attention on batches off the grid:** passes on the H200. Fails on the H100 for decode-only steps, +7.1% and +9.7% median;
  the other seven groups pass. Steps past 2,048 tokens with many short prompts, judged apart, miss by up to 49% on both GPUs.
- **Kernel time against the captures, signed / absolute:** H100 -1.6 / 1.7%, H200 -1.4 / 1.9%.

Not run: a new capture with the reference image, the `diverse_100` case, `just test-gpu`, and any end-to-end comparison.

## Dependencies

None.
