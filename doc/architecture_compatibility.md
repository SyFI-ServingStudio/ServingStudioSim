# Architecture selectors

The `type` of an `arch:` block selects a model program. A tag names more than a model family: precision, parallel layout and the engine whose kernel
boundaries the program follows are part of it. Parameters of a tag vary the layout within what the program supports.

Every MoE tag requires `routing`, which says which experts tokens go to; the dense tags do not have it. `uniform` and `random` are synthetic,
`popularity` and `corpus` read a capture. Not every tag takes all four.

An unknown tag is a configuration error. `uv run python -m launcher list-params` prints every tag with its parameters, `model/arch_catalog.yaml` has the
display names, and `simulator/arch_selector/config.rs` lists them (each one's parameters: `simulator/models/<name>/archs/<type>.rs`).

**Worker** is what deployment `unified` accepts: every tag that neither drafts nor splits into stages runs on either of two. `speculative` means the program verifies drafts. `pp` means the tag runs under deployment `pp`, one
model per stage.

## Llama 3 and Qwen3

| Tag | Program | Layout | Worker |
|---|---|---|---|
| `llama3_dense` | dense | one GPU | `whole_prompt`, `chunked_prefill` |
| `llama3_dense_tp` | dense | one TP group of `tp_size` | `whole_prompt`, `chunked_prefill` |
| `llama3_dp_attn_tp_ffn` | dense | FFN over `ffn_tp_size`, attention in `ffn_tp_size / attn_tp_size` DP groups | `whole_prompt`, `chunked_prefill` |
| `llama3_vllm_neuron_tp` | dense, each forward one compiled program (vLLM Neuron on Trainium2) | one TP group of `tp_size` LNC2 cores | none yet: only timing-predict. The engine runs one whole prompt alone, and every worker runs prompts beside decodes |
| `qwen3_moe_dp_attn_ep_ffn` | BF16 MoE | attention TP and DP, EP, HP, NVLink domains | `whole_prompt`, `chunked_prefill` |
| `qwen3_moe_fp8_dp_attn_ep_ffn` | FP8 MoE, DeepGEMM experts | as above | `whole_prompt`, `chunked_prefill` |
| `qwen3_vllm_moe_dp_attn_ep_ffn` | FP8 MoE at vLLM's kernel boundaries | `attn_tp_size == ep_size`, `hp_size == 1`, no attention DP | `whole_prompt`, `chunked_prefill` |
| `qwen3_attn_tp` with `qwen3_ffn_moe` | BF16, attention and FFN on separate GPUs | attention TP workers, one replicated EP FFN pool | deployment `afd` |
| `qwen3_attn_tp` with `qwen3_fp8_ffn_moe` | the same in FP8 | as above | deployment `afd` |

A predicted step of `llama3_vllm_neuron_tp` is the compiled program alone. It leaves out the host's work per step (scheduling, copying the inputs,
reading the sampled tokens), so it is a lower bound until the first capture gives that work a number.

## Qwen hybrids

All run on one GPU.

| Tag | Program | Worker |
|---|---|---|
| `qwen36_local` | Qwen3.6-35B-A3B FP8: Gated DeltaNet and GQA layers, MoE | `whole_prompt`, `chunked_prefill` |
| `qwen35_vllm_nvfp4_gdn_dense` | Qwen3.5-family text model, ModelOpt mixed precision (Qwen3.8-27B-NVFP4): Gated DeltaNet and gated GQA layers in FP8, dense NVFP4 MLP and lm_head. Precisions come from `quantization_config`; other mixes are refused. Runs on SM100 (FlashInfer kernels) and SM90 (H200, H100: FlashAttention 3, CUTLASS FP8, Marlin W4A16); other GPUs are refused | `whole_prompt`, `chunked_prefill` |
| `qwen4_exp_vllm_nvfp4_gdn_qsa_moe_speculative` | Qwen3.8-Flash-Next-NVFP4: Gated DeltaNet and sparse-GQA layers joined by hyper-connections, an n-gram block, NVFP4 experts with a BF16 shared expert, MTP drafts | `speculative` |

## DeepSeek

`_serial_streams` tags run the same kernels with the parallel streams one after another, to measure what the overlap is worth.

| Tag | Program | Layout | Worker |
|---|---|---|---|
| `deepseek_v4_vllm`, `deepseek_v4_vllm_serial_streams` | V4 FP4 MoE, vLLM | four H200 in one NVLink domain: EP4, four attention-DP groups | `whole_prompt`, `chunked_prefill` |
| `deepseek_v41_vllm`, `deepseek_v41_vllm_serial_streams` | V4.1-Flash: MXFP4 experts, MXFP8 dense, Engram | four B200: TP4 attention, EP4 experts | `whole_prompt`, `chunked_prefill` |
| `deepseek_v41_vllm_dspark` | `deepseek_v41_vllm` with DSpark drafts | as above | `speculative` |
| `deepseek_v41_sglang_dspark` | V4.1-Flash with DSpark drafts, SGLang's kernels on SM120 | four GPUs on PCIe: TP4 attention, EP4 experts | `speculative` |
| `deepseek_v41_vllm_dp_attn_ep_moe` | V4.1-Flash, one engine per rank | attention DP, EP over the ranks, TP1 | `whole_prompt`, `chunked_prefill` |
| `deepseek_v41_vllm_dp_attn_ep_moe_dspark` | the DP program with DSpark drafts | as above | `speculative` |
| `deepseek_v41_vllm_pp` | V4.1-Flash | `pp_size` one-GPU stages, any partition | `pp` |

## GLM-5.2 and GLM-5.3

| Tag | Program | Layout | Worker |
|---|---|---|---|
| `glm52_vllm_dsa_moe` | BF16 or FP8 DSA/MoE, vLLM | one attention rank per GPU, EP over `ep_size`; `nvl_num_gpu` divides `ep_size` | `whole_prompt`, `chunked_prefill` |
| `glm52_vllm_nvfp4_dsa_moe` | NVFP4 DSA/MoE, vLLM | TP attention and EP experts over the same ranks | `whole_prompt`, `chunked_prefill` |
| `glm52_vllm_nvfp4_dsa_moe_speculative` | the same with MTP drafts | as above | `speculative` |
| `glm53_vllm_nvfp4_dsa_moe_dflash2` | the same with one DFlash2 draft pass in place of MTP | as above, the draft sharded over the same ranks | `speculative` |
| `glm52_vllm_nvfp4_dp_attn_dsa_moe` | NVFP4, for GLM-5.2 and GLM-5.3 | `ep_size` (4 or 8) GPUs in one NVLink node, each its own attention-DP rank | `whole_prompt`, `chunked_prefill` |
| `glm53_vllm_nvfp4_dp_attn_ep_moe_dflash2` | the DP program with one DFlash2 proposer per attention rank | as above | `speculative` |
| `glm54_vllm_nvfp4_dp_attn_ep_moe` | GLM-5.4 NVFP4 (looped layers, NVFP4 latent KV), MegaMoE, without MTP | as above | `whole_prompt`, `chunked_prefill` |
| `glm54_vllm_nvfp4_dp_attn_ep_moe_dflash2` | the GLM-5.4 program with one DFlash2 proposer per attention rank | as above | `speculative` |
| `glm52_vllm_nvfp4_pp_dsa_moe` | NVFP4, for GLM-5.2 and GLM-5.3 | `pp_size` one-GPU stages, vLLM's layer split | `pp` |
| `glm52_sglang_nvfp4_tp_dsa_moe` | NVFP4 at SGLang's kernel boundaries | pure TP; every rank owns all experts | `whole_prompt`, `chunked_prefill` |

## GLM-5.3-Flash

Hybrid KDA / DSA attention, MoE and mHC, at the kernel boundaries of the vLLM fork. `fp8` tags take the FP8-block checkpoint, `nvfp4` tags NVIDIA's ModelOpt
one (NVFP4 experts and dense FFN, BF16 attention).

| Tag | Layout | Worker |
|---|---|---|
| `glm53_flash_vllm_fp8_kda_dsa_moe`, `glm53_flash_vllm_nvfp4_kda_dsa_moe` | TP attention and EP experts over the same ranks | `whole_prompt`, `chunked_prefill` |
| `glm53_flash_vllm_fp8_dp_attn_ep_moe`, `glm53_flash_vllm_nvfp4_dp_attn_ep_moe` | `ep_size` one-GPU engines, each its own attention-DP rank | `whole_prompt`, `chunked_prefill` |
| `glm53_flash_vllm_fp8_pp_kda_dsa_moe`, `glm53_flash_vllm_nvfp4_pp_kda_dsa_moe` | `pp_size` one-GPU stages | `pp` |
| `glm53_flash_vllm_nvfp4_dp_attn_ep_moe_dflash2` | the NVFP4 DP program verifying DFlash2 drafts, one proposer per rank | `speculative` |
| `glm53_flash_nvfp4_dp_attn_kda_tp_fused_ep_moe_dflash2` | a studied design, not an engine's layout: eight B200, attention DP8, KDA over TP groups of `kda_tp_gpus`, EP8, fused kernel chains | `speculative` |

## Hy4.1-flash

| Tag | Program | Layout | Worker |
|---|---|---|---|
| `hy41_flash_sglang_nvfp4_dfly` | NVFP4 target with its DFly draft, SGLang's kernels on SM100 | TP over `tp_size` GPUs with NVLink, every expert split over them; rows for two B200s | `speculative`, `batch_policy: separate-prefill-priority` |

## MiniMax-M4

Sparse attention, NVFP4 experts in one MegaMoE launch, DSpark drafts. With `draft_tokens: 0` the three `_dspark` tags run the target alone on
`chunked_prefill`.

| Tag | Layout | Worker |
|---|---|---|
| `minimax_m4_tp_attn_ep_moe_dspark` | attention and dense FFN over `tp_size`, `dp_size` groups; EP over all ranks | `speculative` |
| `minimax_m4_dp_attn_ep_moe_dspark` | every rank its own requests; EP `dp_size` | `speculative` |
| `minimax_m4_owner_attn_ep_moe_dspark` | every rank owns its requests' KV and attention; projections and dense FFN over TP groups | `speculative` |
| `minimax_m4_cp_prefill_ep_moe` | prefill only: a chunk's rows split over eight ranks that all hold the KV | `whole_prompt`, `chunked_prefill` |
| `minimax_m4_pp` | prefill only: `pp_size` stages of `dp_size` ranks | `pp` |
| `minimax_m4_official_dcp8`, `minimax_m4_official_tp7_batch` | MiniMax's own eight-rank decode graphs | `speculative` |

## Others

| Tag | Program | Layout | Worker |
|---|---|---|---|
| `ergo_vllm_mxfp4_tp_attn_ep_moe` | Ergo MXFP4, vLLM: sliding-window and global attention, MoE | `tp_size` x `dp_size` attention, EP over all ranks | `whole_prompt`, `chunked_prefill` |
| `ergo_vllm_mxfp4_tp_attn_ep_moe_dspark` | the same with DSpark drafts | as above | `speculative` |
| `ergo_vllm_mxfp4_pp` | the same | `pp_size` one-GPU stages | `pp` |
| `kimi_k31_vllm_nvfp4_tp_attn_ep_moe_dspark` | Kimi-K3.1-Pro NVFP4 with DSpark drafts, vLLM fork | `tp_size` x `dp_size` attention, EP over all ranks | `speculative` |
| `inkling_vllm_nvfp4_rel_attn_moe` | Inkling ModelOpt NVFP4, vLLM fork: relative-position attention, short convolutions, MoE | one TP group of at least 2; experts EP or TP | `whole_prompt`, `chunked_prefill` |
| `mimo_v2_vllm_fp8_swa_moe` | MiMo-V2, vLLM: FP8 attention and dense FFN, MXFP4 experts; needs `fp8: true` | one TP group of at least 2, EP over it; a step above the fused all-reduce's token cap is refused | `whole_prompt`, `chunked_prefill` |

## Prefill and decode on separate GPUs

Deployment `pd` pairs a prefill selector with a decode selector. The pairs it builds are the match in `simulator/deployment/pd.rs`: Llama 3 TP to
TP or to DP attention, Ergo, and a pipeline-parallel prefill with a speculative decode of the same model.
