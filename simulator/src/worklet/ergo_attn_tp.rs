//! Ergo tensor-parallel sequence-parallel attention worklet (`ErgoAttnTpWorklet`).
//!
//! Models one Ergo attention sublayer + post-attention sandwich gated residual
//! RMSNorm under sequence-parallel residual sharding (`T_shard = cdiv(T, tp)`):
//!
//! - `wqkv`: when `T_pad >= fused_ag_min_rows` (2048), runs `fused_ag_gemm`
//!   (`torch.ops.symm_mem.fused_all_gather_matmul`); below it runs
//!   `row_all_gather` (`mnnvl_lamport`) + `single_gemm` (BF16).
//! - `qk_norm_rope` (local SWA-512 layers) or `_norm_heads` (global NoPE layers).
//! - `kv_cache_append`: BF16 on SWA-512 layers (`kv_cache_dtype_skip_layers =
//!   ["sliding_window"]`), FP8 E4M3 on global NoPE layers.
//! - Attention:
//!   - Decode: `paged_attn_batch_decode` (`flashinfer_trtllm_gen`, `q_len = 1 + K`).
//!     Global layers apply `BALANCED_DECODE_TIERS = (1, 3)` / `BALANCED_DECODE_MOVE = 2`
//!     so decode rows longer than `2 * mean` split into up to two tier launches
//!     (tier 0: 1 longest row; tier 1: next 3 longest rows).
//!   - Prefill: optional FP8->BF16 KV dequant on global layers when `prefix > 0`,
//!     then `paged_attn_batch_prefill` (`flashinfer_trtllm_gen`, BF16 Q/KV/O).
//! - `wo`: when `T >= fused_rs_min_rows` (1024), runs `cute_gemm_rs`
//!   (`Sm100GemmRsAr`); below it runs `single_gemm` + `moe_ep_reduce_scatter`
//!   (`mnnvl_lamport`).
//! - `post_attn_norm`: `sandwich_gated_residual_rms_norm` on `T_shard` tokens.

use std::sync::Arc;

use crate::common::Fabric;
use crate::op::Op;
use crate::timing::bridge::DType;
use crate::timing::kernels::moe_ep_all_gather::MoeEpCollectiveKernelInput;
use crate::timing::kernels::{
    CuteGemmRsKernel, CuteGemmRsKernelConfig, CuteGemmRsKernelInput, ElementwiseKernel,
    ElementwiseKernelConfig, ElementwiseKernelInput, FusedAgGemmKernel, FusedAgGemmKernelConfig,
    FusedAgGemmKernelInput, KvCacheAppendKernel, KvCacheAppendKernelConfig,
    KvCacheAppendKernelInput, MoeEpReduceScatterKernel, MoeEpReduceScatterKernelConfig,
    PagedAttnBatchDecodeKernel, PagedAttnBatchDecodeKernelConfig, PagedAttnBatchDecodeKernelInput,
    PagedAttnBatchPrefillKernel, PagedAttnBatchPrefillKernelConfig,
    PagedAttnBatchPrefillKernelInput, RowAllGatherKernel, RowAllGatherKernelConfig,
    SandwichGatedResidualRmsNormKernel, SandwichGatedResidualRmsNormKernelConfig,
    SandwichGatedResidualRmsNormKernelInput, SingleGemmKernel, SingleGemmKernelConfig,
    SingleGemmKernelInput,
};
use crate::timing::result::Probe;
use crate::timing::{
    BuildError, CostNode, CostTreeBuilder, Evaluator, LeafMetrics, PerfApiBridge, SlotInput,
};

fn push<K>(op: &Op<K>, input: K::Input, zero: bool, ev: &mut Evaluator)
where
    K: Probe,
    K::Input: Clone + Into<SlotInput>,
{
    let metrics = if zero {
        LeafMetrics::ZERO
    } else {
        op.kernel.eval(&input)
    };
    ev.push(metrics, || input.clone().into());
}

/// vLLM `flashinfer.py` balanced-decode thresholds for global attention.
pub const BALANCED_DECODE_MOVE: u64 = 2;
pub const BALANCED_DECODE_TIER0: usize = 1;
pub const BALANCED_DECODE_TIER1: usize = 3;

/// Split global decode request KV lengths into `(main, tier0, tier1)` matching
/// `vllm/v1/attention/backends/flashinfer.py::plan_balanced_decode`.
///
/// A row moves out of `main` when `seq_len > BALANCED_DECODE_MOVE * mean(seq_lens)`
/// (integer floor mean), capped at `(rows - 1) / BALANCED_DECODE_MOVE` and at
/// `BALANCED_DECODE_TIER0 + BALANCED_DECODE_TIER1 = 4` longest rows.
pub fn split_balanced_decode(kv_lens: &[u32]) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
    let n = kv_lens.len();
    if n < 3 {
        return (kv_lens.to_vec(), Vec::new(), Vec::new());
    }
    let sum: u64 = kv_lens.iter().map(|&x| u64::from(x)).sum();
    let max_move = ((n - 1) / (BALANCED_DECODE_MOVE as usize))
        .min(BALANCED_DECODE_TIER0 + BALANCED_DECODE_TIER1);
    if max_move == 0 || sum == 0 {
        return (kv_lens.to_vec(), Vec::new(), Vec::new());
    }
    // Condition: len > 2 * (sum / n)  <=>  len * n > 2 * sum.
    let mut indexed: Vec<(usize, u32)> = kv_lens.iter().copied().enumerate().collect();
    indexed.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let mut moved_indices = Vec::new();
    for &(idx, len) in &indexed {
        if moved_indices.len() >= max_move {
            break;
        }
        if u64::from(len) * (n as u64) > BALANCED_DECODE_MOVE * sum {
            moved_indices.push((idx, len));
        } else {
            break;
        }
    }
    if moved_indices.is_empty() {
        return (kv_lens.to_vec(), Vec::new(), Vec::new());
    }
    let mut is_moved = vec![false; n];
    for &(idx, _) in &moved_indices {
        is_moved[idx] = true;
    }
    let main: Vec<u32> = kv_lens
        .iter()
        .enumerate()
        .filter(|&(i, _)| !is_moved[i])
        .map(|(_, &len)| len)
        .collect();
    let tier0: Vec<u32> = moved_indices
        .iter()
        .take(BALANCED_DECODE_TIER0)
        .map(|&(_, len)| len)
        .collect();
    let tier1: Vec<u32> = moved_indices
        .iter()
        .skip(BALANCED_DECODE_TIER0)
        .take(BALANCED_DECODE_TIER1)
        .map(|&(_, len)| len)
        .collect();
    (main, tier0, tier1)
}

#[derive(Clone, Debug)]
pub struct ErgoAttnTpWorkletConfig {
    pub gpu_name: String,
    pub tp_size: u32,
    pub hidden_size: u32,
    pub num_qo_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    /// `Some(512)` for local SWA layers (BF16 KV); `None` for global NoPE layers (FP8 KV).
    pub sliding_window: Option<u32>,
    /// Decode verify width `1 + draft_tokens` (e.g. `9` for DSpark `k=8`).
    pub decode_q_len: u32,
    /// KV-cache page block size in tokens (vLLM FlashInfer default `16`).
    pub kv_block_size: u32,
    /// Largest total token count across TP ranks for SP collective sweep grids.
    pub max_total_tokens: u32,
    /// vLLM's sequence-parallel residual (`true`): row all-gather before `wqkv`,
    /// reduce-scatter after `wo`, norms on `T_shard`. `false` is SGLang's TP
    /// layout: the residual is replicated, `wqkv`/`wo` run on all `T` rows with
    /// no gather/scatter, and the caller charges the all-reduce after `wo`.
    pub sequence_parallel: bool,
    /// Multiplies the `attn_prefill` kernel's DB time: the DB prices BF16
    /// Q/K/V, SGLang's FP8-KV `trtllm_mha` runs FP8 Q/K/V (1.0 = as priced).
    pub prefill_attn_time_scale: f32,
    /// `VLLM_ERGO_SP_FUSED_ALL_GATHER_MIN_ROWS` (2048).
    pub fused_ag_min_rows: u32,
    /// `VLLM_ERGO_SP_FUSED_REDUCE_SCATTER_MIN_ROWS` (1024).
    pub fused_rs_min_rows: u32,
    pub gemm_backends: Vec<&'static str>,
    pub elementwise_backends: Vec<&'static str>,
    pub sp_collective_backends: Vec<&'static str>,
    pub fused_ag_backends: Vec<&'static str>,
    pub fused_rs_backends: Vec<&'static str>,
    pub attn_backends: Vec<&'static str>,
    pub kv_append_backends: Vec<&'static str>,
    pub sandwich_norm_backends: Vec<&'static str>,
}

#[derive(Clone, Debug)]
pub struct ErgoAttnTpWorkletResolved {
    pub tp_size: u32,
    pub is_global: bool,
    pub heads_per_rank: u32,
    pub kv_heads_per_rank: u32,
    pub head_dim: u32,
    pub fused_ag_min_rows: u32,
    pub fused_rs_min_rows: u32,
    pub wqkv_ag: Option<RowAllGatherKernelConfig>,
    pub wqkv_gemm: SingleGemmKernelConfig,
    pub wqkv_fused_ag: Option<FusedAgGemmKernelConfig>,
    pub qk_norm_rope: ElementwiseKernelConfig,
    pub kv_append: KvCacheAppendKernelConfig,
    pub attn_decode: PagedAttnBatchDecodeKernelConfig,
    pub prefill_kv_dequant: Option<ElementwiseKernelConfig>,
    pub attn_prefill: PagedAttnBatchPrefillKernelConfig,
    pub prefill_attn_time_scale: f32,
    pub wo_gemm: SingleGemmKernelConfig,
    pub wo_rs: Option<MoeEpReduceScatterKernelConfig>,
    pub wo_fused_rs: Option<CuteGemmRsKernelConfig>,
    pub post_attn_norm: SandwichGatedResidualRmsNormKernelConfig,
}

#[derive(Clone, Debug, Default)]
pub struct ErgoAttnTpWorkletInput {
    /// Actual unpadded token count `T` in this step.
    pub num_tokens: u32,
    /// Padded token count `T_pad = cdiv(T, tp) * tp`.
    pub padded_tokens: u32,
    /// Per-rank shard `T_shard = cdiv(T, tp)`.
    pub shard_tokens: u32,
    /// Decode requests' KV context lengths (each query attends `kv_len`).
    pub decode_kv_lens: Vec<u32>,
    /// Prefill chunks as `(prefix_len, append_len)`.
    pub prefill_chunks: Vec<(u32, u32)>,
}

pub struct ErgoAttnTpWorklet {
    pub name: String,
    tp_size: u32,
    is_global: bool,
    sliding_window: Option<u32>,
    decode_q_len: u32,
    fused_ag_min_rows: u32,
    fused_rs_min_rows: u32,
    wqkv_ag: Option<Op<RowAllGatherKernel>>,
    wqkv_gemm: Op<SingleGemmKernel>,
    wqkv_fused_ag: Option<Op<FusedAgGemmKernel>>,
    qk_norm_rope: Op<ElementwiseKernel>,
    kv_append: Op<KvCacheAppendKernel>,
    attn_decode_main: Op<PagedAttnBatchDecodeKernel>,
    attn_decode_tier0: Option<Op<PagedAttnBatchDecodeKernel>>,
    attn_decode_tier1: Option<Op<PagedAttnBatchDecodeKernel>>,
    prefill_kv_dequant: Option<Op<ElementwiseKernel>>,
    attn_prefill: Op<PagedAttnBatchPrefillKernel>,
    prefill_attn_time_scale: f32,
    wo_gemm: Op<SingleGemmKernel>,
    wo_rs: Option<Op<MoeEpReduceScatterKernel>>,
    wo_fused_rs: Option<Op<CuteGemmRsKernel>>,
    post_attn_norm: Op<SandwichGatedResidualRmsNormKernel>,
}

impl ErgoAttnTpWorklet {
    pub fn resolve_config(cfg: &ErgoAttnTpWorkletConfig) -> ErgoAttnTpWorkletResolved {
        assert!(cfg.tp_size >= 1, "tp_size must be >= 1");
        assert!(
            cfg.num_qo_heads % cfg.tp_size == 0 && cfg.num_kv_heads % cfg.tp_size == 0,
            "heads ({}/{}) must divide by tp_size {}",
            cfg.num_qo_heads,
            cfg.num_kv_heads,
            cfg.tp_size
        );
        let heads_per_rank = cfg.num_qo_heads / cfg.tp_size;
        let kv_heads_per_rank = cfg.num_kv_heads / cfg.tp_size;
        let hd = cfg.head_dim;
        let is_global = cfg.sliding_window.is_none();
        // Live server log: `kv_cache_dtype_skip_layers: ['sliding_window']`.
        // 48 SWA-512 layers store BF16 KV; 16 global NoPE layers store FP8 E4M3 KV.
        let kv_dtype = if is_global {
            DType::Fp8E4m3
        } else {
            DType::Bf16
        };
        let qkv_out = (heads_per_rank + 2 * kv_heads_per_rank) * hd;
        let o_in = heads_per_rank * hd;
        // Q+K norm (+ RoPE on SWA layers): reads Q and K in BF16, writes Q and K in BF16.
        let qk_bytes = 2 * (heads_per_rank + kv_heads_per_rank) * hd;
        let prefill_kv_dequant = if is_global {
            // FP8 (1B) -> BF16 (2B) per cached K+V token on this rank.
            let kv_elems = 2 * kv_heads_per_rank * hd;
            Some(ElementwiseKernelConfig {
                backends: cfg.elementwise_backends.clone(),
                gpu_name: cfg.gpu_name.clone(),
                input_bytes_per_token: kv_elems.into(),
                output_bytes_per_token: (2 * kv_elems).into(),
            })
        } else {
            None
        };
        let q_len_per_req = if cfg.decode_q_len > 1 {
            Some(cfg.decode_q_len)
        } else {
            None
        };
        let has_tp = cfg.tp_size > 1 && cfg.sequence_parallel;
        ErgoAttnTpWorkletResolved {
            prefill_attn_time_scale: cfg.prefill_attn_time_scale,
            tp_size: cfg.tp_size,
            is_global,
            heads_per_rank,
            kv_heads_per_rank,
            head_dim: hd,
            fused_ag_min_rows: cfg.fused_ag_min_rows,
            fused_rs_min_rows: cfg.fused_rs_min_rows,
            wqkv_ag: has_tp.then(|| RowAllGatherKernelConfig {
                backends: cfg.sp_collective_backends.clone(),
                gpu_name: cfg.gpu_name.clone(),
                num_gpus: cfg.tp_size,
                hidden_size: cfg.hidden_size.into(),
                dtype: DType::Bf16,
                fabric: Fabric::Nvlink.as_str().to_string(),
                max_total_tokens: cfg.max_total_tokens,
            }),
            wqkv_gemm: SingleGemmKernelConfig {
                backends: cfg.gemm_backends.clone(),
                gpu_name: cfg.gpu_name.clone(),
                n: qkv_out.into(),
                k: cfg.hidden_size.into(),
                dtype: DType::Bf16,
            },
            wqkv_fused_ag: has_tp.then(|| FusedAgGemmKernelConfig {
                backends: cfg.fused_ag_backends.clone(),
                gpu_name: cfg.gpu_name.clone(),
                num_gpus: cfg.tp_size,
                n: qkv_out.into(),
                k: cfg.hidden_size.into(),
                dtype: DType::Bf16,
                fabric: Fabric::Nvlink,
            }),
            qk_norm_rope: ElementwiseKernelConfig {
                backends: cfg.elementwise_backends.clone(),
                gpu_name: cfg.gpu_name.clone(),
                input_bytes_per_token: qk_bytes.into(),
                output_bytes_per_token: qk_bytes.into(),
            },
            kv_append: KvCacheAppendKernelConfig {
                backends: cfg.kv_append_backends.clone(),
                gpu_name: cfg.gpu_name.clone(),
                num_kv_heads: kv_heads_per_rank.into(),
                head_dim: hd.into(),
                head_dim_v: None,
                block_size: cfg.kv_block_size,
                input_dtype: DType::Bf16,
                kv_dtype,
                cache_layout: "nhd".to_string(),
                scale_granularity: "tensor".to_string(),
            },
            attn_decode: PagedAttnBatchDecodeKernelConfig {
                backends: cfg.attn_backends.clone(),
                gpu_name: cfg.gpu_name.clone(),
                num_qo_heads: heads_per_rank.into(),
                num_kv_heads: kv_heads_per_rank.into(),
                head_dim: hd.into(),
                q_dtype: DType::Bf16,
                kv_dtype,
                o_dtype: DType::Bf16,
                sliding_window: cfg.sliding_window,
                q_len: q_len_per_req,
            },
            prefill_kv_dequant,
            attn_prefill: PagedAttnBatchPrefillKernelConfig {
                backends: cfg.attn_backends.clone(),
                gpu_name: cfg.gpu_name.clone(),
                num_qo_heads: heads_per_rank.into(),
                num_kv_heads: kv_heads_per_rank.into(),
                head_dim: hd.into(),
                q_dtype: DType::Bf16,
                // trtllm_batch_context_with_kv_cache runs BF16 Q/KV/O (global prefix
                // blocks are dequantized FP8->BF16 beforehand).
                kv_dtype: DType::Bf16,
                o_dtype: DType::Bf16,
                sliding_window: cfg.sliding_window,
            },
            wo_gemm: SingleGemmKernelConfig {
                backends: cfg.gemm_backends.clone(),
                gpu_name: cfg.gpu_name.clone(),
                n: cfg.hidden_size.into(),
                k: o_in.into(),
                dtype: DType::Bf16,
            },
            wo_rs: has_tp.then(|| MoeEpReduceScatterKernelConfig {
                backends: cfg.sp_collective_backends.clone(),
                gpu_name: cfg.gpu_name.clone(),
                num_gpus: cfg.tp_size,
                hidden_size: cfg.hidden_size.into(),
                dtype: DType::Bf16,
                fabric: Fabric::Nvlink.as_str().to_string(),
                max_total_tokens: cfg.max_total_tokens,
                extra_total_tokens: Vec::new(),
            }),
            wo_fused_rs: has_tp.then(|| CuteGemmRsKernelConfig {
                backends: cfg.fused_rs_backends.clone(),
                gpu_name: cfg.gpu_name.clone(),
                num_gpus: cfg.tp_size,
                n: cfg.hidden_size.into(),
                k: o_in.into(),
                dtype: DType::Bf16,
                fabric: Fabric::Nvlink,
            }),
            post_attn_norm: SandwichGatedResidualRmsNormKernelConfig {
                backends: cfg.sandwich_norm_backends.clone(),
                gpu_name: cfg.gpu_name.clone(),
                hidden: cfg.hidden_size.into(),
                dtype: DType::Bf16,
                residual_dtype: DType::Fp32,
                has_shared: false,
            },
        }
    }

    pub fn build(
        name: String,
        r: ErgoAttnTpWorkletResolved,
        bridge: &PerfApiBridge,
    ) -> Result<Self, BuildError> {
        let mk = |slot: &str| format!("{name}.{slot}");
        let sliding_window = r.attn_decode.sliding_window;
        let decode_q_len = r.attn_decode.q_len.unwrap_or(1);
        let decode_kernel = Arc::new(PagedAttnBatchDecodeKernel::build(
            mk("attn_decode"),
            r.attn_decode,
            bridge,
        )?);
        let (attn_decode_tier0, attn_decode_tier1) = if r.is_global {
            (
                Some(Op::new(mk("attn_decode_tier0"), Arc::clone(&decode_kernel))),
                Some(Op::new(mk("attn_decode_tier1"), Arc::clone(&decode_kernel))),
            )
        } else {
            (None, None)
        };
        let prefill_kv_dequant = match r.prefill_kv_dequant {
            Some(cfg) => Some(Op::new(
                mk("prefill_kv_dequant"),
                Arc::new(ElementwiseKernel::build(
                    mk("prefill_kv_dequant"),
                    cfg,
                    bridge,
                )?),
            )),
            None => None,
        };
        let wqkv_ag = match r.wqkv_ag {
            Some(cfg) => Some(Op::new(
                mk("wqkv_ag"),
                Arc::new(RowAllGatherKernel::build(mk("wqkv_ag"), cfg, bridge)?),
            )),
            None => None,
        };
        let wqkv_fused_ag = match r.wqkv_fused_ag {
            Some(cfg) => Some(Op::new(
                mk("wqkv_fused_ag"),
                Arc::new(FusedAgGemmKernel::build(mk("wqkv_fused_ag"), cfg, bridge)?),
            )),
            None => None,
        };
        let wo_rs = match r.wo_rs {
            Some(cfg) => Some(Op::new(
                mk("wo_rs"),
                Arc::new(MoeEpReduceScatterKernel::build(mk("wo_rs"), cfg, bridge)?),
            )),
            None => None,
        };
        let wo_fused_rs = match r.wo_fused_rs {
            Some(cfg) => Some(Op::new(
                mk("wo_fused_rs"),
                Arc::new(CuteGemmRsKernel::build(mk("wo_fused_rs"), cfg, bridge)?),
            )),
            None => None,
        };
        Ok(Self {
            wqkv_ag,
            wqkv_gemm: Op::new(
                mk("wqkv_gemm"),
                Arc::new(SingleGemmKernel::build(
                    mk("wqkv_gemm"),
                    r.wqkv_gemm,
                    bridge,
                )?),
            ),
            wqkv_fused_ag,
            qk_norm_rope: Op::new(
                mk("qk_norm_rope"),
                Arc::new(ElementwiseKernel::build(
                    mk("qk_norm_rope"),
                    r.qk_norm_rope,
                    bridge,
                )?),
            ),
            kv_append: Op::new(
                mk("kv_append"),
                Arc::new(KvCacheAppendKernel::build(
                    mk("kv_append"),
                    r.kv_append,
                    bridge,
                )?),
            ),
            attn_decode_main: Op::new(mk("attn_decode"), decode_kernel),
            attn_decode_tier0,
            attn_decode_tier1,
            prefill_kv_dequant,
            attn_prefill: Op::new(
                mk("attn_prefill"),
                Arc::new(PagedAttnBatchPrefillKernel::build(
                    mk("attn_prefill"),
                    r.attn_prefill,
                    bridge,
                )?),
            ),
            prefill_attn_time_scale: r.prefill_attn_time_scale,
            wo_gemm: Op::new(
                mk("wo_gemm"),
                Arc::new(SingleGemmKernel::build(mk("wo_gemm"), r.wo_gemm, bridge)?),
            ),
            wo_rs,
            wo_fused_rs,
            post_attn_norm: Op::new(
                mk("post_attn_norm"),
                Arc::new(SandwichGatedResidualRmsNormKernel::build(
                    mk("post_attn_norm"),
                    r.post_attn_norm,
                    bridge,
                )?),
            ),
            name,
            tp_size: r.tp_size,
            is_global: r.is_global,
            sliding_window,
            decode_q_len,
            fused_ag_min_rows: r.fused_ag_min_rows,
            fused_rs_min_rows: r.fused_rs_min_rows,
        })
    }

    pub fn compile(&self, b: &mut CostTreeBuilder) -> CostNode {
        let mut children = Vec::with_capacity(14);
        if let Some(op) = &self.wqkv_ag {
            children.push(op.compile(b));
        }
        children.push(self.wqkv_gemm.compile(b));
        if let Some(op) = &self.wqkv_fused_ag {
            children.push(op.compile(b));
        }
        children.extend([
            self.qk_norm_rope.compile(b),
            self.kv_append.compile(b),
            self.attn_decode_main.compile(b),
        ]);
        if let Some(t0) = &self.attn_decode_tier0 {
            children.push(t0.compile(b));
        }
        if let Some(t1) = &self.attn_decode_tier1 {
            children.push(t1.compile(b));
        }
        if let Some(dq) = &self.prefill_kv_dequant {
            children.push(dq.compile(b));
        }
        children.push(self.attn_prefill.compile(b));
        children.push(self.wo_gemm.compile(b));
        if let Some(op) = &self.wo_rs {
            children.push(op.compile(b));
        }
        if let Some(op) = &self.wo_fused_rs {
            children.push(op.compile(b));
        }
        children.push(self.post_attn_norm.compile(b));
        let kind = if self.is_global {
            "global_fp8kv"
        } else {
            "swa512_bf16kv"
        };
        CostNode::Labeled {
            label: format!(
                "{} (ErgoAttnTpWorklet) [tp={}; {kind}]",
                self.name, self.tp_size
            ),
            child: Box::new(CostNode::Sum(children)),
        }
    }

    pub fn eval(&self, input: &ErgoAttnTpWorkletInput, ev: &mut Evaluator) {
        let t = input.num_tokens;
        let t_pad = input.padded_tokens;
        let t_shard = input.shard_tokens;
        let zero = t == 0;
        let coll = MoeEpCollectiveKernelInput {
            per_rank_tokens: vec![t_shard; self.tp_size as usize],
        };
        let zero_coll = MoeEpCollectiveKernelInput {
            per_rank_tokens: vec![0; self.tp_size as usize],
        };

        // 1. wqkv: when tp > 1, fused AG+GEMM if T_pad >= 2048 else row_all_gather + single_gemm;
        //    when tp == 1, single_gemm directly (no TP communication).
        let use_fused_ag = self.wqkv_fused_ag.is_some() && !zero && t_pad >= self.fused_ag_min_rows;
        if let Some(op) = &self.wqkv_ag {
            push(
                op,
                if zero || use_fused_ag {
                    zero_coll.clone()
                } else {
                    coll.clone()
                },
                zero || use_fused_ag,
                ev,
            );
        }
        push(
            &self.wqkv_gemm,
            SingleGemmKernelInput {
                m: if zero || use_fused_ag { 0 } else { t },
            },
            zero || use_fused_ag,
            ev,
        );
        if let Some(op) = &self.wqkv_fused_ag {
            push(
                op,
                FusedAgGemmKernelInput {
                    m: if use_fused_ag { t_pad } else { 0 },
                },
                !use_fused_ag,
                ev,
            );
        }

        // 2. QK norm (+ RoPE on local layers) and KV cache append.
        push(
            &self.qk_norm_rope,
            ElementwiseKernelInput { num_tokens: t },
            zero,
            ev,
        );
        push(
            &self.kv_append,
            KvCacheAppendKernelInput { num_tokens: t },
            zero,
            ev,
        );

        // 3. Decode attention (with global balanced-decode tier splitting).
        let eval_decode =
            |op: &Op<PagedAttnBatchDecodeKernel>, lens: &[u32], ev: &mut Evaluator| {
                let max_kv_len = lens.iter().copied().max().unwrap_or(0);
                let total_kv_len: u64 = lens.iter().map(|&l| u64::from(l.max(1))).sum();
                push(
                    op,
                    PagedAttnBatchDecodeKernelInput {
                        batch_size: lens.len() as u32,
                        max_kv_len,
                        total_kv_len,
                    },
                    lens.is_empty(),
                    ev,
                );
            };
        if self.is_global {
            let (main, tier0, tier1) = split_balanced_decode(&input.decode_kv_lens);
            eval_decode(&self.attn_decode_main, &main, ev);
            if let Some(op) = &self.attn_decode_tier0 {
                eval_decode(op, &tier0, ev);
            }
            if let Some(op) = &self.attn_decode_tier1 {
                eval_decode(op, &tier1, ev);
            }
        } else {
            // SWA layers only attend the last `sliding_window + q_len - 1` KV tokens.
            let clamped: Vec<u32> = if let Some(w) = self.sliding_window {
                let cap = w.saturating_add(self.decode_q_len.saturating_sub(1));
                input.decode_kv_lens.iter().map(|&l| l.min(cap)).collect()
            } else {
                input.decode_kv_lens.clone()
            };
            eval_decode(&self.attn_decode_main, &clamped, ev);
        }

        // 4. Prefill attention (+ FP8->BF16 KV dequant on global layers when prefix > 0).
        if let Some(dq) = &self.prefill_kv_dequant {
            let prefix_tokens: u32 = input
                .prefill_chunks
                .iter()
                .map(|&(prefix, _)| prefix)
                .fold(0u32, u32::saturating_add);
            push(
                dq,
                ElementwiseKernelInput {
                    num_tokens: prefix_tokens,
                },
                prefix_tokens == 0,
                ev,
            );
        }
        let prefill_reqs: Vec<(u32, u32)> = if let Some(w) = self.sliding_window {
            let max_prefix = w.saturating_sub(1);
            input
                .prefill_chunks
                .iter()
                .map(|&(prefix, append)| (prefix.min(max_prefix), append))
                .collect()
        } else {
            input.prefill_chunks.clone()
        };
        let prefill_input = PagedAttnBatchPrefillKernelInput {
            requests: prefill_reqs,
        };
        let mut prefill_metrics = if input.prefill_chunks.is_empty() {
            LeafMetrics::ZERO
        } else {
            self.attn_prefill.kernel.eval(&prefill_input)
        };
        prefill_metrics.m.time_ms *= self.prefill_attn_time_scale;
        prefill_metrics.m.energy_j *= self.prefill_attn_time_scale;
        ev.push(prefill_metrics, || prefill_input.clone().into());

        // 5. wo: when tp > 1, cute_gemm_rs if T >= 1024 else single_gemm + moe_ep_reduce_scatter;
        //    when tp == 1, single_gemm directly (no TP communication).
        let use_fused_rs = self.wo_fused_rs.is_some() && !zero && t >= self.fused_rs_min_rows;
        push(
            &self.wo_gemm,
            SingleGemmKernelInput {
                m: if zero || use_fused_rs { 0 } else { t },
            },
            zero || use_fused_rs,
            ev,
        );
        if let Some(op) = &self.wo_rs {
            push(
                op,
                if zero || use_fused_rs {
                    zero_coll
                } else {
                    coll
                },
                zero || use_fused_rs,
                ev,
            );
        }
        if let Some(op) = &self.wo_fused_rs {
            push(
                op,
                CuteGemmRsKernelInput {
                    m: if use_fused_rs { t } else { 0 },
                },
                !use_fused_rs,
                ev,
            );
        }

        // 6. Post-attention sandwich gated residual RMSNorm on T_shard tokens.
        push(
            &self.post_attn_norm,
            SandwichGatedResidualRmsNormKernelInput { m: t_shard },
            t_shard == 0,
            ev,
        );
    }
}
