//! Ergo MXFP4 (vLLM). One network ([`model`]) covers every deployment: TP × DP attention + EP MoE, with or without the DSpark draft
//! ([`dspark_draft`](model_shared::dspark_draft)), and pipeline parallelism ([`pipeline`]: each stage is a run of layers at TP1 / EP1). Engine
//! rules are in [`batch`].
//!
//! The default [sequence_parallel] path splits the residual across TP ranks. With DSpark, [replicated]
//! keeps the residual on each rank (DP1). By default each rank runs its own experts and all-reduces follow: shared and routed
//! reductions are modeled separately, but one fused MegaMoE measurement per EP shard stands for their combined computation. With
//! `expert_exchange: in_moe_kernel` one kernel exchanges the rows, computes and gathers, and the shared expert runs beside it.
//!
//! Both TP deployments select target `attention` independently. `mixed_kv` (default) keeps the vLLM mixed cache and
//! balanced global decode. `paged_fp8` uses SGLang's 64-token FP8 KV pools for every target layer. The fused QKV
//! conversion replaces the standalone KV write, and context attention consumes cached prefixes directly.
//! Verification selects the generation kernel at k + 1 rows per request. Only its price assumes that width for a
//! final verify clipped by the context limit. The router and token projections still see the clipped request.
//! The draft retains its own BF16 attention and separate KV pool.
//!
//! Source: `vllm/models/ergo/model.py` (`ErgoReluSquaredFeedForward`, `ErgoMoEFeedForward.forward_mega_moe`). Fused projections:
//! `torch.ops.symm_mem.fused_all_gather_matmul` from 2048 rows, `Sm100GemmRsAr` from 1024. Attention: `flashinfer_trtllm_gen`.
//!
//! Follows the engine of its alignment captures, vLLM's Ergo branch at 7fd7b0f938. vLLM v0.36.0 does not fuse the attention's gather: it
//! runs a plain all-gather, then the GEMM. Moving the program to it takes a new capture.
//!
//! From a config to its forward: `arch.type` → the file of that name in [`archs`] → [`build`], or [`pipeline::Pipeline::build`] for the
//! pipeline.

pub mod archs;
mod attention;
pub(crate) mod batch;
pub mod config;
mod ffn;
mod model;
pub mod pipeline;
mod replicated;
mod sequence_parallel;
#[cfg(test)]
mod launch_tests;
#[cfg(test)]
mod tests;

use std::ops::Range;

use contract::{IterwiseUnifiedModel, SpeculativeArchInput, SpeculativeUnifiedModel, UnifiedArchInput};
use crate::config::{AllReduceKernels, ErgoModelCfg, ErgoParallel, ExpertExchange, ResidualLayout, TargetAttention, kv_cache_layout};
use contract::kv_layout::KvCacheLayout;
use kernel::bridge::DType;
use kernel::expert_demand::ExpertDemand;
use kernel::kernels::{
    AllReduceFusionSpec, AllReduceSpec, CuteGemmRsSpec, ElementwiseSpec, FlashinferAttnRectSpec, FusedAgGemmSpec, FusedFp8QkvKvCacheSpec, GemmFp32OutputSpec, KvCacheAppendSpec,
    MegaMoeRelu2PostnormSpec, MoeEpReduceScatterSpec, MoeFusedTopkSpec, PagedAttnBatchDecodeSpec, PagedAttnBatchPrefillSpec, ResidualRmsNormSpec, RmsNormSpec, RowAllGatherSpec,
    SandwichGatedResidualRmsNormSpec, SiluAndMulSpec, SingleGemmSpec,
};
use kernel::{BackendDefaults, BuildError, CostManifest, LeafMetrics, PerfApiBridge, SlotInput};
use language::batch::IterationBatch;
use language::compile::{CompiledProgram, LayerFolding};
use language::dsl::{self, Recording};
use model_shared::dspark_draft::{DsparkDraft, DsparkConfig, check_draft};
use model_shared::logits_exchange::LogitsExchange;

use self::batch::BatchRules;
use self::model::{Deployment, Ergo};

/// Candidate backends of every kernel, from `parallel.backends`. `samples`: sampling follows the recorded layers (in a pipeline only the
/// last stage).
fn backend_defaults(parallel: &ErgoParallel, samples: bool) -> BackendDefaults {
    let backends = &parallel.backends;
    let mega_moe = match parallel.expert_exchange.unwrap_or_default() {
        ExpertExchange::AllReduceAfterExperts => &backends.mega_moe[..],
        ExpertExchange::InMoeKernel => &["deepgemm_gathered_output"],
    };
    let mut defaults = BackendDefaults::new()
        .kind_with_dtype::<SingleGemmSpec>(DType::Bf16, &backends.bf16_gemm)
        .kind_with_dtype::<SingleGemmSpec>(DType::Mxfp8E4m3, &backends.mxfp8_gemm)
        .kind::<GemmFp32OutputSpec>(&backends.router_gemm)
        .kind::<ElementwiseSpec>(&backends.elementwise)
        .kind::<RmsNormSpec>(&backends.rms_norm)
        .kind::<ResidualRmsNormSpec>(&backends.rms_norm)
        .kind::<SandwichGatedResidualRmsNormSpec>(&backends.sandwich_norm)
        .kind::<SiluAndMulSpec>(&backends.act)
        .kind::<RowAllGatherSpec>(&backends.sp_collective)
        .kind::<MoeEpReduceScatterSpec>(&backends.sp_collective)
        .kind::<FusedAgGemmSpec>(&backends.fused_ag_gemm)
        .kind::<CuteGemmRsSpec>(&backends.cute_gemm_rs)
        .kind::<MoeFusedTopkSpec>(&backends.topk)
        .kind::<MegaMoeRelu2PostnormSpec>(mega_moe)
        .kind::<FlashinferAttnRectSpec>(&backends.draft_attn)
        // This shape is measured on the other build of the same kernel.
        .call("moe_input_mxfp8", &["triton"]);
    defaults = match parallel.attention {
        TargetAttention::MixedKv => defaults
            .kind::<KvCacheAppendSpec>(&backends.kv_append)
            .kind::<PagedAttnBatchDecodeSpec>(&backends.trtllm_attn)
            .kind::<PagedAttnBatchPrefillSpec>(&backends.trtllm_attn),
        TargetAttention::PagedFp8 => defaults
            .kind::<FusedFp8QkvKvCacheSpec>(&["sglang"])
            .kind::<PagedAttnBatchDecodeSpec>(match parallel.decode_kv_splits.unwrap_or_default() {
                config::DecodeKvSplits::FlashinferCount => &["sglang_trtllm_gen_kv_splits_auto"],
                config::DecodeKvSplits::RaisedTo32 => &["sglang_trtllm_gen_kv_splits32"],
            })
            .kind::<PagedAttnBatchPrefillSpec>(&["sglang_trtllm_gen"])
            .call("q_copy", &["torch_strided_copy_vllm"])
            .call("k_copy", &["torch_strided_copy_vllm"])
            .call("q_norm", &["sglang_triton"])
            .call("k_norm", &["sglang_triton"]),
    };
    defaults = match parallel.all_reduce {
        AllReduceKernels::FlashinferThenNccl => {
            let defaults = defaults.kind::<AllReduceFusionSpec>(&backends.all_reduce_fusion).kind::<AllReduceSpec>(&backends.all_reduce);
            match parallel.layout() {
                ResidualLayout::SequenceParallel => defaults,
                ResidualLayout::Replicated => defaults
                    .call("oneshot", &["flashinfer_mnnvl"])
                    .call("twoshot", &["flashinfer_mnnvl_unbudgeted_twoshot"]),
            }
        }
        AllReduceKernels::SglangCommunicator => defaults.kind::<AllReduceSpec>(&["sglang_communicator"]),
    };
    if parallel.expert_exchange == Some(ExpertExchange::InMoeKernel) && replicated::exceeds_one_launch(parallel.max_step_rows().div_ceil(u32::from(parallel.tp_size))) {
        // Each launch's rows go into a slice of every rank's part of the output: a copy between unlike strides
        // (SGLang `srt/layers/moe/ergo_mega_moe.py`), which Torch runs on the kernel this backend measures.
        defaults = defaults.call("gathered_copy", &["torch_strided_copy_vllm"]);
    }
    if !samples {
        return defaults;
    }
    let splits_vocabulary = parallel.tp_size > 1;
    match parallel.logits_exchange {
        LogitsExchange::TradeForRequests => {
            defaults = defaults.call("batch_sharded_sample", &["torch_vllm"]);
            if splits_vocabulary {
                defaults = defaults.call("batch_sharded_all_to_all", &["nccl"]);
            }
        }
        LogitsExchange::GatherOnEveryRank if splits_vocabulary => {
            // Not among the TP all-reduces: SGLang gathers logits with NCCL whatever its all-reduce is.
            defaults = defaults.call("logits_all_gather", &["nccl"]).call("logits_layout_copy", &["torch_strided_copy_vllm"]);
            if parallel.draft_tokens > 0 {
                defaults = defaults.call("draft.logits_all_gather", &["nccl"]).call("draft.logits_layout_copy", &["torch_strided_copy_vllm"]);
            }
        }
        LogitsExchange::GatherOnEveryRank => {}
    }
    defaults
}

/// A compiled Ergo (whole network or one pipeline stage): [`IterwiseUnifiedModel`] without a draft, else [`SpeculativeUnifiedModel`].
pub struct UnisonErgoModel {
    pub name: String,
    rules: BatchRules,
    kv_cache_layout: KvCacheLayout,
    forward: CompiledProgram,
}

/// With `draft` None there is no speculation, and `parallel.draft_tokens == 0` is required.
#[allow(clippy::too_many_arguments)]
pub fn build(name: String, model: &ErgoModelCfg, draft: Option<&DsparkConfig>, parallel: ErgoParallel, demand: &ExpertDemand, folding: LayerFolding,
    bridge: &PerfApiBridge) -> Result<UnisonErgoModel, BuildError> {
    check_deployment(model, draft, &parallel).map_err(|reason| BuildError::InvalidProgram { program: name.clone(), reason })?;
    let recording = record_layers(model, draft, &parallel, demand, 0..model.num_hidden_layers);
    let forward = CompiledProgram::build(&recording, "forward", &name, folding, &backend_defaults(&parallel, true), bridge)?;
    let kv_cache_layout = kv_cache_layout(model, draft, parallel.tp_size, parallel.attention);
    let rules = BatchRules { parallel, draft_window: draft.map_or(0, |draft| draft.sliding_window) };
    Ok(UnisonErgoModel { name, rules, kv_cache_layout, forward })
}

/// Records a run of layers. The embedding goes with layer 0; sampling and the draft go with the last layer.
fn record_layers(model: &ErgoModelCfg, draft: Option<&DsparkConfig>, parallel: &ErgoParallel, demand: &ExpertDemand, layers: Range<u32>) -> Recording {
    let deployment = Deployment::new(model, parallel);
    dsl::record(&parallel.gpu_name, || {
        dsl::provide_row_counts(batch::PROVIDED_ROW_COUNTS);
        dsl::provide_row_counts(model_shared::dspark_draft::PROVIDED_ROW_COUNTS);
        let draft = draft.map(|config| {
            (DsparkDraft::new(config, parallel.draft_tokens, deployment.group(), deployment.all_reduce, deployment.logits_exchange), config.num_aux_layers)
        });
        match parallel.layout() {
            ResidualLayout::SequenceParallel => {
                Ergo::new(deployment, demand, layers, draft, sequence_parallel::moe).forward()
            }
            ResidualLayout::Replicated => {
                Ergo::new(deployment, demand, layers, draft, replicated::moe).forward()
            }
        }
    })
}

/// Rejects sizes that do not divide over the ranks and draft settings that do not fit.
fn check_deployment(model: &ErgoModelCfg, draft: Option<&DsparkConfig>, parallel: &ErgoParallel) -> Result<(), String> {
    let (tp, dp) = (u32::from(parallel.tp_size), u32::from(parallel.dp_size));
    if tp == 0 || dp == 0 {
        return Err(format!("tp_size ({tp}) and dp_size ({dp}) must be >= 1"));
    }
    if parallel.decode_kv_splits.is_some() && parallel.attention != TargetAttention::PagedFp8 {
        return Err("decode_kv_splits is a choice of attention: paged_fp8; leave it out otherwise".into());
    }
    if parallel.residual == ResidualLayout::Replicated && dp != 1 {
        return Err("replicated residual requires dp_size = 1".into());
    }
    if parallel.expert_exchange.is_some() && parallel.layout() != ResidualLayout::Replicated {
        return Err("expert_exchange is a choice of the replicated residual over more than one TP rank; leave it out otherwise".into());
    }
    let widths = [
        ("num_attention_heads", model.num_attention_heads),
        ("num_key_value_heads", model.num_key_value_heads),
        ("vocab_size", model.vocab_size),
        ("first_dense_intermediate_size", model.first_dense_intermediate_size),
        ("shared_intermediate_size", model.shared_intermediate_size),
    ];
    for (what, width) in widths {
        if width % tp != 0 {
            return Err(format!("{what} {width} must divide by TP {tp}"));
        }
    }
    if model.num_experts % (tp * dp) != 0 {
        return Err(format!("num_experts {} must divide by EP {} (tp={tp}, dp={dp})", model.num_experts, tp * dp));
    }
    match draft {
        Some(draft) => check_draft(draft, parallel.draft_tokens, tp),
        None if parallel.draft_tokens != 0 => Err(format!("non-speculative Ergo requires draft_tokens == 0, got {}", parallel.draft_tokens)),
        None => Ok(()),
    }
}

impl UnisonErgoModel {
    pub fn forward_program(&self) -> &CompiledProgram {
        &self.forward
    }

    fn iterwise_batch(&self, input: &UnifiedArchInput) -> Result<IterationBatch, String> {
        if self.rules.parallel.draft_tokens != 0 {
            return Err("the non-speculative face runs a model built without a draft".into());
        }
        self.rules.iterwise(input)
    }
}

impl IterwiseUnifiedModel for UnisonErgoModel {
    fn check_input(&self, batch: &UnifiedArchInput) -> Result<(), String> {
        self.iterwise_batch(batch).map(|_| ())
    }

    fn eval_iter(&self, batch: &UnifiedArchInput, slots: &mut Vec<LeafMetrics>, scratch: &mut Vec<LeafMetrics>) -> LeafMetrics {
        self.forward.eval(&self.iterwise_batch(batch).expect("invalid Ergo input"), slots, scratch)
    }

    fn eval_iter_with_inputs(&self, batch: &UnifiedArchInput, slots: &mut Vec<LeafMetrics>, scratch: &mut Vec<LeafMetrics>, inputs: &mut Vec<SlotInput>) -> LeafMetrics {
        self.forward.eval_with_inputs(&self.iterwise_batch(batch).expect("invalid Ergo input"), slots, scratch, inputs)
    }

    fn cost_log_manifest(&self) -> CostManifest {
        self.forward.manifest()
    }

    fn kv_cache_layout(&self) -> KvCacheLayout {
        self.kv_cache_layout.clone()
    }

    fn gpus_per_replica(&self) -> u16 {
        self.rules.parallel.ep_size()
    }

    fn num_attn_dp_groups(&self) -> u16 {
        self.rules.parallel.dp_size
    }

    fn num_attn_shards(&self) -> u16 {
        self.rules.parallel.tp_size
    }
}

impl SpeculativeUnifiedModel for UnisonErgoModel {
    fn check_input(&self, batch: &SpeculativeArchInput) -> Result<(), String> {
        self.rules.speculative(batch).map(|_| ())
    }

    fn eval_speculative_iter(&self, batch: &SpeculativeArchInput, slots: &mut Vec<LeafMetrics>, scratch: &mut Vec<LeafMetrics>) -> LeafMetrics {
        self.forward.eval(&self.rules.speculative(batch).expect("invalid Ergo input"), slots, scratch)
    }

    fn eval_speculative_iter_with_inputs(&self, batch: &SpeculativeArchInput, slots: &mut Vec<LeafMetrics>, scratch: &mut Vec<LeafMetrics>,
        inputs: &mut Vec<SlotInput>) -> LeafMetrics {
        self.forward.eval_with_inputs(&self.rules.speculative(batch).expect("invalid Ergo input"), slots, scratch, inputs)
    }

    fn cost_log_manifest(&self) -> CostManifest {
        self.forward.manifest()
    }

    fn kv_cache_layout(&self) -> KvCacheLayout {
        self.kv_cache_layout.clone()
    }

    fn max_model_len(&self) -> u32 {
        self.rules.parallel.max_model_len
    }

    fn gpus_per_replica(&self) -> u16 {
        self.rules.parallel.ep_size()
    }

    fn num_attn_dp_groups(&self) -> u16 {
        self.rules.parallel.dp_size
    }

    fn num_attn_shards(&self) -> u16 {
        self.rules.parallel.tp_size
    }

    fn drafting_slots_per_request(&self) -> u32 {
        0
    }
}
