//! Llama-3 dense inference with Megatron TP.
//!
//! Modeling decisions (not DSL rules):
//! - the embedding is a byte placeholder (`elementwise`); embedding / final_norm / lm_head are not sharded (no vocab parallelism);
//! - RoPE and the residual additions are not priced;
//! - lm_head runs only on each request's last token.
//!
//! TP sharding is written once: the constructors divide the head counts and intermediate by the named dimension `tp`, so a weight's
//! shape is its shape on one rank. Kernel configs are derived from tensor shapes, and each `Dim` carries its formula.

use crate::unison::model::llama3_config::ModelCfg;
use crate::unison::model::llama3_config::DenseTpParallel;
use crate::common::Fabric;
use crate::timing::bridge::DType;
use crate::timing::kernels::{AllReduceSpec, ElementwiseSpec, FlashinferAttnDecodeSpec, FlashinferAttnPrefillSpec, KvCacheAppendSpec, RmsNormSpec, SingleGemmSpec};
use crate::timing::{BackendDefaults, BuildError, Dim, PerfApiBridge};
use crate::unison::batch::RowCountSource;
use crate::unison::compile::{CompiledProgram, LayerFolding};
use crate::unison::dsl::{self, Approximation, program, Extent, Tensor};
use crate::unison::model::gqa_blocks::{paged_kv_cache, GqaAttentionBlock, GqaShape, SwigluMlpBlock, RESIDUAL_NOT_ADDED};
use crate::unison::model::iterwise::{gqa_kv_cache_layout, one_batch_per_group, UnisonIterwiseModel};
use crate::unison::op::{self, CommunicationGroup, GemmOutput};

/// Deployment: default candidate backends of every kernel.
pub(super) fn backend_defaults() -> BackendDefaults {
    BackendDefaults::new()
        .kind::<RmsNormSpec>(&["flashinfer"])
        .kind_with_dtype::<SingleGemmSpec>(DType::Bf16, &["torch", "torch_linear"])
        .kind::<ElementwiseSpec>(&["triton"])
        // FlashInfer's implementation is registered as fa2 / fa3; prefill and decode share one set.
        .kind::<FlashinferAttnPrefillSpec>(&["fa2", "fa3"])
        .kind::<FlashinferAttnDecodeSpec>(&["fa2", "fa3"])
        .kind::<KvCacheAppendSpec>(&["vllm_cuda"])
        .kind::<AllReduceSpec>(&["nccl"])
}

const TENSOR_PARALLEL_FABRIC: Fabric = Fabric::Nvlink;

// ───────────────────────── Model ─────────────────────────

/// Llama-3 dense. Attention and FFN may have different TP widths: attention runs as ffn_tp / attn_tp independent DP groups
/// ([`super::llama3_dense`]), and the rest runs on the tokens of all groups together.
pub(super) struct Llama3Dense {
    embedding: Tensor,
    layers: Vec<(GqaAttentionBlock, SwigluMlpBlock)>,
    final_norm: Tensor,
    lm_head: Tensor,
    attention_parallel: CommunicationGroup,
    attention_dp_groups: u32,
}

impl Llama3Dense {
    pub(super) fn new(model: &ModelCfg, attention_tp: &Dim, ffn_tp: &Dim) -> Self {
        assert!(ffn_tp.get() % attention_tp.get() == 0, "FFN 的 tp {ffn_tp} 应是 attention 的 tp {attention_tp} 的整数倍");
        let group = |tp: &Dim| CommunicationGroup { rank_count: tp.get(), fabric: TENSOR_PARALLEL_FABRIC };
        let shape = GqaShape {
            hidden: model.hidden.clone(),
            heads: GqaShape::sharded_heads(&model.num_qo_heads, &model.num_kv_heads, &model.head_dim, attention_tp),
            activation_dtype: model.dtype,
            linear_dtype: model.dtype,
            kv_cache: paged_kv_cache(model.kv_dtype),
        };
        let layers = (0..model.num_layers)
            .map(|layer| (
                GqaAttentionBlock::new(&format!("layers.{layer}.attn_block"), shape.clone()),
                SwigluMlpBlock::new(&format!("layers.{layer}.mlp_block"), &model.hidden, &model.intermediate, model.dtype, ffn_tp, group(ffn_tp)),
            ))
            .collect();
        Llama3Dense {
            embedding: dsl::parameter("embedding.weight", vec![model.vocab.clone(), model.hidden.clone()], model.dtype),
            layers,
            final_norm: dsl::parameter("final_norm.weight", vec![model.hidden.clone()], model.dtype),
            lm_head: dsl::parameter("lm_head.weight", vec![model.vocab.clone(), model.hidden.clone()], model.dtype),
            attention_parallel: group(attention_tp),
            attention_dp_groups: ffn_tp.get() / attention_tp.get(),
        }
    }

    fn attention(&self, block: &GqaAttentionBlock, hidden: Tensor) -> Tensor {
        let partial_attention_output = block.forward("attn_block", hidden);
        op::all_reduce("attn_block.tp_allreduce", partial_attention_output, self.attention_parallel)
    }

    #[program("forward")]
    pub(super) fn forward(&self) {
        self.forward_calls();
    }

    /// Every call of the forward program, without opening a program. A test puts the whole of it inside `dsl::when`.
    fn forward_calls(&self) {
        // The simulator's DType has no 32-bit integer; token ids are not priced, so Fp32 stands for their 4 bytes each.
        let token_ids = dsl::input_port("token_ids", vec![Extent::BatchRows(RowCountSource::Tokens)], DType::Fp32, false);
        let mut hidden = op::embedding("embedding", token_ids, self.embedding);
        for (index, (attention_block, mlp_block)) in self.layers.iter().enumerate() {
            hidden = dsl::in_layer(index, || {
                let attended = match self.attention_dp_groups {
                    1 => self.attention(attention_block, hidden),
                    // Each DP group runs on its own tokens; then the FFN runs on all tokens.
                    groups => {
                        // A group's rows follow the rows of the groups before it; the start row is not recorded.
                        let attended = dsl::per_rank_with_local_batch(groups, |_| self.attention(attention_block, dsl::view_with_rows(hidden, RowCountSource::Tokens, "attn_block.group_rows")));
                        dsl::one_rank_for_all("attention_group", attended[0], Approximation::Undefined("the FFN reads the rows of every DP group; only group 0's are read here"));
                        op::approximate_view("attention_to_ffn_rows", attended[0], hidden.shape(), hidden.dtype(),
                            Approximation::Undefined("the FFN reads the rows of every DP group; the exchange that brings them together is not recorded"))
                    }
                };
                dsl::omitted_launch("attn_residual_add", &[hidden, attended], RESIDUAL_NOT_ADDED);
                let output = mlp_block.forward("mlp_block", attended);
                dsl::omitted_launch("mlp_residual_add", &[attended, output], RESIDUAL_NOT_ADDED);
                output
            });
        }
        let normed = op::rms_norm("final_norm", hidden, self.final_norm, None);
        let last_tokens = dsl::view_with_rows(normed, RowCountSource::Requests, "last_tokens");
        let logits = op::gemm("lm_head", last_tokens, self.lm_head.transposed(), GemmOutput::New);
        dsl::output_port("logits", vec![logits]);
    }
}

// ───────────────────────── Simulator interface ─────────────────────────

pub fn build(model_name: String, model: &ModelCfg, parallel: &DenseTpParallel, bridge: &PerfApiBridge) -> Result<UnisonIterwiseModel, BuildError> {
    let tensor_parallel_size = Dim::param("tp", u32::from(parallel.tp_size));
    let recording = dsl::record(&parallel.gpu_name, || Llama3Dense::new(model, &tensor_parallel_size, &tensor_parallel_size).forward());
    let forward = CompiledProgram::build(&recording, "forward", &model_name, LayerFolding::AdjacentIdentical, &backend_defaults(), bridge)?;
    Ok(UnisonIterwiseModel {
        name: model_name,
        forward,
        batch_rule: Box::new(|input| one_batch_per_group(input, 1)),
        kv_cache_layout: gqa_kv_cache_layout(model.num_layers, model.num_kv_heads.get(), model.head_dim.get(), model.kv_dtype, parallel.tp_size),
        weight_layout: None,
        gpus_per_replica: parallel.tp_size,
        attention_dp_groups: 1,
        logs_decode_kv_lens: false,
    })
}

/// Golden checks per TP size: every slot's name, L1 kind and config (with the `Dim` formulas behind it), then per iteration the Input
/// and time/flops/bytes of every kernel that ran, and the totals.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::unison::batch::IterationBatch;
    use crate::contract::ArchGroupInput;
    use crate::contract::{IterwiseUnifiedModel, UnifiedArchInput};
    use crate::arch::llama3_dense_tp as original;
    use crate::unison::batch::BatchPredicate;
    use crate::unison::model::arch_comparison::{iterwise_answers, tree_from, Evaluated};
    use crate::unison::model::golden::Golden;

    const GPU: &str = "NVIDIA H200";
    const TP_SIZES: [u16; 4] = [1, 2, 4, 8];

    fn parallel(tp_size: u16) -> DenseTpParallel {
        DenseTpParallel { tp_size, gpu_name: GPU.to_string() }
    }

    fn build_both(tp_size: u16, bridge: &PerfApiBridge) -> (original::Llama3DenseTpModel, UnisonIterwiseModel) {
        let model = ModelCfg::llama3_8b();
        let configs = original::build_configs(&model, &parallel(tp_size));
        let before = original::build("llama".to_string(), original::resolve_configs(&configs), bridge).unwrap();
        let after = build("llama".to_string(), &model, &parallel(tp_size), bridge).unwrap();
        (before, after)
    }

    #[test]
    fn slots_match_original_arch() {
        let mut golden = Golden::open("llama3_dense_tp/slots_match_original_arch");
        let bridge = PerfApiBridge::structure_only();
        for tp_size in TP_SIZES {
            let (before, after) = build_both(tp_size, &bridge);
            let context = format!("tp={tp_size}");
            golden.original_kernels(&context, &tree_from(before.cost_log_manifest()));
            golden.check_kernels(&context, after.forward.tree());
            golden.original_answer(&context, iterwise_answers(&before));
            golden.check_answer(&context, iterwise_answers(&after));
            // Slot by slot, with the names and the formulas behind the config values.
            golden.original_answer(&format!("{context} slots"), before.cost_log_manifest().slots);
            golden.check_answer(&format!("{context} slots"), after.cost_log_manifest().slots);
        }
        golden.finish();
    }

    #[test]
    fn layers_fold_into_one_scale() {
        let bridge = PerfApiBridge::structure_only();
        let after = build("llama".to_string(), &ModelCfg::llama3_8b(), &parallel(2), &bridge).unwrap();
        let description = after.forward.tree().describe();
        assert!(description.contains("32"), "层应该折叠成 Scale{{32}}：\n{description}");
    }

    fn group(prefill_chunk_pairs: Vec<(u32, u32)>, decode_kv_lens: Vec<u32>) -> UnifiedArchInput {
        let prefill_tokens: u32 = prefill_chunk_pairs.iter().map(|(_, appended_tokens)| appended_tokens).sum();
        let decode_tokens = decode_kv_lens.len() as u32;
        let total_kv_len = prefill_chunk_pairs.iter().map(|(prefix_tokens, appended_tokens)| prefix_tokens + appended_tokens).sum::<u32>() + decode_kv_lens.iter().sum::<u32>();
        UnifiedArchInput {
            groups: vec![ArchGroupInput {
                batch_tokens: prefill_tokens + decode_tokens,
                prefill_tokens,
                decode_tokens,
                prefill_chunk_pairs,
                decode_kv_lens,
                total_kv_len,
            }],
            redistributed_prefix_tokens: Vec::new(),
            back_pass: None,
            tokens_per_source_rank: vec![prefill_tokens + decode_tokens],
        }
    }

    fn batches() -> Vec<(&'static str, UnifiedArchInput)> {
        vec![
            ("decode", group(vec![], (0..64).map(|request| 512 + 37 * request).collect())),
            ("prefill", group(vec![(0, 2048), (0, 700)], vec![])),
            ("mixed", group(vec![(4096, 512), (0, 300)], (0..24).map(|request| 1000 + 113 * request).collect())),
        ]
    }

    #[test]
    #[ignore = "需要 profile.db 和 Python perf_api：PYTHONPATH=<worktree> cargo test --lib unison -- --ignored"]
    fn metrics_match_original_arch() {
        let mut golden = Golden::open("llama3_dense_tp/metrics_match_original_arch");
        let bridge = PerfApiBridge::new().unwrap();
        for tp_size in TP_SIZES {
            let (before, after) = build_both(tp_size, &bridge);
            for (batch_name, batch) in batches() {
                let context = format!("tp={tp_size} {batch_name}");
                golden.original(&context, &Evaluated::iterwise(&before, tree_from(before.cost_log_manifest()), &batch));
                golden.check(&context, &Evaluated::iterwise(&after, after.forward.tree().clone(), &batch));
            }
        }
        golden.finish();
    }

    /// The whole forward, including the composite op FlashInfer attention, inside `dsl::when`.
    #[program("forward")]
    fn forward_under(network: &Llama3Dense, predicate: &BatchPredicate) {
        dsl::when(predicate, || network.forward_calls());
    }

    fn build_under(predicate: &BatchPredicate, tp_size: u16, bridge: &PerfApiBridge) -> CompiledProgram {
        let model = ModelCfg::llama3_8b();
        let recording = dsl::record(GPU, || {
            let tensor_parallel_size = Dim::param("tp", u32::from(tp_size));
            forward_under(&Llama3Dense::new(&model, &tensor_parallel_size, &tensor_parallel_size), predicate)
        });
        CompiledProgram::build(&recording, "forward", "llama", LayerFolding::AdjacentIdentical, &backend_defaults(), bridge).unwrap()
    }

    /// Predicate false: every slot is there with zero metrics (also when Inputs are not recorded), and one Input per slot is recorded,
    /// equal to the one recorded when it runs. Predicate true: every slot equals the program without `when`.
    #[test]
    #[ignore = "需要 profile.db 和 Python perf_api：PYTHONPATH=<worktree> cargo test --lib unison -- --ignored"]
    fn compound_attention_under_when() {
        let bridge = PerfApiBridge::new().unwrap();
        let tp_size = 2;
        // A non-empty batch always has more than 0 tokens, so this predicate never holds and its negation always does.
        let never = BatchPredicate::row_count_at_most(RowCountSource::Tokens, 0);
        let plain = build("llama".to_string(), &ModelCfg::llama3_8b(), &parallel(tp_size), &bridge).unwrap();
        let (skipped, taken) = (build_under(&never, tp_size, &bridge), build_under(&never.negated(), tp_size, &bridge));
        assert_eq!(skipped.manifest().slots, plain.forward.manifest().slots, "包进 when 不改变 slot");
        let manifest = plain.forward.manifest();
        assert!(manifest.slots.iter().any(|slot| slot.kind == "flashinfer_attn_prefill"), "程序里应有 FlashInfer attention");
        for (batch_name, batch) in batches() {
            let batch = IterationBatch::from_group(&batch.groups[0]);
            let (mut plain_slots, mut plain_inputs, mut scratch) = (Vec::new(), Vec::new(), Vec::new());
            let plain_total = plain.forward.eval_with_inputs(&batch, &mut plain_slots, &mut scratch, &mut plain_inputs);

            let (mut skipped_slots, mut skipped_inputs) = (Vec::new(), Vec::new());
            let skipped_total = skipped.eval_with_inputs(&batch, &mut skipped_slots, &mut scratch, &mut skipped_inputs);
            assert_eq!(skipped_inputs.len(), skipped.n_slots(), "{batch_name}: 记录模式下每个 slot 一个 Input");
            for (index, metrics) in skipped_slots.iter().enumerate() {
                assert!(metrics.m.time_ms == 0.0 && metrics.m.flops == 0.0 && metrics.m.bytes == 0.0, "{batch_name} slot {index} {} 应为零", manifest.slots[index].name);
            }
            assert_eq!(skipped_total.m.time_ms, 0.0, "{batch_name} 总时间");
            assert_eq!(serde_json::to_string(&skipped_inputs).unwrap(), serde_json::to_string(&plain_inputs).unwrap(), "{batch_name}: 不成立时记录的 Input 应与执行时相同");
            let mut unrecorded_slots = Vec::new();
            skipped.eval(&batch, &mut unrecorded_slots, &mut scratch);
            assert!(unrecorded_slots.iter().all(|metrics| metrics.m.time_ms == 0.0 && metrics.m.flops == 0.0 && metrics.m.bytes == 0.0), "{batch_name}: 不记录 Input 时也写零");

            let (mut taken_slots, mut taken_inputs) = (Vec::new(), Vec::new());
            let taken_total = taken.eval_with_inputs(&batch, &mut taken_slots, &mut scratch, &mut taken_inputs);
            for (index, (expected, actual)) in plain_slots.iter().zip(&taken_slots).enumerate() {
                let context = format!("{batch_name} slot {index} {}", manifest.slots[index].name);
                assert_eq!((expected.m.time_ms, expected.m.flops, expected.m.bytes, expected.backend_index),
                    (actual.m.time_ms, actual.m.flops, actual.m.bytes, actual.backend_index), "{context}");
            }
            assert_eq!(serde_json::to_string(&taken_inputs).unwrap(), serde_json::to_string(&plain_inputs).unwrap(), "{batch_name}: 成立时 Input 与不包 when 相同");
            assert_eq!(plain_total.m.time_ms, taken_total.m.time_ms, "{batch_name} 总时间");
            println!("{batch_name:8} {} slots  when 成立 {:.4} ms  不成立 {:.4} ms", skipped.n_slots(), taken_total.m.time_ms, skipped_total.m.time_ms);
        }
    }
}
