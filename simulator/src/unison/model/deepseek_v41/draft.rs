//! DSpark / DFlash speculation: verify the previous draft, then draft a whole block of tokens for every request.
//!
//! The draft model is a few target layers with sliding-window attention only (and fewer experts), using the target's embedding and
//! lm_head. Its KV is projected from the residual streams after chosen target layers (context KV). One forward gives the block's base
//! logits, then a Markov head corrects them position by position. vLLM and DeepInfer have the same draft layers (each with its own
//! kernels) but launch sampling, context KV, the Markov head and the bookkeeping differently.

use crate::unison::model::deepseek_v41::dspark::{DsparkCfg, draft_kind};
use crate::timing::bridge::DType;
use crate::timing::Dim;
use crate::unison::batch::{BatchPredicate, RowCountSource};
use crate::unison::dsl::{self, Extent, Tensor};
use crate::unison::op::{self, GemmOutput, NormRopeCast, SamplingFilters};
use crate::unison::model::deepseek_v41::config::DeepseekV41AttentionEntry;

use super::attention::{AttentionBlock, DeepInferLayout, EngineLayout, Geometry, ResidualStream, VllmLayout};
use super::batch::{has_rows, DraftGroups, CONTEXT_ROWS, REJECTION_ROWS, RESAMPLED_REQUESTS, RUNS, SAMPLED_ROWS, TARGET_ROWS};
use super::ffn::{MoeBlock, MoeExchange};
use super::model::{exchange, sublayers, DeepseekV41, RankState};
use super::plumbing;

/// Deployment parameters of speculation.
#[derive(Clone, Debug)]
pub struct Speculation {
    pub dspark: DsparkCfg,
    /// Tokens in a draft block; the verify width is one more.
    pub draft_tokens: u32,
    /// Widths and deployment limits of the draft layers (the expert count is the draft's own).
    pub geometry: Geometry,
    pub moe: MoeExchange,
    pub kv_groups: DraftGroups,
    /// DeepInfer's sampler; None for vLLM.
    pub deepinfer_sampler: Option<DeepInferSampler>,
}

/// DeepInfer's sampler settings.
#[derive(Clone, Copy, Debug)]
pub struct DeepInferSampler {
    /// Candidates kept from each row of logits.
    pub kept_logits: u32,
    pub filters: SamplingFilters,
    /// Top logprobs returned per row; 0 skips them.
    pub top_logprobs: u32,
}

/// Weights that project the draft's KV and correct its logits.
struct ProposerWeights {
    projection: Tensor,
    projection_norm: Tensor,
    context_kv: Tensor,
    kv_norm: Tensor,
    markov_w1: Tensor,
    markov_w2: Tensor,
}

pub struct Proposer {
    spec: Speculation,
    layers: Vec<(AttentionBlock, MoeBlock)>,
    weights: ProposerWeights,
}

impl Proposer {
    pub fn new(spec: &Speculation) -> Self {
        let geometry = &spec.geometry;
        let model = &geometry.model;
        let layers = (0..spec.dspark.num_draft_layers).map(|layer| {
            let name = format!("draft.layers.{layer}");
            let entry = if layer == 0 { DeepseekV41AttentionEntry::Layer0Pre } else { DeepseekV41AttentionEntry::FusedPostPre };
            // Every layer routes by the draft's single distribution.
            (AttentionBlock::new(&format!("{name}.attention"), geometry, draft_kind(entry), false), MoeBlock::new(&format!("{name}.ffn"), 0, geometry, &spec.moe))
        }).collect();
        let (hidden, head_dim) = (geometry.hidden.clone(), Dim::param("head_dim", model.head_dim));
        let (sources, draft_layers) = (spec.dspark.target_layer_ids.len() as u32, spec.dspark.num_draft_layers);
        let (vocab, rank) = (Dim::lit(model.vocab_size), Dim::param("markov_rank", spec.dspark.markov_rank));
        let weight = |local: &str, shape: Vec<Dim>, dtype: DType| dsl::parameter(&format!("draft.{local}.weight"), shape, dtype);
        Proposer {
            weights: ProposerWeights {
                projection: weight("main_proj", vec![hidden.clone(), hidden.clone() * sources], DType::Mxfp8E4m3),
                projection_norm: weight("main_norm", vec![hidden.clone()], DType::Bf16),
                context_kv: weight("context_wkv", vec![head_dim.clone() * draft_layers, hidden], DType::Mxfp8E4m3),
                kv_norm: weight("kv_norm", vec![head_dim], DType::Bf16),
                markov_w1: weight("markov_w1", vec![vocab.clone(), rank.clone()], DType::Bf16),
                markov_w2: weight("markov_w2", vec![vocab, rank], DType::Bf16),
            },
            layers,
            spec: spec.clone(),
        }
    }

    /// All draft layers' KV is projected together; splits it by layer.
    fn split_by_layer(&self, context_kv: Tensor) -> Vec<Tensor> {
        let head_dim = Dim::param("head_dim", self.spec.geometry.model.head_dim);
        let names: Vec<String> = (0..self.layers.len()).map(|layer| format!("layer{layer}")).collect();
        dsl::define_parts(context_kv, &names.iter().map(|name| (name.as_str(), head_dim.clone())).collect::<Vec<_>>());
        names.iter().map(|name| dsl::part(context_kv, name)).collect()
    }

    fn quantized(&self, name: &str, value: Tensor) -> Tensor {
        self.spec.geometry.gemm_input(&format!("{name}.mxfp8"), value)
    }

    /// vLLM's rejection sampling: max and exp-sum per 8192-wide block of a verified row, then one resampled row per request (1024-wide).
    fn rejection_sample(&self, logits: Tensor) {
        const STATS_BLOCK: u32 = 8192;
        const RESAMPLE_BLOCK: u32 = 1024;
        let vocab = self.spec.geometry.model.vocab_size;
        dsl::when(&has_rows(REJECTION_ROWS), || {
            // One fp32 max and one fp32 exp-sum per block.
            let verified = dsl::view_with_rows(logits, REJECTION_ROWS, "sample.verified_logits");
            op::row_stream("sample.rejection_logits_stats", REJECTION_ROWS, &[verified], &[("stats", vec![Dim::lit(2 * vocab.div_ceil(STATS_BLOCK))], DType::Fp32)]);
            // One int64 index and one fp32 max per block.
            let resampled = dsl::view_with_rows(logits, RESAMPLED_REQUESTS, "sample.resampled_logits");
            op::row_stream("sample.resample", RESAMPLED_REQUESTS, &[resampled], &[("block_max", vec![Dim::lit(3 * vocab.div_ceil(RESAMPLE_BLOCK))], DType::Fp32)]);
        });
    }

    /// vLLM: writes draft KV for each target row scheduled this step. sources: residual streams after the chosen layers [rows, hc, hidden].
    fn write_context_kv(&self, sources: &[Tensor], layout: &VllmLayout) {
        let geometry = &self.spec.geometry;
        let hidden = geometry.hidden.clone();
        let joined = [("output", vec![hidden.clone() * sources.len() as u32], DType::Bf16)];
        let collapsed = op::row_stream("context_kv.aux_hc_mean", CONTEXT_ROWS, sources, &joined)[0];
        let concatenated = op::row_stream("context_kv.aux_concat", CONTEXT_ROWS, &[collapsed], &joined)[0];
        let projected = op::gemm("context_kv.main_proj", self.quantized("context_kv.concatenated", concatenated), self.weights.projection.transposed(), GemmOutput::New);
        let normed = op::row_stream("context_kv.main_norm", CONTEXT_ROWS, &[projected, self.weights.projection_norm], &[("output", vec![hidden], DType::Bf16)])[0];
        let kv = op::gemm("context_kv.wkv_proj", self.quantized("context_kv.normed", normed), self.weights.context_kv.transposed(), GemmOutput::New);
        for layer_kv in self.split_by_layer(kv) {
            let normed = op::row_stream("context_kv.layer.kv_norm", CONTEXT_ROWS, &[layer_kv, self.weights.kv_norm], &[("output", vec![layer_kv.last_dim()], DType::Bf16)])[0];
            op::q_pad_kv_rope_mxfp8_insert("context_kv.layer.kv_insert", None, normed, layout.padded_heads, layout.padded_heads, layout.swa_page_rows);
        }
    }

    /// DeepInfer: draft KV for every target row, padding included. The target already merged the streams, stored as [rows, layers·hidden].
    fn write_main_cache(&self, sources: &[Tensor], layout: &DeepInferLayout) {
        let geometry = &self.spec.geometry;
        let shape = vec![Extent::BatchRows(TARGET_ROWS), Extent::Fixed(geometry.hidden.clone() * self.spec.dspark.target_layer_ids.len() as u32)];
        let stored = dsl::omitted_writer("dflash.main_cache.stored_hidden", sources, shape, DType::Mxfp8E4m3,
            "each of these target layers averages its residual paths and stores the row; priced as dflash.main_cache.dflash_input_store, recorded after this");
        let max_rows = geometry.max_rank_rows;
        dsl::when(&has_rows(TARGET_ROWS), || {
            let projected = op::gemm("dflash.main_cache.projection", stored, self.weights.projection.transposed(), GemmOutput::New);
            let (normed, _) = op::rms_norm_cast("dflash.main_cache.projection_norm", projected, self.weights.projection_norm, false, max_rows);
            let kv = op::gemm("dflash.main_cache.main_kv_proj", normed, self.weights.context_kv.transposed(), GemmOutput::New);
            let cast = NormRopeCast { heads: 1, rope_dim: geometry.model.rope_dim, norm: true, cast_format: "mxfp8", output: "cache", block_size: layout.swa_ring_rows };
            for layer_kv in self.split_by_layer(kv) {
                op::fused_norm_rope_cast("dflash.main_cache.kv_store", layer_kv, TARGET_ROWS, &cast, max_rows);
            }
        });
    }

    /// DeepInfer's verification: keeps kept_logits candidates per row, then rejection-samples.
    fn verify(&self, logits: Tensor, sampler: &DeepInferSampler) {
        let logits = dsl::view_with_rows(logits, SAMPLED_ROWS, "dflash.verify.logits");
        dsl::when(&has_rows(SAMPLED_ROWS), || {
            let kept = op::select_logits_topk("dflash.verify.topk", logits, sampler.kept_logits, false);
            if sampler.top_logprobs > 0 {
                op::select_logits_topk("dflash.verify.top_logprobs", kept, sampler.top_logprobs, true);
            }
            op::fused_sample("dflash.verify.fused_sample", kept, sampler.filters, true);
        });
    }

    /// DeepInfer's Markov head: at each position, add w2's correction to the base logits, then pick candidates and sample.
    fn markov_loop(&self, sampler: &DeepInferSampler) {
        let row = |width: Dim| vec![Extent::BatchRows(RowCountSource::Requests), Extent::Fixed(width)];
        let base_logits = dsl::omitted_writer("dflash.markov.base_logits", &[], row(Dim::lit(self.spec.geometry.model.vocab_size)), DType::Fp32,
            "the position's rows of draft.head.lm_head's output; the loop runs after the draft's forward and is recorded before it");
        let previous = dsl::omitted_writer("dflash.markov.w1_row", &[self.weights.markov_w1], row(self.weights.markov_w2.last_dim()), DType::Bf16,
            "looks the previous token up in markov_w1; priced as dflash.markov.markov_w1_gather, recorded after this");
        op::repeat("dflash.markov.positions", self.spec.draft_tokens, || {
            op::gemm_fp32_accumulate("dflash.markov.w2", previous, self.weights.markov_w2, base_logits);
            let kept = op::select_logits_topk("dflash.markov.topk", base_logits, sampler.kept_logits, false);
            op::fused_sample("dflash.markov.fused_sample", kept, sampler.filters, false);
        });
    }
}

impl DeepseekV41 {
    /// Runs on the DRAFT batch: its rows are the draft's, with named row counts for the target's parts.
    /// logits are each rank's verified logits; sources[rank] are the residual streams after the chosen layers.
    pub(super) fn propose(&self, proposer: &Proposer, logits: &[Tensor], sources: &[Vec<Tensor>]) {
        let spec = &proposer.spec;
        let geometry = &spec.geometry;
        let runs = BatchPredicate::flag(RUNS);
        // Each rank samples and prepares its own draft; the ranks then wait for each other.
        let mut states: Vec<ResidualStream> = self.on_ranks(|rank| {
            match (&geometry.engine, &spec.deepinfer_sampler) {
                (EngineLayout::Vllm(layout), _) => {
                    proposer.rejection_sample(logits[rank]);
                    proposer.write_context_kv(&sources[rank], layout);
                }
                (EngineLayout::DeepInfer(layout), Some(sampler)) => {
                    proposer.verify(logits[rank], sampler);
                    proposer.write_main_cache(&sources[rank], layout);
                    // The Markov loop runs after the draft's forward; as each rank's own work it is recorded here, before the ranks' wait.
                    proposer.markov_loop(sampler);
                    plumbing::deepinfer(geometry, layout.kv_page_tokens, sampler, spec.dspark.num_draft_layers, spec.draft_tokens, spec.dspark.markov_rank);
                }
                (EngineLayout::DeepInfer(_), None) => panic!("a DeepInfer draft needs a sampler"),
            }
            let token_ids = dsl::omitted_writer("draft.prepare_token_ids", &[], geometry.row(1), DType::Fp32,
                "writes each request's block of draft inputs: the token just sampled, then noise tokens");
            let embedded = dsl::when(&runs, || self.embed("draft", token_ids));
            // The first layer expands it to hc streams.
            ResidualStream { streams: embedded, mixes: embedded, pending: embedded, selected_index: None }
        });
        for (index, (attention, ffn)) in proposer.layers.iter().enumerate() {
            // Numbered after the target's layers.
            states = dsl::in_layer(geometry.model.num_layers as usize + index, || dsl::call_prefix("draft", || {
                let ranks = self.on_ranks(|rank| dsl::when(&runs, || {
                    let mut stream = if index == 0 { geometry.open_stream(states[rank].pending) } else { states[rank] };
                    let local = sublayers(attention, ffn, &mut stream, None, false);
                    (RankState { stream, engram: Vec::new() }, local)
                }));
                exchange(ffn, ranks).into_iter().map(|state| state.stream).collect()
            }));
        }
        let drafted = self.on_ranks(|rank| dsl::when(&runs, || {
            let base_logits = self.draft_head(states[rank]);
            if spec.deepinfer_sampler.is_some() {
                return base_logits;
            }
            op::dspark_markov_steps("draft.markov", base_logits, proposer.weights.markov_w1, proposer.weights.markov_w2, spec.draft_tokens)
        }));
        if spec.deepinfer_sampler.is_none() {
            self.on_ranks(|_| plumbing::vllm(geometry, &spec.kv_groups, spec.draft_tokens));
        }
        dsl::output_port("drafted", drafted);
    }
}
