//! The forward SGLang 9d547e19 runs for DeepSeek-V4.1 with DSpark: four GPUs, each with a quarter of the attention heads and of the
//! experts, on a card without NVLink (SM120). The rules and the options are in [`rules::sglang`](crate::rules::sglang).
//!
//! A decode step replays two graphs: the draft proposes a block for every request, then the target verifies it, accepts, and writes the
//! draft's KV. A prefill runs all rows through the layers before the sliding-window replay, and each request's last window of rows through
//! the rest. The kernels, the streams and the rows of a block depend on which of these it runs in ([`Pass`]).
//!
//! Left out, each at its place in the program: launches that only prepare indices or positions, and small row copies.

pub mod draft;
pub mod layers;
#[cfg(test)]
mod tests;

use std::ops::Range;

use anyhow::{ensure, Context, Result};
use contract::kv_layout::KvCacheLayout;
use contract::{SpeculativeArchInput, SpeculativeUnifiedModel};
use kernel::bridge::DType;
use kernel::expert_demand::ExpertDemand;
use kernel::kernels::*;
use kernel::{BackendDefaults, BuildError, CostManifest, Dim, LeafMetrics, PerfApiBridge, SlotInput};
use language::batch::{BatchPredicate, IterationBatch, RowCountSource};
use language::compile::{CompiledProgram, LayerFolding};
use language::config_constants::ConfigConstants;
use language::dsl::{self, program, Approximation, Extent, Tensor};
use model_shared::logits_exchange::gather_logits;
use op::{self, CommunicationGroup, EngramTable, GemmOutput, RowGatherTable};

use crate::config::DeepseekV41ModelCfg;
use crate::programs::sglang::draft::Draft;
use crate::programs::sglang::layers::{Attention, Moe, Pass, Seam, Selection, SublayerEntry, SublayerExit, LIVE_ROWS, ROWS};
use crate::rules::dspark::DsparkCfg;
use crate::rules::sglang::{self as rules, EngramPlacement, SglangEngine, GPUS};

/// Output width of an Engram layer's projection: a key per stream and one value (the checkpoint's shape; not in the config).
const ENGRAM_KEY_VALUE_WIDTH: u32 = 25_600;
const ENGRAM_QUANT_BLOCK: u32 = 32;
/// (read, written) bytes of one unit of a row copy, as in the copy of gathered logits.
const COPY_UNIT_BYTES: (u32, u32) = (16_384, 16_384);

/// A deployment: the model, the engine's options, and where tokens are routed.
#[derive(Clone, Debug)]
pub struct Deployment {
    pub engine: SglangEngine,
    pub model: DeepseekV41ModelCfg,
    pub dspark: DsparkCfg,
    pub constants: ConfigConstants,
    pub demand: ExpertDemand,
    /// Routing of the draft's experts, which are fewer than the target's.
    pub draft_demand: ExpertDemand,
    pub norm_eps: Option<f64>,
    pub sinkhorn_iterations: u32,
}

impl Deployment {
    pub fn new(engine: SglangEngine, model: DeepseekV41ModelCfg, dspark: DsparkCfg, constants: ConfigConstants, demand: ExpertDemand, draft_demand: ExpertDemand) -> Result<Self> {
        engine.check(&model, &dspark)?;
        let sinkhorn_iterations = constants.hc_sinkhorn_iterations.context("the model config has no hc_sinkhorn_iters")?;
        ensure!(dspark.target_layer_ids.iter().all(|&layer| layer >= model.candidate_source_layer_id),
            "the draft reads target layers {:?}, but a prefill has only each request's last window of rows from layer {} on", dspark.target_layer_ids, model.candidate_source_layer_id);
        Ok(Deployment { norm_eps: constants.rms_norm_eps, engine, model, dspark, constants, demand, draft_demand, sinkhorn_iterations })
    }

    pub fn group(&self) -> CommunicationGroup {
        CommunicationGroup { rank_count: GPUS, fabric: self.engine.fabric }
    }

    /// The first layer whose prefill runs only the tail's rows: the last KV source.
    fn tail_start(&self) -> usize {
        self.model.candidate_source_layer_id as usize
    }

    /// The pass whose rows a prefill's last layers run.
    fn last_prefill_pass(&self) -> Pass {
        if self.engine.decoder_swa_bounded_replay { Pass::Tail } else { Pass::Prefill }
    }

    fn passes(&self) -> Vec<Pass> {
        let mut passes = vec![Pass::Draft, Pass::Verify, Pass::Prefill];
        passes.extend(self.engine.decoder_swa_bounded_replay.then_some(Pass::Tail));
        passes
    }
}

/// The weights every pass ends with, except its norm.
pub struct Head {
    norm: Tensor,
    lm_head: Tensor,
}

struct Engram {
    layer: usize,
    table_rows: u64,
    key_value: Tensor,
}

struct Program {
    deployment: Deployment,
    embedding: Tensor,
    engrams: Vec<Engram>,
    layers: Vec<(Attention, Moe)>,
    head: Head,
    draft: Draft,
}

/// What the layers leave besides the streams.
#[derive(Default)]
struct Carried {
    selected: Selection,
    /// The means of the streams that enter the draft's target layers, side by side in one buffer (`layers/aux_hidden_states.py`).
    hidden_states: Vec<Tensor>,
}

// ───────────────────────── Launches at the ends of a forward ─────────────────────────

impl Deployment {
    fn token_ids(&self, pass: Pass) -> Tensor {
        dsl::input_port(&pass.name("token_ids"), vec![Extent::BatchRows(ROWS), Extent::Fixed(Dim::lit(1))], DType::Fp32, false)
    }

    /// Each rank gathers its part of the vocabulary and an all-reduce adds them (`models/deepseek_v4.py:4564`).
    pub fn embed_tokens(&self, pass: Pass, token_ids: Tensor, embedding: Tensor) -> Tensor {
        let table = RowGatherTable { table: embedding, heads: 1, residency: "device".into(), id_rows: Some(u64::from(self.model.vocab_size)) };
        op::all_reduce(&pass.name("embedding_all_reduce"), op::embedding_row_gather(&pass.name("embedding"), token_ids, &table), self.group())
    }

    pub fn embed(&self, pass: Pass, embedding: Tensor) -> Tensor {
        self.embed_tokens(pass, self.token_ids(pass), embedding)
    }

    /// Every stream starts as the embedding, so the first input is the norm of one of them (`models/deepseek_v4_mhc.py:479`).
    pub fn first_entry(&self, pass: Pass, embedded: Tensor, norm: Tensor) -> SublayerEntry {
        let streams = op::broadcast_to_streams(&pass.name("streams"), embedded, Dim::param("hc_mult", self.model.hc_mult), self.max_rows(pass));
        SublayerEntry { streams, input: op::rms_norm(&pass.name("first_norm"), embedded, norm, self.norm_eps) }
    }

    /// This rank's part of the logits.
    pub fn logits_shard(&self, pass: Pass, output: Tensor, head: &Head) -> Tensor {
        op::gemm(&pass.name("head.lm_head"), output, head.lm_head.transposed(), GemmOutput::New)
    }

    /// Every rank gets the whole logits, as FP32 (`layers/logits_processor.py:1177`).
    fn whole_logits(&self, pass: Pass, output: Tensor, head: &Head) -> Tensor {
        let gathered = gather_logits(&pass.name("head."), self.logits_shard(pass, output, head), self.group());
        let max_rows = if pass == Pass::Verify { self.max_rows(pass) } else { self.engine.max_running_requests };
        op::store_logits(&pass.name("head.logits_to_fp32"), gathered, DType::Fp32, max_rows)
    }
}

/// The rows of `value`, which are not contiguous or belong into another buffer, copied to new storage.
fn copy_rows(name: &str, value: Tensor) -> Tensor {
    let row = value.shape()[1..].iter().map(|extent| extent.fixed().clone()).collect();
    op::elementwise_in_units(name, &[value], row, value.dtype(), COPY_UNIT_BYTES)
}

// ───────────────────────── The forward ─────────────────────────

impl Program {
    fn new(deployment: Deployment) -> Self {
        let model = &deployment.model;
        let hidden = deployment.hidden();
        let vocab_shard = Dim::param("vocab", model.vocab_size) / GPUS;
        let engram_width = Dim::param("engram_heads", model.engram_hash_heads) * Dim::param("engram_head_dim", model.engram_head_dim);
        Program {
            embedding: dsl::parameter("embedding.weight", vec![vocab_shard.clone(), hidden.clone()], DType::Bf16),
            engrams: model.engram_layer_ids.iter().zip(&model.engram_table_rows)
                .map(|(&layer, &table_rows)| Engram {
                    layer: layer as usize,
                    table_rows,
                    key_value: dsl::parameter(&format!("layers.{layer}.engram.wkv.weight"), vec![Dim::lit(ENGRAM_KEY_VALUE_WIDTH), engram_width.clone()], DType::Fp8E4m3),
                })
                .collect(),
            layers: (0..model.num_layers)
                .map(|layer| {
                    let moe = Moe::new(&deployment, &format!("layers.{layer}.ffn"), model.num_experts, model.top_k, &deployment.demand);
                    (Attention::target(&deployment, layer), moe)
                })
                .collect(),
            head: Head { norm: deployment.norm_weight("norm"), lm_head: dsl::parameter("lm_head.weight", vec![vocab_shard, hidden], DType::Bf16) },
            draft: Draft::new(&deployment),
            deployment,
        }
    }

    #[program("forward")]
    fn forward(&self) {
        dsl::when(&BatchPredicate::flag(rules::DECODES), || {
            let drafted = dsl::on_batch(rules::DRAFT, || self.deployment.propose(&self.draft, self.embedding, &self.head));
            dsl::output_port("last_draft_tokens", vec![drafted]);
            let accepted = dsl::on_batch(rules::VERIFY, || self.verify());
            dsl::output_port("accepted_tokens", vec![accepted]);
        });
        dsl::when(&BatchPredicate::flag(rules::PREFILLS), || dsl::output_port("logits", vec![self.prefill()]));
    }

    fn verify(&self) -> Tensor {
        let (deployment, pass) = (&self.deployment, Pass::Verify);
        let (entry, hash_ids) = self.prologue(pass);
        let mut carried = Carried::default();
        let exit = self.run_layers(pass, 0..self.layers.len(), entry, &hash_ids, &mut carried);
        let output = deployment.enter(pass, "head", exit, self.head.norm).input;
        let logits = deployment.whole_logits(pass, output, &self.head);
        let accepted = op::speculative_rejection_sample("verify.accept", logits, deployment.engine.verify_rows());
        // `_run_tail`, `speculative/dspark_components/dspark_verify.py:750`.
        self.write_draft_kv(pass, &carried);
        dsl::omitted_launch("verify.engram_history", &[accepted], "each request keeps its last tokens for the next step's n-grams; 2.1 us at 16 requests in SGLang v0.5.23");
        dsl::omitted_launch("verify.attention_metadata", &[accepted],
            "window indices, page tables and positions for the whole step; about ten launches of 0.8 to 2.4 us each at 16 requests in SGLang v0.5.23");
        accepted
    }

    fn prefill(&self) -> Tensor {
        let start = self.deployment.tail_start();
        let bounded = self.deployment.engine.decoder_swa_bounded_replay;
        let mut carried = Carried::default();
        let exit = dsl::on_batch(rules::PREFILL, || {
            let (entry, hash_ids) = self.prologue(Pass::Prefill);
            let end = if bounded { start } else { self.layers.len() };
            let exit = self.run_layers(Pass::Prefill, 0..end, entry, &hash_ids, &mut carried);
            if bounded {
                let input = exit.input.expect("the layer before the tail makes its first input");
                dsl::in_layer(start, || self.deployment.write_cut_source_kv(&self.layers[start].0, input));
            }
            exit
        });
        if !bounded {
            return dsl::on_batch(rules::PREFILL, || self.finish_prefill(exit, &carried));
        }
        dsl::on_batch(rules::TAIL, || {
            let entry = dsl::in_layer(start, || self.enter_tail(exit));
            let mut carried = Carried::default();
            let exit = self.run_layers(Pass::Tail, start..self.layers.len(), entry, &[], &mut carried);
            self.finish_prefill(exit, &carried)
        })
    }

    /// One row of logits per request, the first token, and the draft's KV. Every chunk does this, also one that does not end its prompt.
    fn finish_prefill(&self, exit: SublayerExit, carried: &Carried) -> Tensor {
        let (deployment, pass) = (&self.deployment, self.deployment.last_prefill_pass());
        let output = deployment.enter(pass, "head", exit, self.head.norm).input;
        let last = dsl::view_with_rows(output, RowCountSource::Requests, &pass.name("head.last_rows"));
        dsl::omitted_launch(&pass.name("head.gather_last_rows"), &[last], "copies one row of 10 KB per request; estimated at 2 us");
        let logits = deployment.whole_logits(pass, last, &self.head);
        dsl::omitted_launch(&pass.name("head.first_token"), &[logits], "largest of 129,280 FP32 values per request; estimated at 2 us and 0.4 us per request, not measured");
        self.write_draft_kv(pass, carried);
        logits
    }

    fn write_draft_kv(&self, pass: Pass, carried: &Carried) {
        let hidden_states = op::packed(&pass.name("draft_kv.hidden_states"), &carried.hidden_states, 1);
        self.deployment.write_draft_kv(pass, &self.draft, hidden_states);
    }

    /// The embedding, and the hash ids of each Engram layer.
    fn prologue(&self, pass: Pass) -> (SublayerEntry, Vec<Tensor>) {
        let deployment = &self.deployment;
        let model = &deployment.model;
        let token_ids = deployment.token_ids(pass);
        let entry = deployment.first_entry(pass, deployment.embed_tokens(pass, token_ids, self.embedding), self.layers[0].0.norm);
        // One launch hashes the n-grams of every Engram layer.
        let heads_per_ngram = model.engram_hash_heads / model.engram_lookback_depth * self.engrams.len() as u32;
        let hash_ids = op::ple_ngram_ids(&pass.name("engram_hash"), token_ids, RowCountSource::Requests, model.engram_lookback_depth, heads_per_ngram);
        let parts: Vec<String> = self.engrams.iter().map(|engram| format!("layer{}", engram.layer)).collect();
        dsl::define_parts(hash_ids, &parts.iter().map(|part| (part.as_str(), Dim::param("engram_heads", model.engram_hash_heads))).collect::<Vec<_>>());
        (entry, parts.iter().map(|part| dsl::part(hash_ids, part)).collect())
    }

    /// `hash_ids` has one tensor per Engram layer; the tail has none of these layers.
    fn run_layers(&self, pass: Pass, range: Range<usize>, first: SublayerEntry, hash_ids: &[Tensor], carried: &mut Carried) -> SublayerExit {
        let deployment = &self.deployment;
        let engram_at = |layer: usize| self.engrams.iter().position(|engram| engram.layer == layer);
        let mut entry = first;
        for layer in range.clone() {
            let (attention, moe) = &self.layers[layer];
            let exit = dsl::in_layer(layer, || {
                if deployment.dspark.target_layer_ids.contains(&(layer as u32)) {
                    carried.hidden_states.push(op::mean_over_streams(&pass.name("draft_kv.mean_of_streams"), entry.streams, deployment.max_rows(pass)));
                }
                let exit = deployment.attention(pass, attention, entry, Seam::IntoNext(moe.norm), &mut carried.selected);
                // An Engram layer first adds to the streams, and the head is not a sub-layer.
                let seam = match self.layers.get(layer + 1) {
                    Some((next, _)) if engram_at(layer + 1).is_none() => Seam::IntoNext(next.norm),
                    _ => Seam::Alone,
                };
                deployment.moe(pass, moe, deployment.enter(pass, "ffn", exit, moe.norm), seam)
            });
            if layer + 1 == range.end {
                return exit;
            }
            entry = dsl::in_layer(layer + 1, || {
                if let Some(position) = engram_at(layer + 1) {
                    self.add_engram(pass, &self.engrams[position], hash_ids[position], exit.streams);
                }
                deployment.enter(pass, "attn", exit, self.layers[layer + 1].0.norm)
            });
        }
        unreachable!("no layers in {range:?}")
    }

    /// Looks up the rows' n-grams and adds them to the streams through a gate (`layers/engram.py:1577`).
    fn add_engram(&self, pass: Pass, engram: &Engram, hash_ids: Tensor, streams: Tensor) {
        let deployment = &self.deployment;
        let model = &deployment.model;
        let max_rows = deployment.max_rows(pass);
        let columns = model.engram_hash_heads;
        let residency = match deployment.engine.engram {
            EngramPlacement::HostShared => "host_shared",
            EngramPlacement::HostWholeAnonymous => "host_whole_anonymous",
            EngramPlacement::HostPrivate => "host_private",
        };
        let shared = deployment.engine.engram != EngramPlacement::HostPrivate;
        let table = EngramTable {
            // A rank that holds a quarter of the rows finds a quarter of the ids in them.
            local_heads: if shared { columns } else { columns / GPUS },
            head_dim: model.engram_head_dim,
            quant_block_size: ENGRAM_QUANT_BLOCK,
            table_rows: if shared { engram.table_rows } else { engram.table_rows / u64::from(GPUS) },
            residency,
            weight_dtype: DType::Fp8E4m3,
            hash_heads: (!shared).then_some(columns),
            max_rows: Some(max_rows),
        };
        let entries = op::engram_lookup(&pass.name("engram.lookup"), hash_ids, &table);
        if deployment.engine.engram == EngramPlacement::HostWholeAnonymous {
            dsl::approximate_last_call(Approximation::PriceOnly(
                "measured on one GPU reading the table from its own process's huge pages; the four ranks share one table, and their contention for host memory is not included"));
        }
        let mut entries = op::reshape(&pass.name("engram.entries"), entries, vec![Extent::BatchRows(ROWS), Extent::Fixed(engram.key_value.last_dim())]);
        if !shared {
            entries = op::all_reduce(&pass.name("engram.all_reduce"), entries, deployment.group());
        }
        let key_value = op::gemm_with_quantized_weight(&pass.name("engram.wkv"), entries, engram.key_value);
        op::engram_gate(&pass.name("engram.gate"), key_value, streams, max_rows);
    }

    /// Keeps each request's last window of rows (`models/deepseek_v4_replay_tail.py`). With one request they are contiguous. A graph has
    /// buffers of its own, and makes the first input again from the streams in them.
    fn enter_tail(&self, exit: SublayerExit) -> SublayerEntry {
        let (deployment, pass) = (&self.deployment, Pass::Tail);
        let gathers = BatchPredicate::flag(rules::TAIL_GATHERS);
        let last_rows = |value: Tensor, name: &str| dsl::view_with_rows(value, LIVE_ROWS, &pass.name(name));
        let in_tail = |value: Tensor, name: &str| dsl::view_with_rows(value, ROWS, &pass.name(name));
        let gathered = |value: Tensor, name: &str| {
            let rows = last_rows(value, &format!("{name}.last_rows"));
            dsl::if_else(&gathers, &pass.name(name), || copy_rows(&pass.name(&format!("{name}.gather")), rows), || rows)
        };
        let pre = in_tail(exit.pre, "cut.pre");
        dsl::when(&gathers, || dsl::omitted_launch(&pass.name("cut.gather_small_rows"), &[pre],
            "copies the mixes, positions, token ids and hashes of the kept rows, under 1 KB a row; estimated at 2 us each"));
        let streams = gathered(exit.streams, "cut.streams");
        dsl::if_else(&BatchPredicate::flag(rules::TAIL_GRAPH), &pass.name("cut.entry"), || {
            let streams = in_tail(copy_rows(&pass.name("cut.streams.copy_into_graph"), streams), "cut.graph_streams");
            let input = op::mhc_combine_rms_norm(&pass.name("cut.combine_norm"), streams, pre, self.layers[deployment.tail_start()].0.norm, deployment.max_rows(pass));
            SublayerEntry { streams, input }
        }, || {
            let input = gathered(exit.input.expect("the layer before the tail makes its first input"), "cut.input");
            SublayerEntry { streams: in_tail(streams, "cut.eager_streams"), input: in_tail(input, "cut.eager_input") }
        })
    }
}

// ───────────────────────── Kernels ─────────────────────────

impl Deployment {
    /// The kernels this engine picks on SM120. Where one kind has several, the shape decides.
    fn backend_defaults(&self) -> BackendDefaults {
        let mut defaults = BackendDefaults::new()
            .kind::<ElementwiseSpec>(&["torch_sglang"])
            .kind::<EmbeddingRowGatherSpec>(&["sglang_triton"])
            .kind::<ResidualStreamMapSpec>(&["sglang_triton"])
            .kind::<RmsNormSpec>(&["sglang_cuda"])
            .kind::<AllReduceSpec>(&["sglang_nccl"])
            .kind::<FixedCollectiveSpec>(&["sglang_nccl"])
            .kind::<EngramLookupSpec>(&["sglang_triton"])
            .kind::<EngramGateSpec>(&["sglang_triton"])
            .kind::<MhcMixStatsSinkhornSpec>(&["sglang_triton"])
            .kind::<MhcCombineRmsNormSpec>(&["sglang_triton"])
            .kind::<MhcPostCombineRmsNormSpec>(&["sglang_auto"])
            .kind::<MhcPostSpec>(&["sglang_auto"])
            .kind_with_dtype::<SingleGemmSpec>(DType::Fp8E4m3, &["sglang_triton_block32_fp8"])
            .kind_with_dtype::<SingleGemmSpec>(DType::Bf16, &["torch_linear_sglang"])
            .kind::<GemmFp32OutputSpec>(&["sglang_router_auto"])
            .kind::<RopeRotateSpec>(&["sglang_jit"])
            .kind::<LayeredKvNormRopeCacheWriteSpec>(&["sglang_jit"])
            .kind::<DsaIndexCacheAppendSpec>(&["sglang_norm_rope_fp4_store"])
            .kind::<DenseIndexerSelectDecodeSpec>(&["sglang_torch_topk"])
            .kind::<DenseIndexerSelectPrefillSpec>(&["sglang_torch_topk"])
            .kind::<PagedSparseMlaSpec>(&["sglang_flashinfer_sm120"])
            .kind::<MoeTopkSoftplusSqrtSpec>(&["sglang_auto"])
            .kind::<ClampedSwigluSpec>(&["sglang_jit"])
            .kind::<Nvfp4FusedMoeSpec>(&["flashinfer_cutlass_sm120_mxfp4"])
            .kind::<BiasedTokenSelectSpec>(&["sglang_triton"])
            .kind::<SpeculativeRejectionSampleSpec>(&["sglang_greedy"])
            .call("draft.streams", &["torch_sglang"])
            .call("verify.engram_hash", &["sglang_triton_verify"])
            .call("prefill.engram_hash", &["sglang_triton_extend"]);
        for step in 0..self.engine.draft_tokens {
            defaults = defaults.call(&format!("draft.markov.step{step}.w1"), &["torch_sglang"]);
        }
        for pass in self.passes() {
            let grouped = if pass.is_decode() { "sglang_grouped_o_proj_verify" } else { "sglang_grouped_o_proj_prefill" };
            defaults = defaults.call(&pass.name("attn.wo_a"), &[grouped]);
        }
        for pass in [Pass::Verify, self.last_prefill_pass()] {
            defaults = defaults.call(&pass.name("head.logits_to_fp32"), &["sglang_cast"]);
        }
        for pass in [Pass::Draft, Pass::Verify, self.last_prefill_pass()] {
            defaults = defaults.call(&pass.name("head.combine_norm"), &["sglang_combine_then_rmsnorm"]);
        }
        // The compressed sources run on every row, so never in the tail.
        for (pass, store) in [(Pass::Verify, "sglang_decode"), (Pass::Prefill, "sglang_prefill")] {
            defaults = defaults
                .call(&pass.name("attn.source.wkv_and_score"), &["sglang_linear_bf16_fp32"])
                .call(&pass.name("attn.source.store_pairs"), &[store])
                .call(&pass.name("attn.source.store"), &[store])
                .call(&pass.name("attn.source.index_key"), &["sglang_tiny_or_linear"]);
        }
        for pass in self.passes().into_iter().filter(|&pass| pass != Pass::Draft) {
            defaults = defaults.call(&pass.name("attn.index.head_weights"), &["sglang_tiny_or_linear"]);
        }
        defaults
    }
}

// ───────────────────────── The model a worker runs ─────────────────────────

pub struct DeepseekV41SglangModel {
    pub deployment: Deployment,
    pub compiled: CompiledProgram,
}

impl DeepseekV41SglangModel {
    pub fn build(name: &str, deployment: Deployment, bridge: &PerfApiBridge) -> Result<Self, BuildError> {
        let recording = dsl::record(&deployment.engine.gpu_name, || {
            dsl::provide_row_counts(rules::PROVIDED_ROW_COUNTS);
            Program::new(deployment.clone()).forward();
        });
        let compiled = CompiledProgram::build(&recording, "forward", name, LayerFolding::AllIdentical, &deployment.backend_defaults(), bridge)?;
        Ok(DeepseekV41SglangModel { deployment, compiled })
    }

    pub fn iteration_batch(&self, input: &SpeculativeArchInput) -> Result<IterationBatch, String> {
        self.deployment.engine.iteration_batch(&self.deployment.model, input)
    }

    fn valid_batch(&self, input: &SpeculativeArchInput) -> IterationBatch {
        self.iteration_batch(input).unwrap_or_else(|reason| panic!("invalid SGLang DeepSeek-V4.1 input: {reason}"))
    }
}

impl SpeculativeUnifiedModel for DeepseekV41SglangModel {
    fn check_input(&self, batch: &SpeculativeArchInput) -> Result<(), String> {
        self.iteration_batch(batch).map(|_| ())
    }

    fn eval_speculative_iter(&self, batch: &SpeculativeArchInput, slots: &mut Vec<LeafMetrics>, scratch: &mut Vec<LeafMetrics>) -> LeafMetrics {
        self.compiled.eval(&self.valid_batch(batch), slots, scratch)
    }

    fn eval_speculative_iter_with_inputs(&self, batch: &SpeculativeArchInput, slots: &mut Vec<LeafMetrics>, scratch: &mut Vec<LeafMetrics>,
        inputs: &mut Vec<SlotInput>) -> LeafMetrics {
        inputs.clear();
        self.compiled.eval_with_inputs(&self.valid_batch(batch), slots, scratch, inputs)
    }

    fn cost_log_manifest(&self) -> CostManifest {
        self.compiled.manifest()
    }

    fn kv_cache_layout(&self) -> KvCacheLayout {
        self.deployment.engine.kv_cache_layout(&self.deployment.model, &self.deployment.dspark)
    }

    fn max_model_len(&self) -> u32 {
        self.deployment.engine.max_model_len
    }

    fn gpus_per_replica(&self) -> u16 {
        GPUS as u16
    }

    fn num_attn_dp_groups(&self) -> u16 {
        1
    }

    fn num_attn_shards(&self) -> u16 {
        GPUS as u16
    }
}
