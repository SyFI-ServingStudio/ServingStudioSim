//! The forward SGLang's Hy4.1-flash image runs on one of `tp_size` GPUs. Launch order and counts follow the B200 capture of the two-GPU
//! deployment; where the source has several paths the capture decides.
//!
//! A verification runs the draft's block and then the target's rows ([`Pass::Draft`], [`Pass::Verify`]), a prefill only the target's
//! ([`Pass::Prefill`]). There is one stream. Small torch launches that prepare indices are grouped into one call with their count.

pub mod draft;
pub mod layers;
#[cfg(test)]
mod tests;

use contract::kv_layout::KvCacheLayout;
use contract::{SpeculativeArchInput, SpeculativeUnifiedModel};
use kernel::bridge::DType;
use kernel::expert_demand::ExpertDemand;
use kernel::kernels::*;
use kernel::{BackendDefaults, BuildError, CostManifest, Dim, LeafMetrics, PerfApiBridge, SlotInput};
use language::batch::{BatchPredicate, IterationBatch, RowCountSource};
use language::compile::{CompiledProgram, LayerFolding};
use language::config_constants::ConfigConstants;
use language::dsl::{self, program, Tensor};
use op::{self, CommunicationGroup, RowGatherTable};

use self::draft::Draft;
use self::layers::{helpers, rows_by, weight, Attention, Engram, Mlp, Streams};
use crate::config::Hy41FlashCfg;
use crate::rules::{self, Engine};

/// Rows of a launch. In a verification that is the graph's, padding requests included.
pub const ROWS: RowCountSource = RowCountSource::PaddedTokens;

/// Which forward a block runs in. Calls are named after it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pass {
    Draft,
    Verify,
    Prefill,
}

impl Pass {
    pub fn name(self, call: &str) -> String {
        let pass = match self {
            Pass::Draft => "draft",
            Pass::Verify => "verify",
            Pass::Prefill => "prefill",
        };
        format!("{pass}.{call}")
    }
}

/// A deployment: the model, the engine's options, and where tokens are routed.
#[derive(Clone, Debug)]
pub struct Deployment {
    pub engine: Engine,
    pub model: Hy41FlashCfg,
    pub constants: ConfigConstants,
    pub demand: ExpertDemand,
}

pub fn token_ids(pass: Pass) -> Tensor {
    dsl::input_port(&pass.name("token_ids"), rows_by(Dim::lit(1)), DType::Fp32, false)
}

impl Deployment {
    pub fn group(&self) -> CommunicationGroup {
        CommunicationGroup { rank_count: self.engine.tp_size, fabric: self.engine.fabric }
    }

    pub fn vocab_shard(&self) -> Dim {
        Dim::param("vocab", self.model.vocab_size) / self.engine.tp_size
    }

    /// Each GPU gathers its part of the vocabulary and an all-reduce adds them.
    pub fn embed(&self, name: &str, token_ids: Tensor, embedding: Tensor) -> Tensor {
        let table = RowGatherTable { table: embedding, heads: 1, residency: "device".into(), id_rows: Some(u64::from(self.model.vocab_size)) };
        op::all_reduce(&format!("{name}_all_reduce"), op::embedding_row_gather(name, token_ids, &table), self.group())
    }

    /// The best token of each row [rows, 1]: every GPU's best of its part of the vocabulary with its logit, then the best of those, which
    /// the last launch reads from the other GPU's memory (`speculative/sharded_verify.py`). Outside a graph (`eager`) an all-reduce first
    /// lines the GPUs up. Above 64 rows SGLang gathers the keys with its own all-gather instead, a few us that are not told apart here.
    pub fn best_token(&self, name: &dyn Fn(&str) -> String, logits: Tensor, eager: bool) -> Tensor {
        let mut best = op::row_reduction(&name("best_of_shard"), logits, Dim::lit(2 * self.engine.tp_size), DType::Fp32);
        if eager {
            best = op::all_reduce(&name("rendezvous"), best, self.group());
        }
        op::elementwise(&name("best_of_gpus"), &[best], vec![Dim::lit(1)], DType::Fp32)
    }
}

/// The learned mix of the streams after the last layer, and the norm and projection behind it.
struct Head {
    gates: Tensor,
    norm: Tensor,
    lm_head: Tensor,
}

struct Program {
    deployment: Deployment,
    embedding: Tensor,
    engrams: Vec<(usize, Engram)>,
    layers: Vec<(Attention, Mlp)>,
    head: Head,
    draft: Draft,
}

impl Program {
    fn new(deployment: Deployment) -> Self {
        let model = &deployment.model;
        let (hidden, vocab_shard, streams) = (deployment.hidden(), deployment.vocab_shard(), Dim::param("hc_mult", model.hc_mult));
        Program {
            embedding: weight("embedding", vec![vocab_shard.clone(), hidden.clone()]),
            engrams: model.engram_layers.iter().map(|&layer| (layer as usize, Engram::new(&deployment, layer))).collect(),
            layers: (0..model.num_layers()).map(|layer| (Attention::new(&deployment, layer), Mlp::new(&deployment, layer))).collect(),
            head: Head {
                gates: dsl::parameter("hc_head.weight", vec![streams.clone(), streams * hidden.clone()], DType::Fp32),
                norm: deployment.norm_weight("norm"),
                lm_head: weight("lm_head", vec![vocab_shard, hidden]),
            },
            draft: Draft::new(&deployment),
            deployment,
        }
    }

    #[program("forward")]
    fn forward(&self) {
        dsl::when(&BatchPredicate::flag(rules::VERIFIES), || {
            let drafted = dsl::on_batch(rules::DRAFT, || self.deployment.propose(&self.draft, self.embedding, self.head.lm_head));
            dsl::output_port("last_draft_tokens", vec![drafted]);
            let accepted = dsl::on_batch(rules::VERIFY, || self.verify());
            dsl::output_port("target_tokens", vec![accepted]);
        });
        dsl::when(&BatchPredicate::flag(rules::PREFILLS), || {
            let first = dsl::on_batch(rules::PREFILL, || self.prefill());
            dsl::output_port("first_tokens", vec![first]);
        });
    }

    fn verify(&self) -> Tensor {
        let (deployment, pass) = (&self.deployment, Pass::Verify);
        let output = self.run_layers(pass);
        let logits = op::gemm_fp32_output("verify.head.lm_head", output, self.head.lm_head);
        let best = deployment.best_token(&|call| pass.name(&format!("head.{call}")), logits, true);
        helpers("verify.commit", "accepts the drafts that agree, and keeps each request's tokens, n-grams and last hidden state", 22);
        best
    }

    /// The first token of each request, also of a chunk that does not end its prompt.
    fn prefill(&self) -> Tensor {
        let (deployment, pass) = (&self.deployment, Pass::Prefill);
        let output = self.run_layers(pass);
        helpers("prefill.head.gather_last_rows", "finds and copies each request's last row", 5);
        let last = dsl::view_with_rows(output, RowCountSource::Requests, "prefill.head.last_rows");
        let logits = op::gemm_fp32_output("prefill.head.lm_head", last, self.head.lm_head);
        let logits = op::all_gather_as_all_reduce("prefill.head.all_gather", logits, deployment.group());
        let first = op::row_reduction("prefill.head.argmax", logits, Dim::lit(1), DType::Fp32);
        helpers("prefill.commit", "keeps each request's tokens, n-grams and last hidden state", 7);
        first
    }

    /// From the token ids to the normalized output of the last layer.
    fn run_layers(&self, pass: Pass) -> Tensor {
        let deployment = &self.deployment;
        let model = &deployment.model;
        if pass == Pass::Prefill {
            helpers("prefill.inputs", "token ids, positions and cache slots of the rows", 25);
        }
        let ids = token_ids(pass);
        let embedded = deployment.embed(&pass.name("embedding"), ids, self.embedding);
        let hash_ids = self.hash_ngrams(pass, ids);
        let streams = op::copy_streams(&pass.name("streams"), embedded, Dim::param("hc_mult", model.hc_mult));
        let value = op::reshape(&pass.name("streams_by_row"), streams, rows_by(Dim::param("hc_mult", model.hc_mult) * deployment.hidden()));
        let mut streams = Streams { value, pending: None };
        let mut window_tokens = None;
        for (layer, (attention, mlp)) in self.layers.iter().enumerate() {
            dsl::in_layer(layer, || {
                if let Some(position) = self.engrams.iter().position(|(engram_layer, _)| *engram_layer == layer) {
                    deployment.add_engram(pass, &self.engrams[position].1, hash_ids[position], &mut streams);
                }
                deployment.attention(pass, layer, attention, &mut streams, &mut window_tokens);
                deployment.mlp(pass, mlp, &mut streams);
            });
        }
        deployment.write_back(&pass.name("head"), &mut streams);
        self.mix_streams(pass, streams.value)
    }

    /// The table rows of each row's n-grams, per Engram layer.
    fn hash_ngrams(&self, pass: Pass, token_ids: Tensor) -> Vec<Tensor> {
        let formula = "hashes the n-grams that end at each row, older tokens from the request's history";
        helpers(&pass.name("engram_hash"), formula, if pass == Pass::Verify { 30 } else { 49 });
        let columns = self.deployment.local_engram_columns();
        let hash_ids = dsl::omitted_writer(&pass.name("engram_hash_ids"), &[token_ids], rows_by(self.engrams.len() as u32 * columns.clone()), DType::Fp32, "what the launches before it compute");
        let parts: Vec<String> = self.engrams.iter().map(|(layer, _)| format!("layer{layer}")).collect();
        dsl::define_parts(hash_ids, &parts.iter().map(|part| (part.as_str(), columns.clone())).collect::<Vec<_>>());
        parts.iter().map(|part| dsl::part(hash_ids, part)).collect()
    }

    /// `HYV4HCHeadLayer.forward` without its fused kernel, which this image lacks for the model's width: every stream is weighted by the
    /// sigmoid of a gate computed from all of them, in FP32.
    fn mix_streams(&self, pass: Pass, streams: Tensor) -> Tensor {
        let name = |call: &str| pass.name(&format!("head.mix.{call}"));
        let (width, hidden) = (streams.last_dim(), self.deployment.hidden());
        let wide = op::elementwise(&name("to_fp32"), &[streams], vec![width.clone()], DType::Fp32);
        let squares = op::elementwise(&name("square"), &[wide], vec![width.clone()], DType::Fp32);
        op::row_reduction(&name("mean_square"), squares, Dim::lit(1), DType::Fp32);
        helpers(&name("inverse_norm"), "one over the root of the mean", 2);
        let gates = op::gemm_fp32_output(&name("gates"), wide, self.head.gates);
        helpers(&name("gate_scale"), "scales the gates by the streams' inverse norm and takes their sigmoid", 5);
        let bytes = width.clone() * DType::Fp32.size_bytes();
        let weighted = op::elementwise_with_bytes(&name("weigh"), &[wide, gates], ROWS, bytes.clone(), bytes, width, DType::Fp32);
        let mixed = op::elementwise(&name("sum"), &[weighted], vec![hidden.clone()], DType::Fp32);
        let mixed = op::elementwise(&name("to_bf16"), &[mixed], vec![hidden], DType::Bf16);
        op::rms_norm(&pass.name("head.norm"), mixed, self.head.norm, self.deployment.constants.rms_norm_eps)
    }
}

// ───────────────────────── Kernels ─────────────────────────

impl Deployment {
    /// The kernels this image picks on SM100.
    fn backend_defaults(&self) -> BackendDefaults {
        let mut defaults = BackendDefaults::new()
            .kind::<ElementwiseSpec>(&["torch_sglang"])
            .kind::<EmbeddingRowGatherSpec>(&["sglang_triton"])
            .kind::<AllReduceSpec>(&["sglang_communicator_eager"])
            .kind::<RmsNormSpec>(&["sglang_jit"])
            .kind::<QKvRmsNormSpec>(&["sglang_jit"])
            .kind::<HcFusedPostPreRmsNormSpec>(&["sglang_auto"])
            .kind::<HcCombineSpec>(&["sglang_triton"])
            .kind::<SiluAndMulSpec>(&["sglang_cuda_fast_math"])
            .kind::<SingleGemmSpec>(&["sglang_bf16_dispatch"])
            .kind::<DsaSparseMlaAttentionSpec>(&["sglang_flashmla_bf16"])
            .kind::<MlaRopeCacheWriteQueryConcatSpec>(&["sglang_jit"])
            .kind::<MlaCacheAppendSpec>(&["sglang_jit"])
            .kind::<RopeRotateSpec>(&["sglang_fused_rope"])
            .kind::<DsaPooledIndexCacheUpdateSpec>(&["sglang_triton"])
            .kind::<DsaPooledIndexCacheWriteSpec>(&["sglang_triton"])
            .kind::<DsaPooledLogitsDecodeSpec>(&["sglang_triton"])
            .kind::<DsaPooledLogitsPrefillSpec>(&["sglang_triton"])
            .kind::<DsaPersistentTopkDecodeSpec>(&["flashinfer_radix"])
            .kind::<LogitsTopkByWidthSpec>(&["flashinfer_unsorted"])
            .kind::<DsaIndexerQRopeQuantSpec>(&["sglang_triton"])
            .kind::<DsaPooledTopkPageTableSpec>(&["sglang_triton"])
            .kind::<Nvfp4QuantSpec>(&["flashinfer_cutedsl_static_scale"])
            .kind::<Nvfp4FusedMoeSpec>(&["flashinfer_trtllm_sm100_sglang"])
            .call("draft.head.lm_head", &["torch_linear_sglang"])
            .call("draft.token_tables", &["triton"])
            .call("verify.head.best_of_shard", &["triton"])
            .call("verify.head.best_of_gpus", &["triton"])
            .call("prefill.head.argmax", &["triton"])
            .call("prefill.attn.query_concat", &["triton"])
            // Sums and casts of whole rows are bound by their bytes. The `torch_sglang` row of their bytes times a reduction or cast of uint8,
            // with two to four times the elements (`profiling/runners/elementwise/torch.py`).
            .call("draft.attn.residual_add", &["triton"])
            .call("draft.ffn.residual_add", &["triton"]);
        if self.engine.tp_size > 1 {
            // These two go through NCCL and not SGLang's own all-reduce.
            defaults = defaults.call("verify.head.rendezvous", &["nccl"]).call("prefill.head.all_gather", &["nccl"]);
        }
        for slot in 0..self.engine.draft_tokens {
            defaults = defaults
                .call(&format!("draft.correction.step{slot}.add"), &["triton"])
                .call(&format!("draft.correction.step{slot}.best_of_shard"), &["triton"])
                .call(&format!("draft.correction.step{slot}.best_of_gpus"), &["triton"]);
        }
        for pass in [Pass::Draft, Pass::Verify, Pass::Prefill] {
            defaults = defaults
                .call(&pass.name("attn.wqkv_a"), &["sglang_fused_a_dispatch"])
                .call(&pass.name("attn.wk_c"), &["sglang_mla_q_absorb"])
                .call(&pass.name("attn.wv_c"), &["sglang_mla_v_up"])
                .call(&pass.name("attn.output_gate_mul"), &["triton"]);
        }
        for pass in [Pass::Verify, Pass::Prefill] {
            defaults = defaults
                .call(&pass.name("attn.index.key_and_weights"), &["torch_linear_sglang"])
                .call(&pass.name("attn.window_tokens"), &["triton"])
                .call(&pass.name("ffn.router"), &["sglang_router_auto"])
                .call(&pass.name("ffn.add_shared"), &["triton"])
                .call(&pass.name("engram.key_value"), &["torch_linear_sglang"])
                .call(&pass.name("engram.lookup"), &["triton"])
                .call(&pass.name("engram.combine"), &["triton"])
                .call(&pass.name("head.mix.to_fp32"), &["triton"])
                .call(&pass.name("head.mix.gates"), &["torch_cublas"])
                .call(&pass.name("head.mix.sum"), &["triton"])
                .call(&pass.name("head.mix.to_bf16"), &["triton"])
                .call(&pass.name("head.lm_head"), &["sglang_linear_bf16_fp32"]);
        }
        defaults
    }
}

// ───────────────────────── The model a worker runs ─────────────────────────

pub struct Hy41FlashModel {
    pub deployment: Deployment,
    pub compiled: CompiledProgram,
}

impl Hy41FlashModel {
    pub fn build(name: &str, deployment: Deployment, bridge: &PerfApiBridge) -> Result<Self, BuildError> {
        let recording = dsl::record(&deployment.engine.gpu_name, || Program::new(deployment.clone()).forward());
        let compiled = CompiledProgram::build(&recording, "forward", name, LayerFolding::AllIdentical, &deployment.backend_defaults(), bridge)?;
        Ok(Hy41FlashModel { deployment, compiled })
    }

    fn valid_batch(&self, input: &SpeculativeArchInput) -> IterationBatch {
        self.deployment.engine.iteration_batch(input).unwrap_or_else(|reason| panic!("invalid Hy4.1-flash input: {reason}"))
    }
}

impl SpeculativeUnifiedModel for Hy41FlashModel {
    fn check_input(&self, batch: &SpeculativeArchInput) -> Result<(), String> {
        self.deployment.engine.iteration_batch(batch).map(|_| ())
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
        self.deployment.engine.kv_cache_layout(&self.deployment.model)
    }

    fn max_model_len(&self) -> u32 {
        self.deployment.engine.max_model_len
    }

    fn gpus_per_replica(&self) -> u16 {
        self.deployment.engine.tp_size as u16
    }

    fn num_attn_dp_groups(&self) -> u16 {
        1
    }

    fn num_attn_shards(&self) -> u16 {
        self.deployment.engine.tp_size as u16
    }
}
