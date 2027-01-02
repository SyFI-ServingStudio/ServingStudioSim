//! The blocks of the target's forward: the hyper-connection boundaries, attention with its index, the MLP and the experts, and Engram.

use kernel::bridge::DType;
use kernel::Dim;
use language::dsl::{self, Extent, Tensor};
use op::dsa::{batched_gemm, helper_launch, q_kv_rms_norm, RowwiseOpCost, RowwiseOpRowCount};
use op::{self, ExpertRouting, ExpertWeights, GemmOutput, PendingCombine, PoolRows, PooledKeyIndex, RopeDirection, RopeHeads, SparseLatentAttention, StreamGateWeights};

use super::{Deployment, Pass, ROWS};
use crate::config::AttentionKind;
use crate::rules::PAGE_TOKENS;

/// `eps` of the fused norm of the query and KV latents, which SGLang does not take from the checkpoint.
const LATENT_NORM_EPS: f64 = 1e-6;
/// Raw keys each request keeps for the pools its later rows complete (`INDEXPOOL_RING_SIZE`, `configs/hy_v4_flash.py`).
const RAW_KEY_RING: u32 = 32;
/// Most bytes of index scores one prefill launch writes, and the step their width is rounded to (`FlashIndexPool._select`).
const MAX_LOGITS_BYTES: u64 = 512 << 20;
const LOGITS_WIDTH_STEP: u32 = 128;
const NVFP4_GROUP: u32 = 16;
/// Bytes a helper launch reads and writes per row: a position or a cache slot, and a flag.
const HELPER_ROW_BYTES: u32 = 16;

/// `launches` small torch launches that compute positions, slots or masks. Each is priced as one launch over the step's rows.
pub fn helpers(name: &str, formula: &'static str, launches: u32) {
    helper_launch(name, formula, RowwiseOpCost {
        input_bytes_per_row: HELPER_ROW_BYTES,
        output_bytes_per_row: HELPER_ROW_BYTES,
        rows: RowwiseOpRowCount::Tokens,
        launch_count: launches,
        kernel_runs: true,
    });
}

// ───────────────────────── Weights ─────────────────────────

pub fn weight(name: &str, shape: Vec<Dim>) -> Tensor {
    dsl::parameter(&format!("{name}.weight"), shape, DType::Bf16)
}

impl Deployment {
    pub fn hidden(&self) -> Dim {
        Dim::param("hidden", self.model.hidden_size)
    }

    pub fn tp(&self) -> u32 {
        self.engine.tp_size
    }

    pub fn local_heads(&self, kind: AttentionKind) -> Dim {
        Dim::param("heads", self.model.attention_heads(kind)) / self.tp()
    }

    pub fn norm_weight(&self, name: &str) -> Tensor {
        weight(name, vec![self.hidden()])
    }

    fn stream_weights(&self, name: &str) -> StreamGateWeights {
        let streams = Dim::param("hc_mult", self.model.hc_mult);
        StreamGateWeights {
            gates: dsl::parameter(&format!("{name}.hc.gates.weight"), vec![2 * streams.clone(), streams * self.hidden()], DType::Fp32),
            input_norm: self.norm_weight(&format!("{name}.input_norm")),
        }
    }

    fn index(&self) -> PooledKeyIndex {
        let index = &self.model.index;
        PooledKeyIndex {
            heads: Dim::param("index_heads", index.heads),
            head_dim: Dim::param("index_head_dim", index.head_dim),
            tokens_per_pool: index.tokens_per_pool,
            selected_pools: index.pools - 1,
            expanded_tokens: self.model.index_topk,
            page_tokens: PAGE_TOKENS,
            tail_ring: RAW_KEY_RING,
            verify_rows: self.engine.verify_rows(),
            max_model_len: self.model.max_position_embeddings,
            max_logits_bytes: MAX_LOGITS_BYTES,
            logits_width_step: LOGITS_WIDTH_STEP,
        }
    }

    /// The sparse MLA of a layer whose rows read up to `selected_k` tokens.
    pub fn latent_attention(&self, selected_k: u32) -> SparseLatentAttention {
        let model = &self.model;
        SparseLatentAttention {
            cache_dtype: DType::Bf16,
            latent_dim: Dim::param("kv_lora", model.kv_lora_rank),
            rope_dim: Dim::param("rope_dim", model.rope_dim),
            selected_k,
            softmax_scale_denominator: ((model.qk_nope_head_dim + model.rope_dim) as f64).sqrt() as u32,
            max_model_len: model.max_position_embeddings,
            prefill_index_distribution: op::RECENT_CONTIGUOUS,
        }
    }
}

/// The projections of one MLA layer, of the target or the draft.
pub struct AttentionWeights {
    gate: Tensor,
    qkv: Tensor,
    query_norm: Tensor,
    latent_norm: Tensor,
    query: Tensor,
    absorb: Tensor,
    value: Tensor,
    output: Tensor,
}

impl AttentionWeights {
    pub fn new(deployment: &Deployment, name: &str, kind: AttentionKind) -> Self {
        let model = &deployment.model;
        let heads = deployment.local_heads(kind);
        let (hidden, q_lora, latent) = (deployment.hidden(), Dim::param("q_lora", model.q_lora_rank), Dim::param("kv_lora", model.kv_lora_rank));
        let (nope, rope, value) = (Dim::param("qk_nope", model.qk_nope_head_dim), Dim::param("rope_dim", model.rope_dim), Dim::param("v_head_dim", model.v_head_dim));
        let of = |local: &str, shape: Vec<Dim>| weight(&format!("{name}.{local}"), shape);
        AttentionWeights {
            gate: of("output_gate", vec![heads.clone() * value.clone(), hidden.clone()]),
            qkv: of("wqkv_a", vec![q_lora.clone() + latent.clone() + rope.clone(), hidden.clone()]),
            query_norm: of("q_norm", vec![q_lora.clone()]),
            latent_norm: of("kv_norm", vec![latent.clone()]),
            query: of("wq_b", vec![heads.clone() * (nope.clone() + rope), q_lora]),
            absorb: of("wk_c", vec![heads.clone(), latent.clone(), nope]),
            value: of("wv_c", vec![heads.clone(), value.clone(), latent]),
            output: of("wo", vec![hidden, heads * value]),
        }
    }
}

struct IndexWeights {
    /// The key of the index and the weight of each query head, one GEMM.
    key_and_weights: Tensor,
    key_norm: Tensor,
    query: Tensor,
}

pub struct Attention {
    kind: AttentionKind,
    boundary: StreamGateWeights,
    output_norm: Tensor,
    projections: AttentionWeights,
    index: Option<IndexWeights>,
    /// The draft reads this layer's selections.
    saves_selection: bool,
}

impl Attention {
    pub fn new(deployment: &Deployment, layer: u32) -> Self {
        let model = &deployment.model;
        let name = format!("layers.{layer}.attention");
        let kind = model.layer_kinds[layer as usize];
        let (heads, head_dim) = (Dim::param("index_heads", model.index.heads), Dim::param("index_head_dim", model.index.head_dim));
        Attention {
            kind,
            boundary: deployment.stream_weights(&name),
            output_norm: deployment.norm_weight(&format!("{name}.output_norm")),
            projections: AttentionWeights::new(deployment, &name, kind),
            index: (kind == AttentionKind::Index).then(|| IndexWeights {
                key_and_weights: weight(&format!("{name}.index.key_and_weights"), vec![head_dim.clone() + heads.clone(), deployment.hidden()]),
                key_norm: weight(&format!("{name}.index.key_norm"), vec![head_dim.clone()]),
                query: weight(&format!("{name}.index.query"), vec![heads * head_dim, Dim::param("q_lora", model.q_lora_rank)]),
            }),
            saves_selection: model.draft.target_layers.contains(&layer),
        }
    }
}

enum MlpKind {
    Dense { gate_up: Tensor, down: Tensor },
    Experts(Box<MoeWeights>),
}

struct MoeWeights {
    router: Tensor,
    latent_down: Tensor,
    experts: ExpertWeights,
    latent_up: Tensor,
    shared_gate_up: Tensor,
    shared_down: Tensor,
}

pub struct Mlp {
    boundary: StreamGateWeights,
    output_norm: Tensor,
    kind: MlpKind,
}

impl Mlp {
    pub fn new(deployment: &Deployment, layer: u32) -> Self {
        let model = &deployment.model;
        let name = format!("layers.{layer}.ffn");
        let (hidden, tp) = (deployment.hidden(), deployment.tp());
        let of = |local: &str, shape: Vec<Dim>| weight(&format!("{name}.{local}"), shape);
        let kind = if layer < model.dense_layers {
            let width = Dim::param("intermediate", model.intermediate_size) / tp;
            MlpKind::Dense { gate_up: of("gate_up", vec![2 * width.clone(), hidden.clone()]), down: of("down", vec![hidden, width]) }
        } else {
            let (experts, latent) = (Dim::param("num_experts", model.num_experts), Dim::param("expert_hidden", model.expert_hidden_size));
            let width = Dim::param("moe_intermediate", model.moe_intermediate_size) / tp;
            let shared = width.clone() * model.num_shared_experts;
            let expert = |local: &str, shape: Vec<Dim>, dtype: DType| dsl::parameter(&format!("{name}.experts.{local}"), shape, dtype);
            MlpKind::Experts(Box::new(MoeWeights {
                router: of("gate", vec![experts.clone(), hidden.clone()]),
                latent_down: of("latent_down", vec![latent.clone(), hidden.clone()]),
                experts: ExpertWeights {
                    gate_up: expert("gate_up.weight", vec![experts.clone(), 2 * width.clone(), latent.clone()], DType::Nvfp4E2m1),
                    down: expert("down.weight", vec![experts.clone(), latent.clone(), width], DType::Nvfp4E2m1),
                    score_bias: Some(expert("e_score_correction_bias", vec![experts], DType::Fp32)),
                },
                latent_up: of("latent_up", vec![hidden.clone(), latent]),
                shared_gate_up: of("shared.gate_up", vec![2 * shared.clone(), hidden.clone()]),
                shared_down: of("shared.down", vec![hidden, shared]),
            }))
        };
        Mlp { boundary: deployment.stream_weights(&name), output_norm: deployment.norm_weight(&format!("{name}.output_norm")), kind }
    }
}

/// An Engram layer's tables and its one projection to a key per stream and a value.
pub struct Engram {
    table: Tensor,
    key_value: Tensor,
}

impl Engram {
    pub fn new(deployment: &Deployment, layer: u32) -> Self {
        let model = &deployment.model;
        let name = format!("layers.{layer}.engram");
        let column_dim = Dim::param("engram_column_dim", model.engram_column_dim);
        // An even share. SGLang gives each GPU whole heads, whose sizes differ by less than 0.01%.
        let rows = u32::try_from(model.engram_table_rows / u64::from(deployment.tp())).expect("one GPU's Engram rows fit u32");
        Engram {
            table: weight(&format!("{name}.table"), vec![Dim::param("engram_rows", rows), column_dim.clone()]),
            key_value: weight(&format!("{name}.key_value"), vec![(model.hc_mult + 1) * deployment.hidden(), deployment.local_engram_columns() * column_dim]),
        }
    }
}

// ───────────────────────── Residual streams ─────────────────────────

/// The residual streams [rows, hc·hidden], and the sublayer output that has not been written back to them.
pub struct Streams {
    pub value: Tensor,
    pub pending: Option<Pending>,
}

/// A sublayer's output, the norm it goes through first, and the logits that write it back.
pub struct Pending {
    output: Tensor,
    norm: Tensor,
    injection: Tensor,
}

impl Deployment {
    /// The next sublayer's input and write-back logits. A pending output is normalized and written back in the same launch.
    fn enter(&self, name: &str, streams: &mut Streams, boundary: StreamGateWeights) -> (Tensor, Tensor) {
        let pending = streams.pending.take().map(|pending| (PendingCombine { sublayer_output: pending.output.into(), injection: Some(pending.injection) }, pending.norm));
        op::hc_fused_post_pre_rms_norm(name, pending, streams.value, boundary, self.model.hc_mult)
    }

    /// Writes the pending output back where no sublayer follows: before an Engram layer and after the last one.
    pub fn write_back(&self, prefix: &str, streams: &mut Streams) {
        let pending = streams.pending.take().expect("a sublayer ran before");
        let output = op::rms_norm(&format!("{prefix}.output_norm"), pending.output, pending.norm, self.constants.rms_norm_eps);
        op::hc_combine(&format!("{prefix}.hc_post"), PendingCombine { sublayer_output: output.into(), injection: Some(pending.injection) }, streams.value, self.model.hc_mult);
    }
}

// ───────────────────────── Linears ─────────────────────────

pub fn linear(name: &str, input: Tensor, weight: Tensor) -> Tensor {
    op::gemm(name, input, weight.transposed(), GemmOutput::New)
}

/// Multiplies the attention's output by the sigmoid of its gate (`_fused_sigmoid_mul_kernel`).
fn gated(name: &str, output: Tensor, gate: Tensor) -> Tensor {
    op::elementwise(name, &[output, gate], vec![output.last_dim()], output.dtype())
}

/// What a layer's prologue makes of its input: the query, the gate of the output and the normalized KV latent.
pub struct Projected {
    gate: Tensor,
    query_latent: Tensor,
    latent: Tensor,
    rope_key: Tensor,
    /// [rows, heads·(nope + rope)].
    query: Tensor,
}

impl Projected {
    pub fn gate(&self) -> Tensor {
        self.gate
    }
}

impl Deployment {
    pub fn project(&self, name: &dyn Fn(&str) -> String, weights: &AttentionWeights, kind: AttentionKind, input: Tensor) -> Projected {
        let model = &self.model;
        let heads = self.local_heads(kind);
        let gate = linear(&name("output_gate"), input, weights.gate);
        let qkv = linear(&name("wqkv_a"), input, weights.qkv);
        let parts = [("q", Dim::param("q_lora", model.q_lora_rank)), ("kv", Dim::param("kv_lora", model.kv_lora_rank)), ("rope_key", Dim::param("rope_dim", model.rope_dim))];
        dsl::define_parts(qkv, &parts);
        let normed = q_kv_rms_norm(&name("qkv_norm"), qkv, Some([weights.query_norm, weights.latent_norm]), LATENT_NORM_EPS);
        dsl::define_parts(normed, &parts);
        let query_latent = dsl::part(normed, "q");
        let query = linear(&name("wq_b"), query_latent, weights.query);
        dsl::define_parts(query, &[("nope", heads.clone() * model.qk_nope_head_dim), ("rope", heads * model.rope_dim)]);
        Projected { gate, query_latent, latent: dsl::part(normed, "kv"), rope_key: dsl::part(normed, "rope_key"), query }
    }

    /// The absorbed query with its rotated part, after the rows' KV went to the cache. In a verification one launch does all but the
    /// multiply; a prefill has a launch for each.
    pub fn store_and_absorb(&self, pass: Pass, name: &dyn Fn(&str) -> String, weights: &AttentionWeights, kind: AttentionKind, projected: &Projected) -> Tensor {
        let model = &self.model;
        let heads = self.local_heads(kind);
        let absorbed = batched_gemm(&name("wk_c"), dsl::part(projected.query, "nope"), weights.absorb);
        let query_rope = dsl::part(projected.query, "rope");
        if pass != Pass::Prefill {
            return op::mla_rope_cache_write_query_concat(&name("rope_store_concat"), absorbed, query_rope, projected.latent, projected.rope_key, heads);
        }
        // `fused_rope_kernel` turns the end of every head; the same launch turns the row's key.
        let shape = RopeHeads { head_dim: Dim::param("qk_nope", model.qk_nope_head_dim) + Dim::param("rope_dim", model.rope_dim), rope_dim: model.rope_dim, max_rows: self.engine.chunked_prefill_size };
        op::rope_rotate_in_place(&name("rope"), projected.query, &shape, heads.clone(), RopeDirection::Forward);
        op::mla_cache_append(&name("kv_store"), projected.latent, projected.rope_key, DType::Bf16, PAGE_TOKENS, "plain");
        let width = heads * (model.kv_lora_rank + model.rope_dim);
        op::elementwise(&name("query_concat"), &[absorbed, query_rope], vec![width], absorbed.dtype())
    }

    /// From the attention's output to the layer's, summed over the GPUs.
    pub fn finish_attention(&self, name: &dyn Fn(&str) -> String, weights: &AttentionWeights, attended: Tensor, gate: Tensor) -> Tensor {
        let values = batched_gemm(&name("wv_c"), attended, weights.value);
        let output = linear(&name("wo"), gated(&name("output_gate_mul"), values, gate), weights.output);
        op::all_reduce(&name("all_reduce"), output, self.group())
    }

    // ───────────────────────── Attention ─────────────────────────

    /// `window_tokens` holds the window layers' token table once the first of them has made it.
    pub fn attention(&self, pass: Pass, layer: usize, attention: &Attention, streams: &mut Streams, window_tokens: &mut Option<Tensor>) {
        let name = |call: &str| pass.name(&format!("attn.{call}"));
        let (input, injection) = self.enter(&name("hc_pre"), streams, attention.boundary);
        let projected = self.project(&name, &attention.projections, attention.kind, input);
        if layer == 0 {
            helpers(&name("index.layout"), "each request's rows, first position and cache slots, kept for the later index layers", if pass == Pass::Verify { 5 } else { 8 });
        }
        let tokens = match &attention.index {
            Some(index) => self.search_index(pass, attention, index, input, projected.query_latent),
            None => *window_tokens.get_or_insert_with(|| {
                let (ids, width) = (Dim::lit(DType::Fp32.size_bytes()), Dim::param("sliding_window", self.model.sliding_window));
                op::elementwise_with_bytes(&name("window_tokens"), &[], ROWS, ids.clone(), width.clone() * ids, width, DType::Fp32)
            }),
        };
        let query = self.store_and_absorb(pass, &name, &attention.projections, attention.kind, &projected);
        let (heads, sparse) = (self.local_heads(attention.kind), self.latent_attention(tokens.last_dim().get()));
        let call = match attention.kind {
            AttentionKind::Index => "sparse_mla",
            AttentionKind::Window => {
                helpers(&name("sink_padding"), "clears the slots of the sink token's padding", 1);
                "window_mla"
            }
        };
        let attended = match pass {
            Pass::Prefill => op::sparse_mla_packed_prefill(&name(call), query, tokens, heads, &sparse),
            _ => op::sparse_mla_request_groups(&name(call), query, tokens, heads, &sparse, self.engine.verify_rows(), sparse.selected_k),
        };
        let output = self.finish_attention(&name, &attention.projections, attended, projected.gate);
        streams.pending = Some(Pending { output, norm: attention.output_norm, injection });
    }

    /// Adds the rows' keys to the index and returns the cache slots each row reads.
    fn search_index(&self, pass: Pass, attention: &Attention, weights: &IndexWeights, input: Tensor, query_latent: Tensor) -> Tensor {
        let name = |call: &str| pass.name(&format!("attn.index.{call}"));
        let index = self.index();
        let projected = linear(&name("key_and_weights"), input, weights.key_and_weights);
        dsl::define_parts(projected, &[("key", index.head_dim.clone()), ("weights", index.heads.clone())]);
        let (key, head_weights) = (dsl::part(projected, "key"), dsl::part(projected, "weights"));
        let verify = pass == Pass::Verify;
        let head_weights = if verify {
            op::update_pooled_keys(&name("key_update"), key, language::batch::RowCountSource::Requests, &index);
            head_weights
        } else {
            // PyTorch's own RMSNorm of 128 values, which has no row: the conversion to FP32 and the norm, by the bytes each moves.
            let bytes = index.head_dim.clone() * key.dtype().size_bytes();
            let in_fp32 = op::elementwise(&name("key_to_fp32"), &[key], vec![index.head_dim.clone()], DType::Fp32);
            let key = op::elementwise_with_bytes(&name("key_norm"), &[in_fp32, weights.key_norm], ROWS, bytes.clone(), bytes, index.head_dim.clone(), key.dtype());
            helpers(&name("key_members"), "finds the pools the rows complete and gathers their keys and positions, older ones from the ring", 43);
            op::write_pooled_keys(&name("key_write"), key, &index);
            helpers(&name("key_ring"), "keeps the keys of incomplete pools and finds each row's pool count", 21);
            head_weights
        };
        let query = linear(&name("query"), query_latent, weights.query);
        let (query, head_weights) = op::dsa_index_query_rope_hadamard_quant(&name("query_rope_quant"), query, head_weights, Dim::param("rope_dim", self.model.rope_dim));
        let selected = if verify {
            let logits = op::pooled_key_logits_verify(&name("logits"), query, head_weights, &index);
            op::pooled_key_topk_verify(&name("topk"), logits, &index)
        } else {
            let logits = op::pooled_key_logits_prefill(&name("logits"), query, head_weights, &index);
            op::pooled_key_topk_prefill(&name("topk"), logits, &index)
        };
        let tokens = op::expand_selected_pools(&name("expand"), selected, if verify { PoolRows::Verify } else { PoolRows::Prefill }, &index);
        if attention.saves_selection && !verify {
            // In a verification this is one memory copy of a few hundred KB, which no kernel runs.
            helpers(&name("save_for_draft"), "keeps the last committed row's tokens for the draft's next block", 5);
        }
        tokens
    }

    // ───────────────────────── MLP and experts ─────────────────────────

    pub fn mlp(&self, pass: Pass, mlp: &Mlp, streams: &mut Streams) {
        let name = |call: &str| pass.name(&format!("ffn.{call}"));
        let (input, injection) = self.enter(&name("hc_post_pre"), streams, mlp.boundary);
        let output = match &mlp.kind {
            MlpKind::Dense { gate_up, down } => self.gated_mlp(&|call| name(&format!("dense.{call}")), input, *gate_up, *down),
            MlpKind::Experts(weights) => self.experts(&name, weights, input),
        };
        let output = op::all_reduce(&name("all_reduce"), output, self.group());
        streams.pending = Some(Pending { output, norm: mlp.output_norm, injection });
    }

    pub fn gated_mlp(&self, name: &dyn Fn(&str) -> String, input: Tensor, gate_up: Tensor, down: Tensor) -> Tensor {
        let gate_up = linear(&name("gate_up"), input, gate_up);
        linear(&name("down"), op::silu_and_mul(&name("act"), gate_up, down.last_dim()), down)
    }

    /// The routed experts in their narrower hidden state, and the shared one beside them. Both are this GPU's part of the sum.
    fn experts(&self, name: &dyn Fn(&str) -> String, weights: &MoeWeights, input: Tensor) -> Tensor {
        let model = &self.model;
        let router = op::gemm_fp32_output(&name("router"), input, weights.router);
        let latent = linear(&name("latent_down"), input, weights.latent_down);
        let quantized = op::nvfp4_quant(&name("quant"), latent, NVFP4_GROUP, "linear_e4m3");
        let (scaling_numerator, scaling_denominator) = thousandths(model.routed_scaling_factor);
        let routing = ExpertRouting {
            num_experts: Dim::param("num_experts", model.num_experts),
            top_k: model.top_k,
            n_group: 1,
            topk_group: 1,
            scaling_numerator,
            scaling_denominator,
            method: "deepseek_v3".into(),
            demand: self.demand.clone(),
            gated_activation: None,
            extra_token_points: Vec::new(),
            rule: self.constants.routing.clone(),
            swiglu_limit: self.constants.swiglu_limit,
        };
        let routed = op::fused_moe(&name("experts"), latent, quantized, NVFP4_GROUP, router, weights.experts, &routing, 0);
        let routed = linear(&name("latent_up"), routed, weights.latent_up);
        let shared = self.gated_mlp(&|call| name(&format!("shared.{call}")), input, weights.shared_gate_up, weights.shared_down);
        op::add(&name("add_shared"), routed, shared)
    }

    // ───────────────────────── Engram ─────────────────────────

    /// Hash columns whose entries are on this GPU.
    pub fn local_engram_columns(&self) -> Dim {
        Dim::param("engram_columns", self.model.engram_columns) / self.tp()
    }

    /// Looks up the rows' n-grams and adds them to the streams through a gate per stream. Each GPU has the entries of half the columns at
    /// two GPUs, so the projection's output is a part of the sum.
    pub fn add_engram(&self, pass: Pass, engram: &Engram, hash_ids: Tensor, streams: &mut Streams) {
        let name = |call: &str| pass.name(&format!("engram.{call}"));
        self.write_back(&pass.name("engram"), streams);
        let width = engram.key_value.last_dim();
        let bytes = width.clone() * DType::Bf16.size_bytes();
        let entries = op::elementwise_with_bytes(&name("lookup"), &[hash_ids, engram.table], ROWS, bytes.clone(), bytes, width, DType::Bf16);
        let key_value = op::all_reduce(&name("all_reduce"), linear(&name("key_value"), entries, engram.key_value), self.group());
        streams.value = op::elementwise(&name("combine"), &[key_value, streams.value], vec![streams.value.last_dim()], DType::Bf16);
    }
}

/// A checkpoint's factor, given in thousandths, as the smallest integer ratio.
fn thousandths(factor: f64) -> (u32, u32) {
    let numerator = (factor * 1000.0).round() as u32;
    let (mut left, mut right) = (numerator, 1000);
    while right != 0 {
        (left, right) = (right, left % right);
    }
    (numerator / left, 1000 / left)
}

/// [rows, width] of a launch over the step's rows.
pub fn rows_by(width: Dim) -> Vec<Extent> {
    vec![Extent::BatchRows(ROWS), Extent::Fixed(width)]
}
