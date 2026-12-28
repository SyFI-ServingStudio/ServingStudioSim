//! 整个 forward、每个 kernel 的默认 backend，和接到 Sim 的 `SpeculativeUnifiedModel`。

use crate::arch::contract::{SpeculativeArchInput, SpeculativeUnifiedModel};
use crate::arch::kv_layout::KvCacheLayout;
use crate::arch::qwen4_exp_model_cfg::{PleTableResidency, Qwen4ExpMixer, Qwen4ExpModelCfg};
use crate::arch::qwen4_exp_vllm_nvfp4_gdn_qsa_moe::{kv_cache_layout, Qwen4ExpDemand, Qwen4ExpVllmParallel};
use crate::timing::bridge::DType;
use crate::timing::expert_demand::ExpertDemand;
use crate::timing::kernels::{
    ElementwiseSpec, EmbeddingRowGatherSpec, Fp8PerTokenGroupQuantSpec, GdnCausalConvDecodeSpec, GdnCausalConvPrefillSpec, GdnChunkDeltaRuleSpec, GdnGatedRmsNormSpec,
    GdnPrefillPostConvSpec, GdnRecurrentDecodeGatedNormSpec, GdnRecurrentDecodeSpec, GroupedRmsNormSpec, HcCombineNormSpec, HcCombineSpec, HcGateMixSpec, IndexedRowCopySpec,
    KvCacheAppendSpec, Nvfp4FusedMoeSpec, Nvfp4QuantSpec, PleGateSpec, PleNgramIdsSpec, PleShortConvSpec, QkRmsNormRopeGateSpec, RmsNormSpec, ScaledSiluSpec, SiluAndMulSpec,
    SingleGemmSpec, SparseGqaPagedAttentionSpec, SparseIndexExpandSpec, SparseIndexerLogitsDecodeSpec, SparseIndexerLogitsPrefillSpec, SparseIndexerPrepareSpec, SparseIndexerTopkSpec,
};
use crate::timing::{BackendDefaults, BuildError, CostManifest, Dim, LeafMetrics, PerfApiBridge, SlotInput};
use crate::unison::batch::{IterationBatch, RowCountSource};
use crate::unison::compile::{CompiledProgram, LayerFolding};
use crate::unison::dsl::{self, program, Extent, Tensor};
use crate::unison::model::iterwise::sorted_capture_sizes;
use crate::unison::op::{self, GemmOutput, PendingCombine, RowGatherTable};

use super::batch::{greedy_target, BatchRules, ENDPOINTS, GDN, LOGITS_ROWS, STREAM_ROWS};
use super::gdn::{supports_fused_verify, GatedDeltaNet};
use super::moe::{ExpertPrecision, MoeBlock};
use super::qsa::SparseAttention;
use super::residual::{HyperConnection, NgramEmbedding, ResidualStreams};
use super::{linear_weight, ACTIVATION};

const MODEL_KIND: &str = "qwen4_exp_vllm_nvfp4_gdn_qsa_moe_speculative";
const INT32_BYTES: u32 = 4;
const INT64_BYTES: u32 = 8;

/// 每个 kernel 的默认候选 backend，与原 arch 的常量相同。
fn backend_defaults(model: &Qwen4ExpModelCfg, parallel: &Qwen4ExpVllmParallel) -> BackendDefaults {
    const TRITON: &[&str] = &["vllm_triton"];
    const CUDA: &[&str] = &["vllm_cuda"];
    const EAGER_TORCH: &[&str] = &["torch_vllm"];
    let mut defaults = BackendDefaults::new()
        .kind::<SingleGemmSpec>(&["torch_linear_vllm"])
        .kind::<RmsNormSpec>(&["vllm_gemma_native"])
        .kind::<HcCombineNormSpec>(TRITON)
        .kind::<HcCombineSpec>(TRITON)
        .kind::<HcGateMixSpec>(TRITON)
        .kind::<GroupedRmsNormSpec>(TRITON)
        .kind::<ScaledSiluSpec>(TRITON)
        .kind::<EmbeddingRowGatherSpec>(&["torch"])
        .kind::<PleNgramIdsSpec>(TRITON)
        .kind::<PleGateSpec>(TRITON)
        .kind::<PleShortConvSpec>(TRITON)
        .kind::<GdnCausalConvPrefillSpec>(TRITON)
        .kind::<GdnPrefillPostConvSpec>(TRITON)
        .kind::<GdnChunkDeltaRuleSpec>(&["flashinfer"])
        .kind::<GdnCausalConvDecodeSpec>(TRITON)
        .kind::<GdnRecurrentDecodeSpec>(&["vllm_triton_sigmoid_gating"])
        .kind::<GdnRecurrentDecodeGatedNormSpec>(CUDA)
        .kind::<GdnGatedRmsNormSpec>(TRITON)
        .kind::<IndexedRowCopySpec>(EAGER_TORCH)
        .kind::<QkRmsNormRopeGateSpec>(TRITON)
        .kind::<SparseIndexerPrepareSpec>(TRITON)
        .kind::<SparseIndexerLogitsDecodeSpec>(TRITON)
        .kind::<SparseIndexerLogitsPrefillSpec>(TRITON)
        .kind::<SparseIndexerTopkSpec>(CUDA)
        .kind::<SparseIndexExpandSpec>(TRITON)
        .kind::<KvCacheAppendSpec>(CUDA)
        .kind::<SparseGqaPagedAttentionSpec>(TRITON)
        .kind::<SiluAndMulSpec>(CUDA)
        .kind::<Nvfp4QuantSpec>(CUDA)
        .kind::<Fp8PerTokenGroupQuantSpec>(CUDA)
        .kind_with_dtype::<Nvfp4FusedMoeSpec>(DType::Nvfp4E2m1, &["flashinfer_trtllm_sm100"])
        .kind_with_dtype::<Nvfp4FusedMoeSpec>(DType::Fp8E4m3, &["flashinfer_trtllm_fp8_block_sm100"])
        .kind::<ElementwiseSpec>(EAGER_TORCH);
    // 源不连续的拷贝。
    let mut strided_copies = vec!["hidden_repeat", "moe.shared.gate_mul", "moe.scale_transpose"];
    if model.mixers.contains(&Qwen4ExpMixer::Gdn) {
        strided_copies.extend(["gdn.ba_contiguous.beta", "gdn.ba_contiguous.gate", "gdn.verify.query_copy", "gdn.verify.key_copy", "gdn.verify.value_copy", "gdn.output_gate_copy"]);
        defaults = defaults.call("gdn.verify.qkv_cat", &["torch_cat_vllm"]);
    }
    for call in strided_copies {
        defaults = defaults.call(call, &["torch_strided_copy_vllm"]);
    }
    // 采样和输入准备是 Triton 发射，按字节估。
    for call in ["sample.logits_stats", "sample.rejection_resample", "prep.input", "prep.qsa_metadata", "prep.state_align_precopy"] {
        defaults = defaults.call(call, &["triton"]);
    }
    if !model.ple_layers.is_empty() && parallel.ple_table_residency == PleTableResidency::HostUva {
        defaults = defaults.call("ple.lookup", TRITON);
    }
    defaults
}

enum Mixer {
    Gdn(GatedDeltaNet),
    Qsa(SparseAttention),
}

struct Layer {
    ngram_embedding: Option<NgramEmbedding>,
    attention_input: HyperConnection,
    mixer: Mixer,
    mlp_input: HyperConnection,
    moe: MoeBlock,
}

/// MTP 层：把 token embedding 并进目标模型最后的残差流，过一层 QSA + MoE。embedding 表和 lm_head 用目标模型的。
struct MtpLayer {
    embedding_norm: Tensor,
    embedding_proj: Tensor,
    streams_norm: Tensor,
    streams_proj: Tensor,
    attention_input: HyperConnection,
    attention: SparseAttention,
    mlp_input: HyperConnection,
    moe: MoeBlock,
    final_mixer: HyperConnection,
}

struct Qwen4Exp<'a> {
    model: &'a Qwen4ExpModelCfg,
    demand: &'a Qwen4ExpDemand,
    max_model_len: u32,
    kv_block_size: u32,
    draft_tokens: u32,
    hidden: Dim,
    embedding: RowGatherTable,
    layers: Vec<Layer>,
    final_mixer: HyperConnection,
    lm_head: Tensor,
    mtp: MtpLayer,
}

impl<'a> Qwen4Exp<'a> {
    fn new(model: &'a Qwen4ExpModelCfg, parallel: &Qwen4ExpVllmParallel, demand: &'a Qwen4ExpDemand, kv_block_size: u32) -> Self {
        let hidden = Dim::param("hidden", model.hidden);
        let vocab_size = Dim::param("vocab_size", model.vocab_size);
        let norm = |name: &str, width: Dim| dsl::parameter(&format!("mtp.{name}.weight"), vec![width], ACTIVATION);
        Qwen4Exp {
            model,
            demand,
            max_model_len: parallel.max_model_len,
            kv_block_size,
            draft_tokens: parallel.draft_tokens,
            embedding: RowGatherTable { table: dsl::parameter("embedding.weight", vec![vocab_size.clone(), hidden.clone()], ACTIVATION), heads: 1, residency: "device".to_string() },
            layers: model.mixers.iter().enumerate().map(|(index, mixer)| {
                let weights = format!("layers.{index}");
                Layer {
                    ngram_embedding: model.ple_layers.contains(&(index as u32)).then(|| NgramEmbedding::new(index, model, parallel.ple_table_residency)),
                    attention_input: HyperConnection::new(&weights, "attn_hc", model, true),
                    mixer: match mixer {
                        Qwen4ExpMixer::Gdn => Mixer::Gdn(GatedDeltaNet::new(index, model, parallel.draft_tokens + 1)),
                        Qwen4ExpMixer::Qsa => Mixer::Qsa(SparseAttention::new(&weights, model, parallel, kv_block_size)),
                    },
                    mlp_input: HyperConnection::new(&weights, "mlp_hc", model, true),
                    moe: MoeBlock::new(&weights, model, ExpertPrecision::Nvfp4),
                }
            }).collect(),
            final_mixer: HyperConnection::new("target", "final_mixer", model, false),
            lm_head: linear_weight("lm_head", vocab_size, hidden.clone()),
            mtp: MtpLayer {
                embedding_norm: norm("embedding_norm", hidden.clone()),
                embedding_proj: linear_weight("mtp.embedding_proj", hidden.clone(), hidden.clone()),
                streams_norm: norm("streams_norm", hidden.clone() * model.hc_count),
                streams_proj: linear_weight("mtp.streams_proj", hidden.clone(), hidden.clone()),
                attention_input: HyperConnection::new("mtp", "attn_hc", model, true),
                attention: SparseAttention::new("mtp", model, parallel, kv_block_size),
                mlp_input: HyperConnection::new("mtp", "mlp_hc", model, true),
                moe: MoeBlock::new("mtp", model, ExpertPrecision::Fp8Block),
                final_mixer: HyperConnection::new("mtp", "final_mixer", model, false),
            },
            hidden,
        }
    }

    #[program("forward")]
    fn forward(&self) {
        let token_ids = dsl::input_port("token_ids", vec![Extent::BatchRows(RowCountSource::PaddedTokens), Extent::Fixed(1.into())], DType::Fp32, false);
        let embedded = op::embedding_row_gather("embedding", token_ids, &self.embedding);
        // 每路残差流的初值都是 embedding。按写出的字节计价。
        let streams_width = self.hidden.clone() * self.model.hc_count;
        let streams_bytes = streams_width.clone() * ACTIVATION.size_bytes();
        let streams = op::elementwise_with_bytes("hidden_repeat", &[embedded], RowCountSource::PaddedTokens, streams_bytes.clone(), streams_bytes, streams_width.clone(), ACTIVATION);
        let mut residual = ResidualStreams { streams, pending: None };
        for (index, layer) in self.layers.iter().enumerate() {
            residual = dsl::in_layer(index, || self.layer(layer, residual, token_ids));
        }
        let hidden = self.final_mixer.merge(residual);
        let mtp_streams = op::elementwise("mtp_hidden_copy", &[residual.streams], vec![streams_width], ACTIVATION);
        let logits = self.lm_head("head", hidden, LOGITS_ROWS);
        dsl::when(&greedy_target(), || self.greedy_reduce("head", logits));
        self.sample(logits);
        self.draft(mtp_streams);
        self.prepare_next_step();
    }

    fn layer(&self, layer: &Layer, mut residual: ResidualStreams, token_ids: Tensor) -> ResidualStreams {
        if let Some(ngram_embedding) = &layer.ngram_embedding {
            residual = ngram_embedding.add_to(residual, token_ids);
        }
        let residual = layer.attention_input.around(residual, |input| match &layer.mixer {
            Mixer::Gdn(gdn) => dsl::on_batch(GDN, || gdn.forward(input)),
            Mixer::Qsa(attention) => attention.forward(input, self.draft_tokens + 1),
        });
        layer.mlp_input.around(residual, |input| layer.moe.forward(input, &self.demand.body))
    }

    /// 取要算的行，过 lm_head。返回 logits [rows, vocab]。
    fn lm_head(&self, name: &str, hidden: Tensor, rows: RowCountSource) -> Tensor {
        let hidden_bytes = self.hidden.clone() * ACTIVATION.size_bytes();
        let gathered = op::elementwise_with_bytes(&format!("{name}.logits_gather"), &[hidden], rows, hidden_bytes.clone() + INT64_BYTES, hidden_bytes, self.hidden.clone(), ACTIVATION);
        op::gemm(&format!("{name}.lm_head"), gathered, self.lm_head.transposed(), GemmOutput::New)
    }

    /// argmax，按读写一整行 logits 估。
    fn greedy_reduce(&self, name: &str, logits: Tensor) {
        op::elementwise(&format!("{name}.logits_reduce"), &[logits], vec![logits.last_dim()], ACTIVATION);
    }

    /// 拒绝采样：每行 logits 的统计量，再给每个请求重采一个 token。
    fn sample(&self, logits: Tensor) {
        let statistics = op::elementwise("sample.logits_stats", &[logits], vec![logits.last_dim()], ACTIVATION);
        let rejected = dsl::view_with_rows(statistics, RowCountSource::Requests, "sample.rejected_rows");
        let next_tokens = op::elementwise("sample.rejection_resample", &[rejected], vec![logits.last_dim()], ACTIVATION);
        dsl::output_port("next_tokens", vec![next_tokens]);
    }

    /// 第一遍在目标模型的全部行上，之后每个 draft 位置一遍，只算每个请求的末尾一行。同构的后几遍编译时折成一份。
    fn draft(&self, streams: Tensor) {
        let first_pass = self.layers.len();
        let streams = dsl::in_layer(first_pass, || self.mtp_pass(streams, self.draft_tokens + 1, &self.demand.mtp));
        let mut streams = dsl::on_batch(ENDPOINTS, || dsl::view_with_rows(streams, RowCountSource::PaddedTokens, "mtp.endpoint_streams"));
        for pass in 1..self.draft_tokens as usize {
            streams = dsl::in_layer(first_pass + pass, || dsl::on_batch(ENDPOINTS, || self.mtp_pass(streams, 1, &self.demand.mtp_recurrent)));
        }
    }

    /// 返回这一遍之后的残差流。
    fn mtp_pass(&self, streams: Tensor, query_len: u32, demand: &ExpertDemand) -> Tensor {
        let mtp = &self.mtp;
        let streams_shape = streams.shape();
        let token_ids = dsl::input_port("mtp.token_ids", vec![Extent::BatchRows(RowCountSource::PaddedTokens), Extent::Fixed(1.into())], DType::Fp32, false);
        let embedded = op::embedding_row_gather("mtp.token_embedding", token_ids, &self.embedding);
        let embedded = op::rms_norm("mtp.embedding_norm", embedded, mtp.embedding_norm, None);
        let embedded = op::gemm("mtp.embedding_proj", embedded, mtp.embedding_proj.transposed(), GemmOutput::New);
        let normed = op::rms_norm("mtp.streams_norm", streams, mtp.streams_norm, None);
        // 每路各过一次同一个投影。
        let per_stream = op::reshape("mtp.per_stream", normed, vec![Extent::BatchRows(STREAM_ROWS), Extent::Fixed(self.hidden.clone())]);
        let projected = op::gemm("mtp.streams_proj", per_stream, mtp.streams_proj.transposed(), GemmOutput::New);
        let streams = op::reshape("mtp.streams", projected, streams_shape);
        // embedding 以系数 1 加进每一路。
        let residual = ResidualStreams { streams, pending: Some(PendingCombine { sublayer_output: embedded, injection: None }) };
        let residual = mtp.attention_input.around(residual, |input| mtp.attention.forward(input, query_len));
        let residual = mtp.mlp_input.around(residual, |input| mtp.moe.forward(input, demand));
        let logits = self.lm_head("mtp.head", mtp.final_mixer.merge(residual), RowCountSource::Requests);
        self.greedy_reduce("mtp.head", logits);
        residual.streams
    }

    /// 引擎搬到 GPU 上的下标：每请求一行 block table 和 4 个 int64（token、位置、序列长、query 起点）；每 token 一个 slot 和一个稀疏
    /// attention 的工作项；每请求一对递推状态的下标。
    fn prepare_next_step(&self) {
        let request_bytes = self.max_model_len.div_ceil(self.kv_block_size) * INT32_BYTES + 4 * INT64_BYTES;
        for (name, rows, read_bytes, written_bytes) in [
            ("prep.input", RowCountSource::Requests, request_bytes, request_bytes),
            ("prep.qsa_metadata", RowCountSource::Tokens, INT64_BYTES, 2 * INT64_BYTES),
            ("prep.state_align_precopy", RowCountSource::Requests, 2 * INT32_BYTES, 2 * INT32_BYTES),
        ] {
            op::elementwise_with_bytes(name, &[], rows, read_bytes.into(), written_bytes.into(), (written_bytes / INT32_BYTES).into(), DType::Fp32);
        }
    }
}

pub struct UnisonQwen4ExpModel {
    name: String,
    forward: CompiledProgram,
    rules: BatchRules,
    kv_cache_layout: KvCacheLayout,
}

pub fn build(name: String, model: &Qwen4ExpModelCfg, parallel: &Qwen4ExpVllmParallel, demand: &Qwen4ExpDemand, bridge: &PerfApiBridge) -> Result<UnisonQwen4ExpModel, BuildError> {
    let refused = |reason: String| BuildError::FitFailed { kind: MODEL_KIND, reason };
    if parallel.draft_tokens == 0 {
        return Err(refused("an MTP deployment drafts at least one token".into()));
    }
    if model.mtp_layers != 1 {
        return Err(refused(format!("{} MTP layers; the modeled drafter cycles one", model.mtp_layers)));
    }
    let (kv_cache_layout, kv_block_size) = kv_cache_layout(model, parallel);
    let recording = dsl::record(&parallel.gpu_name, || {
        dsl::provide_row_counts(super::batch::PROVIDED_ROW_COUNTS);
        super::batch::SHORT_CONV_CLASSES.iter().for_each(|class| dsl::provide_row_counts(&[class.requests(), class.tokens_per_request()]));
        Qwen4Exp::new(model, parallel, demand, kv_block_size).forward();
    });
    let forward = CompiledProgram::build(&recording, "forward", &name, LayerFolding::AllIdentical, &backend_defaults(model, parallel), bridge)?;
    let rules = BatchRules {
        draft_tokens: parallel.draft_tokens,
        max_model_len: parallel.max_model_len,
        capture_sizes: sorted_capture_sizes(&parallel.cudagraph_capture_sizes),
        stream_count: model.hc_count,
        fused_verify_supported: supports_fused_verify(model, parallel.draft_tokens + 1),
    };
    Ok(UnisonQwen4ExpModel { name, forward, rules, kv_cache_layout })
}

impl UnisonQwen4ExpModel {
    pub fn forward_program(&self) -> &CompiledProgram {
        &self.forward
    }

    fn valid_batch(&self, input: &SpeculativeArchInput) -> IterationBatch {
        self.rules.iteration_batch(input).unwrap_or_else(|reason| panic!("{}: {reason}", self.name))
    }

    #[cfg(test)]
    pub(super) fn batch_rules(&self) -> &BatchRules {
        &self.rules
    }
}

impl SpeculativeUnifiedModel for UnisonQwen4ExpModel {
    fn check_input(&self, batch: &SpeculativeArchInput) -> Result<(), String> {
        self.rules.iteration_batch(batch).map(drop)
    }

    fn eval_speculative_iter(&self, batch: &SpeculativeArchInput, slots: &mut Vec<LeafMetrics>, scratch: &mut Vec<LeafMetrics>) -> LeafMetrics {
        self.forward.eval(&self.valid_batch(batch), slots, scratch)
    }

    fn eval_speculative_iter_with_inputs(&self, batch: &SpeculativeArchInput, slots: &mut Vec<LeafMetrics>, scratch: &mut Vec<LeafMetrics>,
        inputs: &mut Vec<SlotInput>) -> LeafMetrics {
        self.forward.eval_with_inputs(&self.valid_batch(batch), slots, scratch, inputs)
    }

    fn cost_log_manifest(&self) -> CostManifest {
        self.forward.manifest()
    }

    fn kv_cache_layout(&self) -> KvCacheLayout {
        self.kv_cache_layout.clone()
    }

    fn max_model_len(&self) -> u32 {
        self.rules.max_model_len
    }

    fn gpus_per_replica(&self) -> u16 {
        1
    }
}
