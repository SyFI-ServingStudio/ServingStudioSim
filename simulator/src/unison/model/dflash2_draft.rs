//! DFlash2 块并行 proposer（`arch/glm53_vllm_nvfp4_dsa_moe_dflash2.rs` 的 `Dflash2DraftStage`）的 DSL 版本，一个 TP rank 的视角。
//!
//! 一次前向算完整块：每个请求 1 个 bonus 位置加 draft_tokens 个待填位置，一起对自己的上下文做非因果 attention。三段：
//! - context KV：target 这一迭代的全部行，取几层的 hidden 投影成每个 draft 层的 key / value 写进 draft cache；
//! - num_draft_layers 个相同的层，在每请求 draft_tokens + 1 行上跑；
//! - selector：在 draft 位置上选候选，算相邻位置候选之间的转移分数。
//!
//! 三段的行数不同，由部署在每个 rank 的批次里给三个 named batch（[`draft_batches`]）。
//!
//! draft 按 TP 切头数、FFN 宽度和词表，两个子层末尾各一次 all-reduce；TP 1 时没有。target 按 DP 切时各 rank 同时跑自己的整个 draft，
//! 这一段的墙钟是最慢的 rank，所以一个 `per_rank` 区域盖住全部层；TP 时各 rank 完全相同，只录一份。draft 有几个 kind 用的 backend 与
//! target 不同，部署表里按 draft 的调用名给（[`Dflash2Draft::add_backends`]）。

pub mod checkpoint;

use crate::contract::SpeculativeArchGroupInput;
use crate::timing::bridge::DType;
use crate::timing::kernels::{
    FlashinferAttnRectSpec, GroupedConvResidualRmsNormSpec, KvCacheAppendSpec, LayeredKvNormRopeCacheWriteSpec, LogitsTopkSpec,
    QkNormRopeFp8KvWriteSpec,
};
use crate::timing::{BackendDefaults, Dim};
use crate::unison::batch::{BatchPredicate, IterationBatch, RowCountSource};
use crate::unison::dsl::{self, Approximation, Extent, Tensor};
use crate::unison::op::block_sparse_attention::qk_norm_rope_fp8_kv_write;
use crate::unison::op::{self, AttentionHeads, CommunicationGroup, BlockGroupedConv, BlockQueryKv, Candidate, GemmOutput, PagedKvCache, VarlenAttentionHeads};
use crate::unison::model::dflash2_draft::checkpoint::Dflash2Checkpoint;

const DTYPE: DType = DType::Bf16;
/// 融合的 KV 写入 kernel 按多大的页测的（逐层写入按 cache 的块大小）。
const FUSED_WRITE_PAGE_TOKENS: u32 = 16;

/// target 这一迭代的全部行。
const CONTEXT_BATCH: &str = "draft_context";
/// 每个请求 draft_tokens + 1 行 query；请求就是这一迭代的全部请求，上下文取它们末尾的长度。
const QUERY_BATCH: &str = "draft_query";
/// 每个请求 draft_tokens 行。
const SELECTOR_BATCH: &str = "draft_selector";

/// 给一个 rank 的批次加上 draft 三段用的 named batch。
pub fn draft_batches(rank_batch: IterationBatch, group: &SpeculativeArchGroupInput, draft_tokens: u32) -> IterationBatch {
    let scheduled = IterationBatch::from_speculative_group(group);
    let with_rows = |rows: u32| IterationBatch { token_count: rows, padded_token_count: rows, ..scheduled.clone() };
    let request_count = scheduled.request_count;
    rank_batch
        .with_named_batch(CONTEXT_BATCH, with_rows(scheduled.token_count))
        .with_named_batch(QUERY_BATCH, with_rows(request_count * (draft_tokens + 1)))
        .with_named_batch(SELECTOR_BATCH, with_rows(request_count * draft_tokens))
}

struct DraftLayer {
    input_norm: Tensor,
    attn_conv_projection: Tensor,
    qkv_proj: Tensor,
    q_norm: Tensor,
    k_norm: Tensor,
    o_proj: Tensor,
    post_attn_norm: Tensor,
    mlp_conv_projection: Tensor,
    gate_up_proj: Tensor,
    down_proj: Tensor,
    intermediate: Dim,
}

pub struct Dflash2Draft {
    aux_hidden_fc: Tensor,
    hidden_norm: Tensor,
    fused_kv_proj: Tensor,
    /// 各层的 k norm 权重 [层数, head_dim]。
    context_k_norm: Tensor,
    layers: Vec<DraftLayer>,
    /// 最后一层 MLP 之后的归一化。只有卷积收尾融合了归一化的部署计价它（同原 arch）。
    output_norm: Tensor,
    lm_head: Tensor,
    hidden_projection: Tensor,
    tensor_parallel: CommunicationGroup,
    num_aux_layers: u32,
    hidden: Dim,
    heads: AttentionHeads,
    cache: PagedKvCache,
    conv: BlockGroupedConv,
    selector_rank: u32,
    selector_top_k: u32,
    sliding_window: u32,
    chain: Dflash2DraftChain,
}

impl Dflash2Draft {
    /// tensor_parallel 是切这个 draft 的 rank 组；rank_count 为 1 时不切。
    pub fn new(checkpoint: &Dflash2Checkpoint, tensor_parallel: CommunicationGroup, draft_tokens: u32, sliding_window: u32, chain: &Dflash2DraftChain) -> Self {
        let hidden = Dim::param("dflash2_hidden", checkpoint.hidden_dim);
        let per_rank = |name: &'static str, value: u32| Dim::param(name, value) / Dim::param("draft_tp", tensor_parallel.rank_count);
        let heads = AttentionHeads {
            query_heads: per_rank("dflash2_qo_heads", checkpoint.num_qo_heads),
            kv_heads: per_rank("dflash2_kv_heads", checkpoint.num_kv_heads),
            head_dim: Dim::param("dflash2_head_dim", checkpoint.head_dim),
        };
        let intermediate = per_rank("dflash2_intermediate", checkpoint.intermediate_dim);
        let vocab = per_rank("dflash2_vocab", checkpoint.vocab_size);
        let (query_width, kv_width) = (heads.query_heads.clone() * heads.head_dim.clone(), heads.kv_heads.clone() * heads.head_dim.clone());
        // 每组通道每个抽头一个系数，准备和收尾两次卷积各一套。
        let conv_coefficients = Dim::lit(2 * checkpoint.conv_taps * (checkpoint.hidden_dim / checkpoint.conv_group_size));
        let weight = |name: &str, shape: Vec<Dim>| dsl::parameter(&format!("dflash2.{name}.weight"), shape, DTYPE);
        Dflash2Draft {
            aux_hidden_fc: weight("aux_hidden_fc", vec![hidden.clone(), checkpoint.num_aux_layers * hidden.clone()]),
            hidden_norm: weight("hidden_norm", vec![hidden.clone()]),
            fused_kv_proj: weight("fused_kv_proj", vec![2 * checkpoint.num_draft_layers * kv_width.clone(), hidden.clone()]),
            context_k_norm: weight("context_k_norm", vec![Dim::lit(checkpoint.num_draft_layers), heads.head_dim.clone()]),
            layers: (0..checkpoint.num_draft_layers).map(|layer| {
                let weight = |name: &str, shape: Vec<Dim>| weight(&format!("layers.{layer}.{name}"), shape);
                DraftLayer {
                    input_norm: weight("input_norm", vec![hidden.clone()]),
                    attn_conv_projection: weight("attn_conv_projection", vec![conv_coefficients.clone(), hidden.clone()]),
                    qkv_proj: weight("qkv_proj", vec![query_width.clone() + 2 * kv_width.clone(), hidden.clone()]),
                    q_norm: weight("q_norm", vec![heads.head_dim.clone()]),
                    k_norm: weight("k_norm", vec![heads.head_dim.clone()]),
                    o_proj: weight("o_proj", vec![hidden.clone(), query_width.clone()]),
                    post_attn_norm: weight("post_attn_norm", vec![hidden.clone()]),
                    mlp_conv_projection: weight("mlp_conv_projection", vec![conv_coefficients.clone(), hidden.clone()]),
                    gate_up_proj: weight("gate_up_proj", vec![2 * intermediate.clone(), hidden.clone()]),
                    down_proj: weight("down_proj", vec![hidden.clone(), intermediate.clone()]),
                    intermediate: intermediate.clone(),
                }
            }).collect(),
            output_norm: weight("output_norm", vec![hidden.clone()]),
            lm_head: weight("lm_head", vec![vocab, hidden.clone()]),
            hidden_projection: weight("selector.hidden_projection", vec![Dim::lit(checkpoint.selector_rank), hidden.clone()]),
            tensor_parallel,
            num_aux_layers: checkpoint.num_aux_layers,
            hidden,
            cache: PagedKvCache { dtype: DType::Fp8E4m3, block_size: 64, layout: "NHD".into(), scale_granularity: "tensor".into() },
            heads,
            conv: BlockGroupedConv { group_size: checkpoint.conv_group_size, taps: checkpoint.conv_taps, block_len: draft_tokens + 1 },
            selector_rank: checkpoint.selector_rank,
            selector_top_k: checkpoint.selector_top_k,
            sliding_window,
            chain: chain.clone(),
        }
    }

    /// 一个请求的一个 token 在 draft cache 里的字节（全部层的 key 和 value，全部 TP rank 合计）。
    pub fn kv_bytes_per_token(&self) -> u64 {
        u64::from(self.tensor_parallel.rank_count * self.num_layers() * 2 * self.heads.kv_heads.get() * self.heads.head_dim.get() * self.cache.dtype.size_bytes())
    }

    pub fn kv_dtype(&self) -> DType {
        self.cache.dtype
    }

    fn num_layers(&self) -> u32 {
        self.layers.len() as u32
    }

    /// 往部署的表里加 draft 的 backend。gemm 和 RMSNorm 与 target 同 kind、不同 backend，所以按调用名；其余是 draft 独有的 kind。
    pub fn add_backends(chain: &Dflash2DraftChain, backends: BackendDefaults) -> BackendDefaults {
        let gemms = ["aux_hidden_fc", "fused_kv_proj", "attn_conv_projection", "qkv_proj", "o_proj", "mlp_conv_projection", "gate_up_proj", "down_proj", "lm_head",
            "hidden_projection", "edge_scores"];
        // 融合了的归一化不单独录，也就没有条目。
        let mut norms = vec!["hidden_norm"];
        if !chain.context_kv_store {
            norms.push("grouped_k_norm");
        }
        if !chain.qk_norm_rope_kv_write {
            norms.extend(["q_norm", "k_norm"]);
        }
        let residual_norms: &[&str] = if chain.conv_residual_norm { &[] } else { &["input_add_rms_norm", "post_attn_add_rms_norm"] };
        let backends = residual_norms.iter().fold(backends, |backends, name| backends.call(&format!("dflash2.{name}"), &["vllm_cuda"]));
        let backends = gemms.iter().fold(backends, |backends, name| backends.call(&format!("dflash2.{name}"), &["torch_linear"]));
        norms.iter().fold(backends, |backends, name| backends.call(&format!("dflash2.{name}"), &["flashinfer"]))
            .kind::<KvCacheAppendSpec>(&["vllm_cuda"])
            .kind::<LayeredKvNormRopeCacheWriteSpec>(&["vllm_triton"])
            .kind::<QkNormRopeFp8KvWriteSpec>(&["triton"])
            .kind::<GroupedConvResidualRmsNormSpec>(&["vllm_triton"])
            .kind::<FlashinferAttnRectSpec>(&chain.attention.backends())
            .kind::<LogitsTopkSpec>(&["flashinfer", "torch"])
    }

    /// 一个 rank 的整个 draft（DP 时在 `dsl::per_rank_with_local_batch` 里调用）。target_hidden 是 target 这一迭代的激活：draft 读它
    /// 几个中间层的 hidden，这里只表示依赖（存下那几层不单独发射 kernel）。没有请求的 rank 全部写零。
    /// 返回各候选之间的转移分数。
    pub fn forward(&self, target_hidden: Tensor) -> Tensor {
        let has_rows = BatchPredicate::row_count_at_most(RowCountSource::Tokens, 0).negated();
        let rows = |width: Dim| vec![Extent::BatchRows(RowCountSource::Tokens), Extent::Fixed(width)];
        let aux_hidden = dsl::on_batch(CONTEXT_BATCH, || {
            let aux_hidden = op::approximate_view("dflash2.aux_hidden", target_hidden, rows(self.num_aux_layers * self.hidden.clone()), DTYPE,
                Approximation::Undefined("the draft reads the hidden states of several target layers side by side; only the dependency on the target is recorded"));
            dsl::when(&has_rows, || self.write_context_kv(aux_hidden));
            aux_hidden
        });
        // 块的输入：bonus token 和 mask 的 embedding，不单独计价（同原 arch）。
        let hidden = dsl::on_batch(QUERY_BATCH, || {
            let hidden = op::approximate_view("dflash2.query_embedding", aux_hidden, rows(self.hidden.clone()), DTYPE,
                Approximation::Undefined("the block starts from the embeddings of the bonus token and the mask tokens; that lookup is not recorded"));
            dsl::when(&has_rows, || (0..self.layers.len()).fold(hidden, |hidden, index| dsl::in_layer(index, || self.draft_layer(index, hidden))))
        });
        // 每个块少一行：只有要猜的位置选候选。
        dsl::on_batch(SELECTOR_BATCH, || {
            let selected = dsl::view_with_rows(hidden, RowCountSource::Tokens, "dflash2.selected_rows");
            dsl::when(&has_rows, || self.select_candidates(selected))
        })
    }

    fn write_context_kv(&self, aux_hidden: Tensor) {
        let hidden = op::gemm("dflash2.aux_hidden_fc", aux_hidden, self.aux_hidden_fc.transposed(), GemmOutput::New);
        let hidden = op::rms_norm("dflash2.hidden_norm", hidden, self.hidden_norm, None);
        // 一次 gemm 算出全部层的 key 和 value。
        let key_value = op::gemm("dflash2.fused_kv_proj", hidden, self.fused_kv_proj.transposed(), GemmOutput::New);
        if self.chain.context_kv_store {
            return op::layered_kv_norm_rope_cache_write("dflash2.layered_store", key_value, self.context_k_norm, self.num_layers(), &self.heads, self.cache.dtype, FUSED_WRITE_PAGE_TOKENS);
        }
        let layer_kv_width = self.heads.kv_heads.clone() * self.heads.head_dim.clone();
        let kv_width = self.num_layers() * layer_kv_width.clone();
        let layer_major = op::elementwise("dflash2.layer_major_transpose", &[key_value], vec![key_value.last_dim()], DTYPE);
        let value_parts: Vec<String> = (0..self.layers.len()).map(|layer| format!("value{layer}")).collect();
        let parts: Vec<(&str, Dim)> = [("key", kv_width.clone())].into_iter().chain(value_parts.iter().map(|part| (part.as_str(), layer_kv_width.clone()))).collect();
        dsl::define_parts(layer_major, &parts);
        let key = op::per_head_rms_norm("dflash2.grouped_k_norm", dsl::part(layer_major, "key"), self.context_k_norm);
        // RoPE：读自己和同样大小的 cos/sin、写回自己；profile 的一行是一层的 key。
        let layer_key_bytes = layer_kv_width.get() * DTYPE.size_bytes();
        let key = op::elementwise_in_units("dflash2.fused_rope", &[key, key], vec![kv_width], DTYPE, (2 * layer_key_bytes, layer_key_bytes));
        let key_parts: Vec<String> = (0..self.layers.len()).map(|layer| format!("key{layer}")).collect();
        dsl::define_parts(key, &key_parts.iter().map(|part| (part.as_str(), layer_kv_width.clone())).collect::<Vec<_>>());
        for (index, (key_part, value_part)) in key_parts.iter().zip(&value_parts).enumerate() {
            dsl::in_layer(index, || self.append_kv("dflash2.context_kv_append", dsl::part(key, key_part), dsl::part(layer_major, value_part)));
        }
    }

    fn append_kv(&self, name: &str, key: Tensor, value: Tensor) {
        let AttentionHeads { query_heads, kv_heads, head_dim } = self.heads.clone();
        op::kv_cache_append(name, key, value, &VarlenAttentionHeads { query_heads, kv_heads, value_head_dim: head_dim.clone(), head_dim }, &self.cache);
    }

    fn draft_layer(&self, index: usize, residual: Tensor) -> Tensor {
        let layer = &self.layers[index];
        let kv_width = self.heads.kv_heads.clone() * self.heads.head_dim.clone();
        let query_width = self.heads.query_heads.clone() * self.heads.head_dim.clone();
        // 上一层 MLP 的卷积收尾融合了残差 norm 时，这里就不再单独发射。
        let normed = if self.chain.conv_residual_norm { residual } else { op::residual_rms_norm("dflash2.input_add_rms_norm", residual, residual, layer.input_norm) };

        // attention 子层，两头各一次分组卷积；卷积系数由 projection 从输入算出。
        let coefficients = op::gemm("dflash2.attn_conv_projection", normed, layer.attn_conv_projection.transposed(), GemmOutput::New);
        let mixed = self.grouped_conv("attn_conv_prepare", normed);
        let qkv = op::gemm("dflash2.qkv_proj", mixed, layer.qkv_proj.transposed(), GemmOutput::New);
        dsl::define_parts(qkv, &[("query", query_width.clone()), ("key", kv_width.clone()), ("value", kv_width.clone())]);
        let attention_dtype = self.chain.attention.dtype();
        let query = if self.chain.qk_norm_rope_kv_write {
            qk_norm_rope_fp8_kv_write("dflash2.qk_norm_rope_kv_write", qkv, layer.q_norm, layer.k_norm, &self.heads, FUSED_WRITE_PAGE_TOKENS)
        } else {
            let query = op::per_head_rms_norm("dflash2.q_norm", dsl::part(qkv, "query"), layer.q_norm);
            let key = op::per_head_rms_norm("dflash2.k_norm", dsl::part(qkv, "key"), layer.k_norm);
            // 每行读 query、key 和同样宽的 cos / sin。
            let rotated = op::elementwise("dflash2.rope", &[query, key, query, key], vec![query_width.clone() + kv_width.clone()], DTYPE);
            dsl::define_parts(rotated, &[("query", query_width), ("key", kv_width)]);
            // 每个块把自己的 key / value 也写进 cache，attention 从 cache 里读。
            self.append_kv("dflash2.query_kv_append", dsl::part(rotated, "key"), dsl::part(qkv, "value"));
            // FA4 读 fp8 的 query；那次量化原 arch 不计价。
            op::approximate_dtype("dflash2.attention_query", dsl::part(rotated, "query"), attention_dtype, Approximation::PriceOnly("the quantization of the query is not priced"))
        };
        let attended = self.block_attention(query);
        let output = self.reduce("attn_all_reduce", op::gemm("dflash2.o_proj", attended, layer.o_proj.transposed(), GemmOutput::New));
        let normed = self.conv_finish("attn_conv_finish", output, coefficients, residual, layer.post_attn_norm, Some("post_attn_add_rms_norm"));

        // MLP 子层，同样两头各一次卷积。
        let coefficients = op::gemm("dflash2.mlp_conv_projection", normed, layer.mlp_conv_projection.transposed(), GemmOutput::New);
        let mixed = self.grouped_conv("mlp_conv_prepare", normed);
        let gate_up = op::gemm("dflash2.gate_up_proj", mixed, layer.gate_up_proj.transposed(), GemmOutput::New);
        let activated = op::swiglu("dflash2.silu_and_mul", gate_up, layer.intermediate.clone());
        let output = self.reduce("ffn_all_reduce", op::gemm("dflash2.down_proj", activated, layer.down_proj.transposed(), GemmOutput::New));
        let next_input_norm = self.layers.get(index + 1).map_or(self.output_norm, |next| next.input_norm);
        self.conv_finish("mlp_conv_finish", output, coefficients, residual, next_input_norm, None)
    }

    fn reduce(&self, name: &str, partial: Tensor) -> Tensor {
        if self.tensor_parallel.rank_count == 1 { partial } else { op::all_reduce(&format!("dflash2.{name}"), partial, self.tensor_parallel) }
    }

    /// 块内的分组卷积按字节占位：每行读 taps 行、写一行。系数很窄，不计。
    fn grouped_conv(&self, name: &str, input: Tensor) -> Tensor {
        op::elementwise(&format!("dflash2.{name}"), &vec![input; self.conv.taps as usize], vec![self.hidden.clone()], DTYPE)
    }

    /// 子层输出的卷积收尾，加进残差后用 norm_weight 归一化。不融合时归一化是 separate_norm 那次发射；None：在下一层开头做
    /// （`input_add_rms_norm`）。
    fn conv_finish(&self, name: &str, output: Tensor, coefficients: Tensor, residual: Tensor, norm_weight: Tensor, separate_norm: Option<&str>) -> Tensor {
        if self.chain.conv_residual_norm {
            return op::grouped_conv_residual_rms_norm(&format!("dflash2.{name}_residual_norm"), output, coefficients, residual, norm_weight, self.conv);
        }
        let output = self.grouped_conv(name, output);
        separate_norm.map_or(output, |norm_name| op::residual_rms_norm(&format!("dflash2.{norm_name}"), output, residual, norm_weight))
    }

    /// 整个批次一次发射。引擎对请求多的批次换一个 backend 时，两个各占一个 slot，按请求数二选一。
    fn block_attention(&self, query: Tensor) -> Tensor {
        let attention = |name: &str| op::sliding_window_block_attention(name, &[query], &self.heads, self.chain.attention.dtype(), DTYPE,
            self.conv.block_len, self.sliding_window, BlockQueryKv::ContextPerRequest);
        let Some((min_requests, large_backends)) = self.chain.attention.large_batch() else { return attention("dflash2.attention") };
        let small = BatchPredicate::row_count_at_most(RowCountSource::Requests, min_requests - 1);
        op::fastest("dflash2.attention_by_batch", vec![
            Candidate::new(|| vec![attention("dflash2.attention")]).only_if(small.clone()),
            Candidate::new(|| vec![attention("dflash2.attention_large_batch")]).only_if(small.negated())
                .with_backends(BackendDefaults::new().kind::<FlashinferAttnRectSpec>(&large_backends)),
        ])[0]
    }

    fn select_candidates(&self, hidden: Tensor) -> Tensor {
        let (top_k, rank) = (self.selector_top_k, self.selector_rank);
        let logits = op::gemm("dflash2.lm_head", hidden, self.lm_head.transposed(), GemmOutput::New);
        let topk = |name: &str| {
            let (values, ids) = op::logits_topk(name, logits, top_k);
            vec![values, ids]
        };
        let candidates = match self.chain.topk.small_rows() {
            None => topk("dflash2.candidate_topk"),
            // 行数少时引擎用另一个 kernel。
            Some((max_rows, small_backends)) => {
                let small = BatchPredicate::row_count_at_most(RowCountSource::Tokens, max_rows);
                op::fastest("dflash2.candidate_topk_by_rows", vec![
                    Candidate::new(|| topk("dflash2.candidate_topk")).only_if(small.clone().negated()),
                    Candidate::new(|| topk("dflash2.candidate_topk_small_rows")).only_if(small)
                        .with_backends(BackendDefaults::new().kind::<LogitsTopkSpec>(&small_backends)),
                ])
            }
        };
        // 每个 rank 只在自己那段词表里选；各 rank 的候选收到一起（那次 all-gather 原 arch 不计）再选一次。
        let candidate_ids = if self.tensor_parallel.rank_count == 1 { candidates[1] } else {
            let gathered = op::approximate_view("dflash2.gathered_candidates", candidates[0],
                vec![dsl::tensor_info(candidates[0]).shape[0].clone(), Extent::Fixed(Dim::lit(top_k * self.tensor_parallel.rank_count))], DTYPE,
                Approximation::Undefined("the all-gather of every rank's candidates, scores and ids, is not recorded"));
            op::logits_topk("dflash2.candidate_topk_merge", gathered, top_k).1
        };
        let projected = op::gemm("dflash2.hidden_projection", hidden, self.hidden_projection.transposed(), GemmOutput::New);
        // 每个候选取前驱、后继两行码本，每行 rank 宽。读写的字节数相同。
        let codebook_row = Dim::lit(2 * top_k * rank);
        let row_bytes = codebook_row.clone() * DTYPE.size_bytes();
        let gathered = op::elementwise_with_bytes("dflash2.codebook_gather", &[candidate_ids], projected.shape()[0].row_count_source(), row_bytes.clone(), row_bytes, codebook_row, DTYPE);
        op::pairwise_candidate_scores("dflash2.edge_scores", gathered, projected, top_k, rank)
    }
}

/// The DFlash2 draft attention leaf (`draft_attention`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DraftAttention {
    /// FlashInfer `fa2` ragged rect at bf16 query and KV: the only rect
    /// backend measured on B200 before the FA4 runner; it reads twice the
    /// engine's KV bytes.
    #[default]
    Fa2Bf16,
    /// vLLM's FA4 over the fp8 paged cache with `num_splits = 32`, the FULL
    /// CUDA graph's default (`max_num_splits`): the engine's call. Forward plus
    /// the split combine.
    Fa4Fp8Split32,
    /// `num_splits = 1` (one forward launch) when a launch carries at least
    /// [`NOSPLIT_MIN_REQUESTS`] requests, where it is bit-identical to 32
    /// splits; 32 splits below.
    Fa4Fp8NosplitFrom16,
}

/// Requests per launch from which `fa4_fp8_nosplit_from16` drops the splits.
pub const NOSPLIT_MIN_REQUESTS: u32 = 16;

/// The `draft_attention` choices the launcher schema advertises.
pub const DRAFT_ATTENTIONS: [&str; 3] = ["fa2_bf16", "fa4_fp8_split32", "fa4_fp8_nosplit_from16"];

impl DraftAttention {
    pub fn backends(self) -> Vec<&'static str> {
        vec![match self {
            Self::Fa2Bf16 => "fa2",
            Self::Fa4Fp8Split32 | Self::Fa4Fp8NosplitFrom16 => "vllm_fa4_split32",
        }]
    }

    /// `Some((min_requests, backends))`: launches of at least `min_requests`
    /// requests run these backends instead of [`Self::backends`].
    pub fn large_batch(self) -> Option<(u32, Vec<&'static str>)> {
        match self {
            Self::Fa4Fp8NosplitFrom16 => Some((NOSPLIT_MIN_REQUESTS, vec!["vllm_fa4_nosplit"])),
            _ => None,
        }
    }

    pub fn dtype(self) -> DType {
        match self {
            Self::Fa2Bf16 => DType::Bf16,
            Self::Fa4Fp8Split32 | Self::Fa4Fp8NosplitFrom16 => DType::Fp8E4m3,
        }
    }
}

/// The DFlash2 draft vocabulary top-k (`draft_topk`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DraftTopk {
    /// FlashInfer's deterministic radix top-k (the engine's).
    #[default]
    Flashinfer,
    /// Exact threshold top-k (slice maxima, a per-row threshold, an exact
    /// select over the candidates at or above it) up to
    /// [`THRESHOLD_MAX_ROWS`] rows per launch, where it reproduces FlashInfer's
    /// tie order; FlashInfer above.
    ThresholdSmallRows,
}

/// Rows per launch up to which the threshold top-k reproduces FlashInfer's
/// deterministic tie order (job 22385: ids identical at 512-576 rows, 31% at
/// 640 and 768, where FlashInfer takes another path).
pub const THRESHOLD_MAX_ROWS: u32 = 560;

/// The `draft_topk` choices the launcher schema advertises.
pub const DRAFT_TOPKS: [&str; 2] = ["flashinfer", "threshold_small_rows"];

impl DraftTopk {
    /// `small_rows` of the selector config: launches of at most `max_rows`
    /// rows run these backends instead of FlashInfer's.
    pub fn small_rows(self) -> Option<(u32, Vec<&'static str>)> {
        match self {
            Self::Flashinfer => None,
            Self::ThresholdSmallRows => Some((THRESHOLD_MAX_ROWS, vec!["triton_threshold"])),
        }
    }
}

/// The DFlash2 draft-chain options (all off by default).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Dflash2DraftChain {
    pub attention: DraftAttention,
    pub topk: DraftTopk,
    /// `draft_context_kv_store`: one launch normalizes, rotates and writes
    /// every draft layer's context K/V.
    pub context_kv_store: bool,
    /// `draft_qk_norm_rope_kv_write`: one launch for q/k norm, RoPE, the fp8
    /// query quant and the block's K/V write.
    pub qk_norm_rope_kv_write: bool,
    /// `draft_conv_residual_norm`: each conv finish fused with the residual
    /// RMSNorm after it.
    pub conv_residual_norm: bool,
}

impl Dflash2DraftChain {
    /// Fail on a combination no engine runs.
    pub fn validate(&self) -> anyhow::Result<()> {
        anyhow::ensure!(
            !self.qk_norm_rope_kv_write || self.attention != DraftAttention::Fa2Bf16,
            "draft_qk_norm_rope_kv_write emits an fp8 query and fp8 K/V for the FA4 call; \
             it needs an fa4_fp8_* draft_attention, not fa2_bf16"
        );
        Ok(())
    }
}
