//! DFlash2 draft decoder layer — the decode-shaped half of a draft call.
//!
//! Split into two rank-local sections because the architecture owns the two
//! tensor-parallel collectives inside a layer: one after `o_proj`, one after
//! the FFN's down projection.
//!
//! What makes this layer unlike the GLM-5.2 MTP layer it replaces:
//!
//! - **The whole draft runs once, not `draft_tokens` times.** DFlash drafts in
//!   parallel, so a request submits `1 + num_speculative_tokens` query rows
//!   (one bonus token plus the mask tokens) in a single forward pass. There is
//!   no recurrence and therefore no folded recurrent pass.
//! - **Attention is non-causal.** Every query row in the block attends the whole
//!   context, so the shape is a rectangle `(q_len, kv_len)` rather than a causal
//!   prefix/append split — which is exactly what `flashinfer_attn_rect` is
//!   parametrized by.
//! - **Four grouped convolutions per layer.** `attention_conv` and `mlp_conv`
//!   each wrap their section with a `prepare` (projection + convolution) and a
//!   `finish` (convolution reusing the prepared coefficients).
//!
//! Measured against `logs/20260920_0_glm53_dflash2_phase0` (B200, tp=4): the
//! grouped convolutions are **not** fused by inductor — they run as plain ATen
//! binary element-wise kernels, three of which together are 22% of the `draft`
//! phase across 97 launches per iteration. Pricing them with the `elementwise`
//! leaf is therefore the faithful identity, not an approximation: the trap
//! `vllm_mla_rope` documents (an inductor fusion that rewrites a whole tensor to
//! change a slice of it) is a different situation.
//!
//! Over the 296 pure-decode iterations of the Phase 0 capture, the draft phase
//! is 1.675 ms of a 22.296 ms decode iteration (7.5%), and attention within it
//! is 0.131 ms — 0.59% of the iteration, over six launches.
//!
//! # The attention leaf is measured in bf16, not fp8
//!
//! The engine attends **fp8** KV with an fp8 query. No `flashinfer_attn_rect`
//! backend can measure that on B200 today: `fa2` has no fp8 tensor-core path,
//! `cudnn` is bf16-only, `fa3`'s ragged kernels are built for SM90 and have no
//! Blackwell image, and FlashInfer's trtllm-gen kernels are paged only. The
//! leaf is therefore measured at bf16/bf16, which reads twice the KV bytes the
//! engine does, so it **overstates** this term and errs slow rather than fast.
//!
//! The capture measures the overstatement rather than leaving it to argument:
//! `dflash2.layer.attn.attention` is 0.131 ms measured against 0.199 ms
//! simulated per decode iteration, **+52%**, or 0.069 ms — **0.31% of a decode
//! iteration**. Two things differ at once and the split between them is not
//! separable here: the dtype, and the implementation (the engine runs vLLM's
//! CuTe SM100 FlashAttention, the leaf is profiled against FlashInfer `fa2`).
//! A pure-bandwidth argument would predict +100% from the dtype alone, so the
//! implementation difference is plainly working the other way.
//!
//! This is second in line behind `selector.candidate_topk`, which overstates by
//! 0.357 ms per decode iteration — 5.2x more. It is also a different kind of
//! repair: closing it needs a Blackwell ragged fp8 rect kernel, or a CuTe SM100
//! identity, at L1. Recomposing this worklet cannot reach it.

use std::sync::Arc;

use crate::timing::bridge::DType;
use crate::timing::kernels::{
    ElementwiseKernel, ElementwiseKernelConfig, ElementwiseKernelInput, FlashinferAttnRectKernel,
    FlashinferAttnRectKernelConfig, FlashinferAttnRectKernelInput,
    GroupedConvResidualRmsNormKernel, GroupedConvResidualRmsNormKernelConfig,
    GroupedConvResidualRmsNormKernelInput, KvCacheAppendKernel, KvCacheAppendKernelConfig,
    KvCacheAppendKernelInput, QkNormRopeFp8KvWriteKernel, QkNormRopeFp8KvWriteKernelConfig,
    QkNormRopeFp8KvWriteKernelInput, ResidualRmsNormKernel, ResidualRmsNormKernelConfig,
    ResidualRmsNormKernelInput, RmsNormKernel, RmsNormKernelConfig, RmsNormKernelInput,
    SingleGemmKernel, SingleGemmKernelConfig, SingleGemmKernelInput,
};
use crate::timing::{
    BuildError, CostNode, CostTreeBuilder, Dflash2DraftAttnLog, Dim, Evaluator, LeafMetrics,
    PerfApiBridge, Probe, SlotInput,
};
use crate::unison::op::compound::Op;

use crate::unison::model::dflash2_draft::checkpoint::validate_against_checkpoints;

/// Shared identity for both halves of one draft layer.
#[derive(Clone, Debug)]
pub struct Dflash2DraftLayerLocalWorkletConfig {
    pub residual_norm_backends: Vec<&'static str>,
    pub norm_backends: Vec<&'static str>,
    pub gemm_backends: Vec<&'static str>,
    pub elementwise_backends: Vec<&'static str>,
    pub attention_backends: Vec<&'static str>,
    /// `Some((min_requests, backends))`: an attention launch carrying at least
    /// `min_requests` requests runs these backends instead (the engine picks
    /// its split count per launch); smaller launches keep
    /// `attention_backends`.
    pub attention_large_batch: Option<(u32, Vec<&'static str>)>,
    pub tp_size: u16,
    pub gpu_name: String,
    pub hidden_dim: Dim,
    pub intermediate_dim: Dim,
    pub num_qo_heads: Dim,
    pub num_kv_heads: Dim,
    pub head_dim: Dim,
    pub conv_taps: u32,
    pub conv_group_size: u32,
    pub dtype: DType,
    pub gemm_dtype: DType,
    /// Dtypes the attention leaf is *measured* at, which are not always the
    /// dtypes the engine runs. The engine attends fp8 KV with an fp8 query (the
    /// capture's server log notes the missing q scale being set from k_scale,
    /// which only matters to fp8 attention backends), but no B200 rect backend
    /// can measure that today -- see the module note. Kept as explicit fields
    /// rather than derived from the cache dtype so the substitution is visible
    /// at the call site instead of hidden in a default.
    pub attn_q_dtype: DType,
    pub attn_kv_dtype: DType,
    /// `Some`: every layer writes its own query block's K/V into the draft's
    /// paged cache (`reshape_and_cache_flash` ahead of the attention call), the
    /// same insert the context-KV section runs over the context rows. `None`
    /// leaves the insert unpriced.
    pub query_kv_append: Option<KvCacheAppendKernelConfig>,
    /// `Some((backends, page_size))`: one launch normalizes and rotates q and
    /// k, quantizes q to the attention's fp8 and writes the block's K/V into
    /// the paged cache of `page_size` tokens (`qk_norm_rope_fp8_kv_write`),
    /// replacing q_norm, k_norm, RoPE and the query-block insert. Needs fp8
    /// attention.
    pub qk_norm_rope_kv_write: Option<(Vec<&'static str>, u32)>,
    /// `Some((backends, query_block_len))`: each grouped convolution's finish
    /// half runs fused with the residual add + RMSNorm after it
    /// (`grouped_conv_residual_rms_norm`): `attn_conv_finish` with
    /// `post_attn_add_rms_norm`, and `mlp_conv_finish` with the next layer's
    /// `input_add_rms_norm`, which the attention section then drops.
    /// `query_block_len` is the bonus position plus the drafts; the fused
    /// kernel keys on it because its taps do not cross a block.
    pub conv_residual_norm: Option<(Vec<&'static str>, u32)>,
}

/// One grouped convolution's byte rates. `prepare` also runs a projection; both
/// halves run the convolution itself, which reads the block and its one-position
/// shift and writes the block back.
fn conv_elementwise(
    cfg: &Dflash2DraftLayerLocalWorkletConfig,
    width: u32,
) -> Result<ElementwiseKernelConfig, String> {
    let dtype_bytes = cfg.dtype.size_bytes();
    let input_bytes = checked_product(
        "grouped_conv.input_bytes_per_token",
        &[cfg.conv_taps, width, dtype_bytes],
    )?;
    let output_bytes =
        checked_product("grouped_conv.output_bytes_per_token", &[width, dtype_bytes])?;
    Ok(ElementwiseKernelConfig {
        backends: cfg.elementwise_backends.clone(),
        gpu_name: cfg.gpu_name.clone(),
        input_bytes_per_token: input_bytes.into(),
        output_bytes_per_token: output_bytes.into(),
    })
}

/// `kernel_projection` is a `ReplicatedLinear`: `hidden -> 2 * taps * num_groups`,
/// unsharded, one per grouped convolution pair.
fn conv_projection(
    cfg: &Dflash2DraftLayerLocalWorkletConfig,
) -> Result<SingleGemmKernelConfig, String> {
    let num_groups = cfg.hidden_dim.get() / cfg.conv_group_size;
    let n = checked_product("conv_projection.n", &[2, cfg.conv_taps, num_groups])?;
    Ok(SingleGemmKernelConfig {
        backends: cfg.gemm_backends.clone(),
        gpu_name: cfg.gpu_name.clone(),
        n: n.into(),
        k: cfg.hidden_dim.clone(),
        dtype: cfg.gemm_dtype,
    })
}

// ---------------------------------------------------------------- attention --

#[derive(Clone, Debug)]
pub struct Dflash2DraftAttnLocalWorkletResolved {
    pub raw_cfg: Dflash2DraftLayerLocalWorkletConfig,
    pub input_add_rms_norm: ResidualRmsNormKernelConfig,
    pub attn_conv_projection: SingleGemmKernelConfig,
    pub attn_conv_prepare: ElementwiseKernelConfig,
    pub qkv_proj: SingleGemmKernelConfig,
    pub q_norm: RmsNormKernelConfig,
    pub k_norm: RmsNormKernelConfig,
    pub rope: ElementwiseKernelConfig,
    pub query_kv_append: Option<KvCacheAppendKernelConfig>,
    pub qk_norm_rope_kv_write: Option<QkNormRopeFp8KvWriteKernelConfig>,
    pub attention: FlashinferAttnRectKernelConfig,
    /// `attention` at the large-batch backends, from `min_requests` requests.
    pub attention_large_batch: Option<(u32, FlashinferAttnRectKernelConfig)>,
    pub o_proj: SingleGemmKernelConfig,
}

#[derive(Clone, Debug, Default)]
pub struct Dflash2DraftAttnLocalWorkletInput {
    /// Query rows this section forwards: `requests * (1 + draft_tokens)`.
    pub query_tokens: u32,
    /// One `(q_len, kv_len)` rectangle per request. `q_len` is the whole query
    /// block, `kv_len` the context it attends — there is no causal split.
    pub rectangles: Vec<(u32, u32)>,
}

/// q/k norm, RoPE and the query-block insert: separate launches, or one.
pub enum QkPrep {
    Separate {
        q_norm: Op<RmsNormKernel>,
        k_norm: Op<RmsNormKernel>,
        rope: Op<ElementwiseKernel>,
        query_kv_append: Option<Op<KvCacheAppendKernel>>,
    },
    Fused(Op<QkNormRopeFp8KvWriteKernel>),
}

pub struct Dflash2DraftAttnLocalWorklet {
    pub name: String,
    /// `None` under `conv_residual_norm`: the previous layer's fused
    /// `mlp_conv_finish` launch already ran it.
    pub input_add_rms_norm: Option<Op<ResidualRmsNormKernel>>,
    pub attn_conv_projection: Op<SingleGemmKernel>,
    pub attn_conv_prepare: Op<ElementwiseKernel>,
    pub qkv_proj: Op<SingleGemmKernel>,
    pub qk_prep: QkPrep,
    pub attention: Op<FlashinferAttnRectKernel>,
    /// Its own slot, so the cost log shows which launches took it.
    pub attention_large_batch: Option<(u32, Op<FlashinferAttnRectKernel>)>,
    pub o_proj: Op<SingleGemmKernel>,
    resolved: Dflash2DraftAttnLocalWorkletResolved,
}

impl Dflash2DraftAttnLocalWorklet {
    pub fn resolve_config(
        cfg: &Dflash2DraftLayerLocalWorkletConfig,
    ) -> Dflash2DraftAttnLocalWorkletResolved {
        validate_config(cfg).unwrap_or_else(|reason| {
            panic!("invalid Dflash2DraftLayerLocalWorkletConfig: {reason}")
        });

        let tp = Dim::param("attn_tp", u32::from(cfg.tp_size));
        let qo_heads_per_rank = cfg.num_qo_heads.clone() / tp.clone();
        let kv_heads_per_rank = cfg.num_kv_heads.clone() / tp;
        let dtype_bytes = cfg.dtype.size_bytes();
        let q_width = checked_product(
            "qkv_proj.q_width",
            &[qo_heads_per_rank.get(), cfg.head_dim.get()],
        )
        .expect("validated DFlash2 query width must fit u32");
        let kv_width = checked_product(
            "qkv_proj.kv_width",
            &[kv_heads_per_rank.get(), cfg.head_dim.get()],
        )
        .expect("validated DFlash2 KV width must fit u32");
        let qkv_n = q_width + 2 * kv_width;
        // RoPE rotates Q and K in place and gathers one cos/sin row per token.
        let rope_width = q_width + kv_width;
        let rope_input_bytes =
            checked_product("rope.input_bytes_per_token", &[2, rope_width, dtype_bytes])
                .expect("validated DFlash2 RoPE input byte rate must fit u32");
        let rope_output_bytes =
            checked_product("rope.output_bytes_per_token", &[rope_width, dtype_bytes])
                .expect("validated DFlash2 RoPE output byte rate must fit u32");

        let attention = FlashinferAttnRectKernelConfig {
            backends: cfg.attention_backends.clone(),
            gpu_name: cfg.gpu_name.clone(),
            num_qo_heads: qo_heads_per_rank.clone(),
            num_kv_heads: kv_heads_per_rank.clone(),
            head_dim: cfg.head_dim.clone(),
            q_dtype: cfg.attn_q_dtype,
            kv_dtype: cfg.attn_kv_dtype,
            o_dtype: cfg.dtype,
        };
        Dflash2DraftAttnLocalWorkletResolved {
            input_add_rms_norm: ResidualRmsNormKernelConfig {
                backends: cfg.residual_norm_backends.clone(),
                gpu_name: cfg.gpu_name.clone(),
                hidden: cfg.hidden_dim.clone(),
                dtype: cfg.dtype,
            },
            attn_conv_projection: conv_projection(cfg)
                .expect("validated DFlash2 conv projection must fit u32"),
            attn_conv_prepare: conv_elementwise(cfg, cfg.hidden_dim.get())
                .expect("validated DFlash2 conv byte rate must fit u32"),
            qkv_proj: SingleGemmKernelConfig {
                backends: cfg.gemm_backends.clone(),
                gpu_name: cfg.gpu_name.clone(),
                n: qkv_n.into(),
                k: cfg.hidden_dim.clone(),
                dtype: cfg.gemm_dtype,
            },
            q_norm: RmsNormKernelConfig {
                backends: cfg.norm_backends.clone(),
                gpu_name: cfg.gpu_name.clone(),
                hidden: cfg.head_dim.clone(),
                dtype: cfg.dtype,
            },
            k_norm: RmsNormKernelConfig {
                backends: cfg.norm_backends.clone(),
                gpu_name: cfg.gpu_name.clone(),
                hidden: cfg.head_dim.clone(),
                dtype: cfg.dtype,
            },
            rope: ElementwiseKernelConfig {
                backends: cfg.elementwise_backends.clone(),
                gpu_name: cfg.gpu_name.clone(),
                input_bytes_per_token: rope_input_bytes.into(),
                output_bytes_per_token: rope_output_bytes.into(),
            },
            query_kv_append: cfg.query_kv_append.clone(),
            qk_norm_rope_kv_write: cfg.qk_norm_rope_kv_write.as_ref().map(
                |(backends, page_size)| QkNormRopeFp8KvWriteKernelConfig {
                    backends: backends.clone(),
                    gpu_name: cfg.gpu_name.clone(),
                    num_qo_heads: qo_heads_per_rank.clone(),
                    num_kv_heads: kv_heads_per_rank.clone(),
                    head_dim: cfg.head_dim.clone(),
                    page_size: *page_size,
                    input_dtype: cfg.dtype,
                    kv_dtype: cfg.attn_kv_dtype,
                    rope_dim: None,
                    shared_kv: false,
                },
            ),
            attention_large_batch: cfg.attention_large_batch.as_ref().map(
                |(min_requests, backends)| {
                    let mut large = attention.clone();
                    large.backends = backends.clone();
                    (*min_requests, large)
                },
            ),
            attention,
            o_proj: SingleGemmKernelConfig {
                backends: cfg.gemm_backends.clone(),
                gpu_name: cfg.gpu_name.clone(),
                n: cfg.hidden_dim.clone(),
                k: q_width.into(),
                dtype: cfg.gemm_dtype,
            },
            raw_cfg: cfg.clone(),
        }
    }

    pub fn build(
        name: String,
        resolved: Dflash2DraftAttnLocalWorkletResolved,
        bridge: &PerfApiBridge,
    ) -> Result<Self, BuildError> {
        let qk_prep = match &resolved.qk_norm_rope_kv_write {
            Some(cfg) => QkPrep::Fused(build_atomic(
                &name,
                "qk_norm_rope_kv_write",
                cfg.clone(),
                QkNormRopeFp8KvWriteKernel::build,
                bridge,
            )?),
            None => QkPrep::Separate {
                q_norm: build_atomic(
                    &name,
                    "q_norm",
                    resolved.q_norm.clone(),
                    RmsNormKernel::build,
                    bridge,
                )?,
                k_norm: build_atomic(
                    &name,
                    "k_norm",
                    resolved.k_norm.clone(),
                    RmsNormKernel::build,
                    bridge,
                )?,
                rope: build_atomic(
                    &name,
                    "rope",
                    resolved.rope.clone(),
                    ElementwiseKernel::build,
                    bridge,
                )?,
                query_kv_append: resolved
                    .query_kv_append
                    .as_ref()
                    .map(|cfg| {
                        build_atomic(
                            &name,
                            "query_kv_append",
                            cfg.clone(),
                            KvCacheAppendKernel::build,
                            bridge,
                        )
                    })
                    .transpose()?,
            },
        };
        let input_add_rms_norm = match resolved.raw_cfg.conv_residual_norm {
            Some(_) => None,
            None => Some(build_atomic(
                &name,
                "input_add_rms_norm",
                resolved.input_add_rms_norm.clone(),
                ResidualRmsNormKernel::build,
                bridge,
            )?),
        };
        Ok(Self {
            qk_prep,
            input_add_rms_norm,
            attn_conv_projection: build_atomic(
                &name,
                "attn_conv_projection",
                resolved.attn_conv_projection.clone(),
                SingleGemmKernel::build,
                bridge,
            )?,
            attn_conv_prepare: build_atomic(
                &name,
                "attn_conv_prepare",
                resolved.attn_conv_prepare.clone(),
                ElementwiseKernel::build,
                bridge,
            )?,
            qkv_proj: build_atomic(
                &name,
                "qkv_proj",
                resolved.qkv_proj.clone(),
                SingleGemmKernel::build,
                bridge,
            )?,
            attention: build_atomic(
                &name,
                "attention",
                resolved.attention.clone(),
                FlashinferAttnRectKernel::build,
                bridge,
            )?,
            attention_large_batch: resolved
                .attention_large_batch
                .as_ref()
                .map(|(min_requests, cfg)| {
                    build_atomic(
                        &name,
                        "attention_large_batch",
                        cfg.clone(),
                        FlashinferAttnRectKernel::build,
                        bridge,
                    )
                    .map(|op| (*min_requests, op))
                })
                .transpose()?,
            o_proj: build_atomic(
                &name,
                "o_proj",
                resolved.o_proj.clone(),
                SingleGemmKernel::build,
                bridge,
            )?,
            name,
            resolved,
        })
    }

    pub fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        CostNode::Labeled {
            label: attn_label(&self.name, &self.resolved.raw_cfg),
            child: Box::new(CostNode::Sum({
                let mut nodes = Vec::with_capacity(10);
                if let Some(op) = &self.input_add_rms_norm {
                    nodes.push(op.compile(builder));
                }
                nodes.push(self.attn_conv_projection.compile(builder));
                nodes.push(self.attn_conv_prepare.compile(builder));
                nodes.push(self.qkv_proj.compile(builder));
                match &self.qk_prep {
                    QkPrep::Separate {
                        q_norm,
                        k_norm,
                        rope,
                        query_kv_append,
                    } => {
                        nodes.push(q_norm.compile(builder));
                        nodes.push(k_norm.compile(builder));
                        nodes.push(rope.compile(builder));
                        if let Some(op) = query_kv_append {
                            nodes.push(op.compile(builder));
                        }
                    }
                    QkPrep::Fused(op) => nodes.push(op.compile(builder)),
                }
                nodes.push(self.attention.compile(builder));
                if let Some((_, op)) = &self.attention_large_batch {
                    nodes.push(op.compile(builder));
                }
                nodes.push(self.o_proj.compile(builder));
                nodes
            })),
        }
    }

    pub fn eval(&self, input: &Dflash2DraftAttnLocalWorkletInput, ev: &mut Evaluator) {
        let tokens = input.query_tokens;
        let zero = tokens == 0;
        let qo_heads = self.resolved.attention.num_qo_heads.get();
        let kv_heads = self.resolved.attention.num_kv_heads.get();

        if let Some(op) = &self.input_add_rms_norm {
            eval_atomic_or_zero(op, ResidualRmsNormKernelInput { m: tokens }, zero, ev);
        }
        eval_atomic_or_zero(
            &self.attn_conv_projection,
            SingleGemmKernelInput { m: tokens },
            zero,
            ev,
        );
        eval_atomic_or_zero(
            &self.attn_conv_prepare,
            ElementwiseKernelInput { num_tokens: tokens },
            zero,
            ev,
        );
        eval_atomic_or_zero(
            &self.qkv_proj,
            SingleGemmKernelInput { m: tokens },
            zero,
            ev,
        );
        match &self.qk_prep {
            QkPrep::Separate {
                q_norm,
                k_norm,
                rope,
                query_kv_append,
            } => {
                eval_atomic_or_zero(
                    q_norm,
                    RmsNormKernelInput {
                        m: tokens.saturating_mul(qo_heads),
                    },
                    zero,
                    ev,
                );
                eval_atomic_or_zero(
                    k_norm,
                    RmsNormKernelInput {
                        m: tokens.saturating_mul(kv_heads),
                    },
                    zero,
                    ev,
                );
                eval_atomic_or_zero(
                    rope,
                    ElementwiseKernelInput { num_tokens: tokens },
                    zero,
                    ev,
                );
                if let Some(op) = query_kv_append {
                    eval_atomic_or_zero(
                        op,
                        KvCacheAppendKernelInput { num_tokens: tokens },
                        zero,
                        ev,
                    );
                }
            }
            QkPrep::Fused(op) => eval_atomic_or_zero(
                op,
                QkNormRopeFp8KvWriteKernelInput { num_tokens: tokens },
                zero,
                ev,
            ),
        }

        // One aggregating slot, priced as ONE launch over the whole batch: the
        // engine runs a single varlen FlashAttention call per layer, not one
        // per request. See `batched_rectangles`. `add_fanin` (not `add`) so the slot carries the selected backend rather than the ZERO
        // accumulator's sentinel, which would read as "never executed".
        // Under `attention_large_batch` the launch goes to exactly one of the
        // two slots by its request count; the other reads ZERO.
        let mut attention = LeafMetrics::ZERO;
        let mut large = LeafMetrics::ZERO;
        if let Some(batch) = batched_rectangles(&input.rectangles) {
            match &self.attention_large_batch {
                Some((min_requests, op)) if batch.num_requests >= *min_requests => {
                    large.add_fanin(op.kernel.eval(&batch))
                }
                _ => attention.add_fanin(self.attention.kernel.eval(&batch)),
            }
        }
        let log = || {
            Dflash2DraftAttnLog {
                rectangles: input.rectangles.clone(),
            }
            .into()
        };
        ev.push(attention, log);
        if self.attention_large_batch.is_some() {
            ev.push(large, log);
        }

        eval_atomic_or_zero(&self.o_proj, SingleGemmKernelInput { m: tokens }, zero, ev);
    }
}

// ---------------------------------------------------------------------- FFN --

#[derive(Clone, Debug)]
pub struct Dflash2DraftFfnLocalWorkletResolved {
    pub raw_cfg: Dflash2DraftLayerLocalWorkletConfig,
    /// Set under `conv_residual_norm`: both conv finishes, each fused with the
    /// residual add + RMSNorm after it.
    pub conv_residual_norm: Option<GroupedConvResidualRmsNormKernelConfig>,
    pub attn_conv_finish: ElementwiseKernelConfig,
    pub post_attn_add_rms_norm: ResidualRmsNormKernelConfig,
    pub mlp_conv_projection: SingleGemmKernelConfig,
    pub mlp_conv_prepare: ElementwiseKernelConfig,
    pub gate_up_proj: SingleGemmKernelConfig,
    pub silu_and_mul: ElementwiseKernelConfig,
    pub down_proj: SingleGemmKernelConfig,
    pub mlp_conv_finish: ElementwiseKernelConfig,
}

#[derive(Clone, Debug, Default)]
pub struct Dflash2DraftFfnLocalWorkletInput {
    pub query_tokens: u32,
}

/// A conv finish and the residual norm after it: two launches, or one.
pub enum ConvFinish {
    Separate {
        conv_finish: Op<ElementwiseKernel>,
        /// `None` for the MLP finish, whose norm is the next layer's
        /// `input_add_rms_norm` (priced there).
        residual_norm: Option<Op<ResidualRmsNormKernel>>,
    },
    Fused(Op<GroupedConvResidualRmsNormKernel>),
}

impl ConvFinish {
    fn compile(&self, builder: &mut CostTreeBuilder, nodes: &mut Vec<CostNode>) {
        match self {
            ConvFinish::Separate {
                conv_finish,
                residual_norm,
            } => {
                nodes.push(conv_finish.compile(builder));
                if let Some(op) = residual_norm {
                    nodes.push(op.compile(builder));
                }
            }
            ConvFinish::Fused(op) => nodes.push(op.compile(builder)),
        }
    }

    fn eval(&self, tokens: u32, ev: &mut Evaluator) {
        let zero = tokens == 0;
        match self {
            ConvFinish::Separate {
                conv_finish,
                residual_norm,
            } => {
                eval_atomic_or_zero(
                    conv_finish,
                    ElementwiseKernelInput { num_tokens: tokens },
                    zero,
                    ev,
                );
                if let Some(op) = residual_norm {
                    eval_atomic_or_zero(op, ResidualRmsNormKernelInput { m: tokens }, zero, ev);
                }
            }
            ConvFinish::Fused(op) => eval_atomic_or_zero(
                op,
                GroupedConvResidualRmsNormKernelInput { num_tokens: tokens },
                zero,
                ev,
            ),
        }
    }
}

pub struct Dflash2DraftFfnLocalWorklet {
    pub name: String,
    /// `attn_conv_finish` + `post_attn_add_rms_norm`.
    pub attn_conv_finish: ConvFinish,
    pub mlp_conv_projection: Op<SingleGemmKernel>,
    pub mlp_conv_prepare: Op<ElementwiseKernel>,
    pub gate_up_proj: Op<SingleGemmKernel>,
    pub silu_and_mul: Op<ElementwiseKernel>,
    pub down_proj: Op<SingleGemmKernel>,
    /// `mlp_conv_finish` (+ the next layer's `input_add_rms_norm` when fused).
    pub mlp_conv_finish: ConvFinish,
    resolved: Dflash2DraftFfnLocalWorkletResolved,
}

impl Dflash2DraftFfnLocalWorklet {
    pub fn resolve_config(
        cfg: &Dflash2DraftLayerLocalWorkletConfig,
    ) -> Dflash2DraftFfnLocalWorkletResolved {
        validate_config(cfg).unwrap_or_else(|reason| {
            panic!("invalid Dflash2DraftLayerLocalWorkletConfig: {reason}")
        });

        let intermediate_per_rank =
            cfg.intermediate_dim.clone() / Dim::param("ffn_tp", u32::from(cfg.tp_size));
        let dtype_bytes = cfg.dtype.size_bytes();
        let gate_up_n = checked_product("gate_up_proj.n", &[2, intermediate_per_rank.get()])
            .expect("validated DFlash2 gate/up width must fit u32");
        let silu_input_bytes = checked_product(
            "silu_and_mul.input_bytes_per_token",
            &[2, intermediate_per_rank.get(), dtype_bytes],
        )
        .expect("validated DFlash2 SiLU input byte rate must fit u32");
        let silu_output_bytes = checked_product(
            "silu_and_mul.output_bytes_per_token",
            &[intermediate_per_rank.get(), dtype_bytes],
        )
        .expect("validated DFlash2 SiLU output byte rate must fit u32");
        let conv = conv_elementwise(cfg, cfg.hidden_dim.get())
            .expect("validated DFlash2 conv byte rate must fit u32");

        Dflash2DraftFfnLocalWorkletResolved {
            conv_residual_norm: cfg
                .conv_residual_norm
                .as_ref()
                .map(
                    |(backends, block_len)| GroupedConvResidualRmsNormKernelConfig {
                        backends: backends.clone(),
                        gpu_name: cfg.gpu_name.clone(),
                        hidden: cfg.hidden_dim.clone(),
                        group_size: cfg.conv_group_size,
                        taps: cfg.conv_taps,
                        block_len: *block_len,
                        dtype: cfg.dtype,
                    },
                ),
            attn_conv_finish: conv.clone(),
            post_attn_add_rms_norm: ResidualRmsNormKernelConfig {
                backends: cfg.residual_norm_backends.clone(),
                gpu_name: cfg.gpu_name.clone(),
                hidden: cfg.hidden_dim.clone(),
                dtype: cfg.dtype,
            },
            mlp_conv_projection: conv_projection(cfg)
                .expect("validated DFlash2 conv projection must fit u32"),
            mlp_conv_prepare: conv.clone(),
            gate_up_proj: SingleGemmKernelConfig {
                backends: cfg.gemm_backends.clone(),
                gpu_name: cfg.gpu_name.clone(),
                n: gate_up_n.into(),
                k: cfg.hidden_dim.clone(),
                dtype: cfg.gemm_dtype,
            },
            silu_and_mul: ElementwiseKernelConfig {
                backends: cfg.elementwise_backends.clone(),
                gpu_name: cfg.gpu_name.clone(),
                input_bytes_per_token: silu_input_bytes.into(),
                output_bytes_per_token: silu_output_bytes.into(),
            },
            down_proj: SingleGemmKernelConfig {
                backends: cfg.gemm_backends.clone(),
                gpu_name: cfg.gpu_name.clone(),
                n: cfg.hidden_dim.clone(),
                k: intermediate_per_rank,
                dtype: cfg.gemm_dtype,
            },
            mlp_conv_finish: conv,
            raw_cfg: cfg.clone(),
        }
    }

    pub fn build(
        name: String,
        resolved: Dflash2DraftFfnLocalWorkletResolved,
        bridge: &PerfApiBridge,
    ) -> Result<Self, BuildError> {
        let (attn_conv_finish, mlp_conv_finish) = match &resolved.conv_residual_norm {
            Some(cfg) => (
                ConvFinish::Fused(build_atomic(
                    &name,
                    "attn_conv_finish_residual_norm",
                    cfg.clone(),
                    GroupedConvResidualRmsNormKernel::build,
                    bridge,
                )?),
                ConvFinish::Fused(build_atomic(
                    &name,
                    "mlp_conv_finish_residual_norm",
                    cfg.clone(),
                    GroupedConvResidualRmsNormKernel::build,
                    bridge,
                )?),
            ),
            None => (
                ConvFinish::Separate {
                    conv_finish: build_atomic(
                        &name,
                        "attn_conv_finish",
                        resolved.attn_conv_finish.clone(),
                        ElementwiseKernel::build,
                        bridge,
                    )?,
                    residual_norm: Some(build_atomic(
                        &name,
                        "post_attn_add_rms_norm",
                        resolved.post_attn_add_rms_norm.clone(),
                        ResidualRmsNormKernel::build,
                        bridge,
                    )?),
                },
                ConvFinish::Separate {
                    conv_finish: build_atomic(
                        &name,
                        "mlp_conv_finish",
                        resolved.mlp_conv_finish.clone(),
                        ElementwiseKernel::build,
                        bridge,
                    )?,
                    residual_norm: None,
                },
            ),
        };
        Ok(Self {
            attn_conv_finish,
            mlp_conv_projection: build_atomic(
                &name,
                "mlp_conv_projection",
                resolved.mlp_conv_projection.clone(),
                SingleGemmKernel::build,
                bridge,
            )?,
            mlp_conv_prepare: build_atomic(
                &name,
                "mlp_conv_prepare",
                resolved.mlp_conv_prepare.clone(),
                ElementwiseKernel::build,
                bridge,
            )?,
            gate_up_proj: build_atomic(
                &name,
                "gate_up_proj",
                resolved.gate_up_proj.clone(),
                SingleGemmKernel::build,
                bridge,
            )?,
            silu_and_mul: build_atomic(
                &name,
                "silu_and_mul",
                resolved.silu_and_mul.clone(),
                ElementwiseKernel::build,
                bridge,
            )?,
            down_proj: build_atomic(
                &name,
                "down_proj",
                resolved.down_proj.clone(),
                SingleGemmKernel::build,
                bridge,
            )?,
            mlp_conv_finish,
            name,
            resolved,
        })
    }

    pub fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        CostNode::Labeled {
            label: ffn_label(&self.name, &self.resolved.raw_cfg),
            child: Box::new(CostNode::Sum({
                let mut nodes = Vec::with_capacity(8);
                self.attn_conv_finish.compile(builder, &mut nodes);
                nodes.push(self.mlp_conv_projection.compile(builder));
                nodes.push(self.mlp_conv_prepare.compile(builder));
                nodes.push(self.gate_up_proj.compile(builder));
                nodes.push(self.silu_and_mul.compile(builder));
                nodes.push(self.down_proj.compile(builder));
                self.mlp_conv_finish.compile(builder, &mut nodes);
                nodes
            })),
        }
    }

    pub fn eval(&self, input: &Dflash2DraftFfnLocalWorkletInput, ev: &mut Evaluator) {
        let tokens = input.query_tokens;
        let zero = tokens == 0;
        let whole = ElementwiseKernelInput { num_tokens: tokens };

        self.attn_conv_finish.eval(tokens, ev);
        eval_atomic_or_zero(
            &self.mlp_conv_projection,
            SingleGemmKernelInput { m: tokens },
            zero,
            ev,
        );
        eval_atomic_or_zero(&self.mlp_conv_prepare, whole.clone(), zero, ev);
        eval_atomic_or_zero(
            &self.gate_up_proj,
            SingleGemmKernelInput { m: tokens },
            zero,
            ev,
        );
        eval_atomic_or_zero(&self.silu_and_mul, whole, zero, ev);
        eval_atomic_or_zero(
            &self.down_proj,
            SingleGemmKernelInput { m: tokens },
            zero,
            ev,
        );
        // Billed in this section although it runs after the architecture's
        // collective. `CostNode::Sum` is additive, so the total is unchanged;
        // only the cost-log narrative places it one boundary early.
        self.mlp_conv_finish.eval(tokens, ev);
    }
}

// ------------------------------------------------------------------ shared --

fn validate_config(cfg: &Dflash2DraftLayerLocalWorkletConfig) -> Result<(), String> {
    validate_against_checkpoints(|c| {
        vec![
            ("hidden_dim", cfg.hidden_dim.get(), c.hidden_dim),
            (
                "intermediate_dim",
                cfg.intermediate_dim.get(),
                c.intermediate_dim,
            ),
            ("head_dim", cfg.head_dim.get(), c.head_dim),
            ("num_qo_heads", cfg.num_qo_heads.get(), c.num_qo_heads),
            ("num_kv_heads", cfg.num_kv_heads.get(), c.num_kv_heads),
            ("conv_taps", cfg.conv_taps, c.conv_taps),
            ("conv_group_size", cfg.conv_group_size, c.conv_group_size),
        ]
    })?;
    if cfg.dtype != DType::Bf16 {
        return Err(format!(
            "dtype must be {}, got {}",
            DType::Bf16.as_str(),
            cfg.dtype.as_str()
        ));
    }
    if cfg.tp_size == 0 {
        return Err("tp_size must be positive".to_string());
    }
    if cfg.qk_norm_rope_kv_write.is_some() && cfg.attn_q_dtype != DType::Fp8E4m3 {
        return Err(format!(
            "qk_norm_rope_kv_write emits an fp8 query for fp8 attention, but the draft \
             attention reads {} queries",
            cfg.attn_q_dtype.as_str()
        ));
    }
    // The ragged rect path requires one compute dtype for both operands.
    if cfg.attn_q_dtype != cfg.attn_kv_dtype {
        return Err(format!(
            "ragged rect attention requires attn_q_dtype == attn_kv_dtype, got {} and {}",
            cfg.attn_q_dtype.as_str(),
            cfg.attn_kv_dtype.as_str()
        ));
    }
    for (name, value) in [
        ("num_qo_heads", cfg.num_qo_heads.get()),
        ("num_kv_heads", cfg.num_kv_heads.get()),
        ("intermediate_dim", cfg.intermediate_dim.get()),
    ] {
        if value % u32::from(cfg.tp_size) != 0 {
            return Err(format!(
                "{name} {value} must be divisible by tp_size {}",
                cfg.tp_size
            ));
        }
    }
    Ok(())
}

fn checked_product(name: &str, factors: &[u32]) -> Result<u32, String> {
    factors.iter().try_fold(1_u32, |value, &factor| {
        value
            .checked_mul(factor)
            .ok_or_else(|| format!("{name} overflows u32"))
    })
}

fn attn_label(name: &str, cfg: &Dflash2DraftLayerLocalWorkletConfig) -> String {
    format!(
        "{name} (Dflash2DraftAttnLocalWorklet) \
         [rank-local; tp={}; non-causal; qo/rank={}; kv/rank={}; head_dim={}]",
        cfg.tp_size,
        cfg.num_qo_heads.get() / u32::from(cfg.tp_size),
        cfg.num_kv_heads.get() / u32::from(cfg.tp_size),
        cfg.head_dim
    )
}

fn ffn_label(name: &str, cfg: &Dflash2DraftLayerLocalWorkletConfig) -> String {
    format!(
        "{name} (Dflash2DraftFfnLocalWorklet) \
         [rank-local; tp={}; intermediate/rank={}; grouped conv taps={}]",
        cfg.tp_size,
        cfg.intermediate_dim.get() / u32::from(cfg.tp_size),
        cfg.conv_taps
    )
}

fn build_atomic<K, C, F>(
    parent: &str,
    suffix: &str,
    config: C,
    build: F,
    bridge: &PerfApiBridge,
) -> Result<Op<K>, BuildError>
where
    K: Probe,
    F: FnOnce(String, C, &PerfApiBridge) -> Result<K, BuildError>,
{
    let name = format!("{parent}.{suffix}");
    Ok(Op::new(
        name.clone(),
        Arc::new(build(name, config, bridge)?),
    ))
}

/// One rank's draft-attention launch: `num_requests` requests, each a block of
/// `q_len` rows attending its own `kv_len` keys.
///
/// The engine makes one varlen call per layer, and on the v0.28 captures
/// (`logs/20260923_4_glm53_dflash2_pack`) a per-request sum overstated
/// `dflash2.layer.attn.attention` 55x at 256 concurrent requests, so the call is
/// one leaf. It is not one rectangle of `sum(q_i)` rows over a mean context
/// either: every request reads its own K/V, so the K/V bytes scale with the
/// request count. The leaf is profiled at that batch shape; a block is the same
/// width for every request, and the window caps the contexts, so the mean
/// context stands for each (rounded up; the leaf is linear in it).
fn batched_rectangles(rectangles: &[(u32, u32)]) -> Option<FlashinferAttnRectKernelInput> {
    let active = rectangles.iter().filter(|&&(q, _)| q > 0);
    let num_requests = active.clone().count() as u64;
    let q_total: u64 = active.clone().map(|&(q, _)| u64::from(q)).sum();
    if q_total == 0 {
        return None;
    }
    let kv_total: u64 = active.map(|&(_, kv)| u64::from(kv)).sum();
    Some(FlashinferAttnRectKernelInput {
        num_requests: u32::try_from(num_requests).expect("draft requests fit u32"),
        q_len: u32::try_from(q_total.div_ceil(num_requests)).expect("draft block fits u32"),
        kv_len: u32::try_from(kv_total.div_ceil(num_requests)).expect("mean kv_len fits u32"),
    })
}

fn eval_atomic_or_zero<K>(op: &Op<K>, input: K::Input, zero: bool, ev: &mut Evaluator)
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::unison::model::dflash2_draft::checkpoint::GLM53_DFLASH2 as CKPT;

    const HIDDEN_DIM: u32 = CKPT.hidden_dim;
    const INTERMEDIATE_DIM: u32 = CKPT.intermediate_dim;
    const HEAD_DIM: u32 = CKPT.head_dim;
    const NUM_QO_HEADS: u32 = CKPT.num_qo_heads;
    const NUM_KV_HEADS: u32 = CKPT.num_kv_heads;
    const CONV_TAPS: u32 = CKPT.conv_taps;
    const CONV_GROUP_SIZE: u32 = CKPT.conv_group_size;

    fn cfg() -> Dflash2DraftLayerLocalWorkletConfig {
        Dflash2DraftLayerLocalWorkletConfig {
            residual_norm_backends: vec!["vllm_cuda"],
            norm_backends: vec!["vllm_cuda"],
            gemm_backends: vec!["torch"],
            elementwise_backends: vec!["triton"],
            attention_backends: vec!["flashinfer"],
            attention_large_batch: None,
            tp_size: 4,
            gpu_name: "NVIDIA B200".to_string(),
            hidden_dim: Dim::param("hidden_dim", HIDDEN_DIM),
            intermediate_dim: Dim::param("intermediate_dim", INTERMEDIATE_DIM),
            num_qo_heads: Dim::param("num_qo_heads", NUM_QO_HEADS),
            num_kv_heads: Dim::param("num_kv_heads", NUM_KV_HEADS),
            head_dim: Dim::param("head_dim", HEAD_DIM),
            conv_taps: CONV_TAPS,
            conv_group_size: CONV_GROUP_SIZE,
            dtype: DType::Bf16,
            gemm_dtype: DType::Bf16,
            attn_q_dtype: DType::Bf16,
            attn_kv_dtype: DType::Bf16,
            query_kv_append: None,
            qk_norm_rope_kv_write: None,
            conv_residual_norm: None,
        }
    }

    fn ffn_leaves(cfg: &Dflash2DraftLayerLocalWorkletConfig) -> Vec<String> {
        let bridge = PerfApiBridge::new_uninit_for_test();
        bridge.enable_enumerate();
        let worklet = Dflash2DraftFfnLocalWorklet::build(
            "ffn".into(),
            Dflash2DraftFfnLocalWorklet::resolve_config(cfg),
            &bridge,
        )
        .unwrap();
        let mut builder = CostTreeBuilder::new();
        let root = worklet.compile(&mut builder);
        builder
            .finish(root)
            .slots
            .iter()
            .map(|slot| slot.name["ffn.".len()..].to_string())
            .collect()
    }

    fn query_kv_append() -> KvCacheAppendKernelConfig {
        KvCacheAppendKernelConfig {
            backends: vec!["vllm_cuda"],
            gpu_name: "NVIDIA B200".to_string(),
            num_kv_heads: 2.into(),
            head_dim: HEAD_DIM.into(),
            head_dim_v: None,
            block_size: 64,
            input_dtype: DType::Bf16,
            kv_dtype: DType::Fp8E4m3,
            cache_layout: "NHD".to_string(),
            scale_granularity: "tensor".to_string(),
        }
    }

    /// Each leaf's name under the attention section, in slot order.
    fn attn_leaves(cfg: &Dflash2DraftLayerLocalWorkletConfig) -> Vec<String> {
        let bridge = PerfApiBridge::new_uninit_for_test();
        bridge.enable_enumerate();
        let worklet = Dflash2DraftAttnLocalWorklet::build(
            "attn".into(),
            Dflash2DraftAttnLocalWorklet::resolve_config(cfg),
            &bridge,
        )
        .unwrap();
        let mut builder = CostTreeBuilder::new();
        let root = worklet.compile(&mut builder);
        builder
            .finish(root)
            .slots
            .iter()
            .map(|slot| slot.name["attn.".len()..].to_string())
            .collect()
    }

    /// Catches the query block's insert going missing or landing after the
    /// attention call that reads it.
    #[test]
    fn the_query_block_insert_precedes_the_attention() {
        let mut with = cfg();
        with.query_kv_append = Some(query_kv_append());
        let leaves = attn_leaves(&with);
        let insert = leaves.iter().position(|l| l == "query_kv_append").unwrap();
        let attention = leaves.iter().position(|l| l == "attention").unwrap();
        assert_eq!(insert + 1, attention);
        assert!(!attn_leaves(&cfg()).contains(&"query_kv_append".to_string()));
    }

    fn shape(batch: Option<FlashinferAttnRectKernelInput>) -> Option<(u32, u32, u32)> {
        batch.map(|b| (b.num_requests, b.q_len, b.kv_len))
    }

    /// Catches the batch collapsing back to one rectangle over one shared
    /// context: two requests must stay two requests, each with its own keys.
    #[test]
    fn a_batch_of_rectangles_is_one_launch_over_every_request() {
        assert_eq!(shape(batched_rectangles(&[])), None);
        assert_eq!(shape(batched_rectangles(&[(0, 100)])), None);
        assert_eq!(shape(batched_rectangles(&[(8, 100)])), Some((1, 8, 100)));
        // Two blocks of 8; contexts 100 and 301 average 200.5, rounded up.
        assert_eq!(
            shape(batched_rectangles(&[(8, 100), (8, 301), (0, 50)])),
            Some((2, 8, 201))
        );
    }

    /// Catches the fused launch standing beside the four it replaces, or
    /// running against a bf16 attention it cannot feed.
    #[test]
    fn the_fused_qk_write_replaces_norms_rope_and_insert() {
        let mut fused = cfg();
        fused.query_kv_append = Some(query_kv_append());
        fused.qk_norm_rope_kv_write = Some((vec!["triton"], 16));
        assert!(validate_config(&fused).is_err());
        fused.attn_q_dtype = DType::Fp8E4m3;
        fused.attn_kv_dtype = DType::Fp8E4m3;
        let leaves = attn_leaves(&fused);
        for gone in ["q_norm", "k_norm", "rope", "query_kv_append"] {
            assert!(!leaves.iter().any(|l| l == gone), "{gone} still priced");
        }
        let write = leaves
            .iter()
            .position(|l| l == "qk_norm_rope_kv_write")
            .unwrap();
        assert_eq!(leaves[write + 1], "attention");
        let resolved = Dflash2DraftAttnLocalWorklet::resolve_config(&fused);
        let write = resolved.qk_norm_rope_kv_write.unwrap();
        assert_eq!(write.num_qo_heads.get(), 16);
        assert_eq!(write.num_kv_heads.get(), 2);
        assert_eq!(write.page_size, 16);
    }

    /// Catches a residual norm priced twice (fused and separate) or not at
    /// all: per layer, the two fused finishes stand for both conv finishes,
    /// the post-attention norm and the next layer's input norm.
    #[test]
    fn the_fused_conv_finish_absorbs_both_residual_norms() {
        let plain = cfg();
        let mut fused = cfg();
        fused.conv_residual_norm = Some((vec!["vllm_triton"], 8));
        let (plain_attn, fused_attn) = (attn_leaves(&plain), attn_leaves(&fused));
        assert_eq!(plain_attn[0], "input_add_rms_norm");
        assert_eq!(fused_attn, plain_attn[1..].to_vec());
        assert_eq!(
            ffn_leaves(&plain),
            [
                "attn_conv_finish",
                "post_attn_add_rms_norm",
                "mlp_conv_projection",
                "mlp_conv_prepare",
                "gate_up_proj",
                "silu_and_mul",
                "down_proj",
                "mlp_conv_finish",
            ]
        );
        assert_eq!(
            ffn_leaves(&fused),
            [
                "attn_conv_finish_residual_norm",
                "mlp_conv_projection",
                "mlp_conv_prepare",
                "gate_up_proj",
                "silu_and_mul",
                "down_proj",
                "mlp_conv_finish_residual_norm",
            ]
        );
        let resolved = Dflash2DraftFfnLocalWorklet::resolve_config(&fused);
        let conv = resolved.conv_residual_norm.unwrap();
        assert_eq!(conv.block_len, 8);
        assert_eq!(conv.hidden.get(), HIDDEN_DIM);
    }

    /// Catches the gate replacing the small-batch attention instead of
    /// standing beside it, or changing the section when it is off.
    #[test]
    fn the_large_batch_attention_is_the_same_call_at_other_backends() {
        let mut gated = cfg();
        gated.attention_large_batch = Some((16, vec!["vllm_fa4_nosplit"]));
        let leaves = attn_leaves(&gated);
        let attention = leaves.iter().position(|l| l == "attention").unwrap();
        assert_eq!(leaves[attention + 1], "attention_large_batch");
        assert!(!attn_leaves(&cfg()).contains(&"attention_large_batch".to_string()));
        let resolved = Dflash2DraftAttnLocalWorklet::resolve_config(&gated);
        let (min_requests, large) = resolved.attention_large_batch.expect("gated");
        assert_eq!(min_requests, 16);
        assert_eq!(large.backends, vec!["vllm_fa4_nosplit"]);
        assert_eq!(resolved.attention.backends, vec!["flashinfer"]);
        assert_eq!(
            large.num_qo_heads.get(),
            resolved.attention.num_qo_heads.get()
        );
        assert_eq!(large.q_dtype, resolved.attention.q_dtype);
    }

    #[test]
    fn attention_shards_heads_but_the_conv_projection_stays_whole() {
        let resolved = Dflash2DraftAttnLocalWorklet::resolve_config(&cfg());
        assert_eq!(resolved.attention.num_qo_heads.get(), 16);
        assert_eq!(resolved.attention.num_kv_heads.get(), 2);
        // `kernel_projection` is a ReplicatedLinear: 2 * taps * (6144 / 16).
        assert_eq!(resolved.attn_conv_projection.n.get(), 1536);
        assert_eq!(resolved.attn_conv_projection.k.get(), HIDDEN_DIM);
    }

    #[test]
    fn qkv_and_output_projections_follow_the_head_shard() {
        let resolved = Dflash2DraftAttnLocalWorklet::resolve_config(&cfg());
        // (16 q + 2 k + 2 v) heads * 128.
        assert_eq!(resolved.qkv_proj.n.get(), 2560);
        // o_proj reads only this rank's query heads.
        assert_eq!(resolved.o_proj.k.get(), 16 * HEAD_DIM);
        assert_eq!(resolved.o_proj.n.get(), HIDDEN_DIM);
    }

    #[test]
    fn the_ffn_shards_the_intermediate_width() {
        let resolved = Dflash2DraftFfnLocalWorklet::resolve_config(&cfg());
        assert_eq!(resolved.gate_up_proj.n.get(), 2 * INTERMEDIATE_DIM / 4);
        assert_eq!(resolved.down_proj.k.get(), INTERMEDIATE_DIM / 4);
    }

    #[test]
    fn a_conv_group_size_other_than_the_checkpoint_is_rejected() {
        let mut bad = cfg();
        bad.conv_group_size = 7;
        assert!(validate_config(&bad).is_err());
    }

    #[test]
    fn a_head_count_that_does_not_shard_is_rejected() {
        let mut bad = cfg();
        bad.tp_size = 16;
        assert!(validate_config(&bad).is_err());
    }
}
