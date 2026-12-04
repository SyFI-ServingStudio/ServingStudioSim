//! Amazon Ergo MXFP4 (`ErgoForCausalLM`, 64 layers: 1 dense + 63 MoE) under
//! SGLang (`lmsysorg/sglang:ergo`, `--tp 8 --ep 8 --moe-a2a-backend megamoe
//! --moe-runner-backend deep_gemm --attention-backend trtllm_mha
//! --kv-cache-dtype fp8_e4m3`, `SGLANG_ERGO_MEGAMOE_IMPL=deepgemm`) verifying
//! the DSpark block proposer (`Amazon-FMR/Ergo-dspark`, 5 BF16 SWA-32768
//! layers, block 8, `markov_rank` 256).
//!
//! The graph is the one the SGLang B300 nsys captures show
//! (`wt-ergo-align/logs/20261202_0_ergo_b300_sglang_diverse100/profile_nsys`),
//! not vLLM's: attention TP keeps every token on every rank (no sequence
//! parallelism: `SGLANG_ERGO_MEGA_MOE_SEQ_PARALLEL` is off), so every
//! row-parallel projection ends in a TP all-reduce (custom all-reduce v2 below
//! its size cap, NCCL above), FP8 Q and FP8 KV on every layer, the shared expert
//! is TP-sharded outside MegaMoE, and MegaMoE routes each rank's
//! `ceil(T / tp)` slice with `broadcast_y` (one launch per
//! `SGLANG_OPT_ERGO_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK` rows).
//!
//! ```text
//! prologue      embed (fp32 VocabParallelEmbedding) + fp32 AR, l0 attention norm
//! per layer     wqkv, q/k norm (+RoPE on SWA), FP8 Q quant + KV store, trtllm-gen
//!               FP8 attention, wo, AR, norm+residual+norm
//! layer_0 FFN   dense ReLU² up/act/down (TP), AR, norm+residual+norm
//! MoE FFN       shared up/act/down (TP) + AR; router GEMM, top-k, pre-dispatch and
//!               MegaMoE on the rank's slice; shared norm + routed sum; norm+res+norm
//! epilogue      lm_head (fp32), NCCL all-gather of the logits, logits processing,
//!               grammar bitmask, argmax/verify
//! draft ctx     fc over the 5 captured layers, hidden norm, per layer K/V proj +
//!               norm/RoPE/store
//! draft block   mask embedding + AR, 5 x (qkv, q/k norm+RoPE, KV store, trtllm-gen
//!               BF16 SWA attention, o, AR, norm, gate_up, SiLU-and-mul, down, AR,
//!               norm), lm_head, logits all-gather, 8 Markov steps
//! ```
//!
//! Every launch is costed per rank; the ranks run the same rows.

use std::sync::Arc;

use crate::arch::contract::{SpeculativeArchInput, SpeculativeUnifiedModel};
use crate::arch::ergo_vllm_mxfp4_tp_attn_ep_moe_dspark::{ErgoDsparkCfg, ErgoModelCfg};
use crate::arch::kv_layout::{EngineOverhead, KvCacheLayout, KvCachePart, KvPrecision};
use crate::common::Fabric;
use crate::op::spec::{DsparkMarkovStepConfig, DsparkMarkovStepOp};
use crate::op::Op;
use crate::timing::bridge::DType;
use crate::timing::expert_demand::ExpertDemand;
use crate::timing::expert_placement::SlotPlacement;
use crate::timing::kernels::moe_ep_all_gather::MoeEpCollectiveKernelInput;
use crate::timing::kernels::{
    AllReduceKernel, AllReduceKernelConfig, AllReduceKernelInput, ElementwiseKernel,
    ElementwiseKernelConfig, ElementwiseKernelInput, MegaMoeRelu2PostnormKernel,
    MegaMoeRelu2PostnormKernelConfig, MegaMoeRelu2PostnormKernelInput,
    PagedAttnBatchDecodeKernel, PagedAttnBatchDecodeKernelConfig,
    PagedAttnBatchDecodeKernelInput, PagedAttnBatchPrefillKernel,
    PagedAttnBatchPrefillKernelConfig, PagedAttnBatchPrefillKernelInput, RowAllGatherKernel,
    RowAllGatherKernelConfig, SingleGemmKernel, SingleGemmKernelConfig, SingleGemmKernelInput,
};
use crate::timing::result::Probe;
use crate::timing::{
    BuildError, CostManifest, CostNode, CostTree, CostTreeBuilder, Evaluator, FlatCostNode,
    LeafMetrics, PerfApiBridge, SlotInput,
};

const ARCH_KIND: &str = "ergo_sglang_mxfp4_tp_attn_ep_moe_dspark";
/// `SGLANG_OPT_ERGO_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK` default (`environ.py`).
pub const DEFAULT_MEGA_MOE_TOKENS_PER_RANK: u32 = 1920;
/// SGLang `--page-size` default for trtllm_mha on this deployment.
pub const KV_PAGE_TOKENS: u32 = 64;

fn fit_failed(reason: impl Into<String>) -> BuildError {
    BuildError::FitFailed {
        kind: ARCH_KIND,
        reason: reason.into(),
    }
}

// ---------------------------------------------------------------------------
// Backends & parallelism

/// Every backend runs in SGLang's environment (the Ergo image), so the rows
/// come from the serving build.
#[derive(Clone, Debug)]
pub struct ErgoSglangBackends {
    pub gemm: Vec<&'static str>,
    pub elementwise: Vec<&'static str>,
    pub attn: Vec<&'static str>,
    /// Decode/verify on full-attention layers: every captured server ran
    /// SGLANG_TRTLLM_MHA_FULL_ATTN_KV_SPLITS=32 (MIN_BS=1), which splits each
    /// (request, KV head) into 32 CTAs; sliding-window calls keep `attn`.
    pub full_attn_decode: Vec<&'static str>,
    pub all_reduce: Vec<&'static str>,
    pub all_gather: Vec<&'static str>,
    pub mega_moe: Vec<&'static str>,
}

impl Default for ErgoSglangBackends {
    fn default() -> Self {
        Self {
            gemm: vec!["sglang_torch_linear"],
            elementwise: vec!["torch_sglang"],
            attn: vec!["sglang_trtllm_gen"],
            full_attn_decode: vec!["sglang_trtllm_gen_kv_splits32"],
            all_reduce: vec!["sglang_tp"],
            all_gather: vec!["sglang_tp"],
            mega_moe: vec!["sglang_deepgemm"],
        }
    }
}

#[derive(Clone, Debug)]
pub struct ErgoSglangParallel {
    /// Attention TP = MegaMoE EP (SGLang requires `attn_tp == moe_ep`).
    pub tp_size: u16,
    pub gpu_name: String,
    pub max_model_len: u32,
    /// `--chunked-prefill-size`: the largest prefill rows one step carries.
    pub chunked_prefill_size: u32,
    pub draft_tokens: u32,
    /// Rows one MegaMoE launch takes per rank; a larger slice runs as several.
    pub mega_moe_tokens_per_rank: u32,
    /// Decode CUDA-graph batch sizes (requests); a decode step pads its request
    /// count up to the next one. Empty: no padding.
    pub cuda_graph_bs: Vec<u32>,
    pub backends: ErgoSglangBackends,
}

impl ErgoSglangParallel {
    fn max_rows(&self) -> u32 {
        let graph_rows = self.cuda_graph_bs.iter().copied().max().unwrap_or(0) * (self.draft_tokens + 1);
        self.chunked_prefill_size.max(graph_rows).max(1)
    }
}

// ---------------------------------------------------------------------------
// Helpers

fn push<K>(op: &Op<K>, input: K::Input, zero: bool, ev: &mut Evaluator)
where
    K: Probe,
    K::Input: Clone + Into<SlotInput>,
{
    push_n(op, input, if zero { 0 } else { 1 }, ev);
}

/// `n` identical launches in one slot (`n == 0` is a zero slot).
fn push_n<K>(op: &Op<K>, input: K::Input, n: u32, ev: &mut Evaluator)
where
    K: Probe,
    K::Input: Clone + Into<SlotInput>,
{
    let metrics = if n == 0 {
        LeafMetrics::ZERO
    } else {
        let mut m = op.kernel.eval(&input);
        if n > 1 {
            m.scale(n as f32);
        }
        m
    };
    ev.push(metrics, || input.clone().into());
}

struct Mk<'a> {
    p: &'a ErgoSglangParallel,
    bridge: &'a PerfApiBridge,
}

impl Mk<'_> {
    fn name(prefix: &str, slot: &str) -> String {
        format!("{prefix}.{slot}")
    }

    fn gemm(&self, prefix: &str, slot: &str, n: u32, k: u32) -> Result<Op<SingleGemmKernel>, BuildError> {
        let name = Self::name(prefix, slot);
        let cfg = SingleGemmKernelConfig {
            backends: self.p.backends.gemm.clone(),
            gpu_name: self.p.gpu_name.clone(),
            n: n.into(),
            k: k.into(),
            dtype: DType::Bf16,
        };
        Ok(Op::new(name.clone(), Arc::new(SingleGemmKernel::build(name, cfg, self.bridge)?)))
    }

    fn ew(&self, prefix: &str, slot: &str, input: u32, output: u32) -> Result<Op<ElementwiseKernel>, BuildError> {
        let name = Self::name(prefix, slot);
        let cfg = ElementwiseKernelConfig {
            backends: self.p.backends.elementwise.clone(),
            gpu_name: self.p.gpu_name.clone(),
            input_bytes_per_token: input.into(),
            output_bytes_per_token: output.into(),
        };
        Ok(Op::new(name.clone(), Arc::new(ElementwiseKernel::build(name, cfg, self.bridge)?)))
    }

    /// TP all-reduce of `row_bytes` per token, with the copies into and out of
    /// the custom all-reduce workspace that SGLang's graphed decode issues
    /// around it (`sglang::memcpy_kernel`, 4 + 11 us at 576 rows on B300).
    fn ar(&self, prefix: &str, slot: &str, row_bytes: u32) -> Result<Option<ArOp>, BuildError> {
        if self.p.tp_size <= 1 {
            return Ok(None);
        }
        let name = Self::name(prefix, slot);
        let cfg = AllReduceKernelConfig {
            backends: self.p.backends.all_reduce.clone(),
            gpu_name: self.p.gpu_name.clone(),
            num_gpus: u32::from(self.p.tp_size),
            fabric: Fabric::Nvlink,
        };
        let ar = Op::new(name.clone(), Arc::new(AllReduceKernel::build(name, cfg, self.bridge)?));
        let copies = self.ew(prefix, &format!("{slot}_copies"), row_bytes, row_bytes)?;
        Ok(Some(ArOp { ar, copies, row_bytes }))
    }

    /// NCCL all-gather of `row_bytes`-wide rows, priced as bf16 rows of
    /// `row_bytes / 2` elements (the row kind keys bf16 widths; bytes match).
    fn ag(&self, prefix: &str, slot: &str, row_bytes: u32, max_rows: u32) -> Result<Option<Op<RowAllGatherKernel>>, BuildError> {
        if self.p.tp_size <= 1 {
            return Ok(None);
        }
        let name = Self::name(prefix, slot);
        let tp = u32::from(self.p.tp_size);
        let cfg = RowAllGatherKernelConfig {
            backends: self.p.backends.all_gather.clone(),
            gpu_name: self.p.gpu_name.clone(),
            num_gpus: tp,
            hidden_size: (row_bytes / 2).into(),
            dtype: DType::Bf16,
            fabric: Fabric::Nvlink.as_str().to_string(),
            max_total_tokens: max_rows.max(1) * tp,
        };
        Ok(Some(Op::new(name.clone(), Arc::new(RowAllGatherKernel::build(name, cfg, self.bridge)?))))
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_attn(
        &self,
        prefix: &str,
        slot: &str,
        heads: u32,
        kv_heads: u32,
        hd: u32,
        dtype: DType,
        window: Option<u32>,
        q_len: u32,
    ) -> Result<Op<PagedAttnBatchDecodeKernel>, BuildError> {
        let name = Self::name(prefix, slot);
        let backends = match window {
            None => self.p.backends.full_attn_decode.clone(),
            Some(_) => self.p.backends.attn.clone(),
        };
        let cfg = PagedAttnBatchDecodeKernelConfig {
            backends,
            gpu_name: self.p.gpu_name.clone(),
            num_qo_heads: heads.into(),
            num_kv_heads: kv_heads.into(),
            head_dim: hd.into(),
            q_dtype: dtype,
            kv_dtype: dtype,
            o_dtype: DType::Bf16,
            sliding_window: window,
            q_len: (q_len > 1).then_some(q_len),
        };
        Ok(Op::new(name.clone(), Arc::new(PagedAttnBatchDecodeKernel::build(name, cfg, self.bridge)?)))
    }

    fn prefill_attn(
        &self,
        prefix: &str,
        slot: &str,
        heads: u32,
        kv_heads: u32,
        hd: u32,
        window: Option<u32>,
    ) -> Result<Op<PagedAttnBatchPrefillKernel>, BuildError> {
        let name = Self::name(prefix, slot);
        let cfg = PagedAttnBatchPrefillKernelConfig {
            backends: self.p.backends.attn.clone(),
            gpu_name: self.p.gpu_name.clone(),
            num_qo_heads: heads.into(),
            num_kv_heads: kv_heads.into(),
            head_dim: hd.into(),
            q_dtype: DType::Fp8E4m3,
            kv_dtype: DType::Fp8E4m3,
            o_dtype: DType::Bf16,
            sliding_window: window,
        };
        Ok(Op::new(name.clone(), Arc::new(PagedAttnBatchPrefillKernel::build(name, cfg, self.bridge)?)))
    }
}

/// A TP all-reduce site: the all-reduce kernel and its workspace copies.
struct ArOp {
    ar: Op<AllReduceKernel>,
    copies: Op<ElementwiseKernel>,
    row_bytes: u32,
}

/// Largest message the custom all-reduce takes (SGLang CustomAllReduceV2 on
/// B300 TP8); above it NCCL runs in place, without copies.
const CUSTOM_AR_MAX_BYTES: u64 = 16 << 20;

fn compile_ar(op: &Option<ArOp>, b: &mut CostTreeBuilder, out: &mut Vec<CostNode>) {
    if let Some(op) = op {
        out.push(op.ar.compile(b));
        out.push(op.copies.compile(b));
    }
}

/// `t` tokens; `graph`: a decode-only step (CUDA graph), where the custom
/// all-reduce copies its input into the workspace and the result out
/// (two copies of the message, priced as one pass over `2 t` rows).
fn eval_ar(op: &Option<ArOp>, t: u32, graph: bool, ev: &mut Evaluator) {
    if let Some(op) = op {
        let bytes = u64::from(t) * u64::from(op.row_bytes);
        push(&op.ar, AllReduceKernelInput { message_size_bytes: bytes }, bytes == 0, ev);
        let copies = graph && bytes > 0 && bytes <= CUSTOM_AR_MAX_BYTES;
        push(&op.copies, ElementwiseKernelInput { num_tokens: 2 * t }, !copies, ev);
    }
}

fn eval_ag(op: &Option<Op<RowAllGatherKernel>>, tp: u32, rows: u32, ev: &mut Evaluator) {
    if let Some(op) = op {
        push(
            op,
            MoeEpCollectiveKernelInput {
                per_rank_tokens: vec![rows; tp as usize],
            },
            rows == 0,
            ev,
        );
    }
}

fn compile_opt<K: Probe>(op: &Option<Op<K>>, b: &mut CostTreeBuilder, out: &mut Vec<CostNode>) {
    if let Some(op) = op {
        out.push(op.compile(b));
    }
}

/// One step's attention view of a rank.
#[derive(Clone, Debug, Default)]
struct Step {
    /// Rows through every target layer (prefill tokens + verify rows, padded).
    rows: u32,
    /// Real (unpadded) rows: the CUDA-graph padding rows get no routes
    /// (`mask_topk_ids_padded_region`), so they never reach the experts.
    real_rows: u32,
    /// Verify requests `(final kv_len)` (padding rows carry no KV).
    decode_kv_lens: Vec<u32>,
    /// Padded decode request count (graph batch).
    decode_batch: u32,
    prefill_chunks: Vec<(u32, u32)>,
    /// Logits rows: verify rows + one per prefill chunk.
    logits_rows: u32,
    /// Requests the draft proposes a block for.
    draft_requests: u32,
    /// Context rows the draft encodes (every target row).
    draft_ctx_rows: u32,
    draft_mean_context: u32,
}

impl Step {
    /// A decode-only step replays a CUDA graph.
    fn graph(&self) -> bool {
        self.prefill_chunks.is_empty()
    }
}

// ---------------------------------------------------------------------------
// Target attention sublayer

struct Attn {
    swa: Option<u32>,
    q_len: u32,
    wqkv: Op<SingleGemmKernel>,
    qk_norm: Op<ElementwiseKernel>,
    rope: Option<Op<ElementwiseKernel>>,
    qkv_quant_store: Op<ElementwiseKernel>,
    decode: Op<PagedAttnBatchDecodeKernel>,
    prefill: Op<PagedAttnBatchPrefillKernel>,
    wo: Op<SingleGemmKernel>,
    ar: Option<ArOp>,
    norm_res: Op<ElementwiseKernel>,
}

impl Attn {
    fn build(mk: &Mk, prefix: &str, m: &ErgoModelCfg, swa: Option<u32>) -> Result<Self, BuildError> {
        let tp = u32::from(mk.p.tp_size);
        let h = m.hidden_size;
        let hq = m.num_attention_heads / tp;
        let hkv = m.num_key_value_heads / tp;
        let hd = m.head_dim;
        let qk = (hq + hkv) * hd * 2;
        let q_len = mk.p.draft_tokens + 1;
        Ok(Self {
            swa,
            q_len,
            wqkv: mk.gemm(prefix, "wqkv", (hq + 2 * hkv) * hd, h)?,
            // q/k head-dim RMSNorm: a contiguous copy then a norm, for q and k.
            qk_norm: mk.ew(prefix, "qk_norm", 2 * qk, 2 * qk)?,
            rope: match swa {
                Some(_) => Some(mk.ew(prefix, "rope", qk, qk)?),
                None => None,
            },
            // fused_fp8_qkv_kv_cache: BF16 q,k,v in; FP8 q out, FP8 k,v to the cache.
            qkv_quant_store: mk.ew(prefix, "qkv_quant_store", (hq + 2 * hkv) * hd * 2, (hq + 2 * hkv) * hd)?,
            decode: mk.decode_attn(prefix, "attn_decode", hq, hkv, hd, DType::Fp8E4m3, swa, q_len)?,
            prefill: mk.prefill_attn(prefix, "attn_prefill", hq, hkv, hd, swa)?,
            wo: mk.gemm(prefix, "wo", h, hq * hd)?,
            ar: mk.ar(prefix, "all_reduce", 2 * h)?,
            // _ergo_norm_residual_norm: norm(branch) blended into the fp32
            // residual, then the next sublayer's norm (bf16 out).
            norm_res: mk.ew(prefix, "norm_residual_norm", 6 * h, 6 * h)?,
        })
    }

    fn compile(&self, b: &mut CostTreeBuilder, label: String) -> CostNode {
        let mut c = vec![self.wqkv.compile(b), self.qk_norm.compile(b)];
        compile_opt(&self.rope, b, &mut c);
        c.extend([
            self.qkv_quant_store.compile(b),
            self.decode.compile(b),
            self.prefill.compile(b),
            self.wo.compile(b),
        ]);
        compile_ar(&self.ar, b, &mut c);
        c.push(self.norm_res.compile(b));
        CostNode::Labeled {
            label,
            child: Box::new(CostNode::Sum(c)),
        }
    }

    fn eval(&self, s: &Step, ev: &mut Evaluator) {
        let t = s.rows;
        let z = t == 0;
        push(&self.wqkv, SingleGemmKernelInput { m: t }, z, ev);
        push(&self.qk_norm, ElementwiseKernelInput { num_tokens: t }, z, ev);
        if let Some(op) = &self.rope {
            push(op, ElementwiseKernelInput { num_tokens: t }, z, ev);
        }
        push(&self.qkv_quant_store, ElementwiseKernelInput { num_tokens: t }, z, ev);
        // Decode / target verify: one trtllm-gen launch over the padded graph batch.
        let lens: Vec<u32> = match self.swa {
            Some(w) => {
                let cap = w + self.q_len - 1;
                s.decode_kv_lens.iter().map(|&l| l.min(cap)).collect()
            }
            None => s.decode_kv_lens.clone(),
        };
        let pad = s.decode_batch.saturating_sub(lens.len() as u32);
        let max_kv = lens.iter().copied().max().unwrap_or(0).max(self.q_len);
        let total: u64 = lens.iter().map(|&l| u64::from(l.max(self.q_len))).sum::<u64>()
            + u64::from(pad) * u64::from(self.q_len);
        push(
            &self.decode,
            PagedAttnBatchDecodeKernelInput {
                batch_size: s.decode_batch,
                max_kv_len: max_kv,
                total_kv_len: total,
            },
            s.decode_batch == 0,
            ev,
        );
        let reqs: Vec<(u32, u32)> = match self.swa {
            Some(w) => s
                .prefill_chunks
                .iter()
                .map(|&(p, a)| (p.min(w.saturating_sub(1)), a))
                .collect(),
            None => s.prefill_chunks.clone(),
        };
        push(
            &self.prefill,
            PagedAttnBatchPrefillKernelInput { requests: reqs },
            s.prefill_chunks.is_empty(),
            ev,
        );
        push(&self.wo, SingleGemmKernelInput { m: t }, z, ev);
        eval_ar(&self.ar, t, s.graph(), ev);
        push(&self.norm_res, ElementwiseKernelInput { num_tokens: t }, z, ev);
    }
}

// ---------------------------------------------------------------------------
// FFN sublayers

/// Layer 0: dense non-gated ReLU² MLP, TP-sharded intermediate.
struct DenseFfn {
    up: Op<SingleGemmKernel>,
    act: Op<ElementwiseKernel>,
    down: Op<SingleGemmKernel>,
    ar: Option<ArOp>,
    norm_res: Op<ElementwiseKernel>,
}

impl DenseFfn {
    fn build(mk: &Mk, prefix: &str, m: &ErgoModelCfg) -> Result<Self, BuildError> {
        let tp = u32::from(mk.p.tp_size);
        let h = m.hidden_size;
        let i = m.first_dense_intermediate_size / tp;
        Ok(Self {
            up: mk.gemm(prefix, "up", i, h)?,
            act: mk.ew(prefix, "relu2", 2 * i, 2 * i)?,
            down: mk.gemm(prefix, "down", h, i)?,
            ar: mk.ar(prefix, "all_reduce", 2 * h)?,
            norm_res: mk.ew(prefix, "norm_residual_norm", 6 * h, 6 * h)?,
        })
    }

    fn compile(&self, b: &mut CostTreeBuilder) -> CostNode {
        let mut c = vec![self.up.compile(b), self.act.compile(b), self.down.compile(b)];
        compile_ar(&self.ar, b, &mut c);
        c.push(self.norm_res.compile(b));
        CostNode::Sum(c)
    }

    fn eval(&self, t: u32, graph: bool, ev: &mut Evaluator) {
        let z = t == 0;
        push(&self.up, SingleGemmKernelInput { m: t }, z, ev);
        push(&self.act, ElementwiseKernelInput { num_tokens: t }, z, ev);
        push(&self.down, SingleGemmKernelInput { m: t }, z, ev);
        eval_ar(&self.ar, t, graph, ev);
        push(&self.norm_res, ElementwiseKernelInput { num_tokens: t }, z, ev);
    }
}

/// Layers 1..63: TP shared expert + MegaMoE on the rank's slice.
struct MoeFfn {
    tp: u32,
    cap: u32,
    shared_up: Op<SingleGemmKernel>,
    shared_act: Op<ElementwiseKernel>,
    shared_down: Op<SingleGemmKernel>,
    shared_ar: Option<ArOp>,
    router: Op<SingleGemmKernel>,
    route: Op<ElementwiseKernel>,
    pre_dispatch: Op<ElementwiseKernel>,
    mega_full: Op<MegaMoeRelu2PostnormKernel>,
    mega_tail: Op<MegaMoeRelu2PostnormKernel>,
    chunk_copy: Op<ElementwiseKernel>,
    combine: Op<ElementwiseKernel>,
    norm_res: Op<ElementwiseKernel>,
}

impl MoeFfn {
    fn build(mk: &Mk, prefix: &str, m: &ErgoModelCfg, demand: &ExpertDemand) -> Result<Self, BuildError> {
        let tp = u32::from(mk.p.tp_size);
        let h = m.hidden_size;
        let s = m.shared_intermediate_size / tp;
        let cap = mk.p.mega_moe_tokens_per_rank;
        let mega_name = Mk::name(prefix, "mega_moe");
        let mega_cfg = MegaMoeRelu2PostnormKernelConfig {
            backends: mk.p.backends.mega_moe.clone(),
            gpu_name: mk.p.gpu_name.clone(),
            ep_size: tp,
            hidden_size: h.into(),
            intermediate_size: m.moe_intermediate_size.into(),
            shared_intermediate_size: 0.into(),
            num_experts: m.num_experts,
            num_shared_experts: 0,
            top_k: m.num_experts_per_tok,
            activation_dtype: DType::Mxfp8E4m3,
            weight_dtype: DType::Mxfp4E2m1,
            shared_weight_dtype: DType::Bf16,
            max_tokens_per_rank: cap,
            expert_demand: demand.clone(),
            placement: SlotPlacement::Contiguous,
        };
        let mega = Arc::new(MegaMoeRelu2PostnormKernel::build(mega_name.clone(), mega_cfg, mk.bridge)?);
        let e = m.num_experts;
        let k = m.num_experts_per_tok;
        Ok(Self {
            tp,
            cap,
            shared_up: mk.gemm(prefix, "shared_up", s, h)?,
            shared_act: mk.ew(prefix, "shared_relu2", 2 * s, 2 * s)?,
            shared_down: mk.gemm(prefix, "shared_down", h, s)?,
            shared_ar: mk.ar(prefix, "shared_all_reduce", 2 * h)?,
            router: mk.gemm(prefix, "router", e, h)?,
            // route_warp (sigmoid top-k + bias) and the padded-row mask.
            route: mk.ew(prefix, "route_topk", 4 * e, 8 * k)?,
            // mega_moe_pre_dispatch: MXFP8 quantization into the symmetric buffer.
            pre_dispatch: mk.ew(prefix, "pre_dispatch", 2 * h + 8 * k, h + h / 32 + 8 * k)?,
            mega_full: Op::new(format!("{mega_name}_full"), Arc::clone(&mega)),
            mega_tail: Op::new(mega_name, mega),
            // A slice above the capacity runs as several launches whose
            // gathered outputs are copied into one [tp * slice, h] tensor.
            chunk_copy: mk.ew(prefix, "mega_moe_chunk_copy", 2 * h, 2 * h)?,
            // fused_rmsnorm over the shared output (one bf16 read + write per
            // token, 160 us at 16K tokens on B300); the routed sum is folded
            // into the following norm_residual_norm.
            combine: mk.ew(prefix, "shared_norm", 2 * h, 2 * h)?,
            norm_res: mk.ew(prefix, "norm_residual_norm", 6 * h, 6 * h)?,
        })
    }

    fn compile(&self, b: &mut CostTreeBuilder) -> CostNode {
        let mut c = vec![
            self.shared_up.compile(b),
            self.shared_act.compile(b),
            self.shared_down.compile(b),
        ];
        compile_ar(&self.shared_ar, b, &mut c);
        c.extend([
            self.router.compile(b),
            self.route.compile(b),
            self.pre_dispatch.compile(b),
            self.mega_full.compile(b),
            self.mega_tail.compile(b),
            self.chunk_copy.compile(b),
            self.combine.compile(b),
            self.norm_res.compile(b),
        ]);
        CostNode::Sum(c)
    }

    fn eval(&self, t: u32, real: u32, graph: bool, ev: &mut Evaluator) {
        let z = t == 0;
        push(&self.shared_up, SingleGemmKernelInput { m: t }, z, ev);
        push(&self.shared_act, ElementwiseKernelInput { num_tokens: t }, z, ev);
        push(&self.shared_down, SingleGemmKernelInput { m: t }, z, ev);
        eval_ar(&self.shared_ar, t, graph, ev);
        let slice = t.div_ceil(self.tp);
        let zs = slice == 0;
        push(&self.router, SingleGemmKernelInput { m: slice }, zs, ev);
        push(&self.route, ElementwiseKernelInput { num_tokens: slice }, zs, ev);
        push(&self.pre_dispatch, ElementwiseKernelInput { num_tokens: slice }, zs, ev);
        let full = slice / self.cap;
        let tail = slice % self.cap;
        push_n(
            &self.mega_full,
            MegaMoeRelu2PostnormKernelInput { num_tokens: self.cap },
            full,
            ev,
        );
        let tail_rows = mega_launch_rows(real, self.tp, slice, full * self.cap, tail);
        push(&self.mega_tail, MegaMoeRelu2PostnormKernelInput { num_tokens: tail_rows }, tail == 0, ev);
        let chunked = slice > self.cap;
        push(&self.chunk_copy, ElementwiseKernelInput { num_tokens: slice * self.tp }, !chunked, ev);
        push(&self.combine, ElementwiseKernelInput { num_tokens: t }, z, ev);
        push(&self.norm_res, ElementwiseKernelInput { num_tokens: t }, z, ev);
    }
}

/// Per-rank tokens a MegaMoE launch is priced at: the launch's real routed
/// tokens over all ranks, divided by the ranks (rounded, at least 1). Every rank
/// launches `chunk` rows, but rank r's real rows of the chunk starting at
/// `start` stop at T: at T = 9 on 8 ranks, ceil(9/8) = 2 rows each yet only 9
/// tokens (72 routes, not 128) reach the experts, and the weight-bound small
/// launch costs by routed rows.
fn mega_launch_rows(t: u32, tp: u32, slice: u32, start: u32, chunk: u32) -> u32 {
    let real: u32 = (0..tp)
        .map(|r| t.saturating_sub(r * slice + start).min(chunk))
        .sum();
    ((real + tp / 2) / tp).clamp(1, chunk.max(1))
}

// ---------------------------------------------------------------------------
// DSpark draft (SGLang)

struct Draft {
    num_layers: u32,
    block: u32,
    window: u32,
    tp: u32,
    draft_tokens: u32,
    // context fill (after verify)
    fc: Op<SingleGemmKernel>,
    hidden_norm: Op<ElementwiseKernel>,
    ctx_kv: Op<SingleGemmKernel>,
    ctx_kv_store: Op<ElementwiseKernel>,
    // block forward
    embed: Op<ElementwiseKernel>,
    embed_ar: Option<ArOp>,
    qkv: Op<SingleGemmKernel>,
    qk_norm_rope: Op<ElementwiseKernel>,
    kv_store: Op<ElementwiseKernel>,
    attn: Op<PagedAttnBatchDecodeKernel>,
    o_proj: Op<SingleGemmKernel>,
    attn_ar: Option<ArOp>,
    post_norm: Op<ElementwiseKernel>,
    gate_up: Op<SingleGemmKernel>,
    act: Op<ElementwiseKernel>,
    down: Op<SingleGemmKernel>,
    mlp_ar: Option<ArOp>,
    mlp_norm: Op<ElementwiseKernel>,
    lm_head: Op<SingleGemmKernel>,
    logits_ag: Option<Op<RowAllGatherKernel>>,
    markov: DsparkMarkovStepOp,
}

impl Draft {
    fn build(mk: &Mk, name: &str, d: &ErgoDsparkCfg) -> Result<Self, BuildError> {
        let tp = u32::from(mk.p.tp_size);
        let div = |what: &str, v: u32| {
            if v % tp != 0 {
                Err(fit_failed(format!("draft {what} {v} must divide by TP {tp}")))
            } else {
                Ok(v / tp)
            }
        };
        let hq = div("heads", d.num_attention_heads)?;
        let hkv = div("kv heads", d.num_key_value_heads)?;
        let inter = div("intermediate", d.intermediate_size)?;
        let vocab = div("vocab", d.vocab_size)?;
        let hd = d.head_dim;
        let h = d.hidden_size;
        let p = format!("{name}.draft");
        let l = format!("{p}.layers");
        let max_block_rows = mk.p.cuda_graph_bs.iter().copied().max().unwrap_or(64).max(64) * d.block_size;
        Ok(Self {
            num_layers: d.num_hidden_layers,
            block: d.block_size,
            window: d.sliding_window,
            tp,
            draft_tokens: mk.p.draft_tokens,
            fc: mk.gemm(&p, "fc", h, d.num_aux_layers * h)?,
            hidden_norm: mk.ew(&p, "hidden_norm", 2 * h, 2 * h)?,
            ctx_kv: mk.gemm(&l, "context_kv", 2 * hkv * hd, h)?,
            ctx_kv_store: mk.ew(&l, "context_kv_norm_rope_store", 4 * hkv * hd, 4 * hkv * hd)?,
            embed: mk.ew(&p, "mask_embedding", 8, 4 * h)?,
            embed_ar: mk.ar(&p, "embedding_all_reduce", 4 * h)?,
            qkv: mk.gemm(&l, "qkv_proj", (hq + 2 * hkv) * hd, h)?,
            qk_norm_rope: mk.ew(&l, "qk_norm_rope", 2 * (hq + hkv) * hd, 2 * (hq + hkv) * hd)?,
            kv_store: mk.ew(&l, "kv_store", 4 * hkv * hd, 4 * hkv * hd)?,
            attn: mk.decode_attn(&l, "attention", hq, hkv, hd, DType::Bf16, Some(d.sliding_window), d.block_size)?,
            o_proj: mk.gemm(&l, "o_proj", h, hq * hd)?,
            attn_ar: mk.ar(&l, "attn_all_reduce", 2 * h)?,
            post_norm: mk.ew(&l, "post_norm", 4 * h, 4 * h)?,
            gate_up: mk.gemm(&l, "gate_up", 2 * inter, h)?,
            act: mk.ew(&l, "silu_and_mul", 4 * inter, 2 * inter)?,
            down: mk.gemm(&l, "down", h, inter)?,
            mlp_ar: mk.ar(&l, "mlp_all_reduce", 2 * h)?,
            mlp_norm: mk.ew(&l, "mlp_norm", 4 * h, 4 * h)?,
            lm_head: mk.gemm(&p, "lm_head", vocab, h)?,
            logits_ag: mk.ag(&p, "logits_all_gather", 4 * vocab, max_block_rows)?,
            markov: DsparkMarkovStepOp::build(
                format!("{p}.markov"),
                DsparkMarkovStepConfig {
                    gpu_name: mk.p.gpu_name.clone(),
                    vocab_size: d.vocab_size,
                    markov_rank: d.markov_rank,
                    gemm_backends: mk.p.backends.gemm.clone(),
                    elementwise_backends: mk.p.backends.elementwise.clone(),
                },
                mk.bridge,
            )?,
        })
    }

    /// Slots are allocated in compile order, so this compiles every leaf in the
    /// order `eval` pushes it.
    fn compile(&self, b: &mut CostTreeBuilder) -> CostNode {
        let fc = self.fc.compile(b);
        let hidden_norm = self.hidden_norm.compile(b);
        let ctx_layer = CostNode::Sum(vec![self.ctx_kv.compile(b), self.ctx_kv_store.compile(b)]);
        let ctx = CostNode::Labeled {
            label: format!("draft_context [fc + {} layers K/V]", self.num_layers),
            child: Box::new(CostNode::Sum(vec![
                fc,
                hidden_norm,
                CostNode::Scale {
                    n: self.num_layers,
                    child: Box::new(ctx_layer),
                },
            ])),
        };
        let mut blk = vec![self.embed.compile(b)];
        compile_ar(&self.embed_ar, b, &mut blk);
        let mut layer = vec![
            self.qkv.compile(b),
            self.qk_norm_rope.compile(b),
            self.kv_store.compile(b),
            self.attn.compile(b),
            self.o_proj.compile(b),
        ];
        compile_ar(&self.attn_ar, b, &mut layer);
        layer.extend([
            self.post_norm.compile(b),
            self.gate_up.compile(b),
            self.act.compile(b),
            self.down.compile(b),
        ]);
        compile_ar(&self.mlp_ar, b, &mut layer);
        layer.push(self.mlp_norm.compile(b));
        blk.push(CostNode::Scale {
            n: self.num_layers,
            child: Box::new(CostNode::Sum(layer)),
        });
        blk.push(self.lm_head.compile(b));
        compile_opt(&self.logits_ag, b, &mut blk);
        blk.push(CostNode::Scale {
            n: self.draft_tokens,
            child: Box::new(self.markov.compile(b)),
        });
        let block = CostNode::Labeled {
            label: format!(
                "draft_block [{} SWA-{} BF16 layers, block {}, {} Markov steps]",
                self.num_layers, self.window, self.block, self.draft_tokens
            ),
            child: Box::new(CostNode::Sum(blk)),
        };
        CostNode::Sum(vec![ctx, block])
    }

    fn eval(&self, s: &Step, ev: &mut Evaluator) {
        let ctx = s.draft_ctx_rows;
        let zc = ctx == 0;
        push(&self.fc, SingleGemmKernelInput { m: ctx }, zc, ev);
        push(&self.hidden_norm, ElementwiseKernelInput { num_tokens: ctx }, zc, ev);
        push(&self.ctx_kv, SingleGemmKernelInput { m: ctx }, zc, ev);
        push(&self.ctx_kv_store, ElementwiseKernelInput { num_tokens: ctx }, zc, ev);

        let r = s.draft_requests;
        let q = r * self.block;
        let zq = q == 0;
        push(&self.embed, ElementwiseKernelInput { num_tokens: q }, zq, ev);
        eval_ar(&self.embed_ar, q, s.graph(), ev);
        push(&self.qkv, SingleGemmKernelInput { m: q }, zq, ev);
        push(&self.qk_norm_rope, ElementwiseKernelInput { num_tokens: q }, zq, ev);
        push(&self.kv_store, ElementwiseKernelInput { num_tokens: q }, zq, ev);
        let kv = s.draft_mean_context.min(self.window) + self.block;
        push(
            &self.attn,
            PagedAttnBatchDecodeKernelInput {
                batch_size: r,
                max_kv_len: kv,
                total_kv_len: u64::from(kv) * u64::from(r),
            },
            zq,
            ev,
        );
        push(&self.o_proj, SingleGemmKernelInput { m: q }, zq, ev);
        eval_ar(&self.attn_ar, q, s.graph(), ev);
        push(&self.post_norm, ElementwiseKernelInput { num_tokens: q }, zq, ev);
        push(&self.gate_up, SingleGemmKernelInput { m: q }, zq, ev);
        push(&self.act, ElementwiseKernelInput { num_tokens: q }, zq, ev);
        push(&self.down, SingleGemmKernelInput { m: q }, zq, ev);
        eval_ar(&self.mlp_ar, q, s.graph(), ev);
        push(&self.mlp_norm, ElementwiseKernelInput { num_tokens: q }, zq, ev);
        push(&self.lm_head, SingleGemmKernelInput { m: q }, zq, ev);
        eval_ag(&self.logits_ag, self.tp, q, ev);
        // SGLang's step (`dspark/markov_sample.py`): w1 gather, w2 projection,
        // then `_markov_sample_partial` adds the step bias inside the
        // sampling read and `_markov_sample_finish` picks the id; there is no
        // separate V-wide bias pass, so that slot is zero.
        let m = &self.markov;
        let zr = r == 0;
        push(&m.embed_gather, ElementwiseKernelInput { num_tokens: r }, zr, ev);
        push(&m.markov_w2, SingleGemmKernelInput { m: r }, zr, ev);
        push(&m.bias_add, ElementwiseKernelInput { num_tokens: r }, true, ev);
        push(&m.argmax, ElementwiseKernelInput { num_tokens: r }, zr, ev);
    }
}

// ---------------------------------------------------------------------------
// Model

pub struct ErgoSglangModel {
    name: String,
    parallel: ErgoSglangParallel,
    num_swa_moe_layers: u32,
    num_global_moe_layers: u32,
    num_aux_layers: u32,
    embed: Op<ElementwiseKernel>,
    embed_ar: Option<ArOp>,
    l0_norm: Op<ElementwiseKernel>,
    l0_attn: Attn,
    l0_ffn: DenseFfn,
    swa_attn: Attn,
    swa_ffn: MoeFfn,
    global_attn: Attn,
    global_ffn: MoeFfn,
    aux_capture: Op<ElementwiseKernel>,
    lm_head: Op<SingleGemmKernel>,
    logits_ag: Option<Op<RowAllGatherKernel>>,
    logits_process: Op<ElementwiseKernel>,
    grammar_mask: Op<ElementwiseKernel>,
    verify: Op<ElementwiseKernel>,
    draft: Draft,
    cost_flat: Vec<FlatCostNode>,
    n_slots: usize,
    kv_cache_layout: KvCacheLayout,
}

/// SGLang's KV for Ergo: FP8 everywhere (`--kv-cache-dtype fp8_e4m3`), in two
/// separate pools (`SWAKVPool`): the 16 global layers' full pool, which is the
/// budget this layout describes (`attn_gpu_memory_gb` = SGLang's logged full
/// pool tokens x 4096 B/GPU), and the 48 SWA-512 layers' pool sized by
/// `--swa-full-tokens-ratio`, which is not part of this budget and is assumed
/// large enough to keep every live context's windows: a context is resumable at
/// any page. A small SWA pool (the cookbook's ratio 0.03-0.05) evicts windows of
/// idle multi-turn sessions and lowers the hit rate; that is SGLang tuning
/// (use a larger ratio, e.g. 0.2), not modelled here. The DSpark draft KV lives in the draft
/// runner's own pool and is not charged here (as in the vLLM arch).
pub fn kv_cache_layout_for(model: &ErgoModelCfg, tp_size: u16) -> KvCacheLayout {
    let tp = u32::from(tp_size);
    let per_layer = 2 * u64::from(model.num_key_value_heads) * u64::from(model.head_dim);
    KvCacheLayout::new()
        .with_part(
            KvCachePart::per_token("target_global", u64::from(model.num_global_layers()) * per_layer, KvPrecision::FP8_E4M3)
                .sharded(tp),
        )
        .with_engine(EngineOverhead {
            block_tokens: Some(KV_PAGE_TOKENS),
            fixed_device_bytes: 0,
        })
}

pub fn build(
    name: String,
    model: &ErgoModelCfg,
    draft_cfg: &ErgoDsparkCfg,
    parallel: ErgoSglangParallel,
    demand: &ExpertDemand,
    bridge: &PerfApiBridge,
) -> Result<ErgoSglangModel, BuildError> {
    let tp = u32::from(parallel.tp_size);
    if tp == 0 {
        return Err(fit_failed("tp_size must be >= 1"));
    }
    for (what, v) in [
        ("num_attention_heads", model.num_attention_heads),
        ("num_key_value_heads", model.num_key_value_heads),
        ("vocab_size", model.vocab_size),
        ("first_dense_intermediate_size", model.first_dense_intermediate_size),
        ("shared_intermediate_size", model.shared_intermediate_size),
        ("num_experts", model.num_experts),
    ] {
        if v % tp != 0 {
            return Err(fit_failed(format!("{what} {v} must divide by TP {tp}")));
        }
    }
    if parallel.mega_moe_tokens_per_rank == 0 {
        return Err(fit_failed("mega_moe_tokens_per_rank must be > 0"));
    }
    if parallel.draft_tokens != draft_cfg.block_size {
        return Err(fit_failed(format!(
            "DSpark drafts its whole block: draft_tokens must be {}, got {}",
            draft_cfg.block_size, parallel.draft_tokens
        )));
    }
    let mk = Mk {
        p: &parallel,
        bridge,
    };
    let h = model.hidden_size;
    let vocab = model.vocab_size / tp;
    let pro = format!("{name}.prologue");
    let epi = format!("{name}.epilogue");
    let swa = Some(model.local_attention_window);
    let max_logits = parallel.max_rows();
    let mut out = ErgoSglangModel {
        embed: mk.ew(&pro, "embed_lookup", 8, 4 * h)?,
        embed_ar: mk.ar(&pro, "embed_all_reduce_fp32", 4 * h)?,
        l0_norm: mk.ew(&pro, "l0_attention_norm", 4 * h, 2 * h)?,
        l0_attn: Attn::build(&mk, &format!("{name}.layer_0.attn"), model, swa)?,
        l0_ffn: DenseFfn::build(&mk, &format!("{name}.layer_0.dense_mlp"), model)?,
        swa_attn: Attn::build(&mk, &format!("{name}.swa_moe_layers.attn"), model, swa)?,
        swa_ffn: MoeFfn::build(&mk, &format!("{name}.swa_moe_layers.moe"), model, demand)?,
        global_attn: Attn::build(&mk, &format!("{name}.global_moe_layers.attn"), model, None)?,
        global_ffn: MoeFfn::build(&mk, &format!("{name}.global_moe_layers.moe"), model, demand)?,
        aux_capture: mk.ew(&name, "aux_capture", 4 * h, 2 * h)?,
        lm_head: mk.gemm(&epi, "lm_head", vocab, h)?,
        logits_ag: mk.ag(&epi, "logits_all_gather", 4 * vocab, max_logits)?,
        logits_process: mk.ew(&epi, "logits_process", 4 * model.vocab_size, 4 * model.vocab_size)?,
        grammar_mask: mk.ew(&epi, "grammar_bitmask", 4 * model.vocab_size + model.vocab_size / 8, 4 * model.vocab_size)?,
        verify: mk.ew(&epi, "argmax_verify", 4 * model.vocab_size, 16)?,
        draft: Draft::build(&mk, &name, draft_cfg)?,
        name,
        num_swa_moe_layers: model.num_swa_moe_layers(),
        num_global_moe_layers: model.num_global_layers(),
        num_aux_layers: draft_cfg.num_aux_layers,
        cost_flat: Vec::new(),
        n_slots: 0,
        kv_cache_layout: kv_cache_layout_for(model, parallel.tp_size),
        parallel,
    };
    let tree = out.cost_tree();
    out.n_slots = tree.n_slots();
    out.cost_flat = tree.flatten();
    Ok(out)
}

impl ErgoSglangModel {
    pub fn cost_tree(&self) -> CostTree {
        let mut b = CostTreeBuilder::new();
        let mut pro = vec![self.embed.compile(&mut b)];
        compile_ar(&self.embed_ar, &mut b, &mut pro);
        pro.push(self.l0_norm.compile(&mut b));
        let prologue = CostNode::Labeled {
            label: "prologue".into(),
            child: Box::new(CostNode::Sum(pro)),
        };
        let l0 = CostNode::Labeled {
            label: "layer_0 [SWA-512 + dense ReLU2 MLP]".into(),
            child: Box::new(CostNode::Sum(vec![
                self.l0_attn.compile(&mut b, "attn".into()),
                self.l0_ffn.compile(&mut b),
            ])),
        };
        let swa = CostNode::Labeled {
            label: format!("swa_moe_layers [x{} SWA-512 + MegaMoE]", self.num_swa_moe_layers),
            child: Box::new(CostNode::Scale {
                n: self.num_swa_moe_layers,
                child: Box::new(CostNode::Sum(vec![
                    self.swa_attn.compile(&mut b, "attn".into()),
                    self.swa_ffn.compile(&mut b),
                ])),
            }),
        };
        let global = CostNode::Labeled {
            label: format!("global_moe_layers [x{} global + MegaMoE]", self.num_global_moe_layers),
            child: Box::new(CostNode::Scale {
                n: self.num_global_moe_layers,
                child: Box::new(CostNode::Sum(vec![
                    self.global_attn.compile(&mut b, "attn".into()),
                    self.global_ffn.compile(&mut b),
                ])),
            }),
        };
        let aux = CostNode::Scale {
            n: self.num_aux_layers,
            child: Box::new(self.aux_capture.compile(&mut b)),
        };
        let mut epi = vec![self.lm_head.compile(&mut b)];
        compile_opt(&self.logits_ag, &mut b, &mut epi);
        epi.extend([
            self.logits_process.compile(&mut b),
            self.grammar_mask.compile(&mut b),
            self.verify.compile(&mut b),
        ]);
        let epilogue = CostNode::Labeled {
            label: "epilogue [fp32 lm_head, logits all-gather, verify]".into(),
            child: Box::new(CostNode::Sum(epi)),
        };
        let draft = self.draft.compile(&mut b);
        b.finish(CostNode::Labeled {
            label: format!(
                "{} (ErgoSglangModel) [TP{} / EP{}, all-reduce TP; verify width {}]",
                self.name,
                self.parallel.tp_size,
                self.parallel.tp_size,
                self.parallel.draft_tokens + 1
            ),
            child: Box::new(CostNode::Sum(vec![prologue, l0, swa, global, aux, epilogue, draft])),
        })
    }

    fn pad_batch(&self, reqs: u32) -> u32 {
        if reqs == 0 {
            return 0;
        }
        self.parallel
            .cuda_graph_bs
            .iter()
            .copied()
            .find(|&b| b >= reqs)
            .unwrap_or(reqs)
    }

    fn normalize(&self, input: &SpeculativeArchInput) -> Result<Step, String> {
        if input.draft_tokens != self.parallel.draft_tokens {
            return Err(format!(
                "built for {} draft tokens, got {}",
                self.parallel.draft_tokens, input.draft_tokens
            ));
        }
        if input.groups.len() != 1 {
            return Err(format!("expected 1 attention group, got {}", input.groups.len()));
        }
        let g = &input.groups[0];
        let q = self.parallel.draft_tokens + 1;
        let mut prefill = 0u32;
        let mut ctx_sum = 0u64;
        for &(p, a) in &g.prefill_chunk_pairs {
            if a == 0 {
                return Err("a prefill chunk appends no tokens".into());
            }
            if p + a > self.parallel.max_model_len {
                return Err(format!("prefill context {} exceeds max_model_len", p + a));
            }
            prefill += a;
            ctx_sum += u64::from(p + a);
        }
        let mut decode_rows = 0u32;
        let mut lens = Vec::with_capacity(g.decode_requests.len());
        for d in &g.decode_requests {
            if d.kv_len == 0 || d.kv_len > self.parallel.max_model_len {
                return Err(format!("decode context {} out of range", d.kv_len));
            }
            decode_rows += d.query_len;
            lens.push(d.kv_len);
            ctx_sum += u64::from(d.kv_len);
        }
        if prefill + decode_rows != g.batch_tokens {
            return Err(format!(
                "batch_tokens {} != prefill+decode rows {}",
                g.batch_tokens,
                prefill + decode_rows
            ));
        }
        if g.batch_tokens == 0 {
            return Err("an iteration must carry at least one token".into());
        }
        // A decode-only step replays the CUDA graph of its padded batch.
        let decode_batch = if prefill == 0 { self.pad_batch(lens.len() as u32) } else { lens.len() as u32 };
        let pad_rows = (decode_batch - lens.len() as u32) * q;
        let requests = g.request_count();
        Ok(Step {
            rows: g.batch_tokens + pad_rows,
            real_rows: g.batch_tokens,
            decode_batch,
            decode_kv_lens: lens,
            prefill_chunks: g.prefill_chunk_pairs.clone(),
            logits_rows: decode_rows + pad_rows + g.prefill_chunk_pairs.len() as u32,
            draft_requests: if prefill == 0 { decode_batch } else { requests },
            draft_ctx_rows: g.batch_tokens + pad_rows,
            draft_mean_context: if requests == 0 { 0 } else { (ctx_sum / u64::from(requests)) as u32 },
        })
    }

    fn eval_step(&self, s: &Step, ev: &mut Evaluator) {
        let t = s.rows;
        let z = t == 0;
        push(&self.embed, ElementwiseKernelInput { num_tokens: t }, z, ev);
        eval_ar(&self.embed_ar, t, s.graph(), ev);
        push(&self.l0_norm, ElementwiseKernelInput { num_tokens: t }, z, ev);
        self.l0_attn.eval(s, ev);
        self.l0_ffn.eval(t, s.graph(), ev);
        self.swa_attn.eval(s, ev);
        self.swa_ffn.eval(t, s.real_rows, s.graph(), ev);
        self.global_attn.eval(s, ev);
        self.global_ffn.eval(t, s.real_rows, s.graph(), ev);
        push(&self.aux_capture, ElementwiseKernelInput { num_tokens: t }, z, ev);
        let l = s.logits_rows;
        let zl = l == 0;
        push(&self.lm_head, SingleGemmKernelInput { m: l }, zl, ev);
        eval_ag(&self.logits_ag, u32::from(self.parallel.tp_size), l, ev);
        push(&self.logits_process, ElementwiseKernelInput { num_tokens: l }, zl, ev);
        push(&self.grammar_mask, ElementwiseKernelInput { num_tokens: l }, zl, ev);
        push(&self.verify, ElementwiseKernelInput { num_tokens: l }, zl, ev);
        self.draft.eval(s, ev);
    }

    fn eval_checked(
        &self,
        s: &Step,
        slots: &mut Vec<LeafMetrics>,
        scratch: &mut Vec<LeafMetrics>,
        inputs: Option<&mut Vec<SlotInput>>,
    ) -> LeafMetrics {
        slots.clear();
        slots.resize(self.n_slots, LeafMetrics::ZERO);
        let mut ev = match inputs {
            Some(inputs) => Evaluator::with_inputs(slots, inputs),
            None => Evaluator::new(slots),
        };
        self.eval_step(s, &mut ev);
        assert_eq!(ev.filled(), self.n_slots, "eval must fill every compiled slot");
        drop(ev);
        CostTree::aggregate(&self.cost_flat, slots, scratch)
    }
}

impl SpeculativeUnifiedModel for ErgoSglangModel {
    fn check_input(&self, batch: &SpeculativeArchInput) -> std::result::Result<(), String> {
        self.normalize(batch).map(|_| ())
    }

    fn eval_speculative_iter(
        &self,
        batch: &SpeculativeArchInput,
        slots: &mut Vec<LeafMetrics>,
        scratch: &mut Vec<LeafMetrics>,
    ) -> LeafMetrics {
        let s = self
            .normalize(batch)
            .unwrap_or_else(|r| panic!("invalid ErgoSglangModel input: {r}"));
        self.eval_checked(&s, slots, scratch, None)
    }

    fn eval_speculative_iter_with_inputs(
        &self,
        batch: &SpeculativeArchInput,
        slots: &mut Vec<LeafMetrics>,
        scratch: &mut Vec<LeafMetrics>,
        inputs: &mut Vec<SlotInput>,
    ) -> LeafMetrics {
        inputs.clear();
        let s = self
            .normalize(batch)
            .unwrap_or_else(|r| panic!("invalid ErgoSglangModel input: {r}"));
        let total = self.eval_checked(&s, slots, scratch, Some(inputs));
        assert_eq!(inputs.len(), self.n_slots, "slot inputs must align with compiled slots");
        total
    }

    fn cost_log_manifest(&self) -> CostManifest {
        self.cost_tree().manifest()
    }

    fn kv_cache_layout(&self) -> KvCacheLayout {
        self.kv_cache_layout.clone()
    }

    fn max_model_len(&self) -> u32 {
        self.parallel.max_model_len
    }

    fn gpus_per_replica(&self) -> u16 {
        self.parallel.tp_size
    }

    fn num_attn_dp_groups(&self) -> u16 {
        1
    }

    fn num_attn_shards(&self) -> u16 {
        self.parallel.tp_size
    }

    fn drafting_slots_per_request(&self) -> u32 {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arch::contract::{SpeculativeArchGroupInput, SpeculativeDecodeInput};
    use crate::timing::routing::RoutingDistribution;
    use std::path::Path;

    fn root() -> &'static Path {
        Path::new(env!("CARGO_MANIFEST_DIR"))
    }

    fn built(cuda_graph_bs: Vec<u32>) -> ErgoSglangModel {
        let m = ErgoModelCfg::from_json(&root().join("model/config/ergo_mxfp4.json")).unwrap();
        let d = ErgoDsparkCfg::from_json(&root().join("model/config/ergo_dspark.json")).unwrap();
        let parallel = ErgoSglangParallel {
            tp_size: 8,
            gpu_name: "NVIDIA B300 SXM6 AC".into(),
            max_model_len: 262_144,
            chunked_prefill_size: 16_384,
            draft_tokens: 8,
            mega_moe_tokens_per_rank: DEFAULT_MEGA_MOE_TOKENS_PER_RANK,
            cuda_graph_bs,
            backends: ErgoSglangBackends::default(),
        };
        let demand = ExpertDemand::popularity(&RoutingDistribution::uniform(m.num_experts), m.num_moe_layers());
        build("ergo".into(), &m, &d, parallel, &demand, &PerfApiBridge::structure_only()).unwrap()
    }

    fn decode(n: u32, kv: u32) -> SpeculativeArchInput {
        SpeculativeArchInput {
            draft_tokens: 8,
            tokens_per_source_rank: vec![],
            groups: vec![SpeculativeArchGroupInput {
                batch_tokens: 9 * n,
                prefill_tokens: 0,
                decode_tokens: 9 * n,
                prefill_chunk_pairs: vec![],
                decode_requests: (0..n)
                    .map(|_| SpeculativeDecodeInput { kv_len: kv, query_len: 9, committed_rows: 1 })
                    .collect(),
                total_kv_len: kv * n,
            }],
        }
    }

    #[test]
    fn tree_names_the_sglang_graph_and_every_slot_is_filled() {
        let model = built(vec![]);
        let manifest = model.cost_log_manifest();
        let text = format!("{manifest:?}");
        for leaf in [
            "swa_moe_layers.attn.all_reduce",
            "swa_moe_layers.moe.shared_all_reduce",
            "swa_moe_layers.moe.mega_moe_full",
            "global_moe_layers.attn.attn_decode",
            "epilogue.logits_all_gather",
            "draft.markov",
            "draft.fc",
        ] {
            assert!(text.contains(leaf), "missing {leaf}");
        }
        let (mut slots, mut scratch, mut inputs) = (Vec::new(), Vec::new(), Vec::new());
        model.eval_speculative_iter_with_inputs(&decode(4, 2000), &mut slots, &mut scratch, &mut inputs);
        let prefill = SpeculativeArchInput {
            draft_tokens: 8,
            tokens_per_source_rank: vec![],
            groups: vec![SpeculativeArchGroupInput {
                batch_tokens: 16_384,
                prefill_tokens: 16_384,
                decode_tokens: 0,
                prefill_chunk_pairs: vec![(1000, 16_384)],
                decode_requests: vec![],
                total_kv_len: 0,
            }],
        };
        model.eval_speculative_iter_with_inputs(&prefill, &mut slots, &mut scratch, &mut inputs);
    }

    #[test]
    fn every_slot_is_evaluated_with_its_own_kernel_input() {
        // Slots are numbered in compile order and filled in eval order: a leaf
        // compiled out of eval order would silently take another leaf's time.
        let model = built(vec![]);
        let manifest = model.cost_log_manifest();
        let (mut slots, mut scratch, mut inputs) = (Vec::new(), Vec::new(), Vec::new());
        model.eval_speculative_iter_with_inputs(&decode(4, 2000), &mut slots, &mut scratch, &mut inputs);
        assert_eq!(manifest.slots.len(), inputs.len());
        for (leaf, input) in manifest.slots.iter().zip(&inputs) {
            let input = serde_json::to_value(input).unwrap();
            let want = match leaf.kind.as_str() {
                "single_gemm" => "m",
                "elementwise" | "mega_moe_relu2_postnorm" => "num_tokens",
                "all_reduce" => "message_size_bytes",
                "row_all_gather" => "per_rank_tokens",
                "paged_attn_batch_decode" => "max_kv_len",
                "paged_attn_batch_prefill" => "requests",
                other => panic!("unexpected kind {other}"),
            };
            assert!(input.get(want).is_some(), "{} ({}) got {input}", leaf.name, leaf.kind);
        }
    }

    #[test]
    fn decode_pads_to_the_graph_batch_and_megamoe_splits_by_capacity() {
        let model = built(vec![1, 2, 4, 8, 16]);
        let s = model.normalize(&decode(5, 1000)).unwrap();
        assert_eq!(s.decode_batch, 8);
        assert_eq!(s.rows, 72);
        assert_eq!(s.logits_rows, 72);
        // 16384 rows over TP8 = 2048 rows per rank: one 1920-row launch + 128.
        let slice = 16_384u32.div_ceil(8);
        assert_eq!((slice / 1920, slice % 1920), (1, 128));
        assert!(model.normalize(&SpeculativeArchInput { draft_tokens: 4, ..decode(1, 10) }).is_err());
        // bs1 verify: 9 rows, 2 per rank, but only 9 tokens are routed.
        assert_eq!(mega_launch_rows(9, 8, 2, 0, 2), 1);
        // bs5 padded to 8: 72 rows (9 per rank), 45 routed.
        assert_eq!(mega_launch_rows(45, 8, 9, 0, 9), 6);
        // 16384 tokens: the 128-row tail launch is full on every rank.
        assert_eq!(mega_launch_rows(16_384, 8, 2048, 1920, 128), 128);
        // 16297 tokens: the last rank holds 2031 rows, so 111 of its tail 118.
        assert_eq!(mega_launch_rows(16_297, 8, 2038, 1920, 118), (7 * 118 + 111 + 4) / 8);
    }

    #[test]
    fn kv_layout_is_the_fp8_full_pool_only() {
        let m = ErgoModelCfg::from_json(&root().join("model/config/ergo_mxfp4.json")).unwrap();
        let layout = kv_cache_layout_for(&m, 8);
        let json = serde_json::to_string(&layout).unwrap();
        // 16 global layers x 2 x 8 heads x 128 x 1 B = 4096 B per GPU at TP8,
        // SGLang's "Full KV Cache ... K size 41.39 GB" for 21.7 M tokens; the
        // SWA pool is not modelled (assumed large enough).
        assert!(json.contains("\"bytes_per_entry\":32768"), "{json}");
        assert!(!json.contains("target_swa"), "{json}");
    }
}
