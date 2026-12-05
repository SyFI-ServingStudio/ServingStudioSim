//! PP x (DP attention + EP MoE). Each stage owns a contiguous layer slice on
//! `dp` GPUs: attention, indexer, dense FFN, shared expert and router are
//! replicated on every stage GPU, and the stage's routed experts are split
//! EP=`dp` over them (MegaMoE synchronized at the busiest rank, as in the DP
//! arch). `dp = 1` is pure PP: one GPU per stage holding all its experts.
//!
//! The stage worker handles queueing, overlap and NVLink, and treats a stage's
//! `dp` GPUs as one KV partition: the stage layout is spread (`sharded`) over
//! them, so the pipeline's KV and host-tier capacity are `dp` GPUs' worth.
//! Each microbatch is split over the stage's ranks here, whole requests only
//! (a chunk's KV stays on one rank), largest append first onto the least
//! loaded rank ([`rank_groups`]). The timing predictor exposes the serial
//! compute path of a single microbatch, grouped by stage.
use super::*;
use crate::arch::contract::{ArchGroupInput, IterwiseUnifiedModel, UnifiedArchInput};
use crate::arch::glm52_vllm_nvfp4_pp_dsa_moe::eval_compiled;
use crate::arch::kv_layout::PipelineKvShares;
use std::sync::Arc;

#[derive(Clone, Copy)]
struct Stage {
    index: u16,
    num_stages: u16,
    /// First decoder layer of the stage, in checkpoint numbering.
    start: u32,
    dense: u32,
    moe: u32,
    head: bool,
    tail: bool,
}

impl Stage {
    /// The stage's tree. Every per-rank section is a `dp`-way `Max` over the
    /// stage's GPUs (`MinimaxM4Model::dp_max`, a single child at `dp = 1`);
    /// MegaMoE is one EP leaf across them.
    fn compile(self, m: &MinimaxM4Model, b: &mut CostTreeBuilder) -> CostNode {
        let mut ops = Vec::new();
        if self.head {
            ops.push(m.dp_max(b, |b| m.embed_lookup.compile(b)));
        }
        // A one-token suffix on a cached prefix uses the decode backend.
        // Its paged-logits metadata is prepared once on each physical GPU.
        if self.dense > 0 {
            ops.push(m.compile_attn(&m.layer0_attn, b));
            ops.push(m.dp_max(b, |b| m.dense_mlp.compile(b)));
        }
        if self.dense > 1 {
            let attn = m.compile_attn(&m.dense_attn, b);
            let mlp = m.dp_max(b, |b| m.dense_mlp.compile(b));
            ops.push(CostNode::Scale {
                n: self.dense - 1,
                child: Box::new(CostNode::Sum(vec![attn, mlp])),
            });
        }
        if self.moe > 0 {
            // A stage without layer 0 builds the step's paged-logits schedule in
            // its first layer. Only that leaf keeps layer 0's location, so every
            // MoE layer's work stays under the MoE locations.
            if self.dense == 0 && m.layer0_attn.builds_decode_metadata() {
                ops.push(m.dp_max(b, |b| {
                    m.layer0_attn
                        .compile_decode_metadata(b)
                        .expect("the schedule leaf exists")
                }));
            }
            let attn = m.compile_attn(&m.moe_attn, b);
            let ffn = match (&m.moe_mega, &m.moe_ag) {
                (Some(op), _) => op.compile(b),
                (_, Some(op)) => op.compile(b),
                _ => unreachable!("one MoE implementation per stage"),
            };
            ops.push(CostNode::Scale {
                n: self.moe,
                child: Box::new(CostNode::Sum(vec![attn, ffn])),
            });
        }
        if self.tail {
            let epilogue = |b: &mut CostTreeBuilder| {
                vec![
                    m.final_norm.compile(b),
                    m.lm_head.compile(b),
                    m.batch_sharded_sample.compile(b),
                ]
            };
            if m.parallel.dp_size == 1 {
                ops.extend(epilogue(b));
            } else {
                ops.push(m.dp_max(b, |b| CostNode::Sum(epilogue(b))));
            }
        }
        // The analyzer reads the stage and its layer range from this label
        // (`analyzer/rust/src/optimality/pipeline.rs`).
        CostNode::Labeled {
            label: format!(
                "minimax_m4 pipeline stage {} of {} (MinimaxM4PpStage) [layers {}..{}: {} dense + {} MoE]",
                self.index,
                self.num_stages,
                self.start,
                self.start + self.dense + self.moe,
                self.dense,
                self.moe,
            ),
            child: Box::new(CostNode::Sum(ops)),
        }
    }

    /// Streams the leaves in [`Self::compile`] order: rank-major inside each
    /// `dp_max` section, MegaMoE once at the busiest EP rank's rows.
    fn eval(self, m: &MinimaxM4Model, step: &MultiStep, ev: &mut Evaluator) {
        if self.head {
            for g in &step.groups {
                push(
                    &m.embed_lookup,
                    ElementwiseKernelInput {
                        num_tokens: g.num_tokens,
                    },
                    g.num_tokens == 0,
                    ev,
                );
            }
        }
        let dense_inputs: Vec<_> = step
            .groups
            .iter()
            .map(|g| MinimaxM4DenseMlpTpWorkletInput {
                num_tokens: g.num_tokens,
                shard_tokens: g.num_tokens,
            })
            .collect();
        if self.dense > 0 {
            m.eval_attn(&m.layer0_attn, step, ev);
            for input in &dense_inputs {
                m.dense_mlp.eval(input, ev);
            }
        }
        if self.dense > 1 {
            m.eval_attn(&m.dense_attn, step, ev);
            for input in &dense_inputs {
                m.dense_mlp.eval(input, ev);
            }
        }
        if self.moe > 0 {
            if self.dense == 0 && m.layer0_attn.builds_decode_metadata() {
                for g in &step.groups {
                    m.layer0_attn.eval_decode_metadata(g, ev);
                }
            }
            m.eval_attn(&m.moe_attn, step, ev);
            if let Some(op) = &m.moe_mega {
                op.eval(
                    &MinimaxM4MegaMoeEpWorkletInput {
                        rank_tokens: step.ep_rank_tokens,
                    },
                    ev,
                );
            } else if let Some(op) = &m.moe_ag {
                op.eval(
                    &MinimaxM4AgMoeEpWorkletInput {
                        per_rank_tokens: step.ep_per_rank_tokens.clone(),
                    },
                    ev,
                );
            }
        }
        if self.tail {
            for g in &step.groups {
                push(
                    &m.final_norm,
                    ResidualRmsNormKernelInput { m: g.num_tokens },
                    g.num_tokens == 0,
                    ev,
                );
                push(
                    &m.lm_head,
                    SingleGemmKernelInput { m: g.logits_rows },
                    g.logits_rows == 0,
                    ev,
                );
                push(
                    &m.batch_sharded_sample,
                    ElementwiseKernelInput {
                        num_tokens: g.logits_rows,
                    },
                    g.logits_rows == 0,
                    ev,
                );
            }
        }
    }
}

/// One microbatch's requests over a stage's `dp` attention ranks: whole
/// prefill chunks (a chunk's KV stays on one rank), largest append first onto
/// the rank with the fewest rows so far (ties to the lower rank), each rank
/// keeping the microbatch's chunk order. `dp = 1` returns the group itself.
pub(super) fn rank_groups(group: &ArchGroupInput, dp: usize) -> Vec<ArchGroupInput> {
    if dp == 1 {
        return vec![group.clone()];
    }
    let chunks = &group.prefill_chunk_pairs;
    let mut order: Vec<usize> = (0..chunks.len()).collect();
    order.sort_by_key(|&i| std::cmp::Reverse(chunks[i].1));
    let mut rows = vec![0u32; dp];
    let mut owner = vec![0usize; chunks.len()];
    for i in order {
        let rank = (0..dp).min_by_key(|&r| (rows[r], r)).expect("dp >= 1");
        rows[rank] += chunks[i].1;
        owner[i] = rank;
    }
    let mut ranks = vec![ArchGroupInput::default(); dp];
    for (i, &pair) in chunks.iter().enumerate() {
        let g = &mut ranks[owner[i]];
        g.prefill_chunk_pairs.push(pair);
        g.prefill_tokens += pair.1;
        g.batch_tokens += pair.1;
    }
    ranks
}

pub struct Model {
    target: Arc<MinimaxM4TargetModel>,
    stages: Vec<Stage>,
    layout: KvCacheLayout,
    hidden: u32,
    tree: CostTree,
    flat: Vec<FlatCostNode>,
}

impl Model {
    fn new(
        target: Arc<MinimaxM4TargetModel>,
        stages: Vec<Stage>,
        layout: KvCacheLayout,
        hidden: u32,
    ) -> Self {
        let mut b = CostTreeBuilder::new();
        let mut nodes: Vec<CostNode> = stages
            .iter()
            .map(|s| s.compile(&target.0, &mut b))
            .collect();
        // A stage worker's root is its labeled stage, which names it a pipeline
        // stage; the whole-pipeline model (timing-predict) sums its stages.
        let root = if nodes.len() == 1 {
            nodes.pop().unwrap()
        } else {
            CostNode::Sum(nodes)
        };
        let tree = b.finish(root);
        let flat = tree.flatten();
        Self {
            target,
            stages,
            layout,
            hidden,
            tree,
            flat,
        }
    }

    fn step(&self, batch: &UnifiedArchInput) -> std::result::Result<MultiStep, String> {
        let [group] = batch.groups.as_slice() else {
            return Err("PP expects one prefill group".into());
        };
        if group.decode_tokens != 0
            || !group.decode_kv_lens.is_empty()
            || group.batch_tokens != group.prefill_tokens
        {
            return Err("MiniMax-M4 PP accepts prefill rows only".into());
        }
        if group.batch_tokens > self.target.0.parallel.max_batch_tokens {
            return Err("PP microbatch exceeds the architecture token budget".into());
        }
        let dp = usize::from(self.target.0.parallel.dp_size);
        if dp == 1 {
            return self.target.step(batch);
        }
        self.target.step(&UnifiedArchInput {
            groups: rank_groups(group, dp),
            ..Default::default()
        })
    }

    fn eval(
        &self,
        batch: &UnifiedArchInput,
        slots: &mut Vec<LeafMetrics>,
        scratch: &mut Vec<LeafMetrics>,
        inputs: Option<&mut Vec<SlotInput>>,
    ) -> LeafMetrics {
        let step = self.step(batch).expect("invalid PP prefill input");
        eval_compiled(
            &self.flat,
            self.tree.n_slots(),
            slots,
            scratch,
            inputs,
            |ev| {
                for stage in &self.stages {
                    stage.eval(&self.target.0, &step, ev);
                }
            },
        )
    }
}

impl IterwiseUnifiedModel for Model {
    fn check_input(&self, batch: &UnifiedArchInput) -> std::result::Result<(), String> {
        self.step(batch).map(|_| ())
    }
    fn eval_iter(
        &self,
        batch: &UnifiedArchInput,
        slots: &mut Vec<LeafMetrics>,
        scratch: &mut Vec<LeafMetrics>,
    ) -> LeafMetrics {
        self.eval(batch, slots, scratch, None)
    }
    fn eval_iter_with_inputs(
        &self,
        batch: &UnifiedArchInput,
        slots: &mut Vec<LeafMetrics>,
        scratch: &mut Vec<LeafMetrics>,
        inputs: &mut Vec<SlotInput>,
    ) -> LeafMetrics {
        self.eval(batch, slots, scratch, Some(inputs))
    }
    fn cost_log_manifest(&self) -> CostManifest {
        self.tree.manifest()
    }
    /// MSA2's necessary work is non-linear in the KV total (see the target).
    fn logs_decode_kv_lens(&self) -> bool {
        true
    }
    fn kv_cache_layout(&self) -> KvCacheLayout {
        self.layout.clone()
    }
    /// Each stage rank sends its own rows to the same rank of the next stage,
    /// in parallel. The transfer spreads its bytes evenly over the stage's
    /// links, so the busiest rank's rows on every link pace it.
    fn pipeline_send_bytes(&self, batch: &UnifiedArchInput) -> Option<u64> {
        let step = self.step(batch).ok()?;
        let rows = step.groups.iter().map(|g| g.num_tokens).max()?;
        Some(u64::from(rows) * step.groups.len() as u64 * activation_bytes_per_token(self.hidden))
    }
    /// A stage's `dp` GPUs (times the stages, for the whole pipeline). The
    /// worker keeps one KV partition per stage spread over them, so its
    /// attention shard count is the same.
    fn gpus_per_replica(&self) -> u16 {
        self.stages.len() as u16 * self.target.0.parallel.dp_size
    }
}

/// After layer j, send its FFN output and its pre-FFN residual for the next
/// fused add + norm. The first two local indexers need x'_(j-1) and x'_j (M4
/// report Eq. 6); the latter is already the residual.
fn activation_bytes_per_token(hidden: u32) -> u64 {
    3 * 2 * u64::from(hidden)
}

pub struct Pipeline {
    pub whole: Model,
    stages: Vec<Arc<Model>>,
    hidden: u32,
}

impl Pipeline {
    /// `pp` stages of `target`'s layers; each stage spans the target's
    /// `dp_size` attention ranks and its EP group.
    pub fn new(target: MinimaxM4Model, cfg: &MinimaxM4ModelCfg, pp: u16) -> Result<Self> {
        let count = u32::from(pp);
        ensure!(
            count > 0 && count <= cfg.num_hidden_layers,
            "PP depth must be between 1 and the number of layers"
        );
        ensure!(
            target.parallel.tp_size == 1
                && !target.parallel.owner_attention
                && !target.parallel.cp_prefill,
            "a MiniMax-M4 PP stage runs DP attention (tp_size 1)"
        );
        let dp = u32::from(target.parallel.dp_size);
        let target = Arc::new(MinimaxM4TargetModel(target));
        let mut stages = Vec::new();
        let mut sections = Vec::new();
        let mut start = 0;
        for index in 0..pp {
            let layers = cfg.num_hidden_layers / count
                + u32::from(u32::from(index) < cfg.num_hidden_layers % count);
            let dense =
                (start + layers).min(cfg.num_dense_layers()) - start.min(cfg.num_dense_layers());
            let moe = layers - dense;
            let head = index == 0;
            let stage = Stage {
                index,
                num_stages: pp,
                start,
                dense,
                moe,
                head,
                tail: index + 1 == pp,
            };
            start += layers;
            let mut layout = target.kv_cache_layout();
            for part in &mut layout.parts {
                part.bytes_per_entry = part.bytes_per_entry / u64::from(cfg.num_hidden_layers)
                    * u64::from(dense + moe);
            }
            // One KV partition over the stage's dp GPUs: requests spread whole.
            let layout = layout.sharded(dp);
            stages.push(Arc::new(Model::new(
                target.clone(),
                vec![stage],
                layout,
                cfg.hidden_size,
            )));
            sections.push(stage);
        }
        let whole = Model::new(
            target.clone(),
            sections,
            target.kv_cache_layout(),
            cfg.hidden_size,
        );
        Ok(Self {
            whole,
            stages,
            hidden: cfg.hidden_size,
        })
    }

    pub fn stages(&self) -> &[Arc<Model>] {
        &self.stages
    }
    pub fn pipeline_kv_cache_layout(&self) -> KvCacheLayout {
        // The remainder goes to the earliest stages. Stage zero has a maximal KV share.
        self.stages[0].kv_cache_layout()
    }
    pub fn pipeline_kv_shares(&self) -> PipelineKvShares {
        PipelineKvShares::without_copies(self.stages.iter().map(|s| s.kv_cache_layout()).collect())
    }
    pub fn activation_bytes_per_token(&self) -> u64 {
        activation_bytes_per_token(self.hidden)
    }
}
