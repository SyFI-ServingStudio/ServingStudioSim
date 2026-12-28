//! PP x (DP attention + EP MoE). Each stage owns a contiguous layer slice on
//! `dp` GPUs: attention, indexer, dense FFN, shared expert and router are
//! replicated on every stage GPU, and the stage's routed experts are split
//! EP=`dp` over them (MegaMoE over every rank's rows, as in the DP arch).
//! `dp = 1` is pure PP: one GPU per stage holding all its experts.
//!
//! The stage worker handles queueing, overlap and NVLink. A stage's `dp` GPUs
//! are `dp` attention-DP ranks (`num_attn_dp_groups`), as in the DP arch: the
//! head keeps one KV partition, queue and token budget per rank, places each
//! request on one rank, and hands the stage one group per rank in every
//! microbatch. Each rank holds the stage layout for its own requests. The
//! timing predictor exposes the serial compute path of a single microbatch,
//! grouped by stage. Prefill rows only (the decode side is another pool).

use super::*;
use crate::arch::glm52_vllm_nvfp4_pp_dsa_moe::eval_compiled;
use crate::contract::kv_layout::PipelineKvShares;
use crate::contract::{IterwiseUnifiedModel, UnifiedArchInput};
use anyhow::ensure;
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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
    /// `pp` contiguous slices of the layers, the remainder to the earliest
    /// stages.
    fn split(cfg: &MinimaxM4ModelCfg, pp: u16) -> Vec<Self> {
        let count = u32::from(pp);
        let dense_layers = cfg.num_dense_layers();
        let mut start = 0;
        (0..pp)
            .map(|index| {
                let layers = cfg.num_hidden_layers / count
                    + u32::from(u32::from(index) < cfg.num_hidden_layers % count);
                let dense = (start + layers).min(dense_layers) - start.min(dense_layers);
                let stage = Self {
                    index,
                    num_stages: pp,
                    start,
                    dense,
                    moe: layers - dense,
                    head: index == 0,
                    tail: index + 1 == pp,
                };
                start += layers;
                stage
            })
            .collect()
    }

    fn layers(self) -> u32 {
        self.dense + self.moe
    }

    /// The stage's tree. Every per-rank section is a `dp`-way `Max` over the
    /// stage's GPUs (a single child at `dp = 1`); MegaMoE is one EP leaf
    /// across them. Layer 0 keeps its own section on the stage that holds it.
    fn compile(self, m: &MinimaxM4Model, b: &mut CostTreeBuilder) -> CostNode {
        let mut ops = Vec::new();
        if self.head {
            ops.push(m.dp_max(b, |b| m.embed_lookup.compile(b)));
        }
        let mut dense = self.dense;
        if self.start == 0 && dense > 0 {
            ops.push(m.compile_dense_layer(&m.layer0_attn, b));
            dense -= 1;
        }
        if dense > 0 {
            ops.push(CostNode::Scale {
                n: dense,
                child: Box::new(m.compile_dense_layer(&m.dense_attn, b)),
            });
        }
        if self.moe > 0 {
            ops.push(CostNode::Scale {
                n: self.moe,
                child: Box::new(m.compile_moe_layer(b)),
            });
        }
        if self.tail {
            ops.push(m.dp_max(b, |b| {
                CostNode::Sum(vec![
                    m.final_norm.compile(b),
                    m.lm_head.compile(b),
                    m.batch_sharded_sample.compile(b),
                ])
            }));
        }
        // The analyzer reads the stage and its layer range from this label
        // (`analyzer/rust/src/optimality/pipeline.rs`).
        CostNode::Labeled {
            label: format!(
                "minimax_m4 pipeline stage {} of {} (MinimaxM4PpStage) [layers {}..{}: {} dense + {} MoE]",
                self.index,
                self.num_stages,
                self.start,
                self.start + self.layers(),
                self.dense,
                self.moe,
            ),
            child: Box::new(CostNode::Sum(ops)),
        }
    }

    /// Streams the leaves in [`Self::compile`] order: rank-major inside each
    /// `dp_max` section, MegaMoE once over every EP rank's rows.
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
        let mut dense = self.dense;
        if self.start == 0 && dense > 0 {
            m.eval_dense_layer(&m.layer0_attn, step, false, ev);
            dense -= 1;
        }
        if dense > 0 {
            m.eval_dense_layer(&m.dense_attn, step, false, ev);
        }
        if self.moe > 0 {
            m.eval_moe_layer(step, ev);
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

/// One stage (or, as `Pipeline::whole`, every stage in sequence).
pub struct Model {
    target: Arc<MinimaxM4TargetModel>,
    stages: Vec<Stage>,
    layout: KvCacheLayout,
    /// The whole pipeline's weights; `None` on a stage's own model.
    weights: Option<WeightLayout>,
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
            weights: None,
            hidden,
            tree,
            flat,
        }
    }

    /// One prefill group per attention-DP rank, each within the token budget.
    fn step(&self, batch: &UnifiedArchInput) -> std::result::Result<MultiStep, String> {
        let parallel = &self.target.0.parallel;
        let dp = usize::from(parallel.dp_size);
        if batch.groups.len() != dp {
            return Err(format!(
                "a MiniMax-M4 PP stage expects one group per attention rank ({dp}), got {}",
                batch.groups.len()
            ));
        }
        for group in &batch.groups {
            if group.decode_tokens != 0
                || !group.decode_kv_lens.is_empty()
                || group.batch_tokens != group.prefill_tokens
            {
                return Err("MiniMax-M4 PP accepts prefill rows only".into());
            }
            if group.batch_tokens > parallel.max_batch_tokens {
                return Err("PP rank microbatch exceeds the architecture token budget".into());
            }
        }
        self.target.step(batch)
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

    fn weight_layout(&self) -> Option<WeightLayout> {
        self.weights.clone()
    }

    /// Each stage rank sends its own rows to the same rank of the next stage,
    /// in parallel. The transfer spreads its bytes evenly over the stage's
    /// links, so the busiest rank's rows on every link pace it.
    fn pipeline_send_bytes(&self, batch: &UnifiedArchInput) -> Option<u64> {
        let step = self.step(batch).ok()?;
        let rows = step.groups.iter().map(|g| g.num_tokens).max()?;
        Some(u64::from(rows) * step.groups.len() as u64 * activation_bytes_per_token(self.hidden))
    }

    /// A stage's `dp` GPUs (times the stages, for the whole pipeline).
    fn gpus_per_replica(&self) -> u16 {
        self.stages.len() as u16 * self.target.0.parallel.dp_size
    }

    /// One attention-DP rank per stage GPU: the head keeps a KV partition,
    /// queue and budget for each.
    fn num_attn_dp_groups(&self) -> u16 {
        self.target.0.parallel.dp_size
    }

    /// Each rank's attention runs on its own GPU (also for the whole
    /// pipeline, whose stages run in sequence).
    fn num_attn_shards(&self) -> u16 {
        1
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
        ensure!(
            pp > 0 && u32::from(pp) <= cfg.num_hidden_layers,
            "PP depth must be between 1 and the number of layers"
        );
        ensure!(
            target.parallel.tp_size == 1 && target.parallel.draft_tokens == 0,
            "a MiniMax-M4 PP stage runs the target alone under DP attention (tp_size 1)"
        );
        let target = Arc::new(MinimaxM4TargetModel(target));
        let sections = Stage::split(cfg, pp);
        let stages = sections
            .iter()
            .map(|&stage| {
                // Each rank holds the stage's layers for its own requests.
                let mut layout = target.0.kv_cache_layout.clone();
                for part in &mut layout.parts {
                    part.bytes_per_entry = part.bytes_per_entry / u64::from(cfg.num_hidden_layers)
                        * u64::from(stage.layers());
                }
                Arc::new(Model::new(
                    target.clone(),
                    vec![stage],
                    layout,
                    cfg.hidden_size,
                ))
            })
            .collect();
        let layer_stages = sections
            .iter()
            .flat_map(|s| std::iter::repeat_n(u32::from(s.index), s.layers() as usize))
            .collect();
        let redundant = target
            .0
            .parallel
            .expert_placement
            .num_slots(cfg.n_routed_experts as usize) as u32
            - cfg.n_routed_experts;
        let mut whole = Model::new(
            target.clone(),
            sections,
            target.0.kv_cache_layout.clone(),
            cfg.hidden_size,
        );
        whole.weights = Some(
            cfg.weight_layout(
                &MinimaxM4WeightPlacement::pipeline(
                    layer_stages,
                    u32::from(target.0.parallel.dp_size),
                )
                .redundant(redundant),
            ),
        );
        Ok(Self {
            whole,
            stages,
            hidden: cfg.hidden_size,
        })
    }

    pub fn pp_size(&self) -> u16 {
        self.stages.len() as u16
    }

    pub fn stages(&self) -> &[Arc<Model>] {
        &self.stages
    }

    pub fn stage_kv_cache_layouts(&self) -> impl Iterator<Item = &KvCacheLayout> {
        self.stages.iter().map(|s| &s.layout)
    }

    /// The most constrained stage's cache: the remainder goes to the earliest
    /// stages, so stage zero holds a maximal share.
    pub fn pipeline_kv_cache_layout(&self) -> KvCacheLayout {
        self.stages[0].layout.clone()
    }

    pub fn pipeline_kv_shares(&self) -> PipelineKvShares {
        PipelineKvShares::without_copies(self.stages.iter().map(|s| s.layout.clone()).collect())
    }

    pub fn activation_bytes_per_token(&self) -> u64 {
        activation_bytes_per_token(self.hidden)
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{build_with, load_target, parallel};
    use super::*;
    use crate::contract::ArchGroupInput;

    fn pipeline(pp: u16, dp: u16) -> Pipeline {
        let model = build_with(MinimaxM4Parallel {
            draft_tokens: 0,
            ..parallel(1, dp)
        });
        Pipeline::new(model, &load_target(), pp).unwrap()
    }

    fn prefill(dp: usize, chunk: (u32, u32)) -> UnifiedArchInput {
        UnifiedArchInput {
            groups: (0..dp)
                .map(|_| ArchGroupInput {
                    batch_tokens: chunk.1,
                    prefill_tokens: chunk.1,
                    prefill_chunk_pairs: vec![chunk],
                    ..Default::default()
                })
                .collect(),
            ..Default::default()
        }
    }

    /// Stages split 68 layers contiguously, the remainder to the earliest;
    /// the 4 dense layers sit on the first stage, layer 0 in its own section.
    #[test]
    fn stages_place_contiguous_layers_with_the_dense_head_first() {
        let cfg = load_target();
        let split = |pp| -> Vec<(u32, u32, u32)> {
            Stage::split(&cfg, pp)
                .into_iter()
                .map(|s| (s.start, s.dense, s.moe))
                .collect()
        };
        assert_eq!(split(2), vec![(0, 4, 30), (34, 0, 34)]);
        assert_eq!(split(3), vec![(0, 4, 19), (23, 0, 23), (46, 0, 22)]);
        assert_eq!(split(8).iter().map(|s| s.1 + s.2).sum::<u32>(), 68);
        assert_eq!(split(8)[0], (0, 4, 5));
        let p = pipeline(2, 4);
        let names = |m: &Model| -> Vec<String> {
            m.cost_log_manifest()
                .slots
                .into_iter()
                .map(|s| s.name)
                .collect()
        };
        let first = names(&p.stages()[0]);
        let second = names(&p.stages()[1]);
        assert!(
            first.iter().any(|s| s.contains(".layer_0."))
                && first.iter().any(|s| s.contains(".prologue."))
        );
        assert!(!second
            .iter()
            .any(|s| s.contains(".layer_0.") || s.contains(".dense_layers.")));
        assert!(
            second.iter().any(|s| s.contains(".epilogue."))
                && !first.iter().any(|s| s.contains(".epilogue."))
        );
        let tree = p.stages()[1].tree.root.clone();
        let CostNode::Labeled { label, .. } = tree else {
            panic!("a stage root is its label")
        };
        assert_eq!(
            label,
            "minimax_m4 pipeline stage 1 of 2 (MinimaxM4PpStage) [layers 34..68: 0 dense + 34 MoE]"
        );
    }

    /// Each stage holds its layers' share of the KV; stage 0 is the largest.
    #[test]
    fn stage_layouts_hold_their_layer_share() {
        let p = pipeline(3, 4);
        let per_token = |l: &KvCacheLayout| l.parts[0].bytes_per_entry;
        let shares: Vec<u64> = p.stage_kv_cache_layouts().map(per_token).collect();
        assert_eq!(shares, vec![23 * 256, 23 * 256, 22 * 256]);
        assert_eq!(per_token(&p.pipeline_kv_cache_layout()), 23 * 256);
        for model in p.stages().iter().map(|s| s.as_ref()) {
            assert_eq!(
                (
                    model.gpus_per_replica(),
                    model.num_attn_dp_groups(),
                    model.num_attn_shards()
                ),
                (4, 4, 1)
            );
        }
        assert_eq!(
            (
                p.whole.gpus_per_replica(),
                p.whole.num_attn_dp_groups(),
                p.whole.num_attn_shards()
            ),
            (12, 4, 1)
        );
    }

    #[test]
    fn stages_evaluate_every_slot_and_reject_decode() {
        let p = pipeline(2, 4);
        let input = prefill(4, (4096, 2048));
        let (mut slots, mut scratch, mut inputs) = (Vec::new(), Vec::new(), Vec::new());
        for stage in p.stages().iter().map(|s| s.as_ref()).chain([&p.whole]) {
            stage.check_input(&input).unwrap();
            stage.eval_iter_with_inputs(&input, &mut slots, &mut scratch, &mut inputs);
            assert_eq!(inputs.len(), stage.cost_log_manifest().slots.len());
        }
        assert_eq!(
            p.stages()[0].pipeline_send_bytes(&input),
            Some(2048 * 4 * 3 * 2 * 7168)
        );
        // A microbatch may leave ranks idle: their sections and MoE rows are zero.
        let mut idle = prefill(4, (4096, 2048));
        idle.groups[1] = ArchGroupInput::default();
        idle.groups[3] = ArchGroupInput::default();
        for stage in p.stages() {
            stage.check_input(&idle).unwrap();
            stage.eval_iter_with_inputs(&idle, &mut slots, &mut scratch, &mut inputs);
        }
        let mut decode = prefill(4, (4096, 2048));
        decode.groups[0].decode_kv_lens = vec![100];
        decode.groups[0].decode_tokens = 1;
        decode.groups[0].batch_tokens += 1;
        assert!(p.stages()[0].check_input(&decode).is_err());
    }
}
