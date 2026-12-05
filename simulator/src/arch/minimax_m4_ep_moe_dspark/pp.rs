//! Pure PP. Each stage owns its layer slice and its complete experts and KV.
//! The stage worker handles queueing, overlap and NVLink. The timing predictor
//! exposes the serial compute path of a single microbatch, grouped by stage.
use super::*;
use crate::arch::contract::{IterwiseUnifiedModel, UnifiedArchInput};
use crate::arch::glm52_vllm_nvfp4_pp_dsa_moe::eval_compiled;
use crate::arch::kv_layout::PipelineKvShares;
use std::sync::Arc;

#[derive(Clone, Copy)]
struct Stage {
    index: u16,
    dense: u32,
    moe: u32,
    head: bool,
    tail: bool,
}

impl Stage {
    fn compile(self, m: &MinimaxM4Model, b: &mut CostTreeBuilder) -> CostNode {
        let mut ops = Vec::new();
        if self.head {
            ops.push(m.embed_lookup.compile(b));
        }
        // A one-token suffix on a cached prefix uses the decode backend.
        // Its paged-logits metadata is prepared once on each physical GPU.
        if self.dense > 0 {
            ops.push(m.layer0_attn.compile(b));
            ops.push(m.dense_mlp.compile(b));
        }
        if self.dense > 1 {
            ops.push(CostNode::Scale {
                n: self.dense - 1,
                child: Box::new(CostNode::Sum(vec![
                    m.dense_attn.compile(b),
                    m.dense_mlp.compile(b),
                ])),
            });
        }
        for (attention, n) in self.moe_groups(m) {
            if n == 0 {
                continue;
            }
            let attn = attention.compile(b);
            let ffn = match (&m.moe_mega, &m.moe_ag) {
                (Some(op), _) => op.compile(b),
                (_, Some(op)) => op.compile(b),
                _ => unreachable!("one MoE implementation per stage"),
            };
            ops.push(CostNode::Scale {
                n,
                child: Box::new(CostNode::Sum(vec![attn, ffn])),
            });
        }
        if self.tail {
            ops.extend([
                m.final_norm.compile(b),
                m.lm_head.compile(b),
                m.batch_sharded_sample.compile(b),
            ]);
        }
        CostNode::Labeled {
            label: format!("stage_{}", self.index),
            child: Box::new(CostNode::Sum(ops)),
        }
    }

    fn moe_groups(self, m: &MinimaxM4Model) -> [(&AttnSublayer, u32); 2] {
        let first = u32::from(self.dense == 0);
        [(&m.layer0_attn, first), (&m.moe_attn, self.moe - first)]
    }

    fn eval(self, m: &MinimaxM4Model, g: &GroupStep, ev: &mut Evaluator) {
        let rows = g.num_tokens;
        if self.head {
            push(
                &m.embed_lookup,
                ElementwiseKernelInput { num_tokens: rows },
                false,
                ev,
            );
        }
        let dense_input = MinimaxM4DenseMlpTpWorkletInput {
            num_tokens: rows,
            shard_tokens: rows,
        };
        if self.dense > 0 {
            m.layer0_attn.eval(g, ev);
            m.dense_mlp.eval(&dense_input, ev);
        }
        if self.dense > 1 {
            m.dense_attn.eval(g, ev);
            m.dense_mlp.eval(&dense_input, ev);
        }
        for (attention, n) in self.moe_groups(m) {
            if n == 0 {
                continue;
            }
            attention.eval(g, ev);
            if let Some(op) = &m.moe_mega {
                op.eval(&MinimaxM4MegaMoeEpWorkletInput { rank_tokens: rows }, ev);
            } else if let Some(op) = &m.moe_ag {
                op.eval(
                    &MinimaxM4AgMoeEpWorkletInput {
                        per_rank_tokens: vec![rows],
                    },
                    ev,
                );
            }
        }
        if self.tail {
            push(
                &m.final_norm,
                ResidualRmsNormKernelInput { m: rows },
                false,
                ev,
            );
            push(
                &m.lm_head,
                SingleGemmKernelInput { m: g.logits_rows },
                false,
                ev,
            );
            push(
                &m.batch_sharded_sample,
                ElementwiseKernelInput {
                    num_tokens: g.logits_rows,
                },
                false,
                ev,
            );
        }
    }
}

pub struct Model {
    target: Arc<MinimaxM4TargetModel>,
    stages: Vec<Stage>,
    layout: KvCacheLayout,
    tree: CostTree,
    flat: Vec<FlatCostNode>,
}

impl Model {
    fn new(target: Arc<MinimaxM4TargetModel>, stages: Vec<Stage>, layout: KvCacheLayout) -> Self {
        let mut b = CostTreeBuilder::new();
        let nodes = stages
            .iter()
            .map(|s| s.compile(&target.0, &mut b))
            .collect();
        let tree = b.finish(CostNode::Sum(nodes));
        let flat = tree.flatten();
        Self {
            target,
            stages,
            layout,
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
                    stage.eval(&self.target.0, &step.groups[0], ev);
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
    fn kv_cache_layout(&self) -> KvCacheLayout {
        self.layout.clone()
    }
    fn num_attn_shards(&self) -> u16 {
        1
    }
    fn gpus_per_replica(&self) -> u16 {
        self.stages.len() as u16
    }
}

pub struct Pipeline {
    pub whole: Model,
    stages: Vec<Arc<Model>>,
    hidden: u32,
}

impl Pipeline {
    pub fn new(target: MinimaxM4Model, cfg: &MinimaxM4ModelCfg, pp: u16) -> Result<Self> {
        let count = u32::from(pp);
        ensure!(
            count > 0 && count <= cfg.num_hidden_layers,
            "PP depth must be between 1 and the number of layers"
        );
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
            start += layers;
            let stage = Stage {
                index,
                dense,
                moe,
                head,
                tail: index + 1 == pp,
            };
            let mut layout = target.kv_cache_layout();
            for part in &mut layout.parts {
                part.bytes_per_entry = part.bytes_per_entry / u64::from(cfg.num_hidden_layers)
                    * u64::from(dense + moe);
            }
            stages.push(Arc::new(Model::new(target.clone(), vec![stage], layout)));
            sections.push(stage);
        }
        let whole = Model::new(target.clone(), sections, target.kv_cache_layout());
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
        // After layer j, send its FFN output and its pre-FFN residual for the
        // next fused add + norm. The first two local indexers need x'_(j-1)
        // and x'_j (M4 report Eq. 6); the latter is already the residual.
        3 * 2 * u64::from(self.hidden)
    }
}
