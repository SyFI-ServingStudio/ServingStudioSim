//! 流水线并行：每个 stage 一个 GPU，拿一段或几段连续的层，录一个程序；层、cut 和头和整个模型用同一份代码。
//!
//! 一个程序的输出端口就是它送给别的 stage 的张量：`to_next` 给下一个 stage，`to_first`（折叠的切法）由最后一个 stage 送回第一个。
//! 传多少字节由端口里张量的 shape 和 dtype 在这一步的批次上算（[`value_bytes`]），不另写公式。哪些张量要传，由层在哪个 stage、
//! 谁读谁写推出（[`Placement::to_next`]）。
//!
//! 切开的边界上，发送方单独做 post、接收方单独做 pre；和不切时一样按融合的一次计价，记在接收方的层上（原 arch 的约定）。
//!
//! 排队、重叠和传输时间由流水线的 worker 计；[`Pipeline::whole`] 只把各 stage 依次相加。

use std::ops::Range;
use std::sync::Arc;

use crate::arch::contract::{IterwiseUnifiedModel, UnifiedArchInput};
use crate::arch::deepseek_v41_engram_fetch::EngramFetch;
use crate::arch::deepseek_v41_vllm::{group_back_pairs, normalize_step, DeepseekV41ModelCfg, DeepseekV41Step, NormalizedInput};
use crate::arch::deepseek_v41_vllm_pp::{self as pp_arch, is_index_non_owner, kv_source_of, layer_places, CutHandoff, DeepseekV41VllmPpParallel};
use crate::arch::kv_layout::{KvCacheLayout, PipelineKvShares};
use crate::timing::bridge::DType;
use crate::timing::expert_demand::ExpertDemand;
use crate::timing::kernels::compressed_sparse_mla_rope_cast::{MXFP8_RECORD_BYTES, NVFP4_RECORD_BYTES};
use crate::timing::kernels::kv_compress_store::FP8_INDEXER_ROW_BYTES;
use crate::timing::{BuildError, CostManifest, CostNode, CostTree, Dim, FlatCostNode, LeafMetrics, PerfApiBridge, SlotInput};
use crate::unison::batch::{BatchPredicate, IterationBatch, RowCountSource};
use crate::unison::compile::{CompiledProgram, LayerFolding};
use crate::unison::config_constants::ConfigConstants;
use crate::unison::dsl::{self, program, Extent, Tensor, TensorInfo};
use crate::unison::report::value_bytes;

use super::attention::{AttentionBlock, ResidualStream, ROWS};
use super::batch::{BatchRules, EVERY_ROW, HEAD_POST_ROWS, LATE, RUNS};
use super::model::{DeepseekV41, Deployment, RankState};

// ───────────────────────── stage 之间传什么 ─────────────────────────

/// 在 cut 之后还要接着跑的行（每个请求的最后 window 行）。
const CONTINUING_ROWS: RowCountSource = RowCountSource::Named("continuing_rows");
/// cut 之前的行里其余的。
const ENDING_ROWS: RowCountSource = RowCountSource::Named("ending_rows");
/// cut 层的滑窗里，接着跑的行要读、又不在它们自己里面的记录。
const WINDOW_RECORDS: RowCountSource = RowCountSource::Named("window_records");
/// cut 之后的层跑的行，在整个迭代的批次上（和写回头部的行数是同一个量）。
const LATE_ROWS: RowCountSource = HEAD_POST_ROWS;

/// 这一步的新 token 凑满了几条压缩 KV（按位置算，和一次发射写几条不同：那里每个块至少写一条）。
fn new_entries(compress_ratio: u32) -> RowCountSource {
    RowCountSource::Named(if compress_ratio == 2 { "new_entries_ratio2" } else { "new_entries_ratio1" })
}

/// 一段层接着上一个 stage 跑时，除了残差流还要的东西。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Reused {
    /// 上游 indexer 选出的 top-k 下标：接手的第一层自己不选。
    selected_index: bool,
    /// 上游算好的候选块：后面还有层在候选块里选。
    candidate_blocks: bool,
}

/// 两个 stage 之间的一次传输。
#[derive(Clone, Debug, Default)]
struct Hop {
    /// cut 之前的行还要在后面的 stage 上接着跑。
    front: Option<Reused>,
    /// cut 之后的行同上。
    late: Option<Reused>,
    /// cut 层的输入过这个边界。
    cut_input: Option<CutHandoff>,
    /// 上游写、下游读的压缩 KV：(写它的层, 要不要带 index key)。
    kv_sources: Vec<(u32, bool)>,
}

/// 层在哪个 stage，和 cut 在哪。
struct Placement<'a> {
    model: &'a DeepseekV41ModelCfg,
    stage_of: Vec<u16>,
    cut: Option<u32>,
    handoff: CutHandoff,
}

impl Placement<'_> {
    fn is_front(&self, layer: u32) -> bool {
        self.cut.is_none_or(|cut| layer < cut)
    }

    /// 在哪个 stage 上写 cut 层的 KV：V3 在 cut 前一层的 stage 上写好再传。
    fn cut_writer(&self) -> Option<u16> {
        self.cut.map(|cut| self.stage_of[if self.handoff == CutHandoff::V3 { cut as usize - 1 } else { cut as usize }])
    }

    fn writer(&self, source: u32) -> u16 {
        if self.cut == Some(source) { self.cut_writer().unwrap() } else { self.stage_of[source as usize] }
    }

    /// 满足条件的层读哪些压缩 KV。
    fn kv_sources(&self, reads: impl Fn(u32, u16) -> bool) -> Vec<(u32, bool)> {
        self.model.kv_source_layer_ids.iter().filter_map(|&source| {
            let readers: Vec<u32> = (0..self.model.num_layers).filter(|&layer| kv_source_of(self.model, layer) == Some(source) && reads(layer, self.writer(source))).collect();
            (!readers.is_empty()).then(|| (source, readers.iter().any(|&layer| is_index_non_owner(self.model, layer))))
        }).collect()
    }

    /// 从 stage 到 stage + 1。
    fn to_next(&self, stage: u16) -> Hop {
        let model = self.model;
        let is_upstream = |layer: u32| self.stage_of[layer as usize] <= stage;
        let continues = |front: bool| {
            let (done, remaining): (Vec<u32>, Vec<u32>) = (0..model.num_layers).filter(|&layer| self.is_front(layer) == front).partition(|&layer| is_upstream(layer));
            let next = *remaining.first().filter(|_| !done.is_empty())?;
            let candidate_source = model.candidate_source_layer_id;
            Some(Reused {
                selected_index: model.compress_ratios[next as usize] > 0 && !model.index_source_layer_ids.contains(&next),
                candidate_blocks: is_upstream(candidate_source) && remaining.iter().any(|&layer| layer > candidate_source && is_index_non_owner(model, layer)),
            })
        };
        Hop {
            front: continues(true),
            late: continues(false),
            cut_input: self.cut.filter(|&cut| is_upstream(cut - 1) && !is_upstream(cut)).map(|_| self.handoff),
            kv_sources: self.kv_sources(|reader, writer| writer <= stage && !is_upstream(reader)),
        }
    }

    /// 折叠的切法：最后一个 stage 送回第一个，给下一个 microbatch 的 back pass。
    fn to_first(&self) -> Option<Hop> {
        let hop = Hop {
            cut_input: self.cut.filter(|&cut| self.stage_of[cut as usize] < self.stage_of[cut as usize - 1]).map(|_| self.handoff),
            kv_sources: self.kv_sources(|reader, writer| self.stage_of[reader as usize] < writer),
            ..Hop::default()
        };
        (hop.cut_input.is_some() || !hop.kv_sources.is_empty()).then_some(hop)
    }
}

// ───────────────────────── 一个 stage 的 forward ─────────────────────────

struct StageProgram {
    model: DeepseekV41,
    /// 持有的层，在 cut 处分开。
    front: Vec<usize>,
    late: Vec<usize>,
    /// 在这个 stage 上写 cut 层的 KV、收集接着跑的行。cut 层自己在别的 stage 上时另有它的 attention 权重。
    cut_attention: Option<(usize, Option<AttentionBlock>)>,
    to_next: Option<Hop>,
    to_first: Option<Hop>,
}

impl StageProgram {
    /// 从别的 stage 收到的残差流：hc 路的流和 pre 系数。发送方已经写回最后一个子层，pending 只为融合计价而在。next 是接着跑的第一层，
    /// 它自己不选下标时，前面选好的也一起送来（[`Self::incoming_index`]）。
    fn incoming(&self, name: &str, next: usize) -> RankState {
        let geometry = &self.model.deployment.geometry;
        let row = |dims: Vec<Dim>| std::iter::once(Extent::BatchRows(ROWS)).chain(dims.into_iter().map(Extent::Fixed)).collect::<Vec<_>>();
        let streams = dsl::input_port(&format!("{name}.streams"), row(geometry.stream_row()), DType::Bf16, false);
        let pre = dsl::input_port(&format!("{name}.pre"), row(vec![geometry.hc.clone()]), DType::Fp32, false);
        let pending = dsl::omitted_writer(&format!("{name}.pending"), &[], geometry.row(geometry.hidden.clone()), DType::Bf16,
            "no such tensor: the sender has already added its last sublayer's output; the first launch here is priced as the fused one that adds it");
        let mixes = geometry.omitted_mixes(&format!("{name}.mixes"), &[pre],
            "only the pre coefficients are sent; post and res belong to the sender's last sublayer, whose output it has already added");
        RankState { stream: ResidualStream { streams, mixes, pending, selected_index: self.incoming_index(name, next) }, engram: Vec::new() }
    }

    fn incoming_index(&self, name: &str, next: usize) -> Option<Tensor> {
        let geometry = &self.model.deployment.geometry;
        let model = &geometry.model;
        let reuses_index = model.compress_ratios[next] > 0 && !model.index_source_layer_ids.contains(&(next as u32));
        reuses_index.then(|| dsl::input_port(&format!("{name}.selected_index"), geometry.row(model.index_topk), DType::Fp32, false))
    }

    #[program("forward")]
    fn forward(&self) {
        let model = &self.model;
        let mut front = if self.front.first() == Some(&0) {
            Some(model.first_layer())
        } else {
            let entries = if model.holds_engram() { dsl::when(&BatchPredicate::flag(RUNS), || model.engram_entries(model.engram_hash())) } else { Vec::new() };
            (!self.front.is_empty()).then(|| vec![RankState { engram: entries, ..self.incoming("front", self.front[0]) }])
        };
        for &layer in self.front.iter().filter(|&&layer| layer > 0) {
            front = front.map(|states| model.layer(layer, &states, None));
        }

        let mut late = None;
        if self.cut_attention.is_some() || !self.late.is_empty() {
            dsl::on_batch(LATE, || {
                let mut remaining = self.late.as_slice();
                late = Some(match &self.cut_attention {
                    None => vec![self.incoming("late", self.late[0])],
                    Some((cut, elsewhere)) => {
                        // cut 前一层不在这里时，它的输出是传来的。
                        let input = if self.front.contains(&(cut - 1)) { front.clone().unwrap() } else {
                            // cut 之前那份行的状态。V2 只传来接着跑的行的，其余的行只有合并后的 hidden；计价都按完整的一份。
                            vec![dsl::on_batch(EVERY_ROW, || self.incoming("cut_input", *cut))]
                        };
                        match elsewhere {
                            None => {
                                remaining = &remaining[1..];
                                model.layer(*cut, &input, Some(&model.layers[cut].attention))
                            }
                            Some(attention) => {
                                let mut stream = dsl::in_layer(*cut, || model.cut(attention, input[0].stream));
                                // cut 层在别的 stage 上选下标。
                                stream.selected_index = remaining.first().and_then(|&next| self.incoming_index("late", next));
                                vec![RankState { stream, engram: Vec::new() }]
                            }
                        }
                    }
                });
                for &layer in remaining {
                    late = late.take().map(|states| model.layer(layer, &states, None));
                }
            });
        }

        let stream = |states: &Option<Vec<RankState>>| states.as_ref().map(|states| states[0].stream);
        let (front, late) = (stream(&front), stream(&late));
        if model.has_head() {
            dsl::output_port("logits", vec![model.head(late.or(front).expect("最后一个 stage 有层"), &[])]);
        }
        for (port, hop) in [("to_next", &self.to_next), ("to_first", &self.to_first)] {
            if let Some(hop) = hop {
                dsl::output_port(port, self.sent(port, hop, front, late));
            }
        }
    }

    /// 一次传输里的张量。行数都是整个迭代的批次上的量，所以端口可以直接在这一步的批次上算字节。
    fn sent(&self, port: &str, hop: &Hop, front: Option<ResidualStream>, late: Option<ResidualStream>) -> Vec<Tensor> {
        let geometry = &self.model.deployment.geometry;
        let model = &geometry.model;
        let buffer = |name: &str, rows: RowCountSource, dims: Vec<Dim>, dtype: DType| {
            let shape = std::iter::once(Extent::BatchRows(rows)).chain(dims.into_iter().map(Extent::Fixed)).collect();
            dsl::uninitialized_activation(&format!("{port}.{name}"), shape, dtype, false)
        };
        // 一行的状态：hc 路的流和 pre 系数。从更早的 stage 传来、这里没碰过的，按同样的 shape 转发。
        let state = |name: &str, stream: Option<ResidualStream>, rows: RowCountSource| match stream {
            Some(stream) => [
                dsl::view_with_rows(stream.streams, rows, &format!("{port}.{name}.streams")),
                dsl::view_with_rows(dsl::part(stream.mixes, "pre"), rows, &format!("{port}.{name}.pre")),
            ],
            None => [buffer(&format!("{name}.streams"), rows, geometry.stream_row(), DType::Bf16), buffer(&format!("{name}.pre"), rows, vec![geometry.hc.clone()], DType::Fp32)],
        };
        let mut sent = Vec::new();
        for (name, reused, stream, rows) in [("front", hop.front, front, ROWS), ("late", hop.late, late, LATE_ROWS)] {
            let Some(reused) = reused else { continue };
            sent.extend(state(name, stream, rows));
            if reused.selected_index {
                sent.push(buffer(&format!("{name}.selected_index"), rows, vec![Dim::lit(model.index_topk)], DType::Fp32));
            }
            if reused.candidate_blocks {
                sent.push(buffer(&format!("{name}.candidate_blocks"), rows, vec![Dim::lit(model.candidate_topk_blocks)], DType::Fp32));
            }
        }
        match hop.cut_input {
            None => {}
            // 全部行的状态。
            Some(CutHandoff::V1) => sent.extend(state("cut_input", front, ROWS)),
            // 接着跑的行带完整状态，其余的行只带合并后的 hidden，够 cut 层写 KV。
            Some(CutHandoff::V2) => {
                sent.extend(state("cut_input", front, CONTINUING_ROWS));
                sent.push(buffer("cut_input.collapsed", ENDING_ROWS, vec![geometry.hidden.clone()], DType::Bf16));
            }
            // KV 已经写好：只传接着跑的行，和它们的滑窗里更早的记录。
            Some(CutHandoff::V3) => {
                sent.extend(state("cut_input", late, CONTINUING_ROWS));
                sent.push(buffer("cut_input.window", WINDOW_RECORDS, vec![Dim::lit(MXFP8_RECORD_BYTES)], DType::Int8));
            }
        }
        for &(source, index_keys) in &hop.kv_sources {
            let rows = new_entries(model.compress_ratios[source as usize]);
            sent.push(buffer(&format!("layer{source}.compressed_kv"), rows, vec![Dim::lit(NVFP4_RECORD_BYTES)], DType::Int8));
            if index_keys {
                sent.push(buffer(&format!("layer{source}.index_key"), rows, vec![Dim::lit(FP8_INDEXER_ROW_BYTES)], DType::Int8));
            }
        }
        sent
    }
}

// ───────────────────────── 编译和求值 ─────────────────────────

/// 流水线的一个 stage。
pub struct StageModel {
    rules: BatchRules,
    /// 每个请求过 cut 的行数上限。
    window: u32,
    /// 折叠的切法：cut 之后的层在它们的输入到达之前就排在前面的 stage 上，prefill 只能带着 deferred back pass 跑。
    deferred_only: bool,
    kv_cache_layout: KvCacheLayout,
    label: String,
    pub compiled: CompiledProgram,
    to_next: Option<Vec<TensorInfo>>,
    to_first: Option<Vec<TensorInfo>>,
}

impl StageModel {
    fn step(&self, input: &UnifiedArchInput) -> Result<(DeepseekV41Step, NormalizedInput), String> {
        let step = DeepseekV41Step::from_unified(input, self.rules.max_model_len)?;
        // 整个在 cut 之前的 stage 不管 back pass：那不是它的活。
        let back = if self.rules.replay.is_some() { group_back_pairs(input, self.rules.max_model_len)? } else { None };
        if self.deferred_only && back.is_none() && !step.prefill.is_empty() {
            return Err("a folded split runs prefill only with a deferred back pass".into());
        }
        let normalized = normalize_step(&self.rules.graphs, &step, 1, step.request_count(), self.rules.replay.as_ref(), back.as_deref());
        Ok((step, normalized))
    }

    pub fn iteration_batch(&self, input: &UnifiedArchInput) -> Result<IterationBatch, String> {
        let (step, normalized) = self.step(input)?;
        let front_rows = normalized.full.rows;
        let requests = || step.prefill.iter().chain(&step.decode);
        let continuing = if normalized.deferred {
            requests().map(|&(query, _)| query.min(self.window)).sum()
        } else {
            normalized.replay.as_ref().map_or(front_rows, |late| late.rows)
        }.min(front_rows);
        let window_records = step.prefill.iter().map(|&(query, _)| query.saturating_sub(self.window).min(self.window)).sum();
        let new_entries = |ratio: u32| requests().map(|&(query, end)| end / ratio - (end - query) / ratio).sum();
        Ok(self.rules.tensor_parallel_batch(&normalized)
            .with_row_count("continuing_rows", continuing)
            .with_row_count("ending_rows", front_rows - continuing)
            .with_row_count("window_records", window_records)
            .with_row_count("new_entries_ratio1", new_entries(1))
            .with_row_count("new_entries_ratio2", new_entries(2)))
    }

    fn valid_batch(&self, input: &UnifiedArchInput) -> IterationBatch {
        self.iteration_batch(input).unwrap_or_else(|reason| panic!("invalid DeepSeek-V4.1 PP stage input: {reason}"))
    }

    fn port_bytes(&self, port: &Option<Vec<TensorInfo>>, input: &UnifiedArchInput) -> Option<u64> {
        let values = port.as_ref()?;
        let batch = self.valid_batch(input);
        Some(values.iter().map(|value| value_bytes(value, &batch).unwrap_or_else(|| panic!("{}: no row count", value.name))).sum())
    }

    /// 送给下一个 stage 的字节；最后一个 stage 没有。
    pub fn send_bytes(&self, input: &UnifiedArchInput) -> Option<u64> {
        self.port_bytes(&self.to_next, input)
    }

    /// 折叠的切法里最后一个 stage 送回第一个的字节。
    pub fn return_bytes(&self, input: &UnifiedArchInput) -> Option<u64> {
        self.port_bytes(&self.to_first, input)
    }

    fn cost_tree(&self) -> CostTree {
        let mut tree = self.compiled.tree().clone();
        tree.root = CostNode::Labeled { label: self.label.clone(), child: Box::new(tree.root) };
        tree
    }
}

impl IterwiseUnifiedModel for StageModel {
    fn back_pass_window(&self) -> Option<u32> {
        Some(self.window)
    }

    fn check_input(&self, batch: &UnifiedArchInput) -> Result<(), String> {
        self.step(batch).map(|_| ())
    }

    fn eval_iter(&self, batch: &UnifiedArchInput, slots: &mut Vec<LeafMetrics>, scratch: &mut Vec<LeafMetrics>) -> LeafMetrics {
        self.compiled.eval(&self.valid_batch(batch), slots, scratch)
    }

    fn eval_iter_with_inputs(&self, batch: &UnifiedArchInput, slots: &mut Vec<LeafMetrics>, scratch: &mut Vec<LeafMetrics>, inputs: &mut Vec<SlotInput>) -> LeafMetrics {
        inputs.clear();
        self.compiled.eval_with_inputs(&self.valid_batch(batch), slots, scratch, inputs)
    }

    fn cost_log_manifest(&self) -> CostManifest {
        self.compiled.labeled_manifest(&self.label)
    }

    fn kv_cache_layout(&self) -> KvCacheLayout {
        self.kv_cache_layout.clone()
    }

    fn pipeline_send_bytes(&self, batch: &UnifiedArchInput) -> Option<u64> {
        self.send_bytes(batch)
    }

    fn gpus_per_replica(&self) -> u16 {
        1
    }

    fn num_attn_shards(&self) -> u16 {
        1
    }
}

/// 整条流水线看成一次迭代：各 stage 依次跑完，不含传输。
pub struct Pipeline {
    stages: Vec<Arc<StageModel>>,
    tree: CostTree,
    flat: Vec<FlatCostNode>,
    fork_accepts: bool,
    kv_cache_layout: KvCacheLayout,
    unique_kv_cache_layout: KvCacheLayout,
    hidden_row_bytes: u64,
}

/// 各 stage 的树依次相加，slot 号顺延。
fn sum_of_trees(trees: Vec<CostTree>, label: String) -> CostTree {
    fn shifted(node: CostNode, offset: usize) -> CostNode {
        let all = |children: Vec<CostNode>| children.into_iter().map(|child| shifted(child, offset)).collect();
        match node {
            CostNode::Leaf(slot) => CostNode::Leaf(slot + offset),
            CostNode::Sum(children) => CostNode::Sum(all(children)),
            CostNode::Max { overlap, children } => CostNode::Max { overlap, children: all(children) },
            CostNode::Parallel { overlap, children } => CostNode::Parallel { overlap, children: all(children) },
            CostNode::Scale { n, child } => CostNode::Scale { n, child: Box::new(shifted(*child, offset)) },
            CostNode::Labeled { label, child } => CostNode::Labeled { label, child: Box::new(shifted(*child, offset)) },
        }
    }
    let (mut children, mut slots) = (Vec::new(), Vec::new());
    for tree in trees {
        children.push(shifted(tree.root, slots.len()));
        slots.extend(tree.slots);
    }
    CostTree { root: CostNode::Labeled { label, child: Box::new(CostNode::Sum(children)) }, slots }
}

impl Pipeline {
    pub fn build(name: &str, model: &DeepseekV41ModelCfg, parallel: &DeepseekV41VllmPpParallel, demand: &ExpertDemand, constants: &ConfigConstants, fetch: EngramFetch, bridge: &PerfApiBridge) -> Result<Self, BuildError> {
        // 能不能这样切、replay 规则、各 stage 的 KV 布局都是引擎的规则，和原 arch 用同一份。
        let engine = pp_arch::build_configs(model, parallel, demand)?;
        let lists: Vec<Vec<(u32, u32)>> = engine.stages.iter().map(|stage| stage.layers.clone()).collect();
        let cut = engine.stages.iter().find_map(|stage| stage.replay_rule).map(|rule| rule.cut_layer);
        let placement = Placement { model, stage_of: layer_places(model.num_layers, &lists), cut, handoff: parallel.cut_handoff };
        let last = engine.stages.len() - 1;
        let stages = engine.stages.iter().enumerate().map(|(index, stage)| {
            let deployment = Deployment::single_gpu(model, parallel, demand, fetch, engine.graphs.clone(), stage.kv_cache_layout.clone(), stage.replay_rule).with_constants(constants.clone());
            let rules = deployment.batch_rules();
            let segments: Vec<Range<u32>> = stage.layers.iter().map(|&(start, end)| start..end).collect();
            let (front, late): (Vec<u32>, Vec<u32>) = segments.iter().cloned().flatten().partition(|&layer| placement.is_front(layer));
            let indices = |layers: Vec<u32>| layers.into_iter().map(|layer| layer as usize).collect::<Vec<_>>();
            let recording = dsl::record(&parallel.gpu_name, || {
                dsl::provide_row_counts(super::batch::PROVIDED_ROW_COUNTS);
                dsl::provide_row_counts(&[CONTINUING_ROWS, ENDING_ROWS, WINDOW_RECORDS, new_entries(1), new_entries(2)]);
                let cut_attention = cut.filter(|_| placement.cut_writer() == Some(index as u16)).map(|cut| {
                    let elsewhere = (!late.contains(&cut)).then(|| AttentionBlock::new(&format!("layers.{cut}.attention"), &deployment.geometry, model.layer_kind(cut), false));
                    (cut as usize, elsewhere)
                });
                StageProgram {
                    model: DeepseekV41::with_segments(deployment.clone(), &segments),
                    front: indices(front.clone()),
                    late: indices(late.clone()),
                    cut_attention,
                    to_next: (index != last).then(|| placement.to_next(index as u16)),
                    to_first: if index == last { placement.to_first() } else { None },
                }.forward();
            });
            let port = |name: &str| recording.programs[0].output_ports.iter().find(|(port, _)| port == name)
                .map(|(_, values)| values.iter().map(|value| recording.tensor_info(*value).clone()).collect::<Vec<_>>());
            let (to_next, to_first) = (port("to_next"), port("to_first"));
            let compiled = CompiledProgram::build(&recording, "forward", &format!("{name}.stage{index}"), LayerFolding::AllIdentical, &deployment.backend_defaults(&recording), bridge)?;
            // analyzer 从标签读 stage 和层的范围。
            let label = format!("{name} pipeline stage {index} of {} (DeepseekV41VllmPpStageModel) [layers {:?}; TP1/EP1 on one GPU, no collectives]", last + 1, stage.layers);
            Ok(Arc::new(StageModel { rules, window: engine.window, deferred_only: stage.deferred_only, kv_cache_layout: stage.kv_cache_layout.clone(), label, compiled, to_next, to_first }))
        }).collect::<Result<Vec<_>, BuildError>>()?;
        let tree = sum_of_trees(stages.iter().map(|stage| stage.cost_tree()).collect(), format!("{name} (DeepseekV41VllmPpModel) [PP{}; stages in sequence, no transfer]", last + 1));
        let hidden_row_bytes = u64::from(model.hc_mult) * (u64::from(model.hidden_size) * u64::from(DType::Bf16.size_bytes()) + u64::from(DType::Fp32.size_bytes()));
        Ok(Pipeline { flat: tree.flatten(), tree, stages, fork_accepts: engine.fork_accepts, kv_cache_layout: engine.kv_cache_layout, unique_kv_cache_layout: engine.unique_kv_cache_layout, hidden_row_bytes })
    }

    pub fn stages(&self) -> &[Arc<StageModel>] {
        &self.stages
    }

    pub fn pp_size(&self) -> u16 {
        self.stages.len() as u16
    }

    /// vLLM 的 fork 能不能跑这种切法。
    pub fn fork_accepts(&self) -> bool {
        self.fork_accepts
    }

    /// 每 token 字节最多的 stage 的 cache：流水线的一个块池在每个 stage 上放同样多的 token。
    pub fn pipeline_kv_cache_layout(&self) -> KvCacheLayout {
        self.stages.iter().map(|stage| &stage.kv_cache_layout).max_by_key(|layout| layout.per_token_bytes()).expect("流水线有 stage").clone()
    }

    pub fn pipeline_kv_shares(&self) -> PipelineKvShares {
        PipelineKvShares { stages: self.stages.iter().map(|stage| stage.kv_cache_layout.clone()).collect(), unique: self.unique_kv_cache_layout.clone() }
    }

    /// 边界上一行残差流的字节；只给没有报出 `pipeline_send_bytes` 的 stage 用。
    pub fn activation_bytes_per_token(&self) -> u64 {
        self.hidden_row_bytes
    }
}

impl IterwiseUnifiedModel for Pipeline {
    fn back_pass_window(&self) -> Option<u32> {
        self.stages[0].back_pass_window()
    }

    fn check_input(&self, batch: &UnifiedArchInput) -> Result<(), String> {
        self.stages.iter().try_for_each(|stage| stage.check_input(batch))
    }

    fn eval_iter(&self, batch: &UnifiedArchInput, slots: &mut Vec<LeafMetrics>, scratch: &mut Vec<LeafMetrics>) -> LeafMetrics {
        let (mut all, mut stage_slots) = (Vec::with_capacity(self.tree.n_slots()), Vec::new());
        for stage in &self.stages {
            stage.eval_iter(batch, &mut stage_slots, scratch);
            all.append(&mut stage_slots);
        }
        *slots = all;
        CostTree::aggregate(&self.flat, slots, scratch)
    }

    fn eval_iter_with_inputs(&self, batch: &UnifiedArchInput, slots: &mut Vec<LeafMetrics>, scratch: &mut Vec<LeafMetrics>, inputs: &mut Vec<SlotInput>) -> LeafMetrics {
        let (mut all, mut all_inputs) = (Vec::with_capacity(self.tree.n_slots()), Vec::with_capacity(self.tree.n_slots()));
        for stage in &self.stages {
            stage.eval_iter_with_inputs(batch, slots, scratch, inputs);
            all.append(slots);
            all_inputs.append(inputs);
        }
        (*slots, *inputs) = (all, all_inputs);
        CostTree::aggregate(&self.flat, slots, scratch)
    }

    fn cost_log_manifest(&self) -> CostManifest {
        let slot_origins = self.stages.iter().flat_map(|stage| stage.compiled.slot_origins()).cloned().collect();
        self.tree.manifest().with_slot_origins(slot_origins)
    }

    fn kv_cache_layout(&self) -> KvCacheLayout {
        self.kv_cache_layout.clone()
    }

    fn gpus_per_replica(&self) -> u16 {
        self.pp_size()
    }

    fn num_attn_shards(&self) -> u16 {
        self.pp_size()
    }
}
