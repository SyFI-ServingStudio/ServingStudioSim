//! Pipeline parallelism: each stage is one GPU with one or more contiguous runs of layers, recorded as one program. Layers, cut and
//! head use the same code as the whole model.
//!
//! A program's output ports are the tensors it sends: `to_next` to the next stage, `to_first` (folded split) from the last stage back
//! to the first. Bytes come from the ports' shapes and dtypes on this step's batch ([`value_bytes`]), not from a separate formula.
//! What to send follows from which stage holds each layer and who reads what ([`Placement::to_next`]).
//!
//! At a stage boundary the sender runs post and the receiver pre; the pair is priced as one fused launch, on the receiver's layer.
//! The pipeline worker counts queueing, overlap and transfer time; [`Pipeline::whole`] only sums the stages.

#[cfg(test)]
mod hop_tests;
#[cfg(test)]
mod tests;

use std::ops::Range;
use std::sync::Arc;

use contract::{IterwiseUnifiedModel, UnifiedArchInput};
use crate::config::DeepseekV41ModelCfg;
use crate::layers::attention::{AttentionBlock, ResidualStream, ROWS};
use crate::programs::whole_model::{DeepseekV41, Deployment, RankState};
use crate::rules::batch::{BatchRules, EVERY_ROW, HEAD_POST_ROWS, LATE, RUNS};
use crate::rules::engram_fetch::EngramFetch;
use crate::rules::pipeline::{CutHandoff, DeepseekV41VllmPpParallel, is_index_non_owner, kv_source_of, pipeline_rules};
use crate::rules::vllm::{DeepseekV41Step, NormalizedInput, group_back_pairs, normalize_step};
use contract::kv_layout::{KvCacheLayout, PipelineKvShares};
use kernel::bridge::DType;
use kernel::expert_demand::ExpertDemand;
use kernel::kernels::compressed_sparse_mla_rope_cast::{MXFP8_RECORD_BYTES, NVFP4_RECORD_BYTES};
use kernel::kernels::kv_compress_store::FP8_INDEXER_ROW_BYTES;
use kernel::{BuildError, CostManifest, CostNode, CostTree, Dim, FlatCostNode, LeafMetrics, PerfApiBridge, SlotInput};
use language::batch::{BatchPredicate, IterationBatch, RowCountSource};
use language::compile::{CompiledProgram, LayerFolding};
use language::config_constants::ConfigConstants;
use language::dsl::{self, program, Extent, Tensor, TensorInfo};
use language::compile::report::value_bytes;


// ───────────────────────── What stages send each other ─────────────────────────

/// Rows that continue past the cut (the last window rows of each request).
const CONTINUING_ROWS: RowCountSource = RowCountSource::Named("continuing_rows");
/// The other rows before the cut.
const ENDING_ROWS: RowCountSource = RowCountSource::Named("ending_rows");
/// Records of the cut layer's sliding window that the continuing rows read but do not contain.
const WINDOW_RECORDS: RowCountSource = RowCountSource::Named("window_records");
/// Rows of the layers after the cut, counted on the whole iteration's batch (the same number as the head's post rows).
const LATE_ROWS: RowCountSource = HEAD_POST_ROWS;

/// Compressed KV entries this step's new tokens complete, by position (a launch's count differs: at least one per chunk).
fn new_entries(compress_ratio: u32) -> RowCountSource {
    RowCountSource::Named(if compress_ratio == 2 { "new_entries_ratio2" } else { "new_entries_ratio1" })
}

/// What a run of layers needs from the previous stage besides the residual stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Reused {
    /// The top-k index an upstream indexer selected: the first layer here does not select its own.
    selected_index: bool,
    /// Candidate blocks computed upstream: a later layer still selects within them.
    candidate_blocks: bool,
}

/// One transfer between two stages.
#[derive(Clone, Debug, Default)]
struct Hop {
    /// Rows before the cut continue on a later stage.
    front: Option<Reused>,
    /// Rows after the cut continue on a later stage.
    late: Option<Reused>,
    /// The cut layer's input crosses this boundary.
    cut_input: Option<CutHandoff>,
    /// Compressed KV written upstream and read downstream: (layer that writes it, whether its index keys go too).
    kv_sources: Vec<(u32, bool)>,
}

/// Which stage holds each layer, and where the cut is.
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

    /// The stage that writes the cut layer's KV: with V3, the stage of the layer before the cut, which then sends it.
    fn cut_writer(&self) -> Option<u16> {
        self.cut.map(|cut| self.stage_of[if self.handoff == CutHandoff::V3 { cut as usize - 1 } else { cut as usize }])
    }

    fn writer(&self, source: u32) -> u16 {
        if self.cut == Some(source) { self.cut_writer().unwrap() } else { self.stage_of[source as usize] }
    }

    /// The compressed KV read by the layers that satisfy reads.
    fn kv_sources(&self, reads: impl Fn(u32, u16) -> bool) -> Vec<(u32, bool)> {
        self.model.kv_source_layer_ids.iter().filter_map(|&source| {
            let readers: Vec<u32> = (0..self.model.num_layers).filter(|&layer| kv_source_of(self.model, layer) == Some(source) && reads(layer, self.writer(source))).collect();
            (!readers.is_empty()).then(|| (source, readers.iter().any(|&layer| is_index_non_owner(self.model, layer))))
        }).collect()
    }

    /// From stage to stage + 1.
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

    /// Folded split: what the last stage returns to the first, for the next microbatch's back pass.
    fn to_first(&self) -> Option<Hop> {
        let hop = Hop {
            cut_input: self.cut.filter(|&cut| self.stage_of[cut as usize] < self.stage_of[cut as usize - 1]).map(|_| self.handoff),
            kv_sources: self.kv_sources(|reader, writer| self.stage_of[reader as usize] < writer),
            ..Hop::default()
        };
        (hop.cut_input.is_some() || !hop.kv_sources.is_empty()).then_some(hop)
    }
}

// ───────────────────────── One stage's forward ─────────────────────────

struct StageProgram {
    model: DeepseekV41,
    /// The layers it holds, split at the cut.
    front: Vec<usize>,
    late: Vec<usize>,
    /// This stage writes the cut layer's KV and gathers the continuing rows; it has its own attention weights if another holds that layer.
    cut_attention: Option<(usize, Option<AttentionBlock>)>,
    to_next: Option<Hop>,
    to_first: Option<Hop>,
}

impl StageProgram {
    /// The residual stream from another stage: hc streams and pre coefficients. The sender wrote back its last sublayer; pending only
    /// prices the fused launch. next is the first layer to run; if it does not select an index, one is received ([`Self::incoming_index`]).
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
                        // If the layer before the cut is not here, its output was received.
                        let input = if self.front.contains(&(cut - 1)) { front.clone().unwrap() } else {
                            // Rows before the cut. V2 sends it only for continuing rows, merged hidden for the rest; priced in full.
                            vec![dsl::on_batch(EVERY_ROW, || self.incoming("cut_input", *cut))]
                        };
                        match elsewhere {
                            None => {
                                remaining = &remaining[1..];
                                model.layer(*cut, &input, Some(&model.layers[cut].attention))
                            }
                            Some(attention) => {
                                let mut stream = dsl::in_layer(*cut, || model.cut(attention, input[0].stream));
                                // The cut layer selects its index on another stage.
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
            dsl::output_port("logits", vec![model.head(late.or(front).expect("the last stage has layers"), &[])]);
        }
        for (port, hop) in [("to_next", &self.to_next), ("to_first", &self.to_first)] {
            if let Some(hop) = hop {
                dsl::output_port(port, self.sent(port, hop, front, late));
            }
        }
    }

    /// The tensors of one transfer. All row counts are on the whole iteration's batch, so this step's batch gives a port's bytes.
    fn sent(&self, port: &str, hop: &Hop, front: Option<ResidualStream>, late: Option<ResidualStream>) -> Vec<Tensor> {
        let geometry = &self.model.deployment.geometry;
        let model = &geometry.model;
        let buffer = |name: &str, rows: RowCountSource, dims: Vec<Dim>, dtype: DType| {
            let shape = std::iter::once(Extent::BatchRows(rows)).chain(dims.into_iter().map(Extent::Fixed)).collect();
            dsl::uninitialized_activation(&format!("{port}.{name}"), shape, dtype, false)
        };
        // A row's state: hc streams and pre coefficients. State from earlier stages, untouched here, is forwarded at the same shape.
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
            // State of every row.
            Some(CutHandoff::V1) => sent.extend(state("cut_input", front, ROWS)),
            // Continuing rows carry their full state; the others only merged hidden, enough for the cut layer to write KV.
            Some(CutHandoff::V2) => {
                sent.extend(state("cut_input", front, CONTINUING_ROWS));
                sent.push(buffer("cut_input.collapsed", ENDING_ROWS, vec![geometry.hidden.clone()], DType::Bf16));
            }
            // KV is already written: send only the continuing rows and the earlier records in their windows.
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

// ───────────────────────── Compile and evaluate ─────────────────────────

/// One stage of the pipeline.
pub struct StageModel {
    rules: BatchRules,
    /// The most rows per request that pass the cut.
    window: u32,
    /// Folded split: layers after the cut sit on an earlier stage than their input, so prefill needs a deferred back pass.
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
        // A stage entirely before the cut ignores the back pass: it has no work in it.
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

    /// Bytes sent to the next stage; None for the last stage.
    pub fn send_bytes(&self, input: &UnifiedArchInput) -> Option<u64> {
        self.port_bytes(&self.to_next, input)
    }

    /// Bytes the last stage returns to the first in a folded split.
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
    fn max_running_requests(&self) -> Option<u32> {
        Some(self.rules.graphs.max_num_seqs())
    }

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

/// The whole pipeline as one iteration: the stages run in sequence, transfers excluded.
pub struct Pipeline {
    stages: Vec<Arc<StageModel>>,
    tree: CostTree,
    flat: Vec<FlatCostNode>,
    fork_accepts: bool,
    kv_cache_layout: KvCacheLayout,
    unique_kv_cache_layout: KvCacheLayout,
    hidden_row_bytes: u64,
}

/// Sums the stages' trees in order, shifting slot numbers.
fn sum_of_trees(trees: Vec<CostTree>, label: String) -> CostTree {
    fn shifted(node: CostNode, offset: usize) -> CostNode {
        let all = |children: Vec<CostNode>| children.into_iter().map(|child| shifted(child, offset)).collect();
        match node {
            CostNode::Leaf(slot) => CostNode::Leaf(slot + offset),
            CostNode::Sum(children) => CostNode::Sum(all(children)),
            CostNode::Max { overlap, children } => CostNode::Max { overlap, children: all(children) },
            CostNode::Parallel { contention, children } => CostNode::Parallel { contention, children: all(children) },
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
        // Whether this split is allowed, the replay rule and each stage's KV layout are engine rules.
        let engine = pipeline_rules(model, parallel, demand)?;
        let cut = engine.replay.map(|rule| rule.cut_layer);
        let placement = Placement { model, stage_of: engine.place, cut, handoff: parallel.cut_handoff };
        let last = engine.stages.len() - 1;
        let stages = engine.stages.iter().enumerate().map(|(index, stage)| {
            let deployment = Deployment::single_gpu(model, parallel, demand, fetch, engine.graphs.clone(), stage.kv_cache_layout.clone(), stage.replay_rule).with_constants(constants.clone());
            let rules = deployment.batch_rules();
            let segments: Vec<Range<u32>> = stage.layers.iter().map(|&(start, end)| start..end).collect();
            let (front, late): (Vec<u32>, Vec<u32>) = segments.iter().cloned().flatten().partition(|&layer| placement.is_front(layer));
            let indices = |layers: Vec<u32>| layers.into_iter().map(|layer| layer as usize).collect::<Vec<_>>();
            let recording = dsl::record(&parallel.gpu_name, || {
                dsl::provide_row_counts(crate::rules::batch::PROVIDED_ROW_COUNTS);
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
            // The analyzer reads the stage and layer range from this label.
            // The analyzer reads one range of layers; it refuses the list a folded stage has.
            let layers = match stage.layers.as_slice() {
                [(start, end)] => format!("{start}..{end}"),
                ranges => format!("{ranges:?}"),
            };
            let label = format!("{name} pipeline stage {index} of {} (DeepseekV41VllmPpStageModel) [layers {layers}; TP1/EP1 on one GPU, no collectives]", last + 1);
            Ok(Arc::new(StageModel { rules, window: engine.window, deferred_only: engine.deferred_only, kv_cache_layout: stage.kv_cache_layout.clone(), label, compiled, to_next, to_first }))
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

    /// Whether vLLM's fork can run this split.
    pub fn fork_accepts(&self) -> bool {
        self.fork_accepts
    }

    /// The cache of the stage with the most bytes per token: the pipeline's block pool holds the same number of tokens on every stage.
    pub fn pipeline_kv_cache_layout(&self) -> KvCacheLayout {
        self.stages.iter().map(|stage| &stage.kv_cache_layout).max_by_key(|layout| layout.per_token_bytes()).expect("a pipeline has stages").clone()
    }

    pub fn pipeline_kv_shares(&self) -> PipelineKvShares {
        PipelineKvShares { stages: self.stages.iter().map(|stage| stage.kv_cache_layout.clone()).collect(), unique: self.unique_kv_cache_layout.clone() }
    }

    /// Bytes of one residual-stream row at a boundary; used only for stages that do not report `pipeline_send_bytes`.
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
