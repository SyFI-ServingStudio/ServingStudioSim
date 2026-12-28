//! 把一个程序编译成 Sim 的 cost tree，并按迭代求值。
//!
//! 结构规则（建模决策，写在这里而不是每个 arch 里）：
//! - op 调用按录制顺序串行相加（Sum）；
//! - 时间由块级 DAG 定（[`crate::unison::blocks`]）：自成一体的 `dsl::start_async` 窗口编成 `Parallel{overlap}`，其余在发出点和
//!   wait 处切块。推理程序是单个块，每迭代走按层折叠的一棵 cost tree（折叠的层只算一次），cost_log 也靠它重算时间；
//!   切成几个块的程序（FSDP 训练），或窗口跨层的程序，总时间由 DAG 求，折叠的树只用来铸 slot、数 kernel 和加工作量；
//! - `dsl::per_rank` / `dsl::per_rank_with_local_batch` 的各 rank 编成 `Max`；
//! - 每个调用在自己批次路径（`dsl::per_rank_with_local_batch`、`dsl::on_batch`）指向的那份批次上求值，谓词在写 `when` 处的批次上判断，
//!   其余调用在整个迭代的批次上；
//! - `dsl::when` 不改变结构：里面的 slot 照常铸出，谓词不成立的迭代写零；
//! - `dsl::include_cost_if(false, …)` 里的 slot 编成 `Scale{0}`；
//! - 整层完全相同（名字、op 的折叠键、谓词、区域结构）的层合并成 `Scale{n}`，只建代表层的 kernel；
//!   合并相邻的还是全部相同的，由编译选项 [`LayerFolding`] 决定；
//! - 恒等调用不发射 kernel，不进 cost tree；
//! - 一个 `dsl::per_rank` 区域可以盖住好几层（每个 rank 自己跑完整个 draft 模型再等齐）：区域成一个 `Max`，层在每个 rank 里面折叠；
//! - 调用名和 op 都相同的调用共用一份建好的 op（各 rank、`AdjacentIdentical` 下不相邻的同构层），slot 仍各铸各的。

use std::collections::hash_map::Entry;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::ops::Range;
use std::sync::Arc;

use crate::timing::{BackendDefaults, BuildError, CostManifest, CostNode, CostTree, CostTreeBuilder, Evaluator, FlatCostNode, LeafMetrics, PerfApiBridge, SlotInput, SlotOrigin};
use crate::unison::batch::{BatchPath, BatchPredicate, IterationBatch, RowCountSource};
use crate::unison::blocks::{BlockPlan, ProgramBlocks, TreeScope};
pub use crate::unison::blocks::{ScheduleResult, ScheduledCall, StreamSummary};
use crate::unison::dsl::{self, async_scope_of, CallKind, Extent, RecordedCall, Recording, Scope};
use crate::unison::listing::{self, ProgramListing};
use crate::unison::op::workspace::{Workspace, WorkspaceParams, WorkspaceQuery};
use crate::unison::op::{BuiltOp, SlotLaunches};

/// 哪些同构层合并成一个 `Scale{n}`。只影响 cost tree 的形状（slot 数、名字、顺序），不影响计价：Sum 与顺序无关。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerFolding {
    /// 只合并相邻的同构层：slot 按层的顺序排，cost_log 能看出每段层的位置。
    AdjacentIdentical,
    /// 所有同构层合并成一组，放在这组第一层的位置：slot 最少（交错的混合层模型，例如 KDA / DSA 交替，差别很大）。
    AllIdentical,
}

/// 编译好的程序：建好的 op（按 slot 顺序）和铺平的 cost tree。
pub struct CompiledProgram {
    element_count_checks: Vec<CompiledElementCountCheck>,
    op_calls: Vec<CompiledOpCall>,
    /// 调用和谓词用到的批次路径，去重。
    batch_paths: Vec<BatchPath>,
    tree: CostTree,
    flat_cost_nodes: Vec<FlatCostNode>,
    /// The recorded calls each slot prices, by slot.
    slot_origins: Vec<SlotOrigin>,
    program_name: String,
    /// 不折叠的块级 DAG，树的叶子是同一批 slot。
    blocks: ProgramBlocks,
    /// 折叠的一棵 cost tree 不能表示这个程序的时间时：原因。这时总时间由 `blocks` 求。
    needs_blocks: Option<String>,
    /// Only in a program built inside `listing::collect`.
    listing: Option<ProgramListing>,
}

struct CompiledOpCall {
    built_op: Arc<dyn BuiltOp>,
    /// 谓词和它看的批次（[`CompiledProgram::batch_paths`] 的下标）。
    predicates: Vec<(BatchPredicate, usize)>,
    batch_index: usize,
    /// 前面已有同一个 op 在同一份批次、同样的谓词下的调用时：它的 slot。两次的结果必然相同，求值时直接抄
    /// （各层只有个别 op 不同、整层折叠不了的模型，其余的 op 每迭代也只求一次）。
    same_as_slots: Option<Range<usize>>,
}

/// 一段连续的调用。
struct LayerSegment {
    kind: SegmentKind,
    call_indices: Vec<usize>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SegmentKind {
    /// 都在同一层。
    Layer,
    /// 都在同一个 micro-batch 里、层外。
    MicroBatch,
    OutsideLayers,
    /// 整个是一个盖住不止一层的 per_rank 区域。
    RegionSpanningLayers,
}

/// 编译时的状态：铸 slot 的 builder 和按 slot 顺序收集的 op。
struct Compiler<'a> {
    recording: &'a Recording,
    model_name: &'a str,
    folding: LayerFolding,
    backend_defaults: &'a BackendDefaults,
    bridge: &'a PerfApiBridge,
    builder: CostTreeBuilder,
    op_calls: Vec<CompiledOpCall>,
    batch_paths: Vec<BatchPath>,
    /// (调用名, op 的折叠键) → 建好的 op。两者相同的调用共用一份：`dsl::per_rank` 的每个 rank 各铸自己的 slot，但不各建一份
    /// 一样的 kernel，构建和每迭代的求值都省内存。
    built_ops: HashMap<(String, String), Arc<dyn BuiltOp>>,
    /// (op 的地址, 批次, 谓词) → 第一个这样的调用的 slot。见 [`CompiledOpCall::same_as_slots`]。
    first_slots: HashMap<(*const (), usize, String), Range<usize>>,
    /// 每个已编译的 op 调用（`recording.calls` 的下标）的子树，块级 DAG 用。
    call_nodes: HashMap<usize, CostNode>,
    /// 每个调用在 cost tree 里的结构区域，下标同 `recording.calls`。
    tree_scopes: Vec<Vec<TreeScope>>,
    /// 盖住不止一层的 per_rank 区域。这样的区域先成节点，层在每个 rank 里面折叠。
    regions_spanning_layers: BTreeSet<usize>,
}

impl CompiledProgram {
    /// 编译 `recording` 里名为 `program` 的程序。slot 名是 `{model_name}.{调用名}`。每个 kernel 的候选 backend
    /// 按 (调用名, L1 kind, compute dtype) 查 `backend_defaults`，preset 的按 slot 名覆盖由 `bridge` 在其上处理。
    pub fn build(recording: &Recording, program: &str, model_name: &str, folding: LayerFolding, backend_defaults: &BackendDefaults,
        bridge: &PerfApiBridge) -> Result<Self, BuildError> {
        let program_index = recording.program_index(program);
        reject_unknown_backend_calls(recording, backend_defaults, program)?;
        reject_undeclared_row_counts(recording, program_index, program)?;
        let block_plan = BlockPlan::new(recording, program_index)
            .map_err(|reason| BuildError::InvalidProgram { program: program.to_string(), reason })?;
        let (tree_scopes, needs_blocks) = match block_plan.tree_scopes(recording) {
            Ok(tree_scopes) => (tree_scopes, None),
            // 树只用来铸 slot、折叠和数 kernel，async 的调用就地排在序列里。
            Err(reason) => (rank_scopes(recording), Some(reason)),
        };
        let mut compiler = Compiler { recording, model_name, folding, backend_defaults, bridge, builder: CostTreeBuilder::new(), op_calls: Vec::new(), batch_paths: Vec::new(),
            built_ops: HashMap::new(), first_slots: HashMap::new(), call_nodes: HashMap::new(), regions_spanning_layers: regions_spanning_layers(recording, &tree_scopes, program_index), tree_scopes };
        let op_call_indices: Vec<usize> = recording.calls.iter().enumerate()
            .filter(|(_, call)| call.program_index == program_index && call.kind == CallKind::Op)
            .map(|(call_index, _)| call_index)
            .collect();
        let children = compiler.compile_folding_layers(&op_call_indices, 0)?;
        let element_count_checks = compiler.element_count_checks(program_index);
        let root = CostNode::Labeled { label: format!("{model_name} [{program}]"), child: Box::new(CostNode::Sum(children)) };
        let tree = compiler.builder.finish(root);
        let flat_cost_nodes = tree.flatten();
        let blocks = block_plan.lower(&compiler.call_nodes);
        let slot_origins = slot_origins(recording, &op_call_indices, &blocks.call_slot_indices(), tree.n_slots());
        Ok(CompiledProgram { element_count_checks, op_calls: compiler.op_calls, batch_paths: compiler.batch_paths, tree, flat_cost_nodes, slot_origins, program_name: program.to_string(), blocks, needs_blocks,
            listing: listing::is_collecting().then(|| ProgramListing::new(recording, program_index, model_name)) })
    }

    pub fn tree(&self) -> &CostTree {
        &self.tree
    }

    /// cost_log 的 manifest：由每个 slot 的时间按这棵树重算总时间。只有一棵树能表示时间的程序才有。
    pub fn manifest(&self) -> CostManifest {
        if let Some(reason) = &self.needs_blocks {
            panic!("{} 的总时间由块级 DAG 求，一棵树的 manifest 重算不出来：{reason}", self.program_name);
        }
        self.tree.manifest().with_slot_origins(self.slot_origins.clone())
    }

    /// [`manifest`](Self::manifest) under a root label of the deployment's own.
    pub fn labeled_manifest(&self, label: &str) -> CostManifest {
        let mut manifest = self.manifest();
        manifest.node_labels[0] = Some(label.to_string());
        manifest
    }

    pub fn slot_origins(&self) -> &[SlotOrigin] {
        &self.slot_origins
    }

    pub fn n_slots(&self) -> usize {
        self.tree.n_slots()
    }

    /// 一次迭代：按 slot 顺序求每个 op（谓词不成立的写零），再按 cost tree 汇总；多个块的程序，时间由块级 DAG 求。
    pub fn eval(&self, batch: &IterationBatch, slots: &mut Vec<LeafMetrics>, scratch: &mut Vec<LeafMetrics>) -> LeafMetrics {
        if self.listing.is_some() {
            return self.eval_with_inputs(batch, slots, scratch, &mut Vec::new());
        }
        slots.clear();
        slots.resize(self.n_slots(), LeafMetrics::ZERO);
        let mut evaluator = Evaluator::new(slots);
        self.eval_op_calls(batch, &mut evaluator);
        self.aggregate(slots, scratch)
    }

    /// 同 eval，另外记下每个 slot 的 Input（cost_log 的 slot_input 列）。
    pub fn eval_with_inputs(&self, batch: &IterationBatch, slots: &mut Vec<LeafMetrics>, scratch: &mut Vec<LeafMetrics>, inputs: &mut Vec<SlotInput>) -> LeafMetrics {
        slots.clear();
        slots.resize(self.n_slots(), LeafMetrics::ZERO);
        let mut evaluator = Evaluator::with_inputs(slots, inputs);
        self.eval_op_calls(batch, &mut evaluator);
        if let Some(listing) = &self.listing {
            listing.add_run(self, batch, inputs);
        }
        self.aggregate(slots, scratch)
    }

    fn aggregate(&self, slots: &[LeafMetrics], scratch: &mut Vec<LeafMetrics>) -> LeafMetrics {
        let mut total = CostTree::aggregate(&self.flat_cost_nodes, slots, scratch);
        if self.needs_blocks.is_some() {
            total.m.time_ms = self.blocks.total_ms(slots) as f32;
        }
        total
    }

    /// 这个程序用到的每条批次路径在这一迭代里指向的批次。每条路径每迭代只走一次。
    fn resolve_batches<'a>(&self, batch: &'a IterationBatch) -> Vec<&'a IterationBatch> {
        self.batch_paths.iter().map(|path| batch.at_path(path)).collect()
    }

    fn eval_op_calls(&self, batch: &IterationBatch, evaluator: &mut Evaluator) {
        let batches = self.resolve_batches(batch);
        self.element_count_checks.iter().for_each(|check| check.run(&batches));
        for op_call in &self.op_calls {
            if let Some(slots) = &op_call.same_as_slots {
                evaluator.push_copy(slots.clone());
                continue;
            }
            let batch = batches[op_call.batch_index];
            let active = op_call.predicates.iter().all(|(predicate, batch_index)| predicate.is_met(batches[*batch_index]));
            op_call.built_op.eval(batch, active, evaluator);
        }
        assert_eq!(evaluator.filled(), self.n_slots(), "求值必须写满每个 slot");
    }

    /// 每个调用的起止时间：先按 slot 顺序求每个 op（同 [`eval`](Self::eval)），再由块级 DAG 得出。
    pub fn schedule(&self, batch: &IterationBatch, slots: &mut Vec<LeafMetrics>) -> ScheduleResult {
        slots.clear();
        slots.resize(self.n_slots(), LeafMetrics::ZERO);
        let mut evaluator = Evaluator::new(slots);
        self.eval_op_calls(batch, &mut evaluator);
        self.schedule_from_slots(slots)
    }

    /// 用已经写好的 slot 指标求每个调用的起止时间（测试可以直接填假时长）。调用的时长是它自己那些 slot 按它的子树汇总；恒等调用、
    /// `include_cost_if(false)` 的调用（`Scale{0}`）和 `dsl::when` 不成立的调用（求值写零）时长为零。
    pub fn schedule_from_slots(&self, slots: &[LeafMetrics]) -> ScheduleResult {
        assert_eq!(slots.len(), self.n_slots(), "slot 指标的个数应等于 slot 数");
        self.blocks.schedule(slots)
    }

    /// 不折叠的块级 DAG（归因、数块用）。
    pub fn blocks(&self) -> &ProgramBlocks {
        &self.blocks
    }

    /// 每个 slot 这一迭代的 Input 和是否执行（所在 `dsl::when` 的谓词都成立，并且 op 自己要发射它），按 slot 顺序。不对任何 kernel 求时：每个 op
    /// 按"不执行"求值（`BuiltOp::eval` 的 active = false 只写零、照样记 Input），所以 `PerfApiBridge::structure_only()`
    /// 编出的程序也能用。给时间线按 slot 另查时长用（见 `unison::trace::mixed_durations`）。
    pub fn slot_inputs(&self, batch: &IterationBatch) -> (Vec<SlotInput>, Vec<bool>) {
        self.visit_slots(batch, |_, _, _| {})
    }

    /// 每个 slot 这一迭代的真实发射（见 [`SlotLaunches`]），按 slot 顺序；不执行的 slot 是 `None`。不对任何 kernel 求时。
    pub fn slot_launches(&self, batch: &IterationBatch) -> Vec<Option<SlotLaunches>> {
        let mut listed = Vec::with_capacity(self.n_slots());
        let (inputs, executed) = self.visit_slots(batch, |built_op, batch, slot| listed.push(slot.and_then(|slot| built_op.slot_launches(batch, slot))));
        listed.into_iter().zip(inputs).zip(executed)
            .map(|((launches, input), executed)| executed.then(|| launches.unwrap_or_else(|| SlotLaunches { inputs: vec![input], repeat: 1, restricted_backends: Vec::new() })))
            .collect()
    }

    /// What each launched slot needs beside its operands ([`BuiltOp::workspace`]). None: it does not launch, or its op does not say, or
    /// not the same for every backend it may run on.
    pub(crate) fn slot_workspaces(&self, batch: &IterationBatch, params: WorkspaceParams) -> Vec<Option<Vec<Workspace>>> {
        let mut listed = Vec::with_capacity(self.n_slots());
        self.visit_slots(batch, |built_op, batch, slot| {
            let candidates = self.tree().slots[listed.len()].kernel_config["backends"].as_array();
            listed.push(slot.and_then(|slot| {
                let mut stated = candidates?.iter().map(|backend| built_op.workspace(&WorkspaceQuery { batch, slot, backend: backend.as_str()?, params }));
                let first = stated.next()??;
                stated.all(|other| other.as_ref() == Some(&first)).then_some(first)
            }));
        });
        listed
    }

    /// Whether the op of each slot lists its launches itself (`BuiltOp::slot_launches`), instead of the default "once".
    pub(crate) fn slots_with_stated_launches(&self, batch: &IterationBatch) -> Vec<bool> {
        let mut stated = Vec::with_capacity(self.n_slots());
        self.visit_slots(batch, |built_op, batch, slot| stated.push(slot.is_some_and(|slot| built_op.slot_launches(batch, slot).is_some())));
        stated
    }

    /// 每个 slot 所在的 op 是不是从不发射、直接把输入交给下游（[`BuiltOp::forwards_input`]）。
    pub fn forwarding_slots(&self, batch: &IterationBatch) -> Vec<bool> {
        let mut forwarding = Vec::with_capacity(self.n_slots());
        self.visit_slots(batch, |built_op, _, _| forwarding.push(built_op.forwards_input()));
        forwarding
    }

    /// [`Self::slot_inputs`]，另外对每个 slot 按顺序调一次 `visit(op, 它的批次, 执行时是 op 内的 slot 号)`。
    fn visit_slots(&self, batch: &IterationBatch, mut visit: impl FnMut(&dyn BuiltOp, &IterationBatch, Option<usize>)) -> (Vec<SlotInput>, Vec<bool>) {
        let mut slots = vec![LeafMetrics::ZERO; self.n_slots()];
        let mut inputs = Vec::with_capacity(self.n_slots());
        let mut executed = Vec::with_capacity(self.n_slots());
        let batches = self.resolve_batches(batch);
        let mut evaluator = Evaluator::with_inputs(&mut slots, &mut inputs);
        for op_call in &self.op_calls {
            let batch = batches[op_call.batch_index];
            let active = op_call.predicates.iter().all(|(predicate, batch_index)| predicate.is_met(batches[*batch_index]));
            let filled_before = evaluator.filled();
            op_call.built_op.eval(batch, false, &mut evaluator);
            for slot in 0..evaluator.filled() - filled_before {
                let launches = active && op_call.built_op.launches_slot(batch, slot);
                executed.push(launches);
                visit(&*op_call.built_op, batch, launches.then_some(slot));
            }
        }
        assert_eq!(evaluator.filled(), self.n_slots(), "求值必须写满每个 slot");
        (inputs, executed)
    }

    /// 每个发射 kernel 的调用（`recording.calls` 的下标）用到的 slot（折叠的层用代表层的 slot），按 slot 在子树里出现的顺序。
    pub fn call_slot_indices(&self) -> HashMap<usize, Vec<usize>> {
        self.blocks.call_slot_indices()
    }
}

/// The recorded calls each slot prices: a representative call and every call folded onto it. Folding only merges calls
/// that agree on everything but their layer, so the first one describes them all.
fn slot_origins(recording: &Recording, op_call_indices: &[usize], call_slots: &HashMap<usize, Vec<usize>>, slot_count: usize) -> Vec<SlotOrigin> {
    let mut first_calls = vec![None; slot_count];
    let mut origins = vec![SlotOrigin::default(); slot_count];
    for &call_index in op_call_indices {
        let call = &recording.calls[call_index];
        let slots = call_slots.get(&call_index).unwrap_or_else(|| panic!("call {} prices no slot", call.name));
        for (position, &slot) in slots.iter().enumerate() {
            // A leaf the call's own subtree names twice is still one call.
            if slots[..position].contains(&slot) {
                continue;
            }
            let origin = &mut origins[slot];
            let first_call = *first_calls[slot].get_or_insert(call_index);
            if first_call == call_index {
                origin.call = call.name.clone();
                origin.ranks = call.scopes.iter().filter_map(|scope| match scope {
                    Scope::Rank { rank_index, .. } => Some(*rank_index),
                    Scope::Async { .. } => None,
                }).collect();
                origin.stream = async_scope_of(call).map(|(_, stream)| stream.to_string());
                origin.excluded = !call.include_in_total;
            }
            debug_assert_eq!(folded_identity(&recording.calls[first_call]), folded_identity(call), "one slot, two different calls");
            origin.layers.extend(call.layer_index.map(|layer| layer as u32));
            origin.calls += 1;
        }
    }
    assert!(origins.iter().all(|origin| origin.calls > 0), "a slot no recorded call mints");
    origins
}

/// Everything two calls folded onto one slot share.
fn folded_identity(call: &RecordedCall) -> impl PartialEq + std::fmt::Debug {
    let ranks: Vec<u32> = call.scopes.iter().filter_map(|scope| match scope {
        Scope::Rank { rank_index, .. } => Some(*rank_index),
        Scope::Async { .. } => None,
    }).collect();
    (call.name.clone(), call.op_description.as_ref().map(|op| op.fold_key()), format!("{:?}", call.predicates), call.batch_path.clone(),
        ranks, async_scope_of(call).map(|(_, stream)| stream.to_string()), call.include_in_total)
}

/// 每个调用所在的 per_rank 区域（由外到内）。
fn rank_scopes(recording: &Recording) -> Vec<Vec<TreeScope>> {
    recording.calls.iter().map(|call| rank_scopes_of(&call.scopes)).collect()
}

fn rank_scopes_of(scopes: &[Scope]) -> Vec<TreeScope> {
    scopes.iter()
        .filter_map(|scope| match scope {
            Scope::Rank { region_id, rank_index } => Some(TreeScope::Rank { region_id: *region_id, rank_index: *rank_index }),
            Scope::Async { .. } => None,
        })
        .collect()
}

impl Compiler<'_> {
    /// 路径在 `batch_paths` 里的下标，没有就加上。
    /// Layers record the same check once each; one is enough.
    fn element_count_checks(&mut self, program_index: usize) -> Vec<CompiledElementCountCheck> {
        let recording = self.recording;
        let mut distinct: Vec<&dsl::ElementCountCheck> = Vec::new();
        for check in recording.element_count_checks.iter().filter(|check| check.program_index == program_index) {
            let same_shapes = |existing: &dsl::ElementCountCheck| existing.shapes.iter().zip(&check.shapes)
                .all(|(left, right)| left.len() == right.len() && left.iter().zip(right).all(|(extent, other)| extent.same_on_every_batch(other)));
            if !distinct.iter().any(|existing| existing.predicates == check.predicates && same_shapes(existing)) {
                distinct.push(check);
            }
        }
        distinct.into_iter().map(|check| CompiledElementCountCheck {
            name: check.name.clone(),
            predicates: check.predicates.iter().map(|(predicate, path)| (predicate.clone(), self.batch_index(path))).collect(),
            shapes: check.shapes.clone().map(|shape| shape.into_iter().map(|extent| {
                let batch_index = if let Extent::BatchRowsOn(_, path) = &extent { self.batch_index(path) } else { 0 };
                (extent, batch_index)
            }).collect()),
        }).collect()
    }
    fn batch_index(&mut self, path: &BatchPath) -> usize {
        self.batch_paths.iter().position(|existing| existing == path).unwrap_or_else(|| {
            self.batch_paths.push(path.clone());
            self.batch_paths.len() - 1
        })
    }

    /// 把一串调用（第 depth 层区域以外的部分都相同）编成节点，其中连续属于同一层的调用成一段，折叠键相同的段合成 `Scale`。
    /// 盖住不止一层的 per_rank 区域不切开：区域成一个节点，层在每个 rank 里面折叠。
    fn compile_folding_layers(&mut self, call_indices: &[usize], depth: usize) -> Result<Vec<CostNode>, BuildError> {
        let segments = self.layer_segments(call_indices, depth);
        // 层里的段参加折叠；micro-batch 里层外的段（embedding、lm_head 这些）也参加，让各 micro-batch 的同构部分合并。
        let fold_keys: Vec<Option<Vec<String>>> = segments.iter()
            .map(|segment| match segment.kind {
                SegmentKind::OutsideLayers | SegmentKind::RegionSpanningLayers => None,
                SegmentKind::Layer | SegmentKind::MicroBatch => Some(layer_fold_key(self.recording, &self.tree_scopes, &segment.call_indices, depth)),
            })
            .collect();
        let mut folded_segments = vec![false; segments.len()];
        let mut nodes = Vec::new();
        for (position, segment) in segments.iter().enumerate() {
            let Some(fold_key) = &fold_keys[position] else {
                let spans_layers = segment.kind == SegmentKind::RegionSpanningLayers;
                nodes.extend(self.compile_calls(&segment.call_indices, depth, spans_layers)?);
                continue;
            };
            if folded_segments[position] {
                continue;
            }
            let matching_segment_indices: Vec<usize> = match self.folding {
                LayerFolding::AdjacentIdentical => (position..segments.len())
                    .take_while(|&other| fold_keys[other].as_ref() == Some(fold_key))
                    .collect(),
                LayerFolding::AllIdentical => (position..segments.len())
                    .filter(|&other| fold_keys[other].as_ref() == Some(fold_key))
                    .collect(),
            };
            matching_segment_indices.iter().for_each(|&matching| folded_segments[matching] = true);
            let layer = CostNode::Sum(self.compile_calls(&segment.call_indices, depth, false)?);
            // 折叠进来的层按位置共享代表层每个调用的子树（同一个折叠键，调用序列逐个对应）。
            for &matching in &matching_segment_indices[1..] {
                for (representative_call, folded_call) in segment.call_indices.iter().zip(&segments[matching].call_indices) {
                    let node = self.call_nodes[representative_call].clone();
                    self.call_nodes.insert(*folded_call, node);
                }
            }
            nodes.push(CostNode::Labeled {
                label: if segment.kind == SegmentKind::Layer { "layer" } else { "micro_batch" }.to_string(),
                child: Box::new(CostNode::Scale { n: matching_segment_indices.len() as u32, child: Box::new(layer) }),
            });
        }
        Ok(nodes)
    }

    /// 按层切段：同一层（同一个 micro-batch）的连续调用是一段，层外的连续调用也是一段，盖住不止一层的区域自己一段。
    fn layer_segments(&self, call_indices: &[usize], depth: usize) -> Vec<LayerSegment> {
        let place_of = |call_index: usize| {
            let call = &self.recording.calls[call_index];
            let spanning_region = self.tree_scopes[call_index].get(depth).map(TreeScope::region_id).filter(|region_id| self.regions_spanning_layers.contains(region_id));
            // 区域里的调用属于不同的层，按区域归在一起。
            let layer = spanning_region.is_none().then_some((call.layer_index, call.micro_batch_index));
            (spanning_region, layer)
        };
        call_indices.chunk_by(|&left, &right| place_of(left) == place_of(right))
            .map(|calls| {
                let kind = match place_of(calls[0]) {
                    (Some(_), _) => SegmentKind::RegionSpanningLayers,
                    (None, Some((Some(_), _))) => SegmentKind::Layer,
                    (None, Some((None, Some(_)))) => SegmentKind::MicroBatch,
                    (None, _) => SegmentKind::OutsideLayers,
                };
                LayerSegment { kind, call_indices: calls.to_vec() }
            })
            .collect()
    }

    /// 把一串调用编成节点：不在更深区域里的调用各成一个 leaf，同一个 async 窗口 / per_rank 区域的调用合成一个节点。
    /// `fold_layers_inside`：这串调用是一个盖住不止一层的区域，它的每个 rank 里再按层折叠。
    fn compile_calls(&mut self, call_indices: &[usize], depth: usize, fold_layers_inside: bool) -> Result<Vec<CostNode>, BuildError> {
        let mut nodes = Vec::new();
        let mut remaining = call_indices;
        while let Some(&call_index) = remaining.first() {
            let Some(scope) = self.tree_scopes[call_index].get(depth).cloned() else {
                nodes.push(self.compile_op_call(call_index)?);
                remaining = &remaining[1..];
                continue;
            };
            let (region, rest) = remaining.split_at(leading_region_length(&self.tree_scopes, remaining, depth));
            remaining = rest;
            let mut children = Vec::new();
            for child_calls in split_by_child(&self.tree_scopes, region, depth) {
                children.push(CostNode::Sum(if fold_layers_inside {
                    self.compile_folding_layers(&child_calls, depth + 1)?
                } else {
                    self.compile_calls(&child_calls, depth + 1, false)?
                }));
            }
            nodes.push(match scope {
                TreeScope::Stream { overlap, .. } => CostNode::Parallel { overlap, children },
                TreeScope::Rank { .. } => CostNode::Max { overlap: 1.0, children },
            });
        }
        Ok(nodes)
    }

    fn compile_op_call(&mut self, call_index: usize) -> Result<CostNode, BuildError> {
        let call = &self.recording.calls[call_index];
        let op_description = call.op_description.as_ref().expect("op 调用一定有 op_description");
        let built_op = match self.built_ops.entry((call.name.clone(), op_description.fold_key())) {
            Entry::Occupied(built) => built.get().clone(),
            Entry::Vacant(vacant) => {
                let built = op_description.build(format!("{}.{}", self.model_name, call.name), &call.name, self.backend_defaults, self.bridge)?;
                vacant.insert(Arc::from(built)).clone()
            }
        };
        let first_slot = self.builder.n_slots();
        let node = built_op.compile(&mut self.builder);
        let slots = first_slot..self.builder.n_slots();
        let node = if call.include_in_total { node } else { CostNode::Scale { n: 0, child: Box::new(node) } };
        self.call_nodes.insert(call_index, node.clone());
        let batch_index = self.batch_index(&call.batch_path);
        let predicates: Vec<(BatchPredicate, usize)> = call.predicates.iter().map(|(predicate, path)| (predicate.clone(), self.batch_index(path))).collect();
        let same_as_slots = match self.first_slots.entry((Arc::as_ptr(&built_op).cast(), batch_index, format!("{predicates:?}"))) {
            Entry::Occupied(first) => Some(first.get().clone()),
            Entry::Vacant(vacant) => {
                vacant.insert(slots);
                None
            }
        };
        self.op_calls.push(CompiledOpCall { built_op, predicates, batch_index, same_as_slots });
        Ok(node)
    }
}

/// 开头连续有几个调用和第一个在同一个第 depth 层区域里。
fn leading_region_length(scopes: &[Vec<TreeScope>], call_indices: &[usize], depth: usize) -> usize {
    let region_of = |call_index: usize| scopes[call_index].get(depth).map(TreeScope::region_id);
    let region_id = region_of(call_indices[0]);
    call_indices.iter().take_while(|&&call_index| region_of(call_index) == region_id).count()
}

/// 把第 depth 层一个区域的调用按路 / rank 分开，各路按第一次出现的顺序，路里保持录制顺序。
fn split_by_child(scopes: &[Vec<TreeScope>], region_call_indices: &[usize], depth: usize) -> Vec<Vec<usize>> {
    let mut children: Vec<(u32, Vec<usize>)> = Vec::new();
    for &call_index in region_call_indices {
        let child_index = scopes[call_index][depth].child_index();
        match children.iter_mut().find(|(existing, _)| *existing == child_index) {
            Some((_, calls)) => calls.push(call_index),
            None => children.push((child_index, vec![call_index])),
        }
    }
    children.into_iter().map(|(_, calls)| calls).collect()
}

/// 部署的 backend 表里每个调用名条目都要匹配到录制里的某个调用（任何程序里的都算：表是整个部署的），否则返回
/// `BuildError::InvalidProgram`。防止拼错的调用名悄悄落到 kind 条目上。
fn reject_unknown_backend_calls(recording: &Recording, backend_defaults: &BackendDefaults, program: &str) -> Result<(), BuildError> {
    let unknown: Vec<&str> = backend_defaults.call_names()
        .filter(|call_name| !recording.calls.iter().any(|call| call.name == *call_name))
        .collect();
    if unknown.is_empty() {
        return Ok(());
    }
    Err(BuildError::InvalidProgram {
        program: program.to_string(),
        reason: format!("部署的 BackendDefaults 有调用名条目 {}，录制里没有这样的调用（调用名不带层号，例如 \"dsa.q_absorb\"）",
            unknown.join("、")),
    })
}

/// Fails when a call counts rows by a name the deployment did not declare with [`dsl::provide_row_counts`]: evaluation would only
/// panic once a batch comes in.
fn reject_undeclared_row_counts(recording: &Recording, program_index: usize, program: &str) -> Result<(), BuildError> {
    let named_rows = |extents: &[Extent]| extents.iter().filter_map(|extent| match extent {
        Extent::BatchRows(RowCountSource::Named(name)) | Extent::BatchRowsOn(RowCountSource::Named(name), _) => Some(name.to_string()),
        _ => None,
    }).collect::<Vec<_>>();
    let mut undeclared: BTreeMap<String, String> = BTreeMap::new();
    let mut check = |names: Vec<String>, user: &str| for name in names {
        if !recording.provided_row_counts.contains(name.as_str()) {
            undeclared.entry(name).or_insert_with(|| user.to_string());
        }
    };
    for call in recording.calls.iter().filter(|call| call.program_index == program_index) {
        for &tensor in call.reads.iter().chain(&call.writes) {
            check(named_rows(&recording.tensor_info(tensor).shape), &call.name);
        }
        // Predicates and fold keys print every row count that evaluating them looks up.
        call.predicates.iter().for_each(|(predicate, _)| check(named_row_counts_in(&format!("{predicate:?}")), &call.name));
        check(call.op_description.as_ref().map_or_else(Vec::new, |description| named_row_counts_in(&description.fold_key())), &call.name);
    }
    for element_counts in recording.element_count_checks.iter().filter(|check| check.program_index == program_index) {
        element_counts.shapes.iter().for_each(|shape| check(named_rows(shape), &element_counts.name));
    }
    if undeclared.is_empty() {
        return Ok(());
    }
    let undeclared: Vec<String> = undeclared.iter().map(|(name, call)| format!("\"{name}\" (used by {call})")).collect();
    Err(BuildError::InvalidProgram {
        program: program.to_string(),
        reason: format!("no batch promises the row counts {}: list them in the deployment's dsl::provide_row_counts (declared: {:?})",
            undeclared.join(", "), recording.provided_row_counts),
    })
}

/// Every `x` in a debug print's `Named("x")`; fold keys nested in a composite op's print have their quotes escaped.
fn named_row_counts_in(text: &str) -> Vec<String> {
    text.split("Named(").skip(1)
        .filter_map(|rest| {
            let rest = rest.trim_start_matches('\\').strip_prefix('"')?;
            Some(rest[..rest.find(['"', '\\'])?].to_string())
        })
        .collect()
}

/// An [`ElementCountCheck`](dsl::ElementCountCheck) with its batch paths looked up.
struct CompiledElementCountCheck {
    name: String,
    predicates: Vec<(BatchPredicate, usize)>,
    /// Each dimension with the batch that gives its rows (unused for a fixed one).
    shapes: [Vec<(Extent, usize)>; 2],
}

impl CompiledElementCountCheck {
    fn run(&self, batches: &[&IterationBatch]) {
        if !self.predicates.iter().all(|(predicate, batch_index)| predicate.is_met(batches[*batch_index])) {
            return;
        }
        let [left, right] = self.shapes.each_ref().map(|shape| shape.iter().map(|(extent, batch_index)| match extent {
            Extent::BatchRows(source) | Extent::BatchRowsOn(source, _) => u64::from(batches[*batch_index].resolve_row_count(*source)),
            Extent::Fixed(dim) => u64::from(dim.get()),
        }).product::<u64>());
        let label = |shape: &[(Extent, usize)]| dsl::shape_label(&shape.iter().map(|(extent, _)| extent.clone()).collect::<Vec<_>>());
        assert_eq!(left, right, "{}: in this batch {} and {} hold different numbers of elements", self.name, label(&self.shapes[0]), label(&self.shapes[1]));
    }
}

/// 发射 kernel 的调用不全在同一层（同一个 micro-batch）里的 per_rank 区域。
fn regions_spanning_layers(recording: &Recording, tree_scopes: &[Vec<TreeScope>], program_index: usize) -> BTreeSet<usize> {
    let mut region_layers: BTreeMap<usize, BTreeSet<(Option<usize>, Option<usize>)>> = BTreeMap::new();
    for (call, scopes) in recording.calls.iter().zip(tree_scopes) {
        if call.program_index != program_index || call.kind != CallKind::Op {
            continue;
        }
        for scope in scopes {
            region_layers.entry(scope.region_id()).or_default().insert((call.layer_index, call.micro_batch_index));
        }
    }
    region_layers.into_iter().filter(|(_, layers)| layers.len() > 1).map(|(region_id, _)| region_id).collect()
}

/// 一层的折叠键：每个调用的名字、op 的折叠键、谓词和结构（区域编号和 handle 换成层内的相对编号；外面 depth 层区域各层都一样，
/// 不算）。两层的键相同才能折叠。
fn layer_fold_key(recording: &Recording, tree_scopes: &[Vec<TreeScope>], call_indices: &[usize], depth: usize) -> Vec<String> {
    let mut first_region_id = None;
    let mut relative = |region_id: usize| region_id as i64 - *first_region_id.get_or_insert(region_id) as i64;
    call_indices.iter().map(|&call_index| {
        let call = &recording.calls[call_index];
        let mut scopes: Vec<String> = tree_scopes[call_index][depth..].iter().map(|scope| match scope {
            TreeScope::Stream { region_id, overlap, branch_index } => format!("stream#{}({overlap}).{branch_index}", relative(*region_id)),
            TreeScope::Rank { region_id, rank_index } => format!("rank#{}.{rank_index}", relative(*region_id)),
        }).collect();
        scopes.extend(async_scope_of(call).map(|(handle_id, stream)| format!("async#{}({stream})", relative(handle_id))));
        format!("{} {} {:?} {:?} include_in_total={} batch={:?}", call.name, call.op_description.as_ref().unwrap().fold_key(),
            call.predicates, scopes, call.include_in_total, call.batch_path)
    }).collect()
}

/// 区域与层的组合：盖住几层的 per_rank 区域成一个 Max，层在里面折叠；自成一体的 async 窗口化成 Parallel，跨层或重叠的不化。
/// backend 表：调用名条目优先于 kind 条目，拼错的调用名和缺条目在构建时报错。
/// 按 stream 排时间：自造 slot 时长（structure_only 编译，测试直接填每个 slot 的时长）。
#[cfg(test)]
mod tests {
    use super::{CompiledProgram, LayerFolding, ScheduleResult};
    use crate::timing::bridge::DType;
    use crate::timing::kernels::{ElementwiseSpec, RmsNormSpec, SingleGemmSpec};
    use crate::timing::{BackendDefaults, BuildError, CostNode, Dim, LeafMetrics, PerfApiBridge};
    use crate::unison::batch::{BatchPredicate, IterationBatch, RowCountSource};
    use crate::unison::dsl::{self, program, Approximation, AsyncStream, Extent, Recording, Tensor};
    use crate::unison::op::{self, GemmOutput};

    fn backend_defaults() -> BackendDefaults {
        BackendDefaults::new().kind_with_dtype::<SingleGemmSpec>(DType::Bf16, &["transformer_engine"])
    }

    #[program("forward")]
    fn forward(weight: Tensor, body: impl FnOnce(Tensor, Tensor) -> Vec<Tensor>) {
        let input = dsl::input_port("input", vec![Extent::BatchRows(RowCountSource::Tokens), Extent::Fixed(Dim::lit(4096))], DType::Bf16, false);
        let outputs = body(input, weight);
        dsl::output_port("outputs", outputs);
    }

    fn record(body: impl FnOnce(Tensor, Tensor) -> Vec<Tensor>) -> Recording {
        dsl::record("NVIDIA H200", || {
            let weight = dsl::parameter("proj.weight", vec![Dim::lit(1024), Dim::lit(4096)], DType::Bf16);
            forward(weight, body);
        })
    }

    fn projection(name: &str, input: Tensor, weight: Tensor) -> Tensor {
        op::gemm(name, input, weight.transposed(), GemmOutput::New)
    }

    fn compile(recording: &Recording, backend_defaults: &BackendDefaults) -> Result<CompiledProgram, BuildError> {
        CompiledProgram::build(recording, "forward", "test", LayerFolding::AdjacentIdentical, backend_defaults, &PerfApiBridge::structure_only())
    }

    fn invalid_program_error(recording: &Recording, backend_defaults: &BackendDefaults) -> String {
        match compile(recording, backend_defaults) {
            Err(error @ BuildError::InvalidProgram { .. }) => error.to_string(),
            Err(other) => panic!("应是 InvalidProgram，实际 {other}"),
            Ok(_) => panic!("应在构建时报错"),
        }
    }

    /// aux stream 上跑 first，默认 stream 上跑 second，然后 wait。
    fn overlapped(overlap: f32, input: Tensor, weight: Tensor) -> Vec<Tensor> {
        let (handle, first) = dsl::start_async(AsyncStream { name: "aux", overlap }, || projection("first", input, weight));
        let second = projection("second", input, weight);
        dsl::wait(handle);
        vec![first, second]
    }

    fn slots_with(times_ms: &[f32]) -> Vec<LeafMetrics> {
        times_ms.iter().map(|time_ms| {
            let mut metrics = LeafMetrics::ZERO;
            metrics.m.time_ms = *time_ms;
            metrics
        }).collect()
    }

    fn tree_time_ms(compiled: &CompiledProgram, slots: &[LeafMetrics]) -> f64 {
        f64::from(compiled.aggregate(slots, &mut Vec::new()).m.time_ms)
    }

    fn one_or_two_projections(chosen: &'static str) -> Recording {
        record(|input, weight| {
            vec![dsl::in_layer(0, || dsl::variant("ffn", chosen, [
                ("split", &|| {
                    projection("first", input, weight);
                    projection("second", input, weight)
                }),
                ("fused", &|| projection("fused", input, weight)),
            ]))]
        })
    }

    /// 只录选中的那条，编出来和直接写那条一样；录制里记下选了哪条、有哪些可选。
    #[test]
    fn variant_records_only_the_chosen_implementation() {
        let names = |recording: &Recording| recording.calls.iter().map(|call| call.name.clone()).collect::<Vec<_>>();
        let (split, fused) = (one_or_two_projections("split"), one_or_two_projections("fused"));
        assert_eq!((names(&split), names(&fused)), (vec!["first".to_string(), "second".to_string()], vec!["fused".to_string()]));
        assert_eq!(fused.segment_variants, [dsl::SegmentVariant {
            segment: "ffn".into(), chosen: "\"fused\"".into(), options: vec!["\"split\"".into(), "\"fused\"".into()], program_index: 0, layer_index: Some(0),
        }]);
        assert_eq!(compile(&fused, &backend_defaults()).unwrap().tree().slots.len(), 1);
    }

    #[test]
    #[should_panic(expected = "ffn: 没有实现 \"unknown\"，可选 [\"\\\"split\\\"\"")]
    fn variant_rejects_an_unknown_choice() {
        one_or_two_projections("unknown");
    }

    #[test]
    fn layers_fold_inside_a_region_spanning_them() {
        // 每个 rank 跑完三层相同的层和一个层外的收尾再等齐：Max{Sum{Scale{3}, 收尾}, …}，不是逐层等齐。
        let recording = record(|input, weight| {
            dsl::per_rank(2, |_| {
                (0..3).for_each(|layer| {
                    dsl::in_layer(layer, || projection("layer_work", input, weight));
                });
                projection("final_work", input, weight)
            })
        });
        let compiled = compile(&recording, &backend_defaults()).unwrap();
        assert_eq!(compiled.n_slots(), 4);
        // 逐层等齐会得到 3·max(1, 2) + max(10, 1) = 16。
        let slots = slots_with(&[1.0, 10.0, 2.0, 1.0]);
        assert_eq!(tree_time_ms(&compiled, &slots), 13.0);
        assert!(close(compiled.schedule_from_slots(&slots).total_ms, 13.0));
    }

    #[test]
    fn a_region_spanning_layers_splits_the_layer_around_it() {
        // 第 0 层的前半在区域外；区域里 rank 0 在第 0 层、rank 1 在层外。区域仍是一个 Max。
        let recording = record(|input, weight| {
            dsl::in_layer(0, || projection("before", input, weight));
            dsl::per_rank(2, |rank| match rank {
                0 => dsl::in_layer(0, || projection("rank_work", input, weight)),
                _ => projection("rank_work", input, weight),
            })
        });
        let compiled = compile(&recording, &backend_defaults()).unwrap();
        assert_eq!(tree_time_ms(&compiled, &slots_with(&[1.0, 2.0, 5.0])), 6.0);
    }

    fn compile_all_identical(recording: &Recording) -> CompiledProgram {
        CompiledProgram::build(recording, "forward", "test", LayerFolding::AllIdentical, &backend_defaults(), &PerfApiBridge::structure_only()).unwrap()
    }

    /// Slots of two layer kinds share a name; their origins tell them apart and lose no call.
    #[test]
    fn slot_origins_name_the_calls_each_slot_prices() {
        let recording = record(|input, weight| {
            projection("before", input, weight);
            (0..5).map(|layer| dsl::in_layer(layer, || {
                if layer % 2 == 1 {
                    overlapped(0.9, input, weight);
                }
                let shared = dsl::per_rank(2, |_| projection("shared", input, weight));
                dsl::include_cost_if(false, || projection("proxy", input, weight));
                shared[0]
            })).collect()
        });
        let manifest = compile_all_identical(&recording).manifest();
        let rows: Vec<_> = manifest.slots.iter().zip(&manifest.slot_origins)
            .map(|(slot, origin)| {
                assert_eq!(slot.name, format!("test.{}", origin.call));
                (origin.call.as_str(), origin.layers.clone(), origin.calls, origin.ranks.clone(), origin.stream.as_deref(), origin.excluded)
            })
            .collect();
        assert_eq!(rows, [
            ("before", vec![], 1, vec![], None, false),
            ("shared", vec![0, 2, 4], 3, vec![0], None, false),
            ("shared", vec![0, 2, 4], 3, vec![1], None, false),
            ("proxy", vec![0, 2, 4], 3, vec![], None, true),
            ("first", vec![1, 3], 2, vec![], Some("aux"), false),
            ("second", vec![1, 3], 2, vec![], None, false),
            ("shared", vec![1, 3], 2, vec![0], None, false),
            ("shared", vec![1, 3], 2, vec![1], None, false),
            ("proxy", vec![1, 3], 2, vec![], None, true),
        ]);
        let priced: u32 = manifest.slot_origins.iter().map(|origin| origin.calls).sum();
        assert_eq!(priced as usize, recording.calls.iter().filter(|call| call.op_description.is_some()).count());
        // The fold already multiplies by the calls: the origin's count must not.
        assert_eq!(tree_time_ms(&compile_all_identical(&recording), &slots_with(&[0.0, 1.0, 1.0, 9.0, 0.0, 0.0, 1.0, 1.0, 9.0])), 5.0);
    }

    /// Whatever changes a call's weight in the total keeps its layer apart, so one slot never mixes two weights.
    #[test]
    fn layers_that_weigh_a_call_differently_do_not_share_its_slot() {
        type Layer<'a> = &'a dyn Fn(Tensor, Tensor);
        let has_prefill = BatchPredicate::has_prefill();
        let plain: Layer = &|input, weight| { projection("work", input, weight); };
        let variants: [(&str, Layer); 5] = [
            ("predicate", &|input, weight| { dsl::when(&has_prefill, || projection("work", input, weight)); }),
            ("excluded", &|input, weight| { dsl::include_cost_if(false, || projection("work", input, weight)); }),
            ("rank", &|input, weight| { dsl::per_rank(2, |_| projection("work", input, weight)); }),
            ("batch", &|input, weight| { dsl::on_batch("other", || projection("work", input, weight)); }),
            ("stream", &|input, weight| {
                let (handle, _) = dsl::start_async(AsyncStream { name: "aux", overlap: 0.9 }, || projection("work", input, weight));
                dsl::wait(handle);
            }),
        ];
        for (reason, variant) in variants {
            let recording = record(|input, weight| {
                dsl::in_layer(0, || plain(input, weight));
                dsl::in_layer(1, || variant(input, weight));
                dsl::in_layer(2, || plain(input, weight));
                vec![input]
            });
            let compiled = compile_all_identical(&recording);
            assert_eq!(compiled.slot_origins()[0].layers, [0, 2], "{reason}");
            assert!(compiled.slot_origins()[1..].iter().all(|origin| origin.layers == [1]), "{reason}");
        }
        // The same layer in two ranks of a region spanning layers: each rank folds its own.
        let recording = record(|input, weight| {
            dsl::per_rank(2, |_| (0..3).for_each(|layer| dsl::in_layer(layer, || plain(input, weight))));
            vec![input]
        });
        let compiled = compile_all_identical(&recording);
        let rows: Vec<_> = compiled.slot_origins().iter().map(|origin| (origin.ranks.clone(), origin.layers.clone())).collect();
        assert_eq!(rows, [(vec![0], vec![0, 1, 2]), (vec![1], vec![0, 1, 2])]);
    }

    #[test]
    fn async_inside_each_layer_becomes_parallel() {
        let recording = record(|input, weight| (0..2).flat_map(|layer| dsl::in_layer(layer, || overlapped(0.5, input, weight))).collect());
        let compiled = compile(&recording, &backend_defaults()).unwrap();
        // 两层同构，折叠成一个 Scale{2}，层里是两路 Parallel。
        assert_eq!(compiled.n_slots(), 2);
        let slots = slots_with(&[1.0, 3.0]);
        assert_eq!(tree_time_ms(&compiled, &slots), 2.0 * 3.0 / 0.5);
        let schedule = compiled.schedule_from_slots(&slots);
        assert!(close(schedule.total_ms, 12.0) && close(schedule.exposed_wait_ms, 0.0), "{schedule:?}");
        // 有一条 stream 没有活时没有争用：两条路径都不除 overlap。
        for times_ms in [[0.0, 3.0], [3.0, 0.0]] {
            let slots = slots_with(&times_ms);
            assert_eq!(tree_time_ms(&compiled, &slots), 6.0);
            assert!(close(compiled.schedule_from_slots(&slots).total_ms, 6.0));
        }
    }

    #[test]
    fn schedule_and_tree_agree_on_nested_ranks_and_streams() {
        // per_rank 里有 async 窗口（TP 的共享专家），async 窗口里有 per_rank（DP 的共享专家），前后各有串行的调用。
        let recording = record(|input, weight| {
            let mut outputs = vec![projection("before", input, weight)];
            outputs.extend(dsl::per_rank(2, |_| overlapped(0.9, input, weight)).concat());
            let (handle, shared) = dsl::start_async(AsyncStream { name: "aux", overlap: 0.8 }, || dsl::per_rank(2, |_| projection("shared", input, weight)));
            outputs.push(projection("dispatch", input, weight));
            outputs.extend(dsl::per_rank(2, |_| projection("routed", input, weight)));
            dsl::wait(handle);
            outputs.extend(shared);
            outputs.push(projection("after", input, weight));
            outputs
        });
        let compiled = compile(&recording, &backend_defaults()).unwrap();
        // slot：before；rank0 first、second；rank1 first、second；shared ×2；dispatch；routed ×2；after。
        let slots = slots_with(&[1.0, 2.0, 5.0, 7.0, 3.0, 4.0, 6.0, 2.0, 1.0, 3.0, 1.5]);
        let expected = 1.0 + 7.0 / 0.9 + 6.0 / 0.8 + 1.5;
        assert!((tree_time_ms(&compiled, &slots) - expected).abs() < 1e-5);
        assert!((compiled.schedule_from_slots(&slots).total_ms - expected).abs() < 1e-6);
    }

    fn tokens(token_count: u32) -> IterationBatch {
        IterationBatch { token_count, padded_token_count: token_count, request_count: 1, ..Default::default() }
    }

    /// 每个 slot 的 (行数, 是否执行)。
    fn slot_rows(compiled: &CompiledProgram, batch: &IterationBatch) -> Vec<(u64, bool)> {
        let (inputs, executed) = compiled.slot_inputs(batch);
        inputs.iter().map(|input| serde_json::to_value(input).unwrap()["m"].as_u64().unwrap()).zip(executed).collect()
    }

    #[test]
    fn calls_evaluate_on_the_batch_their_path_names() {
        // 第 1 层只算每个请求最后几行（bounded replay）；第 2 层按另一种 rank 划分跑，组里再套 rank。
        let recording = record(|input, weight| {
            let mut outputs = vec![dsl::in_layer(0, || projection("proj", input, weight))];
            outputs.push(dsl::on_batch("late", || dsl::in_layer(1, || projection("proj", input, weight))));
            outputs.extend(dsl::in_layer(2, || dsl::on_batch("groups", || {
                dsl::per_rank_with_local_batch(2, |_| dsl::per_rank_with_local_batch(2, |_| projection("member", input, weight)))
            })).concat());
            outputs
        });
        let compiled = compile(&recording, &backend_defaults()).unwrap();
        let group = |first: u32, second: u32| IterationBatch::from_rank_batches(vec![tokens(first), tokens(second)]);
        let batch = tokens(1000).with_named_batch("late", tokens(128))
            .with_named_batch("groups", IterationBatch::from_rank_batches(vec![group(10, 20), group(30, 40)]));
        // 前两层只有批次不同，不能折叠成一层。
        assert_eq!(slot_rows(&compiled, &batch), [1000, 128, 10, 20, 30, 40].map(|rows| (rows, true)));
    }

    #[test]
    fn identical_calls_in_layers_that_do_not_fold_are_evaluated_once() {
        // 两层只有 "head" 不同（后一层在谓词里），整层折叠不了；"proj" 是同一个 op、同一份批次。
        let small = BatchPredicate::row_count_at_most(RowCountSource::Tokens, 256);
        let recording = record(|input, weight| {
            vec![
                dsl::in_layer(0, || projection("proj", input, weight)),
                dsl::in_layer(0, || projection("head", input, weight)),
                dsl::in_layer(1, || projection("proj", input, weight)),
                dsl::in_layer(1, || dsl::when(&small, || projection("head", input, weight))),
                dsl::on_batch("late", || dsl::in_layer(2, || projection("proj", input, weight))),
            ]
        });
        let compiled = compile(&recording, &backend_defaults()).unwrap();
        let copied: Vec<_> = compiled.op_calls.iter().map(|op_call| op_call.same_as_slots.clone()).collect();
        assert_eq!(copied, [None, None, Some(0..1), None, None]);
        let batch = tokens(1000).with_named_batch("late", tokens(128));
        assert_eq!(slot_rows(&compiled, &batch), [(1000, true), (1000, true), (1000, true), (1000, false), (128, true)]);
    }

    #[test]
    fn predicates_are_judged_on_the_batch_where_when_is_written() {
        let small = BatchPredicate::row_count_at_most(RowCountSource::Tokens, 256);
        let recording = record(|input, weight| {
            let outside = dsl::when(&small, || dsl::on_batch("late", || projection("outside", input, weight)));
            let inside = dsl::on_batch("late", || dsl::when(&small, || projection("inside", input, weight)));
            let replayed = dsl::when(&BatchPredicate::flag("replays"), || projection("replayed", input, weight));
            vec![outside, inside, replayed]
        });
        let compiled = compile(&recording, &backend_defaults()).unwrap();
        let batch = |replays| tokens(1000).with_named_batch("late", tokens(128)).with_flag("replays", replays);
        assert_eq!(slot_rows(&compiled, &batch(true)), [(128, false), (128, true), (1000, true)]);
        assert_eq!(slot_rows(&compiled, &batch(false)), [(128, false), (128, true), (1000, false)]);
    }

    #[test]
    fn named_rows_come_from_the_deployment() {
        let recording = record(|input, weight| {
            // A declared row count that no call uses is fine.
            dsl::provide_row_counts(&[RowCountSource::Named("logits"), RowCountSource::Named("unused")]);
            vec![projection("lm_head", dsl::view_with_rows(input, RowCountSource::Named("logits"), "logits_input"), weight)]
        });
        let compiled = compile(&recording, &backend_defaults()).unwrap();
        assert_eq!(slot_rows(&compiled, &tokens(1000).with_row_count("logits", 7)), [(7, true)]);
    }

    fn build_error(region: impl FnOnce(Tensor, Tensor) -> Vec<Tensor>) -> String {
        match compile(&record(region), &backend_defaults()) {
            Ok(_) => panic!("the program must not build"),
            Err(error) => error.to_string(),
        }
    }

    #[test]
    fn undeclared_row_counts_fail_when_the_program_is_built() {
        let logits = RowCountSource::Named("logits");
        // As an operand's rows, and the name and the call are in the message.
        let error = build_error(|input, weight| vec![projection("lm_head", dsl::view_with_rows(input, logits, "logits_input"), weight)]);
        assert!(error.contains("\"logits\"") && error.contains("lm_head"), "{error}");
        // Only in a predicate.
        let error = build_error(|input, weight| vec![dsl::when(&BatchPredicate::row_count_at_most(logits, 4), || projection("guarded", input, weight))]);
        assert!(error.contains("\"logits\"") && error.contains("guarded"), "{error}");
        // Only inside a merged call.
        let error = build_error(|input, weight| vec![op::repeat("twice", 2, || op::elementwise_with_bytes("inner", &[input, weight], logits, 8.into(), 8.into(), 4.into(), DType::Bf16))]);
        assert!(error.contains("\"logits\"") && error.contains("twice"), "{error}");
        // Another name does not help.
        let error = build_error(|input, weight| {
            dsl::provide_row_counts(&[RowCountSource::Named("logit")]);
            vec![projection("lm_head", dsl::view_with_rows(input, logits, "logits_input"), weight)]
        });
        assert!(error.contains("\"logits\"") && error.contains("{\"logit\"}"), "{error}");
    }

    #[test]
    fn element_counts_that_depend_on_the_batch_are_checked_in_every_batch() {
        let grouped = RowCountSource::Named("grouped");
        let recording = record(|input, weight| {
            dsl::provide_row_counts(&[grouped]);
            let groups = dsl::when(&BatchPredicate::has_prefill().negated(), || op::reshape("groups", input,
                vec![Extent::BatchRows(grouped), Extent::Fixed(input.last_dim() / 2_u32)]));
            let _ = groups;
            vec![projection("proj", input, weight)]
        });
        let compiled = compile(&recording, &backend_defaults()).unwrap();
        let eval = |batch: &IterationBatch| compiled.eval(batch, &mut Vec::new(), &mut Vec::new());
        eval(&tokens(10).with_row_count("grouped", 20));
        // The reshape does not run in this batch.
        eval(&IterationBatch { prefill_chunk_pairs: vec![(0, 10)], ..tokens(10).with_row_count("grouped", 3) });
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| eval(&tokens(10).with_row_count("grouped", 19)))).unwrap_err();
        let message = panicked.downcast_ref::<String>().unwrap();
        assert!(message.contains("groups") && message.contains("Named(\"grouped\")"), "{message}");
    }

    #[test]
    fn own_rank_is_always_recorded_and_marked_unless_the_ranks_match() {
        let marks = |region: fn(Tensor, Tensor) -> Vec<Tensor>| {
            let recording = record(|input, weight| vec![dsl::own_rank("ranks", region(input, weight))]);
            // Marked or not, it builds and runs.
            let batch = IterationBatch::from_rank_batches(vec![tokens(7), tokens(8)]);
            compile(&recording, &backend_defaults()).unwrap().eval(&batch, &mut Vec::new(), &mut Vec::new());
            let choice = recording.calls.iter().find(|call| call.name == "ranks").unwrap();
            assert_eq!(choice.rank_choice, Some(dsl::RankChoice::Own));
            choice.approximations.len()
        };
        assert_eq!(marks(|input, weight| dsl::per_rank(2, |_| projection("proj", input, weight))), 0);
        let own_rows = |input: Tensor, weight: Tensor| dsl::per_rank_with_local_batch(2, |_| {
            projection("proj", dsl::view_with_rows(input, RowCountSource::Tokens, "own_rows"), weight)
        });
        assert_eq!(marks(own_rows), 1);
        assert_eq!(marks(|input, weight| dsl::per_rank(2, |rank| if rank == 0 { projection("proj", input, weight) } else { input })), 1);
    }

    #[test]
    fn approximations_stay_on_their_own_call_and_survive_merging() {
        let borrowed = Approximation::PriceOnly("borrowed");
        let recording = record(|input, weight| {
            let marked = projection("marked", input, weight).approximated(borrowed);
            let plain = projection("plain", input, weight);
            let merged = op::repeat("merged", 2, || projection("inner", input, weight).approximated(borrowed));
            let by_price = op::fastest("by_price", vec![
                op::Candidate::new(|| vec![projection("left", input, weight)]), op::Candidate::new(|| vec![projection("right", input, weight)])])[0];
            let few_rows = BatchPredicate::row_count_at_most(RowCountSource::Tokens, 4);
            let by_rule = op::fastest("by_rule", vec![op::Candidate::new(|| vec![projection("left", input, weight)]).only_if(few_rows.clone()),
                op::Candidate::new(|| vec![projection("right", input, weight)]).only_if(few_rows.negated())])[0];
            let bytes = op::elementwise("bytes", &[input], vec![input.last_dim()], input.dtype());
            vec![marked, plain, merged, by_price, by_rule, bytes]
        });
        let of = |name: &str| recording.calls.iter().find(|call| call.name == name).unwrap().approximations.clone();
        assert_eq!(of("marked"), [("marked".to_string(), borrowed)]);
        assert_eq!(of("merged"), [("inner".to_string(), borrowed)]);
        assert!(of("plain").is_empty() && of("by_rule").is_empty());
        assert!(matches!(of("by_price")[..], [(_, Approximation::Undefined(_))]));
        assert_eq!(of("bytes"), [("bytes".to_string(), dsl::ONLY_BYTES_KNOWN)]);
    }

    #[test]
    #[should_panic(expected = "部署没有给批次 late")]
    fn a_batch_the_deployment_did_not_give_is_rejected() {
        let recording = record(|input, weight| vec![dsl::on_batch("late", || projection("proj", input, weight))]);
        compile(&recording, &backend_defaults()).unwrap().slot_inputs(&tokens(1000).with_named_batch("draft", tokens(8)));
    }

    #[test]
    fn handles_issued_together_on_one_stream_queue_in_one_branch() {
        let recording = record(|input, weight| {
            let (first_handle, first) = dsl::start_async(AsyncStream::new("aux"), || projection("first", input, weight));
            let (second_handle, second) = dsl::start_async(AsyncStream::new("aux"), || projection("second", input, weight));
            dsl::wait(first_handle);
            dsl::wait(second_handle);
            vec![first, second]
        });
        let compiled = compile(&recording, &backend_defaults()).unwrap();
        let slots = slots_with(&[1.0, 2.0]);
        assert_eq!(tree_time_ms(&compiled, &slots), 3.0);
        assert_eq!(call_times(&recording, &compiled, &slots), vec![("first", 0.0, 1.0), ("second", 1.0, 3.0), ("wait", 0.0, 1.0), ("wait", 1.0, 3.0)]);
    }

    /// 每个 slot 的 (名字, config 里的 backends)。
    fn slot_backends(compiled: &CompiledProgram) -> Vec<(String, serde_json::Value)> {
        compiled.tree().slots.iter().map(|slot| (slot.name.clone(), slot.kernel_config["backends"].clone())).collect()
    }

    #[test]
    fn call_entry_wins_over_kind_entries() {
        // 两层同名调用（调用名不带层号）：调用名条目对两层都生效，两层照样折叠。
        let recording = record(|input, weight| {
            (0..2).flat_map(|layer| dsl::in_layer(layer, || vec![projection("q_proj", input, weight), projection("o_proj", input, weight)])).collect()
        });
        let backend_defaults = BackendDefaults::new()
            .kind::<SingleGemmSpec>(&["torch"])
            .kind_with_dtype::<SingleGemmSpec>(DType::Bf16, &["torch_linear"])
            .call("o_proj", &["cublas"]);
        let compiled = compile(&recording, &backend_defaults).unwrap();
        assert_eq!(slot_backends(&compiled), vec![
            ("test.q_proj".to_string(), serde_json::json!(["torch_linear"])),
            ("test.o_proj".to_string(), serde_json::json!(["cublas"])),
        ]);
    }

    #[test]
    fn kind_with_dtype_wins_over_kind() {
        let recording = record(|input, weight| vec![projection("proj", input, weight)]);
        let with_dtype = BackendDefaults::new().kind::<SingleGemmSpec>(&["torch"]).kind_with_dtype::<SingleGemmSpec>(DType::Bf16, &["torch_linear"]);
        assert_eq!(slot_backends(&compile(&recording, &with_dtype).unwrap())[0].1, serde_json::json!(["torch_linear"]));
        let other_dtype = BackendDefaults::new().kind::<SingleGemmSpec>(&["torch"]).kind_with_dtype::<SingleGemmSpec>(DType::Fp8E4m3, &["deepgemm"]);
        assert_eq!(slot_backends(&compile(&recording, &other_dtype).unwrap())[0].1, serde_json::json!(["torch"]));
    }

    #[test]
    fn misspelled_call_name_is_rejected() {
        let recording = record(|input, weight| dsl::in_layer(0, || vec![projection("attn.o_proj", input, weight)]));
        // 带了层号的调用名、拼错的调用名都匹配不到任何调用。
        let misspelled = backend_defaults().call("layers.0.attn.o_proj", &["cublas"]).call("attn.oproj", &["cublas"]);
        let message = invalid_program_error(&recording, &misspelled);
        assert!(message.contains("layers.0.attn.o_proj") && message.contains("attn.oproj"), "{message}");
        assert!(compile(&recording, &backend_defaults().call("attn.o_proj", &["cublas"])).is_ok());
    }

    #[test]
    fn missing_entry_is_rejected() {
        let recording = record(|input, weight| {
            let projected = projection("proj", input, weight);
            let norm_weight = dsl::parameter("norm.weight", vec![Dim::lit(1024)], DType::Bf16);
            vec![op::rms_norm("norm", projected, norm_weight, None)]
        });
        match compile(&recording, &backend_defaults()) {
            Err(BuildError::MissingBackendDefaults { call, kind: "rms_norm", compute_dtype: Some(DType::Bf16) }) => assert_eq!(call, "norm"),
            Err(other) => panic!("应是 MissingBackendDefaults，实际 {other}"),
            Ok(_) => panic!("缺条目应在构建时报错"),
        }
        assert!(compile(&recording, &backend_defaults().kind::<RmsNormSpec>(&["flashinfer"])).is_ok());
    }

    // ───── 按 stream 排时间 ─────

    /// 每个 slot 的时长：名字以 ".communication" 结尾的取 communication_ms，其余取 compute_ms。
    fn schedule_with(compiled: &CompiledProgram, compute_ms: f32, communication_ms: f32) -> ScheduleResult {
        let slots: Vec<LeafMetrics> = compiled.tree().slots.iter().map(|slot| {
            let mut metrics = LeafMetrics::ZERO;
            metrics.m.time_ms = if slot.name.ends_with(".communication") { communication_ms } else { compute_ms };
            metrics
        }).collect();
        compiled.schedule_from_slots(&slots)
    }

    fn close(actual: f64, expected: f64) -> bool {
        (actual - expected).abs() < 1e-9
    }

    /// FSDP 式的 prefetch：序言发出第 0 层的通信并 wait；第 i 层开始时 wait 第 i 层的，发出第 i+1 层的，再算第 i 层。3 层。
    fn prefetch_recording() -> Recording {
        record(|input, weight| {
            let (mut pending, _) = dsl::start_async(AsyncStream::new("communication_stream"), || projection("communication", input, weight));
            let mut outputs = Vec::new();
            for layer in 0..3 {
                outputs.push(dsl::in_layer(layer, || {
                    dsl::wait(pending);
                    if layer < 2 {
                        pending = dsl::start_async(AsyncStream::new("communication_stream"), || projection("communication", input, weight)).0;
                    }
                    projection("compute", input, weight)
                }));
            }
            outputs
        })
    }

    #[test]
    fn communication_shorter_than_compute_is_hidden() {
        let compiled = compile(&prefetch_recording(), &backend_defaults()).unwrap();
        // 通信 1 < 计算 4：只有序言的第一次通信暴露，之后每次都藏在上一层的计算后面。总时间 = 首 1 + 计算 3·4。
        let schedule = schedule_with(&compiled, 4.0, 1.0);
        assert!(close(schedule.total_ms, 1.0 + 3.0 * 4.0), "{schedule:?}");
        assert!(close(schedule.exposed_wait_ms, 1.0), "{schedule:?}");
        assert_eq!(schedule.streams.iter().map(|stream| stream.name.as_str()).collect::<Vec<_>>(), vec!["default", "communication_stream"]);
        assert!(close(schedule.streams[0].busy_ms, 12.0) && close(schedule.streams[1].busy_ms, 3.0));
        assert_eq!(compiled.n_slots(), 1 + 2 + 1, "序言 1 个 + 层 0、1 折叠成一组（通信、计算各 1）+ 层 2（只有计算）");
    }

    #[test]
    fn communication_longer_than_compute_is_exposed() {
        let compiled = compile(&prefetch_recording(), &backend_defaults()).unwrap();
        // 通信 5 > 计算 2：通信串行跑满 3·5，最后一层的计算接在后面；总时间 = 通信串行和 15 + 尾 2。空等 = 序言 5 + 两层各差 5 − 2。
        let schedule = schedule_with(&compiled, 2.0, 5.0);
        assert!(close(schedule.total_ms, 3.0 * 5.0 + 2.0), "{schedule:?}");
        assert!(close(schedule.exposed_wait_ms, 5.0 + 2.0 * (5.0 - 2.0)), "{schedule:?}");
    }

    #[test]
    fn async_spanning_two_layers_is_scheduled() {
        // 层 0 发出、层 2 wait：通信与层 0、层 1 的计算重叠。
        let recording = record(|input, weight| {
            let (handle, communicated) = dsl::in_layer(0, || {
                let started = dsl::start_async(AsyncStream::new("communication_stream"), || projection("communication", input, weight));
                projection("compute", input, weight);
                started
            });
            dsl::in_layer(1, || projection("compute", input, weight));
            let last = dsl::in_layer(2, || {
                dsl::wait(handle);
                op::elementwise("compute", &[communicated], vec![Dim::lit(1024)], DType::Bf16)
            });
            vec![last]
        });
        let with_elementwise = backend_defaults().kind::<ElementwiseSpec>(&["triton"]);
        let compiled = compile(&recording, &with_elementwise).unwrap();
        // 通信 5：层 0、1 的计算到 4 结束，层 2 等到 5，再算 2。
        let schedule = schedule_with(&compiled, 2.0, 5.0);
        assert!(close(schedule.total_ms, 5.0 + 2.0), "{schedule:?}");
        assert!(close(schedule.exposed_wait_ms, 1.0), "{schedule:?}");
        // 通信 3：在层 1 结束（4）之前完成，不空等。
        let schedule = schedule_with(&compiled, 2.0, 3.0);
        assert!(close(schedule.total_ms, 6.0) && close(schedule.exposed_wait_ms, 0.0), "{schedule:?}");
    }

    /// 每个调用的 (名字, 开始, 结束)。
    fn call_times<'a>(recording: &'a Recording, compiled: &CompiledProgram, slots: &[LeafMetrics]) -> Vec<(&'a str, f64, f64)> {
        let schedule = compiled.schedule_from_slots(slots);
        schedule.calls.iter().map(|call| (recording.calls[call.call_index].name.as_str(), call.start_ms, call.end_ms)).collect()
    }

    const BACKLOGGED: AsyncStream = AsyncStream::new("aux");
    const CONTENDED: AsyncStream = AsyncStream { name: "aux", overlap: 0.5 };

    #[test]
    fn empty_window_behind_a_backlog_has_no_contention() {
        // stream 上先积压一段通信，再开一个有争用的窗口。
        let recording = record(|input, weight| {
            let (_, backlog) = dsl::start_async(BACKLOGGED, || projection("backlog", input, weight));
            let (handle, shared) = dsl::start_async(CONTENDED, || projection("shared", input, weight));
            let routed = projection("routed", input, weight);
            dsl::wait(handle);
            vec![backlog, shared, routed]
        });
        let compiled = compile(&recording, &backend_defaults()).unwrap();
        // 窗口空（`dsl::when` 不成立写零）：计算 2 之后等积压到 5，没有争用。按窗口长度除 overlap 会多算成 10。
        let empty = slots_with(&[5.0, 0.0, 2.0]);
        assert_eq!(call_times(&recording, &compiled, &empty), vec![("backlog", 0.0, 5.0), ("shared", 5.0, 5.0), ("routed", 0.0, 2.0), ("wait", 2.0, 5.0)]);
        assert!(close(compiled.schedule_from_slots(&empty).exposed_wait_ms, 3.0));
        assert_eq!(tree_time_ms(&compiled, &empty), 5.0);
        // 窗口有活：计算这边 max(1, 2) / 0.5 = 4，stream 那边 5 + 1 = 6。
        assert_eq!(tree_time_ms(&compiled, &slots_with(&[5.0, 1.0, 2.0])), 6.0);
        // 积压短：计算这边决定。
        assert_eq!(tree_time_ms(&compiled, &slots_with(&[1.0, 1.0, 2.0])), 4.0);
    }

    #[test]
    fn work_issued_in_each_rank_and_awaited_outside_keeps_every_rank() {
        // 每个 rank 自己发出、自己算；出来之后再发一段，排在两个 rank 的通信后面。
        let recording = record(|input, weight| {
            let mut handles = Vec::new();
            let mut outputs = dsl::per_rank(2, |_| {
                let (handle, communicated) = dsl::start_async(AsyncStream::new("network"), || projection("communicate", input, weight));
                handles.push(handle);
                dsl::per_rank(2, |_| projection("compute", input, weight));
                communicated
            });
            let (last, communicated) = dsl::start_async(AsyncStream::new("network"), || projection("reduce", input, weight));
            handles.into_iter().for_each(dsl::wait);
            outputs.extend([projection("after", input, weight), communicated]);
            dsl::wait(last);
            outputs
        });
        let compiled = compile(&recording, &backend_defaults()).unwrap();
        // slot：rank 0 通信 3、计算 max(1, 2)；rank 1 通信 7、计算 max(4, 1)；reduce 2；after 1。
        let slots = slots_with(&[3.0, 1.0, 2.0, 7.0, 4.0, 1.0, 2.0, 1.0]);
        assert_eq!(call_times(&recording, &compiled, &slots), vec![
            ("communicate", 0.0, 3.0), ("compute", 0.0, 1.0), ("compute", 0.0, 2.0),
            ("communicate", 0.0, 7.0), ("compute", 0.0, 4.0), ("compute", 0.0, 1.0),
            ("reduce", 7.0, 9.0), ("wait", 4.0, 4.0), ("wait", 4.0, 7.0), ("after", 7.0, 8.0), ("wait", 8.0, 9.0),
        ]);
        assert_eq!(tree_time_ms(&compiled, &slots), 9.0);
    }

    #[test]
    fn wait_ends_with_its_own_handle_not_the_stream() {
        let recording = record(|input, weight| {
            let (first, communicated) = dsl::start_async(AsyncStream::new("network"), || projection("first", input, weight));
            let (second, _) = dsl::start_async(AsyncStream::new("network"), || projection("second", input, weight));
            dsl::wait(first);
            let computed = projection("compute", input, weight);
            dsl::wait(second);
            vec![communicated, computed]
        });
        let compiled = compile(&recording, &backend_defaults()).unwrap();
        assert_eq!(call_times(&recording, &compiled, &slots_with(&[1.0, 5.0, 2.0])),
            vec![("first", 0.0, 1.0), ("second", 1.0, 6.0), ("wait", 0.0, 1.0), ("compute", 1.0, 3.0), ("wait", 3.0, 6.0)]);
    }

    #[test]
    fn async_streams_issued_together_become_one_parallel() {
        // V4.1 attention 的 stage A：main 在默认 stream，compressor、weights_proj 各一条 async。
        let recording = record(|input, weight| {
            let (compressor, compressed) = dsl::start_async(AsyncStream { name: "compressor", overlap: 0.8 }, || projection("compressor", input, weight));
            let (weights, projected) = dsl::start_async(AsyncStream { name: "weights", overlap: 0.8 }, || projection("weights_proj", input, weight));
            let main = projection("main", input, weight);
            dsl::wait(compressor);
            dsl::wait(weights);
            vec![compressed, projected, main]
        });
        let compiled = compile(&recording, &backend_defaults()).unwrap();
        let CostNode::Labeled { child, .. } = &compiled.tree().root else { panic!("{:?}", compiled.tree().root) };
        let CostNode::Sum(nodes) = child.as_ref() else { panic!("{child:?}") };
        assert!(matches!(nodes.as_slice(), [CostNode::Parallel { children, .. }] if children.len() == 3), "{nodes:?}");
        // 三路同时有活，只除一次 overlap：max(2, 6, 4) / 0.8。
        let slots = slots_with(&[2.0, 6.0, 4.0]);
        assert!((tree_time_ms(&compiled, &slots) - 7.5).abs() < 1e-5);
        assert!(close(compiled.schedule_from_slots(&slots).exposed_wait_ms, 2.0));
        assert!((compiled.schedule_from_slots(&slots).total_ms - 7.5).abs() < 1e-6);
        assert_eq!(tree_time_ms(&compiled, &slots_with(&[0.0, 0.0, 4.0])), 4.0, "只有一路有活");
    }

    #[test]
    fn contained_windows_nest() {
        // V4.1 的 mHC 系数支路和整个 attention 并行，attention 里又有自己的窗口；里外在同一串 wait 里结束。
        let recording = record(|input, weight| {
            let (coefficients, coefficient) = dsl::start_async(AsyncStream { name: "mhc", overlap: 0.5 }, || projection("coefficients", input, weight));
            let before = projection("before", input, weight);
            let (side, compressed) = dsl::start_async(AsyncStream { name: "compressor", overlap: 0.8 }, || projection("compressor", input, weight));
            let main = projection("main", input, weight);
            dsl::wait(side);
            dsl::wait(coefficients);
            vec![coefficient, before, compressed, main]
        });
        let compiled = compile(&recording, &backend_defaults()).unwrap();
        let time_ms = |times_ms: &[f32]| {
            let slots = slots_with(times_ms);
            let total_ms = compiled.schedule_from_slots(&slots).total_ms;
            assert!((tree_time_ms(&compiled, &slots) - total_ms).abs() < 1e-5);
            total_ms
        };
        // 内层 max(2, 4) / 0.8 = 5，加 before 1；外层 max(3, 6) / 0.5。
        assert!((time_ms(&[3.0, 1.0, 2.0, 4.0]) - 12.0).abs() < 1e-6);
        // 系数支路没有活：只剩内层的争用。
        assert!((time_ms(&[0.0, 1.0, 2.0, 4.0]) - 6.0).abs() < 1e-6);
    }

    /// 第一个窗口还没 wait 就发出第二个，第一个先结束：交叉。
    fn crossing_windows(overlap: f32) -> Recording {
        record(|input, weight| {
            let (first, a) = dsl::start_async(AsyncStream { name: "left", overlap }, || projection("first", input, weight));
            let b = projection("compute", input, weight);
            let (second, c) = dsl::start_async(AsyncStream::new("right"), || projection("second", input, weight));
            let d = projection("compute", input, weight);
            dsl::wait(first);
            let e = projection("compute", input, weight);
            dsl::wait(second);
            vec![a, b, c, d, e]
        })
    }

    #[test]
    fn crossing_windows_are_rejected_only_when_contended() {
        let message = invalid_program_error(&crossing_windows(0.9), &backend_defaults());
        assert!(message.contains("stream left") && message.contains("first") && message.contains("交叉"), "{message}");
        let recording = crossing_windows(1.0);
        let compiled = compile(&recording, &backend_defaults()).unwrap();
        // first 4；compute 1；second 从 1 跑到 7；compute 1 到 2；等 first 到 4；compute 1 到 5；等 second 到 7。
        let slots = slots_with(&[4.0, 1.0, 6.0, 1.0, 1.0]);
        let schedule = compiled.schedule_from_slots(&slots);
        assert!(close(schedule.total_ms, 7.0) && close(schedule.exposed_wait_ms, 2.0 + 2.0), "{schedule:?}");
        // 一棵树表示不了，总时间取自 DAG。
        assert_eq!(tree_time_ms(&compiled, &slots), 7.0);
        assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| compiled.manifest())).is_err());
    }

    #[test]
    fn identical_layers_share_block_trees() {
        // 每层先发出自己的通信，再等上一层的：相邻的窗口交叉，在每层切开。
        let recording = record(|input, weight| {
            let mut pending: Option<dsl::AsyncHandle> = None;
            (0..8).map(|layer| dsl::in_layer(layer, || {
                let computed = projection("compute", input, weight);
                let issued = dsl::start_async(AsyncStream::new("network"), || projection("communication", input, weight)).0;
                if let Some(previous) = pending.replace(issued) {
                    dsl::wait(previous);
                }
                computed
            })).collect()
        });
        let compiled = compile(&recording, &backend_defaults()).unwrap();
        let dag = compiled.blocks().dag();
        assert_eq!((dag.blocks().len(), dag.tree_count()), (8 + 8, 2), "计算一棵，通信一棵");
    }
}
