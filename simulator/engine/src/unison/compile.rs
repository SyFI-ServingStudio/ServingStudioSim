//! Compiles one program into the simulator's cost tree and evaluates it per iteration.
//!
//! Structure rules (modeling decisions, kept here and not in each arch):
//! - op calls add up in recording order (Sum);
//! - time comes from the DAG of blocks ([`crate::unison::blocks`]): a self-contained `dsl::start_async` window becomes
//!   `Parallel`, any other is cut into blocks at its start and its wait. An inference program is one block, evaluated per
//!   iteration as one cost tree with folded layers (each fold computed once), from which cost_log recomputes the time. For a program with
//!   several blocks (FSDP training) or with windows across layers, the DAG gives the total time, and the folded tree only creates slots,
//!   counts kernels and adds up work;
//! - the ranks of `dsl::per_rank` / `dsl::per_rank_with_local_batch` become a `Max`;
//! - a call is evaluated on the batch its path names (`dsl::per_rank_with_local_batch`, `dsl::on_batch`), a predicate on the batch in use
//!   at its `when`, everything else on the whole iteration's batch;
//! - `dsl::when` does not change the structure: its slots are still created and write zero in iterations where the predicate fails;
//! - slots inside `dsl::include_cost_if(false, …)` become `Scale{0}`;
//! - layers that agree on everything (names, op fold keys, predicates, regions) merge into `Scale{n}` and only the representative builds
//!   kernels; [`LayerFolding`] decides whether only adjacent ones merge or all;
//! - identity calls launch no kernel and are not in the cost tree;
//! - one `dsl::per_rank` region may span layers (each rank runs a whole draft model before they meet): it is one `Max`, and layers fold
//!   inside each rank;
//! - calls with the same name and op share one built op (across ranks, and across non-adjacent identical layers under
//!   `AdjacentIdentical`), but each has its own slots.

use std::collections::hash_map::Entry;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::ops::Range;
use std::sync::Arc;

use crate::timing::{BackendDefaults, BuildError, CostManifest, CostNode, CostTree, CostTreeBuilder, Evaluator, FlatCostNode, LeafMetrics, PerfApiBridge, SlotInput, SlotOrigin};
use crate::unison::batch::{BatchPath, BatchPredicate, IterationBatch, RowCountSource};
use crate::unison::blocks::{BlockPlan, ProgramBlocks, TreeScope};
pub use crate::unison::blocks::{ScheduleResult, ScheduledCall, StreamSummary};
use crate::unison::dsl::{self, async_scope_of, CallKind, Extent, Recording, Scope};
use crate::unison::listing::{self, ProgramListing};
use crate::op::workspace::{Workspace, WorkspaceParams, WorkspaceQuery};
use crate::op::{BuiltOp, SlotLaunches};

/// Which identical layers merge into one `Scale{n}`. Changes only the cost tree's shape (slot count, names, order), not the price: a Sum
/// does not depend on order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerFolding {
    /// Only adjacent ones: slots follow the layer order, so cost_log shows where each run of layers is.
    AdjacentIdentical,
    /// All of them, at the place of the first: fewest slots, a large difference for interleaved layer kinds (such as alternating KDA /
    /// DSA).
    AllIdentical,
}

/// A compiled program: the built ops in slot order and the flattened cost tree.
pub struct CompiledProgram {
    element_count_checks: Vec<CompiledElementCountCheck>,
    op_calls: Vec<CompiledOpCall>,
    /// The batch paths that calls and predicates use, without duplicates.
    batch_paths: Vec<BatchPath>,
    tree: CostTree,
    flat_cost_nodes: Vec<FlatCostNode>,
    /// The recorded calls each slot prices, by slot.
    slot_origins: Vec<SlotOrigin>,
    program_name: String,
    /// The DAG of blocks, not folded; its trees have the same slots as leaves.
    blocks: ProgramBlocks,
    /// Why one folded cost tree cannot give this program's time, if so; `blocks` then gives the total.
    needs_blocks: Option<String>,
    /// Only in a program built inside `listing::collect`.
    listing: Option<ProgramListing>,
}

struct CompiledOpCall {
    built_op: Arc<dyn BuiltOp>,
    /// Each predicate with the batch it looks at (an index into [`CompiledProgram::batch_paths`]).
    predicates: Vec<(BatchPredicate, usize)>,
    batch_index: usize,
    /// The slots of an earlier call of the same op on the same batch under the same predicates. The results must be equal, so evaluation
    /// copies them: in a model whose layers differ in a few ops and do not fold, the other ops are still evaluated once per iteration.
    same_as_slots: Option<Range<usize>>,
}

/// A run of consecutive calls.
struct LayerSegment {
    kind: SegmentKind,
    call_indices: Vec<usize>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SegmentKind {
    /// All in one layer.
    Layer,
    /// All in one micro-batch, outside layers.
    MicroBatch,
    OutsideLayers,
    /// One per_rank region that spans more than one layer.
    RegionSpanningLayers,
}

/// State while compiling: the builder that creates slots, and the ops in slot order.
struct Compiler<'a> {
    recording: &'a Recording,
    model_name: &'a str,
    folding: LayerFolding,
    backend_defaults: &'a BackendDefaults,
    bridge: &'a PerfApiBridge,
    builder: CostTreeBuilder,
    op_calls: Vec<CompiledOpCall>,
    batch_paths: Vec<BatchPath>,
    /// (call name, op fold key) → built op. Calls equal in both share it: each rank of `dsl::per_rank` has its own slots but not its own
    /// copy of the kernels, which saves memory in the build and in every evaluation.
    built_ops: HashMap<(&'a str, &'a str), Arc<dyn BuiltOp>>,
    /// Each op call's fold key, indexed like `recording.calls`; empty for calls that are no op of this program.
    op_fold_keys: &'a [String],
    /// (op address, batch, predicates) → the slots of the first such call. See [`CompiledOpCall::same_as_slots`].
    first_slots: HashMap<(*const (), usize, String), Range<usize>>,
    /// The subtree of each compiled op call (an index into `recording.calls`), for the DAG of blocks.
    call_nodes: HashMap<usize, CostNode>,
    /// The structural regions of each call in the cost tree, indexed like `recording.calls`.
    tree_scopes: Vec<Vec<TreeScope>>,
    /// per_rank regions that span more than one layer. Such a region becomes a node first, and layers fold inside each rank.
    regions_spanning_layers: BTreeSet<usize>,
}

impl CompiledProgram {
    /// Compiles the program named `program`. Slots are named `{model_name}.{call name}`. Candidate backends are looked up in
    /// `backend_defaults` by (call name, L1 kind, compute dtype); `bridge` then applies the preset's overrides by slot name.
    pub fn build(recording: &Recording, program: &str, model_name: &str, folding: LayerFolding, backend_defaults: &BackendDefaults,
        bridge: &PerfApiBridge) -> Result<Self, BuildError> {
        let program_index = recording.program_index(program);
        reject_unknown_backend_calls(recording, backend_defaults, program)?;
        // A key prints a whole kernel config, an expert demand table included: once per call.
        let op_fold_keys: Vec<String> = recording.calls.iter()
            .map(|call| call.op_description.as_ref().filter(|_| call.program_index == program_index).map_or_else(String::new, |description| description.fold_key()))
            .collect();
        reject_undeclared_row_counts(recording, program_index, program, &op_fold_keys)?;
        let block_plan = BlockPlan::new(recording, program_index)
            .map_err(|reason| BuildError::InvalidProgram { program: program.to_string(), reason })?;
        let (tree_scopes, needs_blocks) = match block_plan.tree_scopes(recording) {
            Ok(tree_scopes) => (tree_scopes, None),
            // The tree only creates slots, folds and counts kernels here; async calls stay in place in the sequence.
            Err(reason) => (rank_scopes(recording), Some(reason)),
        };
        let mut compiler = Compiler { recording, model_name, folding, backend_defaults, bridge, builder: CostTreeBuilder::new(), op_calls: Vec::new(), batch_paths: Vec::new(),
            built_ops: HashMap::new(), op_fold_keys: &op_fold_keys, first_slots: HashMap::new(), call_nodes: HashMap::new(), regions_spanning_layers: regions_spanning_layers(recording, &tree_scopes, program_index), tree_scopes };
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
        let slot_origins = slot_origins(recording, &op_fold_keys, &op_call_indices, &blocks.call_slot_indices(), tree.n_slots());
        Ok(CompiledProgram { element_count_checks, op_calls: compiler.op_calls, batch_paths: compiler.batch_paths, tree, flat_cost_nodes, slot_origins, program_name: program.to_string(), blocks, needs_blocks,
            listing: listing::is_collecting().then(|| ProgramListing::new(recording, program_index, model_name)) })
    }

    pub fn tree(&self) -> &CostTree {
        &self.tree
    }

    /// The cost_log manifest, which recomputes the total from slot times over this tree. Only for programs whose time one tree can give.
    pub fn manifest(&self) -> CostManifest {
        if let Some(reason) = &self.needs_blocks {
            panic!("the total time of {} comes from the DAG of blocks, and a one-tree manifest cannot recompute it: {reason}", self.program_name);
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

    /// One iteration: evaluates every op in slot order (zero where a predicate fails), then aggregates over the cost tree, or over the
    /// DAG of blocks if there are several.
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

    /// [`eval`](Self::eval) that also records each slot's Input (the slot_input column of cost_log).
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

    /// The batch each path of this program names in this iteration. Every path is walked once per iteration.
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
        assert_eq!(evaluator.filled(), self.n_slots(), "evaluation must fill every slot");
    }

    /// The start and end of every call: evaluates the ops in slot order as [`eval`](Self::eval) does, then schedules over the DAG of
    /// blocks.
    pub fn schedule(&self, batch: &IterationBatch, slots: &mut Vec<LeafMetrics>) -> ScheduleResult {
        slots.clear();
        slots.resize(self.n_slots(), LeafMetrics::ZERO);
        let mut evaluator = Evaluator::new(slots);
        self.eval_op_calls(batch, &mut evaluator);
        self.schedule_from_slots(slots)
    }

    /// The start and end of every call from slot metrics already written (tests can fill in made-up durations). A call lasts as long as
    /// its subtree gives for its own slots; identity calls, calls in `include_cost_if(false)` (`Scale{0}`) and calls whose `dsl::when`
    /// fails (zeros) last zero.
    pub fn schedule_from_slots(&self, slots: &[LeafMetrics]) -> ScheduleResult {
        assert_eq!(slots.len(), self.n_slots(), "there must be one metric per slot");
        self.blocks.schedule(slots)
    }

    /// The DAG of blocks, not folded (for attribution and for counting blocks).
    pub fn blocks(&self) -> &ProgramBlocks {
        &self.blocks
    }

    /// Each slot's Input in this iteration and whether it runs (every enclosing `dsl::when` holds and the op itself launches it), in slot
    /// order. Times no kernel: every op is evaluated as inactive (`BuiltOp::eval` with active = false writes zeros but still records the
    /// Input), so programs compiled with `PerfApiBridge::structure_only()` work too. The timeline looks up durations by slot with it (see
    /// `unison::trace::mixed_durations`).
    pub fn slot_inputs(&self, batch: &IterationBatch) -> (Vec<SlotInput>, Vec<bool>) {
        self.visit_slots(batch, |_, _, _| {})
    }

    /// What each slot really launches in this iteration ([`SlotLaunches`]), in slot order; `None` for a slot that does not run. Times no
    /// kernel.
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

    /// Whether each slot's op never launches and hands its input on ([`BuiltOp::forwards_input`]).
    pub fn forwarding_slots(&self, batch: &IterationBatch) -> Vec<bool> {
        let mut forwarding = Vec::with_capacity(self.n_slots());
        self.visit_slots(batch, |built_op, _, _| forwarding.push(built_op.forwards_input()));
        forwarding
    }

    /// [`Self::slot_inputs`] that also calls `visit(op, its batch, the slot's index in the op if it runs)` for each slot in order.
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
        assert_eq!(evaluator.filled(), self.n_slots(), "evaluation must fill every slot");
        (inputs, executed)
    }

    /// The slots of each call that launches kernels (an index into `recording.calls`; a folded layer has its representative's), in
    /// subtree order.
    pub fn call_slot_indices(&self) -> HashMap<usize, Vec<usize>> {
        self.blocks.call_slot_indices()
    }
}

/// The recorded calls each slot prices: a representative call and every call folded onto it. Folding only merges calls
/// that agree on everything but their layer, so the first one describes them all.
fn slot_origins(recording: &Recording, op_fold_keys: &[String], op_call_indices: &[usize], call_slots: &HashMap<usize, Vec<usize>>, slot_count: usize) -> Vec<SlotOrigin> {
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
            debug_assert_eq!(folded_identity(recording, op_fold_keys, first_call), folded_identity(recording, op_fold_keys, call_index), "one slot, two different calls");
            origin.layers.extend(call.layer_index.map(|layer| layer as u32));
            origin.calls += 1;
        }
    }
    assert!(origins.iter().all(|origin| origin.calls > 0), "a slot no recorded call mints");
    origins
}

/// Everything two calls folded onto one slot share.
fn folded_identity<'a>(recording: &'a Recording, op_fold_keys: &'a [String], call_index: usize) -> impl PartialEq + std::fmt::Debug + 'a {
    let call = &recording.calls[call_index];
    let ranks: Vec<u32> = call.scopes.iter().filter_map(|scope| match scope {
        Scope::Rank { rank_index, .. } => Some(*rank_index),
        Scope::Async { .. } => None,
    }).collect();
    (&call.name, &op_fold_keys[call_index], format!("{:?}", call.predicates), &call.batch_path,
        ranks, async_scope_of(call).map(|(_, stream)| stream), call.include_in_total)
}

/// The per_rank regions around each call, outermost first.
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

    /// Compiles calls that share their regions down to depth. Consecutive calls of one layer form a segment, and segments with equal fold
    /// keys merge into a `Scale`. A per_rank region that spans layers is not cut: it is one node, and layers fold inside each rank.
    fn compile_folding_layers(&mut self, call_indices: &[usize], depth: usize) -> Result<Vec<CostNode>, BuildError> {
        let segments = self.layer_segments(call_indices, depth);
        // Segments of a micro-batch outside layers (embedding, lm_head) fold too, so identical parts of the micro-batches merge.
        let fold_keys: Vec<Option<Vec<String>>> = segments.iter()
            .map(|segment| match segment.kind {
                SegmentKind::OutsideLayers | SegmentKind::RegionSpanningLayers => None,
                SegmentKind::Layer | SegmentKind::MicroBatch => Some(layer_fold_key(self.recording, self.op_fold_keys, &self.tree_scopes, &segment.call_indices, depth)),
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
            // Equal fold keys mean the calls match one to one, so a folded layer shares its representative's subtrees by position.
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

    /// Consecutive calls of one layer (of one micro-batch), or outside layers, form a segment; so does a region spanning layers.
    fn layer_segments(&self, call_indices: &[usize], depth: usize) -> Vec<LayerSegment> {
        let place_of = |call_index: usize| {
            let call = &self.recording.calls[call_index];
            let spanning_region = self.tree_scopes[call_index].get(depth).map(TreeScope::region_id).filter(|region_id| self.regions_spanning_layers.contains(region_id));
            // The region's calls are in different layers; the region keeps them together.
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

    /// Compiles calls into nodes: a call in no deeper region is a leaf, the calls of one async window / per_rank region are one node.
    /// `fold_layers_inside`: these calls are one region that spans layers, so layers fold again inside each rank.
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
                TreeScope::Stream { contention, .. } => CostNode::Parallel { contention: contention.cloned(), children },
                TreeScope::Rank { .. } => CostNode::Max { overlap: 1.0, children },
            });
        }
        Ok(nodes)
    }

    fn compile_op_call(&mut self, call_index: usize) -> Result<CostNode, BuildError> {
        let call = &self.recording.calls[call_index];
        let op_description = call.op_description.as_ref().expect("an op call has an op_description");
        let built_op = match self.built_ops.entry((&call.name, &self.op_fold_keys[call_index])) {
            Entry::Occupied(built) => built.get().clone(),
            Entry::Vacant(vacant) => {
                let built = op_description.build(format!("{}.{}", self.model_name, call.name), call.local_name(), self.backend_defaults, self.bridge)?;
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

/// How many leading calls are in the same region at this depth as the first one.
fn leading_region_length(scopes: &[Vec<TreeScope>], call_indices: &[usize], depth: usize) -> usize {
    let region_of = |call_index: usize| scopes[call_index].get(depth).map(TreeScope::region_id);
    let region_id = region_of(call_indices[0]);
    call_indices.iter().take_while(|&&call_index| region_of(call_index) == region_id).count()
}

/// Splits one region's calls at this depth by branch / rank: branches in order of first appearance, calls in recording order.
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

/// Every call name in the deployment's backend table must match a recorded call, of any program since the table is the deployment's.
/// Otherwise returns `BuildError::InvalidProgram`, so a misspelled name cannot silently fall back to the kind entry.
fn reject_unknown_backend_calls(recording: &Recording, backend_defaults: &BackendDefaults, program: &str) -> Result<(), BuildError> {
    let unknown: Vec<&str> = backend_defaults.call_names()
        .filter(|call_name| !recording.calls.iter().any(|call| call.local_name() == *call_name))
        .collect();
    if unknown.is_empty() {
        return Ok(());
    }
    Err(BuildError::InvalidProgram {
        program: program.to_string(),
        reason: format!("the deployment's BackendDefaults has entries for call names {}, but no such call is recorded (call names have no layer number, e.g. \"dsa.q_absorb\")",
            unknown.join(", ")),
    })
}

/// Fails when a call counts rows by a name the deployment did not declare with [`dsl::provide_row_counts`]: evaluation would only
/// panic once a batch comes in.
fn reject_undeclared_row_counts(recording: &Recording, program_index: usize, program: &str, op_fold_keys: &[String]) -> Result<(), BuildError> {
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
    for (call, op_fold_key) in recording.calls.iter().zip(op_fold_keys).filter(|(call, _)| call.program_index == program_index) {
        for &tensor in call.reads.iter().chain(&call.writes) {
            check(named_rows(&recording.tensor_info(tensor).shape), &call.name);
        }
        // Predicates and fold keys print every row count that evaluating them looks up.
        call.predicates.iter().for_each(|(predicate, _)| check(named_row_counts_in(&format!("{predicate:?}")), &call.name));
        check(named_row_counts_in(op_fold_key), &call.name);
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

/// The per_rank regions whose kernel-launching calls are not all in one layer (of one micro-batch).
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

/// A layer's fold key: each call's name, op fold key, predicates and structure. Region ids and handles are relative to the layer; the
/// outer depth regions are the same for every layer and left out. Only layers with equal keys fold.
fn layer_fold_key(recording: &Recording, op_fold_keys: &[String], tree_scopes: &[Vec<TreeScope>], call_indices: &[usize], depth: usize) -> Vec<String> {
    let mut first_region_id = None;
    let mut relative = |region_id: usize| region_id as i64 - *first_region_id.get_or_insert(region_id) as i64;
    call_indices.iter().map(|&call_index| {
        let call = &recording.calls[call_index];
        let mut scopes: Vec<String> = tree_scopes[call_index][depth..].iter().map(|scope| match scope {
            TreeScope::Stream { region_id, contention, branch_index } => format!("stream#{}({contention:?}).{branch_index}", relative(*region_id)),
            TreeScope::Rank { region_id, rank_index } => format!("rank#{}.{rank_index}", relative(*region_id)),
        }).collect();
        scopes.extend(async_scope_of(call).map(|(handle_id, stream)| format!("async#{}({stream})", relative(handle_id))));
        format!("{} {} {:?} {:?} include_in_total={} batch={:?}", call.name, op_fold_keys[call_index],
            call.predicates, scopes, call.include_in_total, call.batch_path)
    }).collect()
}

/// Regions and layers together, the backend table, and scheduling by stream with made-up slot durations (compiled with structure_only;
/// the tests fill in each slot's time).
#[cfg(test)]
mod tests {
    use std::borrow::Cow;

    use cost_tree::StreamContention;

    use super::{CompiledProgram, LayerFolding, ScheduleResult};
    use crate::timing::bridge::DType;
    use crate::timing::kernels::{ElementwiseSpec, RmsNormSpec, SingleGemmSpec};
    use crate::timing::{BackendDefaults, BuildError, CostNode, Dim, LeafMetrics, PerfApiBridge};
    use crate::unison::batch::{BatchPredicate, IterationBatch, RowCountSource};
    use crate::unison::dsl::{self, program, Approximation, AsyncStream, Extent, Recording, Tensor};
    use crate::op::{self, GemmOutput};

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
        CompiledProgram::build(recording, "forward", "test", LayerFolding::AdjacentIdentical, backend_defaults, &PerfApiBridge::structure_only().answering_misses())
    }

    fn invalid_program_error(recording: &Recording, backend_defaults: &BackendDefaults) -> String {
        match compile(recording, backend_defaults) {
            Err(error @ BuildError::InvalidProgram { .. }) => error.to_string(),
            Err(other) => panic!("expected InvalidProgram, got {other}"),
            Ok(_) => panic!("the build should fail"),
        }
    }

    /// While both streams run, the default one takes twice as long and the async one four times.
    static CONTENTION: StreamContention = StreamContention { main_slowdown: 2.0, async_slowdowns: Cow::Borrowed(&[(0.0, 4.0)]) };
    const CONTENDED: AsyncStream = AsyncStream::contended("aux", &CONTENTION);

    /// first on the aux stream, second on the default stream, then wait.
    fn overlapped(input: Tensor, weight: Tensor) -> Vec<Tensor> {
        let (handle, first) = dsl::start_async(CONTENDED, || projection("first", input, weight));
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

    /// Only the chosen implementation is recorded and compiled; the recording keeps the choice and the options.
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
    #[should_panic(expected = "ffn: no implementation \"unknown\", options [\"\\\"split\\\"\"")]
    fn variant_rejects_an_unknown_choice() {
        one_or_two_projections("unknown");
    }

    #[test]
    fn layers_fold_inside_a_region_spanning_them() {
        // Each rank runs three identical layers and one call outside layers before they meet: Max{Sum{Scale{3}, final}, …}.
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
        // Meeting after every layer would give 3·max(1, 2) + max(10, 1) = 16.
        let slots = slots_with(&[1.0, 10.0, 2.0, 1.0]);
        assert_eq!(tree_time_ms(&compiled, &slots), 13.0);
        assert!(close(compiled.schedule_from_slots(&slots).total_ms, 13.0));
    }

    #[test]
    fn a_region_spanning_layers_splits_the_layer_around_it() {
        // Half of layer 0 is outside the region; inside, rank 0 is in layer 0 and rank 1 outside layers. Still one Max.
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
        CompiledProgram::build(recording, "forward", "test", LayerFolding::AllIdentical, &backend_defaults(), &PerfApiBridge::structure_only().answering_misses()).unwrap()
    }

    /// Slots of two layer kinds share a name; their origins tell them apart and lose no call.
    #[test]
    fn slot_origins_name_the_calls_each_slot_prices() {
        let recording = record(|input, weight| {
            projection("before", input, weight);
            (0..5).map(|layer| dsl::in_layer(layer, || {
                if layer % 2 == 1 {
                    overlapped(input, weight);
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
                let (handle, _) = dsl::start_async(CONTENDED, || projection("work", input, weight));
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
        let recording = record(|input, weight| (0..2).flat_map(|layer| dsl::in_layer(layer, || overlapped(input, weight))).collect());
        let compiled = compile(&recording, &backend_defaults()).unwrap();
        // The two identical layers fold into one Scale{2}; the layer is a Parallel of two branches.
        assert_eq!(compiled.n_slots(), 2);
        let slots = slots_with(&[1.0, 3.0]);
        // Async takes 4; the default stream does 2 of its 3 meanwhile and the last 1 at its original speed.
        assert_eq!(tree_time_ms(&compiled, &slots), 2.0 * 5.0);
        assert_eq!(call_times(&recording, &compiled, &slots)[..3], [("first", 0.0, 4.0), ("second", 0.0, 5.0), ("wait", 5.0, 5.0)]);
        // The async stream ends last: the default one takes 2, async does 0.5 meanwhile and waits show the rest.
        let schedule = compiled.schedule_from_slots(&slots_with(&[3.0, 1.0]));
        assert!(close(schedule.total_ms, 2.0 * 4.5) && close(schedule.exposed_wait_ms, 2.0 * 2.5), "{schedule:?}");
        // No contention when one stream has no work.
        for times_ms in [[0.0, 3.0], [3.0, 0.0]] {
            let slots = slots_with(&times_ms);
            assert_eq!(tree_time_ms(&compiled, &slots), 6.0);
            assert!(close(compiled.schedule_from_slots(&slots).total_ms, 6.0));
        }
    }

    #[test]
    fn schedule_and_tree_agree_on_nested_ranks_and_streams() {
        // An async window inside per_rank (TP shared expert), per_rank inside an async window (DP shared expert), serial calls around.
        let recording = record(|input, weight| {
            let mut outputs = vec![projection("before", input, weight)];
            outputs.extend(dsl::per_rank(2, |_| overlapped(input, weight)).concat());
            let (handle, shared) = dsl::start_async(CONTENDED, || dsl::per_rank(2, |_| projection("shared", input, weight)));
            outputs.push(projection("dispatch", input, weight));
            outputs.extend(dsl::per_rank(2, |_| projection("routed", input, weight)));
            dsl::wait(handle);
            outputs.extend(shared);
            outputs.push(projection("after", input, weight));
            outputs
        });
        let compiled = compile(&recording, &backend_defaults()).unwrap();
        // Slots: before; rank0 first, second; rank1 first, second; shared ×2; dispatch; routed ×2; after.
        let slots = slots_with(&[1.0, 2.0, 5.0, 7.0, 3.0, 4.0, 6.0, 2.0, 1.0, 3.0, 1.5]);
        // rank0: async 2 takes 8, main 5 = 4 in 8 + 1 → 9; rank1: main 3 takes 6, async 7 = 1.5 in 6 + 5.5 → 11.5.
        // Shared 6 against dispatch 2 + routed 3: main takes 10, async does 2.5 meanwhile + 3.5 → 13.5.
        let expected = 1.0 + 11.5 + 13.5 + 1.5;
        assert!((tree_time_ms(&compiled, &slots) - expected).abs() < 1e-5);
        assert!((compiled.schedule_from_slots(&slots).total_ms - expected).abs() < 1e-6);
    }

    fn tokens(token_count: u32) -> IterationBatch {
        IterationBatch { token_count, padded_token_count: token_count, request_count: 1, ..Default::default() }
    }

    /// (row count, whether it runs) of each slot.
    fn slot_rows(compiled: &CompiledProgram, batch: &IterationBatch) -> Vec<(u64, bool)> {
        let (inputs, executed) = compiled.slot_inputs(batch);
        inputs.iter().map(|input| serde_json::to_value(input).unwrap()["m"].as_u64().unwrap()).zip(executed).collect()
    }

    #[test]
    fn calls_evaluate_on_the_batch_their_path_names() {
        // Layer 1 computes each request's last rows (bounded replay); layer 2 splits into ranks another way, with ranks in each group.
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
        // The first two layers differ only in the batch, and must not fold.
        assert_eq!(slot_rows(&compiled, &batch), [1000, 128, 10, 20, 30, 40].map(|rows| (rows, true)));
    }

    #[test]
    fn identical_calls_in_layers_that_do_not_fold_are_evaluated_once() {
        // Only "head" differs (a predicate in the second layer), so the layers do not fold; "proj" is the same op on the same batch.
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
    #[should_panic(expected = "the deployment did not give batch late")]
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

    /// (name, backends in the config) of each slot.
    fn slot_backends(compiled: &CompiledProgram) -> Vec<(String, serde_json::Value)> {
        compiled.tree().slots.iter().map(|slot| (slot.name.clone(), slot.kernel_config["backends"].clone())).collect()
    }

    #[test]
    fn call_entry_wins_over_kind_entries() {
        // Two layers with the same call names (which have no layer number): the call name entry applies to both, and they still fold.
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

    /// A prefixed call has its own slot and takes the backend entry written for the plain name; inside a composite only the merged
    /// call has the prefix.
    #[test]
    fn call_prefix_names_slots_and_keeps_backends() {
        let recording = record(|input, weight| {
            let hidden = projection("o_proj", input, weight);
            let run = || op::repeat("steps", 2, || { projection("gemm", input, weight); });
            run();
            dsl::call_prefix("mtp", || {
                projection("o_proj", input, weight);
                run();
            });
            vec![hidden]
        });
        let compiled = compile(&recording, &backend_defaults().call("o_proj", &["cublas"])).unwrap();
        let (o_proj, gemm) = (serde_json::json!(["cublas"]), serde_json::json!(["transformer_engine"]));
        assert_eq!(slot_backends(&compiled), [("test.o_proj", &o_proj), ("test.steps.gemm", &gemm), ("test.mtp.o_proj", &o_proj), ("test.mtp.steps.gemm", &gemm)]
            .map(|(name, backends)| (name.to_string(), backends.clone())));
    }

    #[test]
    fn misspelled_call_name_is_rejected() {
        let recording = record(|input, weight| dsl::in_layer(0, || vec![projection("attn.o_proj", input, weight)]));
        // A call name with a layer number, or a misspelled one, matches no call.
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
            Err(other) => panic!("expected MissingBackendDefaults, got {other}"),
            Ok(_) => panic!("a missing entry should fail the build"),
        }
        assert!(compile(&recording, &backend_defaults().kind::<RmsNormSpec>(&["flashinfer"])).is_ok());
    }

    // ───── Scheduling by stream ─────

    /// Slots whose name ends in ".communication" take communication_ms, the others compute_ms.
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

    /// FSDP-like prefetch, 3 layers: the prologue starts and awaits layer 0's; layer i awaits its own, starts layer i+1's, computes.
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
        // Communication 1 < compute 4: only the prologue's is exposed, the others hide behind compute. Total = 1 + 3·4.
        let schedule = schedule_with(&compiled, 4.0, 1.0);
        assert!(close(schedule.total_ms, 1.0 + 3.0 * 4.0), "{schedule:?}");
        assert!(close(schedule.exposed_wait_ms, 1.0), "{schedule:?}");
        assert_eq!(schedule.streams.iter().map(|stream| stream.name.as_str()).collect::<Vec<_>>(), vec!["default", "communication_stream"]);
        assert!(close(schedule.streams[0].busy_ms, 12.0) && close(schedule.streams[1].busy_ms, 3.0));
        assert_eq!(compiled.n_slots(), 1 + 2 + 1, "prologue 1 + layers 0 and 1 folded (communication and compute, 1 each) + layer 2 (compute only)");
    }

    #[test]
    fn communication_longer_than_compute_is_exposed() {
        let compiled = compile(&prefetch_recording(), &backend_defaults()).unwrap();
        // Communication 5 > compute 2: total = 3·5 back to back + 2 for the last layer. Idle = 5 (prologue) + 5 − 2 in two layers.
        let schedule = schedule_with(&compiled, 2.0, 5.0);
        assert!(close(schedule.total_ms, 3.0 * 5.0 + 2.0), "{schedule:?}");
        assert!(close(schedule.exposed_wait_ms, 5.0 + 2.0 * (5.0 - 2.0)), "{schedule:?}");
    }

    #[test]
    fn async_spanning_two_layers_is_scheduled() {
        // Starts in layer 0, waits in layer 2: communication overlaps the compute of layers 0 and 1.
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
        // Communication 5: layers 0 and 1 compute until 4, layer 2 waits until 5 and then computes 2.
        let schedule = schedule_with(&compiled, 2.0, 5.0);
        assert!(close(schedule.total_ms, 5.0 + 2.0), "{schedule:?}");
        assert!(close(schedule.exposed_wait_ms, 1.0), "{schedule:?}");
        // Communication 3 ends before layer 1 does (4): no idle wait.
        let schedule = schedule_with(&compiled, 2.0, 3.0);
        assert!(close(schedule.total_ms, 6.0) && close(schedule.exposed_wait_ms, 0.0), "{schedule:?}");
    }

    /// (name, start, end) of each call.
    fn call_times<'a>(recording: &'a Recording, compiled: &CompiledProgram, slots: &[LeafMetrics]) -> Vec<(&'a str, f64, f64)> {
        let schedule = compiled.schedule_from_slots(slots);
        schedule.calls.iter().map(|call| (recording.calls[call.call_index].name.as_str(), call.start_ms, call.end_ms)).collect()
    }

    const BACKLOGGED: AsyncStream = AsyncStream::new("aux");

    #[test]
    fn empty_window_behind_a_backlog_has_no_contention() {
        // The stream has a backlog of communication when a window with contention opens on it.
        let recording = record(|input, weight| {
            let (_, backlog) = dsl::start_async(BACKLOGGED, || projection("backlog", input, weight));
            let (handle, shared) = dsl::start_async(CONTENDED, || projection("shared", input, weight));
            let routed = projection("routed", input, weight);
            dsl::wait(handle);
            vec![backlog, shared, routed]
        });
        let compiled = compile(&recording, &backend_defaults()).unwrap();
        // Empty window (`dsl::when` fails): compute 2, then the backlog until 5, no contention. Slowing it would give more.
        let empty = slots_with(&[5.0, 0.0, 2.0]);
        assert_eq!(call_times(&recording, &compiled, &empty), vec![("backlog", 0.0, 5.0), ("shared", 5.0, 5.0), ("routed", 0.0, 2.0), ("wait", 2.0, 5.0)]);
        assert!(close(compiled.schedule_from_slots(&empty).exposed_wait_ms, 3.0));
        assert_eq!(tree_time_ms(&compiled, &empty), 5.0);
        // Window with work: async 1 takes 4, so does compute 2; 5 + 1 = 6 on the stream.
        assert_eq!(tree_time_ms(&compiled, &slots_with(&[5.0, 1.0, 2.0])), 6.0);
        // Short backlog: the compute side decides.
        assert_eq!(tree_time_ms(&compiled, &slots_with(&[1.0, 1.0, 2.0])), 4.0);
    }

    #[test]
    fn work_issued_in_each_rank_and_awaited_outside_keeps_every_rank() {
        // Each rank starts its own communication and computes; the one started outside queues behind both ranks'.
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
        // Slots: rank 0 communicates 3, computes max(1, 2); rank 1 communicates 7, computes max(4, 1); reduce 2; after 1.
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
        // Stage A of V4.1 attention: main on the default stream, compressor and weights_proj each on an async one.
        let recording = record(|input, weight| {
            let (compressor, compressed) = dsl::start_async(AsyncStream::contended("compressor", &CONTENTION), || projection("compressor", input, weight));
            let (weights, projected) = dsl::start_async(AsyncStream::contended("weights", &CONTENTION), || projection("weights_proj", input, weight));
            let main = projection("main", input, weight);
            dsl::wait(compressor);
            dsl::wait(weights);
            vec![compressed, projected, main]
        });
        let compiled = compile(&recording, &backend_defaults()).unwrap();
        let CostNode::Labeled { child, .. } = &compiled.tree().root else { panic!("{:?}", compiled.tree().root) };
        let CostNode::Sum(nodes) = child.as_ref() else { panic!("{child:?}") };
        assert!(matches!(nodes.as_slice(), [CostNode::Parallel { children, .. }] if children.len() == 3), "{nodes:?}");
        // All three branches have work; the longest async one, 6, decides: main 4 takes 8, async does 2 meanwhile + 4.
        // The compressor's 2 end at 8.
        let slots = slots_with(&[2.0, 6.0, 4.0]);
        assert!((tree_time_ms(&compiled, &slots) - 12.0).abs() < 1e-5);
        assert!(close(compiled.schedule_from_slots(&slots).exposed_wait_ms, 4.0));
        assert!((compiled.schedule_from_slots(&slots).total_ms - 12.0).abs() < 1e-6);
        assert_eq!(tree_time_ms(&compiled, &slots_with(&[0.0, 0.0, 4.0])), 4.0, "only one branch has work");
    }

    #[test]
    fn contained_windows_nest() {
        // V4.1's mHC coefficient branch runs beside the whole attention, which has its own window; both end in the same run of waits.
        let recording = record(|input, weight| {
            let (coefficients, coefficient) = dsl::start_async(AsyncStream::contended("mhc", &CONTENTION), || projection("coefficients", input, weight));
            let before = projection("before", input, weight);
            let (side, compressed) = dsl::start_async(AsyncStream::contended("compressor", &CONTENTION), || projection("compressor", input, weight));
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
        // Inner: async 2 takes 8, main 4 too; plus before 1 = 9. Outer: async 3 takes 12, main does 6 meanwhile + 3.
        assert!((time_ms(&[3.0, 1.0, 2.0, 4.0]) - 15.0).abs() < 1e-6);
        // No work in the coefficient branch: only the inner contention is left.
        assert!((time_ms(&[0.0, 1.0, 2.0, 4.0]) - 9.0).abs() < 1e-6);
    }

    /// The second window starts before the first is waited for, and the first ends first: they cross.
    fn crossing_windows(left: AsyncStream) -> Recording {
        record(|input, weight| {
            let (first, a) = dsl::start_async(left, || projection("first", input, weight));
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
        let message = invalid_program_error(&crossing_windows(AsyncStream::contended("left", &CONTENTION)), &backend_defaults());
        assert!(message.contains("stream left") && message.contains("first") && message.contains("crosses"), "{message}");
        let recording = crossing_windows(AsyncStream::new("left"));
        let compiled = compile(&recording, &backend_defaults()).unwrap();
        // first 4; compute 1; second from 1 to 7; compute 1 to 2; wait for first until 4; compute 1 to 5; wait for second until 7.
        let slots = slots_with(&[4.0, 1.0, 6.0, 1.0, 1.0]);
        let schedule = compiled.schedule_from_slots(&slots);
        assert!(close(schedule.total_ms, 7.0) && close(schedule.exposed_wait_ms, 2.0 + 2.0), "{schedule:?}");
        // One tree cannot give this; the total comes from the DAG.
        assert_eq!(tree_time_ms(&compiled, &slots), 7.0);
        assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| compiled.manifest())).is_err());
    }

    #[test]
    fn identical_layers_share_block_trees() {
        // Each layer starts its own communication, then awaits the previous one: adjacent windows cross and are cut in every layer.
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
        assert_eq!((dag.blocks().len(), dag.tree_count()), (8 + 8, 2), "one tree for compute, one for communication");
    }
}
