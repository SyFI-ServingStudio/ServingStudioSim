//! Ops made of other ops: [`fastest`] (price several candidates, take the fastest) and [`repeat`] (run the same region n times in a row).
//!
//! Both take a region of ordinary op calls, record it, then [`dsl::take_calls`] turns those calls into one call in the recording. So:
//! - a region cannot use `dsl::when` / `dsl::on_batch` / `dsl::per_rank` / `dsl::start_async` (recording panics): the whole composite is
//!   evaluated on one batch under one predicate, so these go outside it;
//! - the composite has no kernel of its own, so an entry for its call name in the deployment's [`BackendDefaults`] is refused. The ops
//!   inside are looked up by their own call name, then by kind and dtype.

use std::cell::OnceCell;
use std::ops::Range;

use kernel::{BackendDefaults, BuildError, CostNode, CostTreeBuilder, CoverageFlags, Evaluator, LeafMetrics, PerfApiBridge, SlotInput};
use language::batch::{BatchPredicate, IterationBatch};
use language::dsl::{self, Approximation, RecordedCall, Tensor};
use language::workspace::{Workspace, WorkspaceQuery};
use crate::{BuiltOp, OpDescription, OpLaunches};

/// Tensors the composite reads from outside (not what it produced itself, nor a part or some rows of that) and tensors it writes.
fn external_access<'a>(calls: impl Iterator<Item = &'a RecordedCall>) -> (Vec<Tensor>, Vec<Tensor>) {
    let (mut reads, mut writes): (Vec<Tensor>, Vec<Tensor>) = (Vec::new(), Vec::new());
    for call in calls {
        for &read in &call.reads {
            if !writes.contains(&read) && !writes.contains(&dsl::storage_of(read)) && !reads.contains(&read) {
                reads.push(read);
            }
        }
        for &write in &call.writes {
            if !writes.contains(&write) {
                writes.push(write);
            }
        }
    }
    (reads, writes)
}

fn approximations_of(ops: &[RecordedCall]) -> Vec<(String, Approximation)> {
    ops.iter().flat_map(|op| op.approximations.clone()).collect()
}

/// An op inside a composite, and which of the composite's slots are its own.
struct InnerOp {
    op: Box<dyn BuiltOp>,
    slots: Range<usize>,
}

/// Backends set for the composite's own name would be ignored.
fn refuse_backends_of_group(name: &str, call_name: &str, backend_defaults: &BackendDefaults) -> Result<(), BuildError> {
    if backend_defaults.call_names().any(|entry| entry == call_name) {
        return Err(BuildError::InvalidProgram { program: name.to_string(), reason: format!("backends are set for the call {call_name}, which only groups other ops: set them by kernel kind, or give a candidate its own table") });
    }
    Ok(())
}

/// The built ops, in order; slot names are `{composite slot name}.{op name}`. `counting` has the slots of the ops before them: an op's
/// slot count is known only after its slots are created, so they are created on this temporary builder. An op inside takes the backends of
/// its own name, like a call of that name outside.
fn build_ops(name: &str, call_name: &str, ops: &[RecordedCall], backend_defaults: &BackendDefaults, bridge: &PerfApiBridge, counting: &mut CostTreeBuilder) -> Result<Vec<InnerOp>, BuildError> {
    refuse_backends_of_group(name, call_name, backend_defaults)?;
    ops.iter()
        .filter_map(|op| op.op_description.as_ref().map(|description| {
            let built = description.build(format!("{name}.{}", op.name), &op.name, backend_defaults, bridge)?;
            let first_slot = counting.n_slots();
            built.compile(counting);
            Ok(InnerOp { op: built, slots: first_slot..counting.n_slots() })
        }))
        .collect()
}

/// The op that has the composite's slot number `slot`, and that slot's number within the op.
fn op_of_slot<'a>(ops: impl IntoIterator<Item = &'a InnerOp>, slot: usize) -> (&'a dyn BuiltOp, usize) {
    let inner = ops.into_iter().find(|inner| inner.slots.contains(&slot)).expect("every slot of a composite belongs to one of its ops");
    (&*inner.op, slot - inner.slots.start)
}

fn fold_keys(ops: &[RecordedCall]) -> Vec<String> {
    ops.iter().filter_map(|op| op.op_description.as_ref().map(|description| format!("{} {}", op.name, description.fold_key()))).collect()
}

/// [`fastest`] adds slot times directly, so an op's subtree can only be a sum of leaves.
fn assert_in_series(node: &CostNode) {
    match node {
        CostNode::Leaf(_) => {}
        CostNode::Sum(children) => children.iter().for_each(assert_in_series),
        CostNode::Labeled { child, .. } => assert_in_series(child),
        CostNode::Scale { .. } | CostNode::Max { .. } | CostNode::Parallel { .. } => panic!("a fastest candidate can only be slots added in series"),
    }
}

// ───────────────────────── fastest ─────────────────────────

/// One candidate of [`fastest`].
pub struct Candidate<'a> {
    region: Box<dyn FnOnce() -> Vec<Tensor> + 'a>,
    only_if: Option<BatchPredicate>,
    backends: Option<BackendDefaults>,
}

impl<'a> Candidate<'a> {
    /// The ops in the region are this candidate, and it returns their outputs; all candidates must agree on output count and shapes.
    pub fn new(region: impl FnOnce() -> Vec<Tensor> + 'a) -> Self {
        Candidate { region: Box::new(region), only_if: None, backends: None }
    }
    /// Competes only in iterations where the predicate holds (e.g. a fused kernel considered only from some row count up).
    pub fn only_if(mut self, predicate: BatchPredicate) -> Self {
        self.only_if = Some(predicate);
        self
    }
    /// This candidate's own backend table, replacing the deployment's: for candidates on different backends of one L1 kind and dtype.
    pub fn with_backends(mut self, backends: BackendDefaults) -> Self {
        self.backends = Some(backends);
        self
    }
}

/// Candidates for the same result: each iteration prices all, keeps the fastest and writes zero for the rest (slots and Inputs are kept).
///
/// A candidate's time is the sum of its slots (so it cannot contain [`repeat`]). Rules:
/// - one with missing coverage (some slot is NO_COVERAGE) cannot win; when all miss, the first is kept and its missing rows are reported;
/// - on a tie the earlier one is kept.
///
/// Returns the first candidate's outputs, standing for the result of whichever candidate the iteration took.
pub fn fastest(name: &str, candidates: Vec<Candidate<'_>>) -> Vec<Tensor> {
    assert!(candidates.len() >= 2, "{name}: fastest needs at least two candidates");
    let mut chosen_outputs: Option<Vec<Tensor>> = None;
    let mut collected = Vec::new();
    for candidate in candidates {
        let (outputs, ops) = dsl::take_calls(name, candidate.region);
        assert!(!ops.is_empty(), "{name}: a candidate has no op");
        match &chosen_outputs {
            None => chosen_outputs = Some(outputs),
            Some(expected) => {
                let kinds = |tensors: &[Tensor]| tensors.iter().map(|tensor| (tensor.shape(), tensor.dtype())).collect::<Vec<_>>();
                assert_eq!(kinds(expected), kinds(&outputs), "{name}: candidates have different output shapes or dtypes");
            }
        }
        collected.push(CollectedCandidate { ops, only_if: candidate.only_if, backends: candidate.backends });
    }
    // Only one candidate runs: what one writes does not serve another's read.
    let (mut reads, mut writes): (Vec<Tensor>, Vec<Tensor>) = (Vec::new(), Vec::new());
    for candidate in &collected {
        let (own_reads, own_writes) = external_access(candidate.ops.iter());
        own_reads.into_iter().for_each(|read| if !reads.contains(&read) { reads.push(read) });
        own_writes.into_iter().for_each(|write| if !writes.contains(&write) { writes.push(write) });
    }
    let approximations = collected.iter().flat_map(|candidate| approximations_of(&candidate.ops)).collect();
    dsl::record_op(name, Box::new(FastestOpDescription { candidates: collected }), reads, vec![], writes);
    dsl::inherit_approximations(approximations);
    chosen_outputs.expect("at least two candidates")
}

struct CollectedCandidate {
    ops: Vec<RecordedCall>,
    only_if: Option<BatchPredicate>,
    backends: Option<BackendDefaults>,
}

struct FastestOpDescription {
    candidates: Vec<CollectedCandidate>,
}

impl OpDescription for FastestOpDescription {
    fn fold_key(&self) -> String {
        let candidates: Vec<String> = self.candidates.iter()
            .map(|candidate| format!("{:?} only_if={:?} backends={:?}", fold_keys(&candidate.ops), candidate.only_if, candidate.backends))
            .collect();
        format!("fastest {candidates:?}")
    }
    fn approximation(&self) -> Option<Approximation> {
        // Two paths under opposite predicates: the predicate is the engine's rule, nothing is chosen by price.
        if let [first, second] = &self.candidates[..] {
            if first.only_if.is_some() && first.only_if == second.only_if.as_ref().map(BatchPredicate::negated) {
                return None;
            }
        }
        Some(Approximation::Undefined("keeps whichever path is priced fastest; the condition on which the engine switches is not recorded"))
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        // A candidate with its own table does not look at the deployment's.
        refuse_backends_of_group(&name, call_name, backend_defaults)?;
        let mut counting = CostTreeBuilder::new();
        let candidates = self.candidates.iter()
            .map(|candidate| {
                let first_slot = counting.n_slots();
                let ops = build_ops(&name, call_name, &candidate.ops, candidate.backends.as_ref().unwrap_or(backend_defaults), bridge, &mut counting)?;
                Ok(BuiltCandidate { ops, only_if: candidate.only_if.clone(), slots: first_slot..counting.n_slots() })
            })
            .collect::<Result<Vec<_>, BuildError>>()?;
        let slot_count = counting.n_slots();
        assert!(slot_count <= MAX_FASTEST_SLOTS, "{name}: fastest has {slot_count} slots, more than {MAX_FASTEST_SLOTS}");
        Ok(Box::new(BuiltFastestOp { candidates, slot_count }))
    }
}

/// Evaluation writes every candidate into a stack buffer before comparing, to avoid allocating per iteration.
const MAX_FASTEST_SLOTS: usize = 16;

struct BuiltCandidate {
    ops: Vec<InnerOp>,
    only_if: Option<BatchPredicate>,
    /// Range within this composite's slots.
    slots: Range<usize>,
}

impl BuiltCandidate {
    fn competes(&self, batch: &IterationBatch) -> bool {
        self.only_if.as_ref().is_none_or(|predicate| predicate.is_met(batch))
    }
}

struct BuiltFastestOp {
    candidates: Vec<BuiltCandidate>,
    slot_count: usize,
}

/// Whether a candidate (missing coverage, time) beats the current best.
fn beats(candidate: (bool, f32), best: (bool, f32)) -> bool {
    !candidate.0 && (best.0 || candidate.1 < best.1)
}

fn missing_and_time(slots: &[LeafMetrics]) -> (bool, f32) {
    (slots.iter().any(|slot| slot.coverage.contains(CoverageFlags::NO_COVERAGE)), slots.iter().map(|slot| slot.m.time_ms).sum())
}

impl BuiltFastestOp {
    /// The competing candidates but the fastest, by `slots` in which every candidate has already chosen inside itself.
    fn losers<'a>(&'a self, batch: &'a IterationBatch, slots: &[LeafMetrics]) -> impl Iterator<Item = &'a BuiltCandidate> {
        let mut best: Option<(usize, (bool, f32))> = None;
        for (index, candidate) in self.candidates.iter().enumerate().filter(|(_, candidate)| candidate.competes(batch)) {
            let price = missing_and_time(&slots[candidate.slots.clone()]);
            if best.is_none_or(|(_, best_price)| beats(price, best_price)) {
                best = Some((index, price));
            }
        }
        let (winner, _) = best.expect("fastest: no candidate's condition holds in this iteration");
        self.candidates.iter().enumerate().filter(move |(index, candidate)| *index != winner && candidate.competes(batch)).map(|(_, candidate)| candidate)
    }

    fn inputs(&self, batch: &IterationBatch) -> Vec<SlotInput> {
        let (mut slots, mut inputs) = ([LeafMetrics::ZERO; MAX_FASTEST_SLOTS], Vec::new());
        let mut recorder = Evaluator::with_inputs(&mut slots, &mut inputs);
        self.candidates.iter().flat_map(|candidate| &candidate.ops).for_each(|inner| inner.op.eval(batch, false, &mut recorder));
        inputs
    }
}

impl BuiltOp for BuiltFastestOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        let children: Vec<CostNode> = self.candidates.iter().flat_map(|candidate| &candidate.ops).map(|inner| inner.op.compile(builder)).collect();
        children.iter().for_each(assert_in_series);
        CostNode::Sum(children)
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let mut slots = [LeafMetrics::ZERO; MAX_FASTEST_SLOTS];
        if active {
            for candidate in self.candidates.iter().filter(|candidate| candidate.competes(batch)) {
                let mut own_evaluator = Evaluator::new(&mut slots[candidate.slots.clone()]);
                candidate.ops.iter().for_each(|inner| inner.op.eval(batch, true, &mut own_evaluator));
            }
            // The candidates' own evals have already chosen inside themselves.
            for loser in self.losers(batch, &slots[..self.slot_count]) {
                slots[loser.slots.clone()].fill(LeafMetrics::ZERO);
            }
        }
        // Inputs are built only when recording, all slots at once.
        let inputs = OnceCell::new();
        for (index, metrics) in slots[..self.slot_count].iter().enumerate() {
            evaluator.push(*metrics, || inputs.get_or_init(|| self.inputs(batch))[index].clone());
        }
    }
    fn keep_chosen(&self, batch: &IterationBatch, slots: &mut [LeafMetrics], lost: &mut [bool]) {
        let competing = self.candidates.iter().filter(|candidate| candidate.competes(batch));
        competing.flat_map(|candidate| &candidate.ops).for_each(|inner| inner.op.keep_chosen(batch, &mut slots[inner.slots.clone()], &mut lost[inner.slots.clone()]));
        for loser in self.losers(batch, slots) {
            slots[loser.slots.clone()].fill(LeafMetrics::ZERO);
            lost[loser.slots.clone()].fill(true);
        }
    }
    fn mark_uncertain_choice(&self, batch: &IterationBatch, by_rule: &[bool], uncertain: &mut [bool]) {
        let competing: Vec<_> = self.candidates.iter().filter(|candidate| candidate.competes(batch)).collect();
        for inner in competing.iter().flat_map(|candidate| &candidate.ops) {
            inner.op.mark_uncertain_choice(batch, &by_rule[inner.slots.clone()], &mut uncertain[inner.slots.clone()]);
        }
        if competing.len() > 1 && competing.iter().any(|candidate| by_rule[candidate.slots.clone()].contains(&true)) {
            competing.iter().for_each(|candidate| uncertain[candidate.slots.clone()].fill(true));
        }
    }
    /// Which of several competing candidates runs depends on their prices, which are not known here: all of them count as launching until
    /// [`Self::keep_chosen`].
    fn launches_slot(&self, batch: &IterationBatch, slot: usize) -> bool {
        let candidate = self.candidates.iter().find(|candidate| candidate.slots.contains(&slot)).expect("every slot belongs to a candidate");
        let (op, own_slot) = op_of_slot(&candidate.ops, slot);
        candidate.competes(batch) && op.launches_slot(batch, own_slot)
    }
    fn slot_launches(&self, batch: &IterationBatch, slot: usize) -> Option<OpLaunches> {
        let (op, own_slot) = op_of_slot(self.candidates.iter().flat_map(|candidate| &candidate.ops), slot);
        op.slot_launches(batch, own_slot)
    }
    fn workspace(&self, query: &WorkspaceQuery) -> Option<Vec<Workspace>> {
        let (op, own_slot) = op_of_slot(self.candidates.iter().flat_map(|candidate| &candidate.ops), query.slot);
        op.workspace(&WorkspaceQuery { slot: own_slot, ..*query })
    }
}

// ───────────────────────── repeat ─────────────────────────

/// Runs the region's ops count times in a row with the same config and Input: slots are created once and compiled as `Scale{count}`.
///
/// For identical launch sequences outside layers. Target layers use `dsl::in_layer` (a compile option decides folding), but layers inside
/// one `dsl::per_rank` region that spans several (a rank's whole graph, a draft model) cannot, so they use this. Returns the last output.
pub fn repeat<Output>(name: &str, count: u32, region: impl FnOnce() -> Output) -> Output {
    assert!(count > 0, "{name}: repeat needs a count of at least 1");
    let (output, ops) = dsl::take_calls(name, region);
    let (reads, writes) = external_access(ops.iter());
    let approximations = approximations_of(&ops);
    dsl::record_op(name, Box::new(RepeatOpDescription { count, ops }), reads, vec![], writes);
    dsl::inherit_approximations(approximations);
    output
}

struct RepeatOpDescription {
    count: u32,
    ops: Vec<RecordedCall>,
}

impl OpDescription for RepeatOpDescription {
    fn fold_key(&self) -> String {
        format!("repeat {} {:?}", self.count, fold_keys(&self.ops))
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        Ok(Box::new(BuiltRepeatOp { count: self.count, ops: build_ops(&name, call_name, &self.ops, backend_defaults, bridge, &mut CostTreeBuilder::new())? }))
    }
}

struct BuiltRepeatOp {
    count: u32,
    ops: Vec<InnerOp>,
}

impl BuiltOp for BuiltRepeatOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        let children = self.ops.iter().map(|inner| inner.op.compile(builder)).collect();
        CostNode::Scale { n: self.count, child: Box::new(CostNode::Sum(children)) }
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        self.ops.iter().for_each(|inner| inner.op.eval(batch, active, evaluator));
    }
    fn keep_chosen(&self, batch: &IterationBatch, slots: &mut [LeafMetrics], lost: &mut [bool]) {
        self.ops.iter().for_each(|inner| inner.op.keep_chosen(batch, &mut slots[inner.slots.clone()], &mut lost[inner.slots.clone()]));
    }
    fn mark_uncertain_choice(&self, batch: &IterationBatch, by_rule: &[bool], uncertain: &mut [bool]) {
        self.ops.iter().for_each(|inner| inner.op.mark_uncertain_choice(batch, &by_rule[inner.slots.clone()], &mut uncertain[inner.slots.clone()]));
    }
    fn launches_slot(&self, batch: &IterationBatch, slot: usize) -> bool {
        let (op, own_slot) = op_of_slot(&self.ops, slot);
        op.launches_slot(batch, own_slot)
    }
    fn slot_launches(&self, batch: &IterationBatch, slot: usize) -> Option<OpLaunches> {
        let (op, own_slot) = op_of_slot(&self.ops, slot);
        op.slot_launches(batch, own_slot)
    }
    fn workspace(&self, query: &WorkspaceQuery) -> Option<Vec<Workspace>> {
        let (op, own_slot) = op_of_slot(&self.ops, query.slot);
        op.workspace(&WorkspaceQuery { slot: own_slot, ..*query })
    }
}

#[cfg(test)]
mod tests {
    use super::{beats, repeat, BuiltCandidate, BuiltFastestOp, InnerOp};
    use kernel::bridge::DType;
    use kernel::kernels::ElementwiseKernelInput;
    use kernel::{CostNode, CostTreeBuilder, CoverageFlags, Evaluator, LeafMetrics};
    use language::batch::{IterationBatch, RowCountSource};
    use crate::BuiltOp;
    use language::dsl::{self, Extent};

    /// Reading a part of a tensor written inside is not an outside read; reading a part of one never written inside still is.
    #[test]
    fn a_part_of_what_the_composite_wrote_is_not_read_from_outside() {
        let recording = dsl::record("NVIDIA B200", || {
            dsl::begin_program("forward".into());
            let row = vec![Extent::BatchRows(RowCountSource::Tokens), Extent::Fixed(8.into())];
            let outside = dsl::input_port("outside", row.clone(), DType::Bf16, false);
            dsl::define_parts(outside, &[("left", 4.into()), ("right", 4.into())]);
            repeat("twice", 2, || {
                let made = dsl::omitted_writer("made", &[dsl::part(outside, "left")], row, DType::Bf16, "test");
                dsl::define_parts(made, &[("left", 4.into()), ("right", 4.into())]);
                dsl::omitted_launch("read", &[dsl::part(made, "right"), dsl::part(outside, "right")], "test");
            });
            dsl::end_program();
        });
        let reads: Vec<&str> = recording.calls[0].reads.iter().map(|&read| recording.tensor_info(read).name.as_str()).collect();
        assert_eq!(reads, ["outside.left", "outside.right"]);
    }

    /// A candidate with missing coverage cannot win with 0 ms; a tie keeps the earlier one; a later one beats one without coverage.
    #[test]
    fn missing_candidates_never_win_and_ties_keep_the_first() {
        assert!(beats((false, 1.0), (false, 2.0)));
        assert!(!beats((false, 2.0), (false, 2.0)));
        assert!(!beats((true, 0.0), (false, 2.0)));
        assert!(!beats((true, 0.0), (true, 1.0)));
        assert!(beats((false, 9.0), (true, 0.0)));
    }

    /// One slot with a fixed price; `None` has no coverage.
    struct Priced(Option<f32>);

    impl Priced {
        fn price(&self) -> LeafMetrics {
            let mut metrics = LeafMetrics::ZERO;
            match self.0 {
                Some(time_ms) => metrics.m.time_ms = time_ms,
                None => metrics.coverage = CoverageFlags::NO_COVERAGE,
            }
            metrics
        }
    }

    impl BuiltOp for Priced {
        fn compile(&self, _builder: &mut CostTreeBuilder) -> CostNode {
            unreachable!("only priced")
        }
        fn eval(&self, _batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
            evaluator.push(if active { self.price() } else { LeafMetrics::ZERO }, || ElementwiseKernelInput { num_tokens: 1 }.into());
        }
    }

    fn fastest_of(candidates: Vec<(Box<dyn BuiltOp>, usize)>) -> (Box<dyn BuiltOp>, usize) {
        let mut slot_count = 0;
        let candidates = candidates.into_iter().map(|(op, slots)| {
            let own = slot_count..slot_count + slots;
            slot_count = own.end;
            BuiltCandidate { ops: vec![InnerOp { op, slots: own.clone() }], only_if: None, slots: own }
        }).collect();
        (Box::new(BuiltFastestOp { candidates, slot_count }), slot_count)
    }

    /// A `fastest` inside another chooses once, whether the op evaluates or the slots are priced one by one and then sifted.
    #[test]
    fn a_nested_choice_is_made_once() {
        let priced = |price| (Box::new(Priced(price)) as Box<dyn BuiltOp>, 1);
        let batch = IterationBatch::default();
        for (prices, winner) in [
            ([Some(3.0), Some(1.0), Some(2.0)], 1),
            ([Some(3.0), Some(4.0), Some(2.0)], 2),
            ([None, None, Some(2.0)], 2),
            ([None, None, None], 0),
            // A measured zero is a price, not a loser.
            ([Some(0.0), Some(1.0), Some(2.0)], 0),
        ] {
            let [first, second, third] = prices;
            let (nested, slot_count) = fastest_of(vec![fastest_of(vec![priced(first), priced(second)]), priced(third)]);
            let mut evaluated = vec![LeafMetrics::ZERO; slot_count];
            nested.eval(&batch, true, &mut Evaluator::new(&mut evaluated));
            let mut sifted: Vec<LeafMetrics> = prices.map(|price| Priced(price).price()).to_vec();
            let mut lost = vec![false; slot_count];
            nested.keep_chosen(&batch, &mut sifted, &mut lost);
            assert_eq!(lost, [0, 1, 2].map(|slot| slot != winner), "{prices:?}");
            for slots in [evaluated, sifted] {
                let kept: Vec<Option<f32>> = slots.iter().map(|slot| (!slot.coverage.contains(CoverageFlags::NO_COVERAGE)).then_some(slot.m.time_ms)).collect();
                let expected = [0, 1, 2].map(|slot| if slot == winner { prices[slot] } else { Some(0.0) });
                assert_eq!(kept, expected, "{prices:?}");
            }
        }
    }

    /// A slot whose price only the simulation knows makes every choice it takes part in uncertain, whatever its own size: two such slots
    /// can turn a choice that neither turns alone. A competition without one stands.
    #[test]
    fn a_rule_priced_slot_makes_its_competition_uncertain() {
        let priced = || (Box::new(Priced(Some(1.0))) as Box<dyn BuiltOp>, 1);
        let (nested, slot_count) = fastest_of(vec![fastest_of(vec![priced(), priced()]), priced()]);
        let (single, _) = fastest_of(vec![priced()]);
        let marked = |op: &dyn BuiltOp, by_rule: &[bool]| {
            let mut uncertain = vec![false; by_rule.len()];
            op.mark_uncertain_choice(&IterationBatch::default(), by_rule, &mut uncertain);
            uncertain
        };
        assert_eq!(slot_count, 3);
        assert_eq!(marked(nested.as_ref(), &[false; 3]), [false; 3]);
        assert_eq!(marked(nested.as_ref(), &[true, false, false]), [true; 3]);
        assert_eq!(marked(nested.as_ref(), &[false, false, true]), [true; 3]);
        assert_eq!(marked(single.as_ref(), &[true]), [false]);
    }
}
