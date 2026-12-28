//! 由别的 op 组成的 op：[`fastest`]（几条路都查价，取最快的一条）和 [`repeat`]（同一段连续跑 n 次）。
//!
//! 两者都接受写着普通 op 调用的 region。region 里的调用先照常录制，再由 [`dsl::take_calls`] 取走，合成录制里的一次调用。所以：
//! - region 里不能写 `dsl::when` / `dsl::on_batch` / `dsl::per_rank` / `dsl::start_async`（录制时 panic）：整个组合在一份批次、
//!   一个谓词下求值，这些写在组合外面；
//! - 部署的 [`BackendDefaults`] 里按调用名的条目只认组合的名字，里面的 op 按 kind / dtype 取。

use std::cell::OnceCell;

use crate::timing::{BackendDefaults, BuildError, CostNode, CostTreeBuilder, CoverageFlags, Evaluator, LeafMetrics, PerfApiBridge, SlotInput};
use crate::unison::batch::{BatchPredicate, IterationBatch};
use crate::unison::dsl::{self, Approximation, RecordedCall, Tensor};
use crate::unison::op::{BuiltOp, OpDescription};

/// 组合对外读的张量（里面自己产生的不算，读它的一段或一部分行也不算）和写的张量。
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

/// 建好的一串 op：slot 名是 `{组合的 slot 名}.{op 名}`。
fn build_ops(name: &str, ops: &[RecordedCall], backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Vec<Box<dyn BuiltOp>>, BuildError> {
    ops.iter()
        .filter_map(|op| op.op_description.as_ref().map(|description| description.build(format!("{name}.{}", op.name), &op.name, backend_defaults, bridge)))
        .collect()
}

fn fold_keys(ops: &[RecordedCall]) -> Vec<String> {
    ops.iter().filter_map(|op| op.op_description.as_ref().map(|description| format!("{} {}", op.name, description.fold_key()))).collect()
}

/// 一个 op 铸了几个 slot。[`fastest`] 把 slot 的时间直接相加，所以 op 的子树只能是 leaf 的和。
fn slot_count(node: &CostNode) -> usize {
    match node {
        CostNode::Leaf(_) => 1,
        CostNode::Sum(children) => children.iter().map(slot_count).sum(),
        CostNode::Labeled { child, .. } => slot_count(child),
        CostNode::Scale { .. } | CostNode::Max { .. } | CostNode::Parallel { .. } => panic!("fastest 的一条路只能是串行相加的 slot"),
    }
}

// ───────────────────────── fastest ─────────────────────────

/// [`fastest`] 的一条路。
pub struct Candidate<'a> {
    region: Box<dyn FnOnce() -> Vec<Tensor> + 'a>,
    only_if: Option<BatchPredicate>,
    backends: Option<BackendDefaults>,
}

impl<'a> Candidate<'a> {
    /// region 里的 op 就是这条路，返回这条路的输出；各条路的输出个数和 shape 必须相同。
    pub fn new(region: impl FnOnce() -> Vec<Tensor> + 'a) -> Self {
        Candidate { region: Box::new(region), only_if: None, backends: None }
    }
    /// 只在谓词成立的迭代里参加比较（例如行数到了某个门槛才考虑融合 kernel）。
    pub fn only_if(mut self, predicate: BatchPredicate) -> Self {
        self.only_if = Some(predicate);
        self
    }
    /// 这条路自己的 backend 表，整个代替部署的表：两条路用同一个 L1 kind、同一个 dtype 的不同 backend 时用。
    pub fn with_backends(mut self, backends: BackendDefaults) -> Self {
        self.backends = Some(backends);
        self
    }
}

/// 几条路算同一个结果，每迭代各查一次价，留最快的，其余写零（slot 都铸出，Input 照常记录）。
///
/// 一条路的时间是它全部 slot 的时间之和（所以里面不能有 [`repeat`]）。规则：
/// - 缺覆盖（有 slot 是 NO_COVERAGE）的路不能赢；都缺时留第一条，缺行照常报出；
/// - 一样快时留写在前面的。
///
/// 返回第一条路的输出，代表这一迭代走的那条路的结果。
pub fn fastest(name: &str, candidates: Vec<Candidate<'_>>) -> Vec<Tensor> {
    assert!(candidates.len() >= 2, "{name}: fastest 至少两条路");
    let mut chosen_outputs: Option<Vec<Tensor>> = None;
    let mut collected = Vec::new();
    for candidate in candidates {
        let (outputs, ops) = dsl::take_calls(name, candidate.region);
        assert!(!ops.is_empty(), "{name}: 有一条路没有 op");
        match &chosen_outputs {
            None => chosen_outputs = Some(outputs),
            Some(expected) => {
                let shapes = |tensors: &[Tensor]| tensors.iter().map(|tensor| tensor.shape()).collect::<Vec<_>>();
                assert_eq!(shapes(expected), shapes(&outputs), "{name}: 各条路的输出 shape 不同");
            }
        }
        collected.push(CollectedCandidate { ops, only_if: candidate.only_if, backends: candidate.backends });
    }
    let (reads, writes) = external_access(collected.iter().flat_map(|candidate| &candidate.ops));
    let approximations = collected.iter().flat_map(|candidate| approximations_of(&candidate.ops)).collect();
    dsl::record_op(name, Box::new(FastestOpDescription { candidates: collected }), reads, vec![], writes);
    dsl::inherit_approximations(approximations);
    chosen_outputs.expect("至少两条路")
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
    fn build(&self, name: String, _call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        // 每条路的 slot 数要等铸 slot 才知道；铸在一个临时的 builder 上数。
        let mut counting = CostTreeBuilder::new();
        let mut first_slot = 0;
        let candidates = self.candidates.iter()
            .map(|candidate| {
                let ops = build_ops(&name, &candidate.ops, candidate.backends.as_ref().unwrap_or(backend_defaults), bridge)?;
                let slots = ops.iter().map(|op| slot_count(&op.compile(&mut counting))).sum::<usize>();
                let built = BuiltCandidate { ops, only_if: candidate.only_if.clone(), slots: first_slot..first_slot + slots };
                first_slot += slots;
                Ok(built)
            })
            .collect::<Result<Vec<_>, BuildError>>()?;
        assert!(first_slot <= MAX_FASTEST_SLOTS, "{name}: fastest 的 {first_slot} 个 slot 超过 {MAX_FASTEST_SLOTS}");
        Ok(Box::new(BuiltFastestOp { candidates, slot_count: first_slot }))
    }
}

/// 求值时先把各条路写进栈上的缓冲再比较，不在每次迭代里分配。
const MAX_FASTEST_SLOTS: usize = 16;

struct BuiltCandidate {
    ops: Vec<Box<dyn BuiltOp>>,
    only_if: Option<BatchPredicate>,
    /// 在这个组合的 slot 里的区间。
    slots: std::ops::Range<usize>,
}

struct BuiltFastestOp {
    candidates: Vec<BuiltCandidate>,
    slot_count: usize,
}

/// 候选 (缺覆盖, 时间) 能不能赢过现在的最好。
fn beats(candidate: (bool, f32), best: (bool, f32)) -> bool {
    !candidate.0 && (best.0 || candidate.1 < best.1)
}

fn missing_and_time(slots: &[LeafMetrics]) -> (bool, f32) {
    (slots.iter().any(|slot| slot.coverage.contains(CoverageFlags::NO_COVERAGE)), slots.iter().map(|slot| slot.m.time_ms).sum())
}

impl BuiltFastestOp {
    fn inputs(&self, batch: &IterationBatch) -> Vec<SlotInput> {
        let (mut slots, mut inputs) = ([LeafMetrics::ZERO; MAX_FASTEST_SLOTS], Vec::new());
        let mut recorder = Evaluator::with_inputs(&mut slots, &mut inputs);
        self.candidates.iter().flat_map(|candidate| &candidate.ops).for_each(|op| op.eval(batch, false, &mut recorder));
        inputs
    }
}

impl BuiltOp for BuiltFastestOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        CostNode::Sum(self.candidates.iter().flat_map(|candidate| &candidate.ops).map(|op| op.compile(builder)).collect())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let mut slots = [LeafMetrics::ZERO; MAX_FASTEST_SLOTS];
        if active {
            let mut best: Option<(usize, (bool, f32))> = None;
            for (index, candidate) in self.candidates.iter().enumerate() {
                if candidate.only_if.as_ref().is_some_and(|predicate| !predicate.is_met(batch)) {
                    continue;
                }
                let own_slots = &mut slots[candidate.slots.clone()];
                let mut own_evaluator = Evaluator::new(own_slots);
                candidate.ops.iter().for_each(|op| op.eval(batch, true, &mut own_evaluator));
                let price = missing_and_time(own_slots);
                match best {
                    Some((loser, best_price)) if beats(price, best_price) => {
                        slots[self.candidates[loser].slots.clone()].fill(LeafMetrics::ZERO);
                        best = Some((index, price));
                    }
                    Some(_) => slots[candidate.slots.clone()].fill(LeafMetrics::ZERO),
                    None => best = Some((index, price)),
                }
            }
            assert!(best.is_some(), "fastest 这一迭代没有一条路的条件成立");
        }
        // Input 只在记录时才构造，全部 slot 一起构造一次。
        let inputs = OnceCell::new();
        for (index, metrics) in slots[..self.slot_count].iter().enumerate() {
            evaluator.push(*metrics, || inputs.get_or_init(|| self.inputs(batch))[index].clone());
        }
    }
}

// ───────────────────────── repeat ─────────────────────────

/// region 里的 op 连续跑 count 次，每次的 config 和 Input 都相同：slot 只铸一份，编成 `Scale{count}`。
///
/// 层外用它表达相同的 launch 序列。target 的层用 `dsl::in_layer`（折叠由编译选项决定）；一个 `dsl::per_rank` 区域要盖住
/// 好几层时（一个 rank 的整张图、整个 draft 模型）层不能写成 `in_layer`，就用它。返回最后一次的输出。
pub fn repeat<Output>(name: &str, count: u32, region: impl FnOnce() -> Output) -> Output {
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
    fn build(&self, name: String, _call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        Ok(Box::new(BuiltRepeatOp { count: self.count, ops: build_ops(&name, &self.ops, backend_defaults, bridge)? }))
    }
}

struct BuiltRepeatOp {
    count: u32,
    ops: Vec<Box<dyn BuiltOp>>,
}

impl BuiltOp for BuiltRepeatOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        let children = self.ops.iter().map(|op| op.compile(builder)).collect();
        CostNode::Scale { n: self.count, child: Box::new(CostNode::Sum(children)) }
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        self.ops.iter().for_each(|op| op.eval(batch, active, evaluator));
    }
}

#[cfg(test)]
mod tests {
    use super::{beats, repeat};
    use crate::timing::bridge::DType;
    use crate::unison::batch::RowCountSource;
    use crate::unison::dsl::{self, Extent};

    /// 读里面写出的张量的一段，不是读外面的；没在里面写过的那一段仍然是。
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

    /// 缺覆盖的路不能靠 0 ms 赢；一样快留前面的；前面的缺覆盖时后面的赢。
    #[test]
    fn missing_candidates_never_win_and_ties_keep_the_first() {
        assert!(beats((false, 1.0), (false, 2.0)));
        assert!(!beats((false, 2.0), (false, 2.0)));
        assert!(!beats((true, 0.0), (false, 2.0)));
        assert!(!beats((true, 0.0), (true, 1.0)));
        assert!(beats((false, 9.0), (true, 0.0)));
    }
}
