//! Compiles a recorded program into a DAG of blocks ([`cost_tree::BlockDag`]) and turns block times into each call's start and end.
//!
//! Timing (modeling decisions):
//! - A stream runs one thing at a time, in recording order. Async work starts no earlier than where it is started (communication begins
//!   only when compute on the GPU gets there, as FSDP2 starts its prefetch in the pre-forward hook), and after earlier work on its
//!   stream;
//! - a wait is for the handle's last call, not for the whole stream. Exposed wait = max(0, done − arrival). A handle without calls is not
//!   waited for;
//! - the ranks of `dsl::per_rank` start together; afterwards every stream takes the slowest rank;
//! - contention: while both sides of an async window (start → wait) have work, that stretch is divided by the stream's overlap, as
//!   `Parallel` in the cost tree does. A stream with overlap 1 (training communication) has no modeled contention (SMs, memory bandwidth,
//!   shared NVLink and PCIe), so the more it overlaps the more optimistic the time.
//!
//! A self-contained window compiles to a `Parallel` inside a block. That means: its start and wait are at the same per_rank level; it is
//! disjoint from, nested with or simultaneous to every other window (started and awaited together: one `Parallel` with several branches);
//! its stream has no backlog when it starts. Any other window is cut into blocks at its start and its wait: the async block waits for the
//! block at its start and the previous block of its stream, and the block after the wait for the previous compute block and the handle's
//! last block. A per_rank region with a cut copies each stream's frontier per rank and takes the union over the ranks on exit. An
//! inference program has no cuts: one block.
//!
//! Blocks have no contention between them, so a window with overlap below 1 must be self-contained, and the build fails if it crosses.
//! The one exception is a window that fails only for its backlog: the compute side is priced as a window without backlog (`Parallel`),
//! the async work also queues as a block, and the wait is for both. An empty window (its `dsl::when` fails) then has no contention and
//! only waits for the backlog.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use cost_tree::{BlockDag, BlockTimes, CostNode};

use crate::timing::LeafMetrics;
use crate::unison::dsl::{async_scope_of, AsyncStream, CallKind, Recording, Scope, DEFAULT_STREAM};

/// When one call runs (milliseconds from the start of the program).
#[derive(Clone, Debug, PartialEq)]
pub struct ScheduledCall {
    /// Index into `recording.calls`.
    pub call_index: usize,
    /// Index into [`ScheduleResult::streams`]; 0 is the default stream.
    pub stream_index: usize,
    pub start_ms: f64,
    pub end_ms: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct StreamSummary {
    pub name: String,
    /// Summed duration of the stream's calls (the largest rank of a per_rank region).
    pub busy_ms: f64,
    /// When its last call ends.
    pub end_ms: f64,
}

/// The times of every call and stream.
#[derive(Clone, Debug, PartialEq)]
pub struct ScheduleResult {
    /// The latest end over all streams.
    pub total_ms: f64,
    /// The first is the default (compute) stream.
    pub streams: Vec<StreamSummary>,
    /// Idle time of the default stream in waits (exposed communication; the largest rank of a per_rank region).
    pub exposed_wait_ms: f64,
    /// Every call in recording order, identities and waits included. A wait lasts its idle time plus what contention adds to the window
    /// it closes.
    pub calls: Vec<ScheduledCall>,
}

/// A program's DAG of blocks, and the steps from block times to each call's start and end.
pub struct ProgramBlocks {
    dag: BlockDag,
    steps: Vec<Step>,
    stream_names: Vec<String>,
}

/// One step of placing calls in time.
enum Step {
    /// A call that launches kernels (or an identity call) is node `node` of block `block`.
    Call { call_index: usize, stream_index: usize, block: usize, node: usize },
    Wait { call_index: usize, arrival: Arrival, handle_done: Option<Moment>, closes: Option<Moment> },
    Ranks(Vec<Vec<Step>>),
}

/// When the default stream reaches a wait.
enum Arrival {
    At(Moment),
    /// Right after the previous wait.
    AfterPreviousWait,
}

enum Moment {
    /// Node `node` of block `block` ends.
    NodeEnd { block: usize, node: usize },
    /// All these blocks have ended.
    BlocksEnd(Vec<usize>),
}

// ───── Program structure ─────

/// What happens in turn on one stream (within one rank).
enum Item {
    /// A call that launches kernels, or an identity call.
    Call(usize),
    Async { handle_id: usize, stream: AsyncStream, body: Vec<Item> },
    Wait { call_index: usize, handle_id: usize },
    Ranks { region_id: usize, ranks: Vec<Vec<Item>> },
}

fn parse(recording: &Recording, call_indices: &[usize], depth: usize) -> Vec<Item> {
    let mut items = Vec::new();
    let mut remaining = call_indices;
    while let Some(&call_index) = remaining.first() {
        let call = &recording.calls[call_index];
        let Some(scope) = call.scopes.get(depth) else {
            items.push(match call.kind {
                CallKind::Wait { handle_id } => Item::Wait { call_index, handle_id },
                CallKind::Op | CallKind::Identity => Item::Call(call_index),
            });
            remaining = &remaining[1..];
            continue;
        };
        let region_of = |index: &usize| recording.calls[*index].scopes.get(depth).map(region_id);
        let length = remaining.iter().take_while(|index| region_of(index) == Some(region_id(scope))).count();
        let (region, rest) = remaining.split_at(length);
        remaining = rest;
        items.push(match scope {
            Scope::Async { handle_id, stream } => Item::Async { handle_id: *handle_id, stream: *stream, body: parse(recording, region, depth + 1) },
            Scope::Rank { region_id, .. } => {
                let rank_of = |index: &usize| match recording.calls[*index].scopes[depth] {
                    Scope::Rank { rank_index, .. } => rank_index,
                    Scope::Async { .. } => unreachable!("one region holds only ranks"),
                };
                let ranks = region.chunk_by(|left, right| rank_of(left) == rank_of(right)).map(|rank| parse(recording, rank, depth + 1)).collect();
                Item::Ranks { region_id: *region_id, ranks }
            }
        });
    }
    items
}

fn region_id(scope: &Scope) -> usize {
    match scope {
        Scope::Rank { region_id, .. } => *region_id,
        Scope::Async { handle_id, .. } => *handle_id,
    }
}

/// What each handle queues behind when it starts, and which handles each wait completes.
#[derive(Default)]
struct Pending {
    /// handle → handles on its stream not yet waited for when it starts.
    backlog: HashMap<usize, BTreeSet<usize>>,
    /// wait call → the handles it completes: its own and those queued before. Empty: nothing to wait for (no calls, or awaited before).
    completes: HashMap<usize, BTreeSet<usize>>,
}

/// stream name → handles started and not yet waited for.
type OpenHandles = BTreeMap<&'static str, BTreeSet<usize>>;

impl Pending {
    fn visit(&mut self, items: &[Item], open: &mut OpenHandles) {
        for item in items {
            match item {
                Item::Call(_) => {}
                Item::Async { handle_id, stream, .. } => {
                    let queue = open.entry(stream.name).or_default();
                    self.backlog.insert(*handle_id, queue.clone());
                    queue.insert(*handle_id);
                }
                Item::Wait { call_index, handle_id } => {
                    let mut completed = BTreeSet::new();
                    if let Some(queue) = open.values_mut().find(|queue| queue.contains(handle_id)) {
                        completed.extend(queue.intersection(&self.backlog[handle_id]).copied());
                        completed.insert(*handle_id);
                        queue.retain(|handle| !completed.contains(handle));
                    }
                    self.completes.insert(*call_index, completed);
                }
                Item::Ranks { ranks, .. } => {
                    let before = open.clone();
                    let mut after = before.clone();
                    let mut issued_inside = OpenHandles::new();
                    for rank in ranks {
                        let mut rank_open = before.clone();
                        self.visit(rank, &mut rank_open);
                        // The time after the region is no earlier than any rank, so a handle one rank has waited for is done.
                        for (stream, queue) in &mut after {
                            queue.retain(|handle| rank_open[stream].contains(handle));
                        }
                        for (stream, queue) in rank_open {
                            let earlier = before.get(stream);
                            issued_inside.entry(stream).or_default().extend(queue.into_iter().filter(|handle| !earlier.is_some_and(|earlier| earlier.contains(handle))));
                        }
                    }
                    for (stream, queue) in issued_inside {
                        after.entry(stream).or_default().extend(queue);
                    }
                    *open = after;
                }
            }
        }
    }
}

// ───── Windows that compile into the tree ─────

/// An async window in a list of [`Item`]s. Time is counted in beats: consecutive starts share a beat, consecutive waits share one, each
/// piece of work has its own. Identity calls and waits with nothing to wait for take none.
#[derive(Clone)]
struct Window {
    handle_id: usize,
    stream: AsyncStream,
    issue_position: usize,
    wait_position: usize,
    issue_beat: usize,
    wait_beat: usize,
}

impl Window {
    fn same_beats(&self, other: &Window) -> bool {
        (self.issue_beat, self.wait_beat) == (other.issue_beat, other.wait_beat)
    }
    fn contains(&self, other: &Window) -> bool {
        self.issue_beat <= other.issue_beat && other.wait_beat <= self.wait_beat
    }
    fn overlaps_in_order(&self, other: &Window) -> bool {
        self.issue_position < other.wait_position && other.issue_position < self.wait_position
    }
}

struct Classifier<'a> {
    recording: &'a Recording,
    pending: &'a Pending,
    /// Windows that become a `Parallel`.
    tree_windows: HashMap<usize, Window>,
    /// Windows with overlap below 1 that fail only for their backlog (the exception in the module comment).
    backlogged_windows: HashMap<usize, Window>,
    /// per_rank regions that contain a cut.
    split_regions: BTreeSet<usize>,
}

impl Classifier<'_> {
    /// Decides on the windows of this list; returns whether it contains a cut.
    fn classify(&mut self, items: &[Item]) -> Result<bool, String> {
        for item in items {
            if let Item::Ranks { region_id, ranks } = item {
                for rank in ranks {
                    if self.classify(rank)? {
                        self.split_regions.insert(*region_id);
                    }
                }
            }
        }
        let windows = self.windows(items);
        let mut in_tree: Vec<Result<(), String>> = windows.iter().map(|_| Ok(())).collect();
        loop {
            let rejected: Vec<(usize, String)> = (0..windows.len()).filter(|&index| in_tree[index].is_ok())
                .filter_map(|index| {
                    let reason = self.conflict(items, &windows, &in_tree, index).or_else(|| self.behind_backlog(&windows, &in_tree, index));
                    reason.map(|reason| (index, reason))
                })
                .collect();
            if rejected.is_empty() {
                break;
            }
            for (index, reason) in rejected {
                in_tree[index] = Err(reason);
            }
        }
        let mut contended_and_cut = None;
        for (index, (window, verdict)) in windows.iter().zip(&in_tree).enumerate() {
            match verdict {
                Ok(()) => {
                    self.tree_windows.insert(window.handle_id, window.clone());
                }
                Err(_) if window.stream.overlap == 1.0 => {}
                Err(_) if self.conflict(items, &windows, &in_tree, index).is_none() => {
                    self.backlogged_windows.insert(window.handle_id, window.clone());
                }
                Err(reason) => contended_and_cut = contended_and_cut.or(Some((window.handle_id, window.stream, reason.clone()))),
            }
        }
        for item in items {
            let Item::Async { handle_id, stream, .. } = item else { continue };
            if stream.overlap != 1.0 && !windows.iter().any(|window| window.handle_id == *handle_id) {
                contended_and_cut = Some((*handle_id, *stream, "is not waited for at the same per_rank level".to_string()));
            }
        }
        if let Some((handle_id, stream, reason)) = contended_and_cut {
            return Err(format!("the async window on stream {} that starts with {} has contention (overlap = {}) and must be self-contained, but it {reason}. \
                Blocks have no contention between them: move the start and the wait so that the windows nest, or use a stream with overlap 1", stream.name, self.first_call_name(handle_id), stream.overlap));
        }
        Ok(items.iter().any(|item| self.is_cut(item)))
    }

    fn first_call_name(&self, handle_id: usize) -> &str {
        let first = self.recording.calls.iter().find(|call| async_scope_of(call).is_some_and(|(id, _)| id == handle_id));
        &first.expect("an async region has at least one call").name
    }

    /// The windows that both start and complete in this list.
    fn windows(&self, items: &[Item]) -> Vec<Window> {
        #[derive(PartialEq)]
        enum Beat {
            Start,
            Issue,
            Wait,
            Work,
        }
        let mut beat = 0;
        let mut previous = Beat::Start;
        let mut issued: BTreeMap<usize, (AsyncStream, usize, usize)> = BTreeMap::new();
        let mut windows = Vec::new();
        for (position, item) in items.iter().enumerate() {
            if self.takes_no_beat(item) {
                continue;
            }
            let current = match item {
                Item::Async { .. } => Beat::Issue,
                Item::Wait { .. } => Beat::Wait,
                Item::Call(_) | Item::Ranks { .. } => Beat::Work,
            };
            if current == Beat::Work || current != previous {
                beat += 1;
            }
            previous = current;
            match item {
                Item::Async { handle_id, stream, .. } => {
                    issued.insert(*handle_id, (*stream, position, beat));
                }
                Item::Wait { call_index, .. } => {
                    for handle_id in &self.pending.completes[call_index] {
                        if let Some((stream, issue_position, issue_beat)) = issued.remove(handle_id) {
                            windows.push(Window { handle_id: *handle_id, stream, issue_position, wait_position: position, issue_beat, wait_beat: beat });
                        }
                    }
                }
                Item::Call(_) | Item::Ranks { .. } => {}
            }
        }
        windows
    }

    fn takes_no_beat(&self, item: &Item) -> bool {
        match item {
            Item::Call(call_index) => self.recording.calls[*call_index].kind == CallKind::Identity,
            Item::Wait { call_index, .. } => self.pending.completes[call_index].is_empty(),
            Item::Async { .. } | Item::Ranks { .. } => false,
        }
    }

    /// Why this window is not self-contained, apart from its backlog.
    fn conflict(&self, items: &[Item], windows: &[Window], in_tree: &[Result<(), String>], index: usize) -> Option<String> {
        let window = &windows[index];
        let verdict_of = |handle_id: usize| windows.iter().position(|other| other.handle_id == handle_id).map(|position| in_tree[position].is_ok());
        for item in &items[window.issue_position + 1..window.wait_position] {
            match item {
                Item::Ranks { region_id, .. } if self.split_regions.contains(region_id) => {
                    return Some("spans a dsl::per_rank region with a start or wait that crosses the region's boundary".to_string());
                }
                Item::Async { handle_id, .. } if verdict_of(*handle_id) != Some(true) => {
                    return Some(format!("crosses the async window that starts with {} (overlaps without nesting)", self.first_call_name(*handle_id)));
                }
                Item::Wait { call_index, handle_id } if self.pending.completes[call_index].iter().any(|completed| verdict_of(*completed) != Some(true)) => {
                    return Some(format!("crosses the async window that starts with {} (overlaps without nesting)", self.first_call_name(*handle_id)));
                }
                _ => {}
            }
        }
        windows.iter().enumerate()
            .filter(|(position, other)| *position != index && in_tree[*position].is_ok() && window.overlaps_in_order(other))
            .find_map(|(_, other)| {
                let name = self.first_call_name(other.handle_id);
                let (contended, other_contended) = (window.stream.overlap != 1.0, other.stream.overlap != 1.0);
                if !window.contains(other) && !other.contains(window) {
                    Some(format!("crosses the async window that starts with {name} (overlaps without nesting)"))
                } else if window.stream.name == other.stream.name && !(window.same_beats(other) && window.stream.overlap == other.stream.overlap) {
                    Some(format!("overlaps the async window that starts with {name} on the same stream"))
                } else if window.same_beats(other) && contended && other_contended && window.stream.overlap != other.stream.overlap {
                    Some(format!("starts and ends together with the async window that starts with {name}, but with another overlap"))
                } else {
                    None
                }
            })
    }

    /// Its stream has a backlog when it starts. Windows with the same start and wait that are also in the tree do not count: they queue
    /// in the same branch.
    fn behind_backlog(&self, windows: &[Window], in_tree: &[Result<(), String>], index: usize) -> Option<String> {
        let window = &windows[index];
        self.pending.backlog[&window.handle_id].iter()
            .find(|earlier| !windows.iter().zip(in_tree).any(|(other, verdict)| other.handle_id == **earlier && verdict.is_ok() && other.same_beats(window)))
            .map(|earlier| format!("starts while its stream still has work, starting with {}, that was not waited for", self.first_call_name(*earlier)))
    }

    fn is_cut(&self, item: &Item) -> bool {
        match item {
            Item::Call(_) => false,
            Item::Async { handle_id, .. } => !self.tree_windows.contains_key(handle_id),
            Item::Wait { call_index, .. } => self.pending.completes[call_index].iter().any(|handle| !self.tree_windows.contains_key(handle)),
            Item::Ranks { region_id, .. } => self.split_regions.contains(region_id),
        }
    }
}

// ───── The tree in a block ─────

/// The tree in a block; its leaves are calls.
enum TreePlan {
    /// A call that launches kernels, an identity call, or a wait with nothing to wait for (the last two last zero).
    Call(usize),
    Ranks { region_id: usize, ranks: Vec<Vec<TreePlan>> },
    /// One or several simultaneous async windows.
    Window(WindowPlan),
}

struct WindowPlan {
    overlap: f32,
    /// One branch per async stream, with the calls of each handle in the order they start.
    branches: Vec<(&'static str, Vec<(usize, Vec<TreePlan>)>)>,
    /// Work on the default stream inside the window.
    main: Vec<TreePlan>,
    /// The run of waits that ends the window (calls that take no time may be among them, with handle None). When nested windows end in
    /// the same run, only the outermost has it and the inner ones are empty.
    waits: Vec<(usize, Option<usize>)>,
}

/// A window still being collected.
struct OpenWindow {
    wait_beat: usize,
    plan: WindowPlan,
}

impl Classifier<'_> {
    /// Compiles a stretch without cuts into a tree.
    fn plan_tree(&self, items: &[Item]) -> Vec<TreePlan> {
        let mut finished = Vec::new();
        let mut open: Vec<OpenWindow> = Vec::new();
        let mut opened_beat = None;
        // The run of waits under way: (beat, its waits).
        let mut waits: Option<(usize, Vec<(usize, Option<usize>)>)> = None;
        for item in items {
            if self.takes_no_beat(item) {
                let (Item::Call(call_index) | Item::Wait { call_index, .. }) = item else { unreachable!() };
                match &mut waits {
                    Some((_, waits)) => waits.push((*call_index, None)),
                    None => open.last_mut().map_or(&mut finished, |window| &mut window.plan.main).push(TreePlan::Call(*call_index)),
                }
                continue;
            }
            if let Item::Wait { call_index, handle_id } = item {
                waits.get_or_insert_with(|| (self.tree_windows[handle_id].wait_beat, Vec::new())).1.push((*call_index, Some(*handle_id)));
                continue;
            }
            Self::close_windows(waits.take(), &mut open, &mut finished);
            let plan = match item {
                Item::Async { handle_id, .. } => {
                    let beat = self.tree_windows[handle_id].issue_beat;
                    if opened_beat != Some(beat) {
                        opened_beat = Some(beat);
                        open.extend(self.windows_issued_at(items, beat));
                    }
                    continue;
                }
                Item::Call(call_index) => TreePlan::Call(*call_index),
                Item::Ranks { region_id, ranks } => TreePlan::Ranks { region_id: *region_id, ranks: ranks.iter().map(|rank| self.plan_tree(rank)).collect() },
                Item::Wait { .. } => unreachable!("waits are handled above"),
            };
            open.last_mut().map_or(&mut finished, |window| &mut window.plan.main).push(plan);
        }
        Self::close_windows(waits.take(), &mut open, &mut finished);
        assert!(open.is_empty(), "every window ends within a stretch without cuts");
        finished
    }

    /// The windows started in one beat, outermost first: later ends go outside. Those that end together become one window with several
    /// branches, except that the ones without contention (overlap 1) form their own, further out.
    fn windows_issued_at(&self, items: &[Item], beat: usize) -> Vec<OpenWindow> {
        let mut issued: Vec<(&Window, &[Item])> = items.iter()
            .filter_map(|item| match item {
                Item::Async { handle_id, body, .. } => Some((self.tree_windows.get(handle_id)?, body.as_slice())),
                _ => None,
            })
            .filter(|(window, _)| window.issue_beat == beat)
            .collect();
        issued.sort_by_key(|(window, _)| (std::cmp::Reverse(window.wait_beat), window.stream.overlap != 1.0));
        issued.chunk_by(|(left, _), (right, _)| (left.wait_beat, left.stream.overlap) == (right.wait_beat, right.stream.overlap))
            .map(|together| {
                let mut branches: Vec<(&'static str, Vec<(usize, Vec<TreePlan>)>)> = Vec::new();
                for (window, body) in together {
                    let work = (window.handle_id, self.plan_tree(body));
                    match branches.iter_mut().find(|(stream, _)| *stream == window.stream.name) {
                        Some((_, handles)) => handles.push(work),
                        None => branches.push((window.stream.name, vec![work])),
                    }
                }
                let (first, _) = together[0];
                OpenWindow { wait_beat: first.wait_beat, plan: WindowPlan { overlap: first.stream.overlap, branches, main: Vec::new(), waits: Vec::new() } }
            })
            .collect()
    }

    /// A run of waits is over: closes the windows that end in this beat, innermost first.
    fn close_windows(waits: Option<(usize, Vec<(usize, Option<usize>)>)>, open: &mut Vec<OpenWindow>, finished: &mut Vec<TreePlan>) {
        let Some((beat, mut waits)) = waits else { return };
        while open.last().is_some_and(|window| window.wait_beat == beat) {
            let mut window = open.pop().unwrap().plan;
            if open.last().is_none_or(|outer| outer.wait_beat != beat) {
                window.waits = std::mem::take(&mut waits);
            }
            open.last_mut().map_or(&mut *finished, |outer| &mut outer.plan.main).push(TreePlan::Window(window));
        }
    }
}

/// A structural region around a call in the cost tree, outermost first.
#[derive(Clone, Debug, PartialEq)]
pub enum TreeScope {
    /// An async window (or simultaneous ones): the first branches are calls on async streams, the last is the default stream's in the
    /// window.
    Stream { region_id: usize, overlap: f32, branch_index: u32 },
    Rank { region_id: usize, rank_index: u32 },
}

impl TreeScope {
    pub fn region_id(&self) -> usize {
        match self {
            TreeScope::Stream { region_id, .. } | TreeScope::Rank { region_id, .. } => *region_id,
        }
    }

    pub fn child_index(&self) -> u32 {
        match self {
            TreeScope::Stream { branch_index, .. } => *branch_index,
            TreeScope::Rank { rank_index, .. } => *rank_index,
        }
    }
}

// ───── Cutting into blocks ─────

/// The cut program. It first gives the regions for the folded cost tree, and compiles into the DAG once every call has its subtree.
pub struct BlockPlan {
    steps: Vec<PlannedStep>,
    stream_names: Vec<String>,
}

enum PlannedStep {
    /// A stretch of the default stream without cuts.
    Stretch(Vec<TreePlan>),
    Issue { handle_id: usize, stream: &'static str, body: Vec<TreePlan> },
    Wait { call_index: usize, handle_id: usize },
    /// A window with contention that starts behind a backlog, up to its wait.
    BackloggedWindow { stream: &'static str, window: WindowPlan },
    Ranks(Vec<Vec<PlannedStep>>),
}

impl BlockPlan {
    /// Cuts program program_index of `recording`. Returns the reason if a window with contention is not self-contained.
    pub fn new(recording: &Recording, program_index: usize) -> Result<Self, String> {
        let call_indices: Vec<usize> = (0..recording.calls.len()).filter(|&index| recording.calls[index].program_index == program_index).collect();
        let items = parse(recording, &call_indices, 0);
        let mut pending = Pending::default();
        pending.visit(&items, &mut OpenHandles::new());
        let mut classifier = Classifier { recording, pending: &pending, tree_windows: HashMap::new(), backlogged_windows: HashMap::new(), split_regions: BTreeSet::new() };
        classifier.classify(&items)?;
        let mut stream_names = vec![DEFAULT_STREAM.to_string()];
        for (_, stream) in call_indices.iter().filter_map(|&index| async_scope_of(&recording.calls[index])) {
            if !stream_names.iter().any(|name| name == stream) {
                stream_names.push(stream.to_string());
            }
        }
        Ok(BlockPlan { steps: classifier.plan_steps(&items), stream_names })
    }

    /// Each call's structural regions in the cost tree (indexed like `recording.calls`), if the program is one block and every window
    /// stays in one layer (of one micro-batch), so that one tree folded by layer gives its time. Otherwise returns the reason.
    pub fn tree_scopes(&self, recording: &Recording) -> Result<Vec<Vec<TreeScope>>, String> {
        let mut scopes = vec![Vec::new(); recording.calls.len()];
        match self.steps.as_slice() {
            [] => {}
            [PlannedStep::Stretch(tree)] => collect_scopes(recording, tree, &mut Vec::new(), &mut scopes)?,
            _ => return Err("an async window is not self-contained (no wait, crossing, across a per_rank boundary, or behind a backlog on its stream), so the program has more than one block".to_string()),
        }
        Ok(scopes)
    }

    /// Compiles into the DAG. `call_nodes` has the subtree of each call that launches kernels (an index into `recording.calls`). Folded
    /// layers share their representative's slots, so identical layers give identical trees, which the DAG stores once.
    pub fn lower(self, call_nodes: &HashMap<usize, CostNode>) -> ProgramBlocks {
        let mut lowering = Lowering { call_nodes, stream_names: &self.stream_names, dag: BlockDag::default() };
        let mut frontier = Frontier::default();
        let steps = lowering.lower_steps(&self.steps, &mut frontier);
        let dag = lowering.dag;
        ProgramBlocks { dag, steps, stream_names: self.stream_names }
    }
}

fn collect_scopes(recording: &Recording, tree: &[TreePlan], path: &mut Vec<TreeScope>, scopes: &mut [Vec<TreeScope>]) -> Result<(), String> {
    fn kernel_calls(recording: &Recording, tree: &[TreePlan], calls: &mut Vec<usize>) {
        for plan in tree {
            match plan {
                TreePlan::Call(call_index) if recording.calls[*call_index].kind == CallKind::Op => calls.push(*call_index),
                TreePlan::Call(_) => {}
                TreePlan::Ranks { ranks, .. } => ranks.iter().for_each(|rank| kernel_calls(recording, rank, calls)),
                TreePlan::Window(window) => {
                    window.branches.iter().flat_map(|(_, handles)| handles).for_each(|(_, body)| kernel_calls(recording, body, calls));
                    kernel_calls(recording, &window.main, calls);
                }
            }
        }
    }
    for plan in tree {
        match plan {
            TreePlan::Call(call_index) => scopes[*call_index] = path.clone(),
            TreePlan::Ranks { region_id, ranks } => {
                for (rank_index, rank) in ranks.iter().enumerate() {
                    path.push(TreeScope::Rank { region_id: *region_id, rank_index: rank_index as u32 });
                    collect_scopes(recording, rank, path, scopes)?;
                    path.pop();
                }
            }
            TreePlan::Window(window) => {
                let mut calls = Vec::new();
                kernel_calls(recording, std::slice::from_ref(plan), &mut calls);
                let layer_of = |call_index: usize| (recording.calls[call_index].layer_index, recording.calls[call_index].micro_batch_index);
                if let Some(&elsewhere) = calls.iter().find(|&&call_index| layer_of(call_index) != layer_of(calls[0])) {
                    return Err(format!("the async window on stream {} that starts with {} spans layers ({} is in another layer)", window.branches[0].0, recording.calls[calls[0]].name,
                        recording.calls[elsewhere].name));
                }
                let region_id = window.branches[0].1[0].0;
                let in_branch = |branch_index: usize| TreeScope::Stream { region_id, overlap: window.overlap, branch_index: branch_index as u32 };
                for (branch_index, (_, handles)) in window.branches.iter().enumerate() {
                    path.push(in_branch(branch_index));
                    for (_, body) in handles {
                        collect_scopes(recording, body, path, scopes)?;
                    }
                    path.pop();
                }
                path.push(in_branch(window.branches.len()));
                collect_scopes(recording, &window.main, path, scopes)?;
                path.pop();
            }
        }
    }
    Ok(())
}

impl Classifier<'_> {
    fn plan_steps(&self, items: &[Item]) -> Vec<PlannedStep> {
        let mut steps = Vec::new();
        let mut position = 0;
        while position < items.len() {
            let stretch = items[position..].iter().take_while(|item| !self.is_cut(item)).count();
            if stretch > 0 {
                steps.push(PlannedStep::Stretch(self.plan_tree(&items[position..position + stretch])));
                position += stretch;
                continue;
            }
            position += 1;
            steps.push(match &items[position - 1] {
                Item::Async { handle_id, stream, body } => match self.backlogged_windows.get(handle_id) {
                    None => PlannedStep::Issue { handle_id: *handle_id, stream: stream.name, body: self.plan_tree(body) },
                    Some(window) => {
                        let main = self.plan_tree(&items[position..window.wait_position]);
                        let Item::Wait { call_index, .. } = &items[window.wait_position] else { unreachable!("a window ends at a wait") };
                        position = window.wait_position + 1;
                        let branches = vec![(stream.name, vec![(*handle_id, self.plan_tree(body))])];
                        PlannedStep::BackloggedWindow { stream: stream.name,
                            window: WindowPlan { overlap: stream.overlap, branches, main, waits: vec![(*call_index, Some(*handle_id))] } }
                    }
                },
                Item::Wait { call_index, handle_id } => PlannedStep::Wait { call_index: *call_index, handle_id: *handle_id },
                Item::Ranks { ranks, .. } => PlannedStep::Ranks(ranks.iter().map(|rank| self.plan_steps(rank)).collect()),
                Item::Call(_) => unreachable!("a call is not a cut"),
            });
        }
        steps
    }
}

/// The blocks that the next work on each stream waits for.
#[derive(Clone, Default)]
struct Frontier {
    default_stream: Vec<usize>,
    streams: BTreeMap<&'static str, Vec<usize>>,
    /// The last block of each handle.
    handles: BTreeMap<usize, Vec<usize>>,
}

fn union(into: &mut Vec<usize>, from: &[usize]) {
    into.extend_from_slice(from);
    into.sort_unstable();
    into.dedup();
}

struct Lowering<'a> {
    call_nodes: &'a HashMap<usize, CostNode>,
    stream_names: &'a [String],
    dag: BlockDag,
}

impl Lowering<'_> {
    fn lower_steps(&mut self, planned: &[PlannedStep], frontier: &mut Frontier) -> Vec<Step> {
        let mut steps = Vec::new();
        for step in planned {
            match step {
                PlannedStep::Stretch(tree) => {
                    let (block, root) = self.add_block(CostNode::Sum(self.tree_nodes(tree)), frontier.default_stream.clone());
                    self.locate(tree, 0, block, root, &mut steps);
                    frontier.default_stream = vec![block];
                }
                PlannedStep::Issue { handle_id, stream, body } => {
                    let block = self.issue(stream, body, frontier, &mut steps);
                    frontier.handles.insert(*handle_id, vec![block]);
                }
                PlannedStep::Wait { call_index, handle_id } => {
                    let handle_blocks = &frontier.handles[handle_id];
                    let arrival = Arrival::At(Moment::BlocksEnd(frontier.default_stream.clone()));
                    steps.push(Step::Wait { call_index: *call_index, arrival, handle_done: Some(Moment::BlocksEnd(handle_blocks.clone())), closes: None });
                    union(&mut frontier.default_stream, handle_blocks);
                }
                PlannedStep::BackloggedWindow { stream, window } => {
                    let issue_point = frontier.default_stream.clone();
                    let queued = self.issue(stream, &window.branches[0].1[0].1, frontier, &mut steps);
                    let (computing, root) = self.add_block(self.window_node(window), issue_point);
                    let main_node = self.dag.nodes()[root].children().start + 1;
                    self.locate(&window.main, 0, computing, main_node, &mut steps);
                    let both = vec![queued, computing];
                    steps.push(Step::Wait {
                        call_index: window.waits[0].0,
                        arrival: Arrival::At(Moment::NodeEnd { block: computing, node: main_node }),
                        handle_done: Some(Moment::BlocksEnd(vec![queued])),
                        closes: Some(Moment::BlocksEnd(both.clone())),
                    });
                    frontier.default_stream = both;
                }
                PlannedStep::Ranks(ranks) => {
                    let start = std::mem::take(frontier);
                    let mut rank_steps = Vec::new();
                    for rank in ranks {
                        let mut rank_frontier = start.clone();
                        rank_steps.push(self.lower_steps(rank, &mut rank_frontier));
                        union(&mut frontier.default_stream, &rank_frontier.default_stream);
                        for (stream, blocks) in &rank_frontier.streams {
                            union(frontier.streams.entry(stream).or_default(), blocks);
                        }
                        frontier.handles.extend(rank_frontier.handles);
                    }
                    steps.push(Step::Ranks(rank_steps));
                }
            }
        }
        steps
    }

    /// Starts a block of work on a stream: it waits for the point of the start and for the stream's previous block.
    fn issue(&mut self, stream: &'static str, body: &[TreePlan], frontier: &mut Frontier, steps: &mut Vec<Step>) -> usize {
        let queue = frontier.streams.entry(stream).or_default();
        let mut after = frontier.default_stream.clone();
        union(&mut after, queue);
        let (block, root) = self.add_block(CostNode::Sum(self.tree_nodes(body)), after);
        *queue = vec![block];
        self.locate(body, self.stream_index(stream), block, root, steps);
        block
    }

    fn stream_index(&self, stream: &str) -> usize {
        self.stream_names.iter().position(|name| name == stream).expect("every stream name is registered")
    }

    /// Returns (block, the index of its tree's root among the DAG's nodes).
    fn add_block(&mut self, tree: CostNode, after: Vec<usize>) -> (usize, usize) {
        let tree = self.dag.add_tree(&tree);
        (self.dag.add_block(tree, after), self.dag.root(tree))
    }

    fn tree_nodes(&self, tree: &[TreePlan]) -> Vec<CostNode> {
        tree.iter().map(|plan| match plan {
            TreePlan::Call(call_index) => self.call_nodes.get(call_index).cloned().unwrap_or(CostNode::Sum(Vec::new())),
            TreePlan::Ranks { ranks, .. } => CostNode::Max { overlap: 1.0, children: ranks.iter().map(|rank| CostNode::Sum(self.tree_nodes(rank))).collect() },
            TreePlan::Window(window) => self.window_node(window),
        }).collect()
    }

    fn window_node(&self, window: &WindowPlan) -> CostNode {
        let mut children: Vec<CostNode> = window.branches.iter()
            .map(|(_, handles)| CostNode::Sum(handles.iter().map(|(_, body)| CostNode::Sum(self.tree_nodes(body))).collect()))
            .collect();
        children.push(CostNode::Sum(self.tree_nodes(&window.main)));
        CostNode::Parallel { overlap: window.overlap, children }
    }

    /// Records which node each call of tree is. sum_node is the DAG index of the `Sum` around [`Self::tree_nodes`]; stream_index is the
    /// stream of these calls.
    fn locate(&self, tree: &[TreePlan], stream_index: usize, block: usize, sum_node: usize, steps: &mut Vec<Step>) {
        let child = |parent: usize, position: usize| self.dag.nodes()[parent].children().start + position;
        for (position, plan) in tree.iter().enumerate() {
            let node = child(sum_node, position);
            match plan {
                TreePlan::Call(call_index) => steps.push(Step::Call { call_index: *call_index, stream_index, block, node }),
                TreePlan::Ranks { ranks, .. } => {
                    let rank_steps = ranks.iter().enumerate().map(|(rank_index, rank)| {
                        let mut steps = Vec::new();
                        self.locate(rank, stream_index, block, child(node, rank_index), &mut steps);
                        steps
                    }).collect();
                    steps.push(Step::Ranks(rank_steps));
                }
                TreePlan::Window(window) => {
                    let mut handle_nodes = HashMap::new();
                    let arrival_node = self.locate_window(window, block, node, &mut handle_nodes, steps);
                    self.locate_waits(window, block, node, arrival_node, &handle_nodes, steps);
                }
            }
        }
    }

    /// Places the calls of a window's branches. Returns the `Sum` the default stream is in when it reaches the waits that end the window:
    /// its main branch, or that of the innermost window if the main branch finishes with inner windows ended by the same waits.
    fn locate_window(&self, window: &WindowPlan, block: usize, node: usize, handle_nodes: &mut HashMap<usize, usize>, steps: &mut Vec<Step>) -> usize {
        let child = |parent: usize, position: usize| self.dag.nodes()[parent].children().start + position;
        for (branch_index, (stream, handles)) in window.branches.iter().enumerate() {
            for (position, (handle_id, body)) in handles.iter().enumerate() {
                let handle_node = child(child(node, branch_index), position);
                handle_nodes.insert(*handle_id, handle_node);
                self.locate(body, self.stream_index(stream), block, handle_node, steps);
            }
        }
        let main_node = child(node, window.branches.len());
        match window.main.split_last() {
            Some((TreePlan::Window(inner), before)) if inner.waits.is_empty() => {
                self.locate(before, 0, block, main_node, steps);
                self.locate_window(inner, block, child(main_node, before.len()), handle_nodes, steps)
            }
            _ => {
                self.locate(&window.main, 0, block, main_node, steps);
                main_node
            }
        }
    }

    fn locate_waits(&self, window: &WindowPlan, block: usize, node: usize, arrival_node: usize, handle_nodes: &HashMap<usize, usize>, steps: &mut Vec<Step>) {
        // The time contention adds counts toward the last wait.
        let last_wait = window.waits.iter().rposition(|(_, handle_id)| handle_id.is_some());
        for (position, (call_index, handle_id)) in window.waits.iter().enumerate() {
            steps.push(Step::Wait {
                call_index: *call_index,
                arrival: if position == 0 { Arrival::At(Moment::NodeEnd { block, node: arrival_node }) } else { Arrival::AfterPreviousWait },
                handle_done: handle_id.map(|handle_id| Moment::NodeEnd { block, node: handle_nodes[&handle_id] }),
                closes: (Some(position) == last_wait).then_some(Moment::NodeEnd { block, node }),
            });
        }
    }
}

// ───── Evaluation ─────

impl ProgramBlocks {
    pub fn dag(&self) -> &BlockDag {
        &self.dag
    }

    fn evaluate(&self, slots: &[LeafMetrics]) -> BlockTimes {
        let mut times = BlockTimes::default();
        self.dag.evaluate(|slot| f64::from(slots[slot].m.time_ms), &mut times);
        times
    }

    pub fn total_ms(&self, slots: &[LeafMetrics]) -> f64 {
        self.evaluate(slots).total_ms
    }

    /// Each call's start and end, and the summary of each stream.
    pub fn schedule(&self, slots: &[LeafMetrics]) -> ScheduleResult {
        let times = self.evaluate(slots);
        let placement = Placement { offsets_ms: self.dag.node_offsets_ms(&times), times };
        let mut calls = Vec::new();
        let summary = placement.place(&self.steps, self.stream_names.len(), &mut calls);
        calls.sort_by_key(|call: &ScheduledCall| call.call_index);
        let streams = self.stream_names.iter().enumerate()
            .map(|(stream_index, name)| StreamSummary {
                name: name.clone(),
                busy_ms: summary.busy_ms[stream_index],
                end_ms: calls.iter().filter(|call| call.stream_index == stream_index).map(|call| call.end_ms).fold(0.0, f64::max),
            })
            .collect();
        ScheduleResult { total_ms: placement.times.total_ms, streams, exposed_wait_ms: summary.exposed_wait_ms, calls }
    }

    /// The slots of each call that launches kernels (an index into `recording.calls`; a folded layer has its representative's), in
    /// subtree order.
    pub fn call_slot_indices(&self) -> HashMap<usize, Vec<usize>> {
        fn leaves(dag: &BlockDag, node: usize, slots: &mut Vec<usize>) {
            if let cost_tree::FlatCostNode::Leaf(slot) = &dag.nodes()[node] {
                slots.push(*slot);
            }
            dag.nodes()[node].children().for_each(|child| leaves(dag, child, slots));
        }
        fn visit(dag: &BlockDag, steps: &[Step], call_slots: &mut HashMap<usize, Vec<usize>>) {
            for step in steps {
                match step {
                    Step::Call { call_index, node, .. } => {
                        let mut slots = Vec::new();
                        leaves(dag, *node, &mut slots);
                        if !slots.is_empty() {
                            call_slots.insert(*call_index, slots);
                        }
                    }
                    Step::Wait { .. } => {}
                    Step::Ranks(ranks) => ranks.iter().for_each(|rank| visit(dag, rank, call_slots)),
                }
            }
        }
        let mut call_slots = HashMap::new();
        visit(&self.dag, &self.steps, &mut call_slots);
        call_slots
    }
}

struct Placement {
    times: BlockTimes,
    offsets_ms: Vec<f64>,
}

struct Summary {
    busy_ms: Vec<f64>,
    exposed_wait_ms: f64,
}

impl Placement {
    fn moment_ms(&self, moment: &Moment) -> f64 {
        match moment {
            Moment::NodeEnd { block, node } => self.times.start_ms[*block] + self.offsets_ms[*node] + self.times.node_ms[*node],
            Moment::BlocksEnd(blocks) => self.times.finish_ms(blocks),
        }
    }

    fn place(&self, steps: &[Step], stream_count: usize, calls: &mut Vec<ScheduledCall>) -> Summary {
        let mut summary = Summary { busy_ms: vec![0.0; stream_count], exposed_wait_ms: 0.0 };
        let mut previous_wait_end_ms = 0.0;
        for step in steps {
            match step {
                Step::Call { call_index, stream_index, block, node } => {
                    let start_ms = self.times.start_ms[*block] + self.offsets_ms[*node];
                    let duration_ms = self.times.node_ms[*node];
                    summary.busy_ms[*stream_index] += duration_ms;
                    calls.push(ScheduledCall { call_index: *call_index, stream_index: *stream_index, start_ms, end_ms: start_ms + duration_ms });
                }
                Step::Wait { call_index, arrival, handle_done, closes } => {
                    let start_ms = match arrival {
                        Arrival::At(moment) => self.moment_ms(moment),
                        Arrival::AfterPreviousWait => previous_wait_end_ms,
                    };
                    let done_ms = handle_done.as_ref().map_or(start_ms, |done| self.moment_ms(done).max(start_ms));
                    summary.exposed_wait_ms += done_ms - start_ms;
                    let end_ms = closes.as_ref().map_or(done_ms, |closes| self.moment_ms(closes).max(done_ms));
                    previous_wait_end_ms = end_ms;
                    calls.push(ScheduledCall { call_index: *call_index, stream_index: 0, start_ms, end_ms });
                }
                Step::Ranks(ranks) => {
                    let mut slowest = Summary { busy_ms: vec![0.0; stream_count], exposed_wait_ms: 0.0 };
                    for rank in ranks {
                        let rank = self.place(rank, stream_count, calls);
                        slowest.busy_ms.iter_mut().zip(rank.busy_ms).for_each(|(slowest, busy)| *slowest = slowest.max(busy));
                        slowest.exposed_wait_ms = slowest.exposed_wait_ms.max(rank.exposed_wait_ms);
                    }
                    summary.busy_ms.iter_mut().zip(slowest.busy_ms).for_each(|(busy, slowest)| *busy += slowest);
                    summary.exposed_wait_ms += slowest.exposed_wait_ms;
                }
            }
        }
        summary
    }
}
