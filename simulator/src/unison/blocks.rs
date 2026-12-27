//! 把录制的程序编成块级 DAG（[`cost_tree::BlockDag`]），并从求出的块时间得到每个调用的起止。
//!
//! 时间语义（建模决策）：
//! - 每条 stream 一次跑一件事，按录制顺序；async 的工作最早从发出点开始（GPU 上计算走到发出点，通信才能开始，对应 FSDP2 在
//!   pre-forward hook 里发 prefetch），并排在同一条 stream 上更早发出的工作之后；
//! - wait 等的是那个 handle 的最后一个调用，不是整条 stream。暴露的等待 = max(0, 完成 − 到达)。handle 里没有调用时不等；
//! - `dsl::per_rank` 的各 rank 从同一时刻开始，结束后每条 stream 取最慢的 rank；
//! - 争用：async 窗口（发出 → wait）里两边都有活时，这一段除以 stream 的 overlap，规则在 cost tree 的 `Parallel` 里。overlap 为 1
//!   的 stream（训练的通信）不建模争用（SM、显存带宽、NVLink 和 PCIe 的共享），重叠得越多越乐观。
//!
//! 编法：自成一体的窗口编成 `Parallel`，留在块里。自成一体 = 发出和 wait 在同一层 per_rank 里，和别的窗口两两不相交、嵌套或同时
//! （同时发出并且同时 wait，编成一个多路 `Parallel`），发出时它那条 stream 上没有积压。其余的窗口在发出点和 wait 处切块：
//! async 的块等发出点的块和同一条 stream 上的前一个块；wait 之后的块等计算的前一个块和那个 handle 的最后一个块。含切口的
//! per_rank 区域逐 rank 复制各 stream 的前沿，出来时每条 stream 取各 rank 的并集。推理程序没有切口，就是单个块。
//!
//! 块之间不表示争用，所以 overlap 小于 1 的窗口必须自成一体，交叉时构建报错。唯一的例外是只有积压不满足的窗口：计算这边仍按
//! 没有积压的窗口算（`Parallel`），另外让 async 的工作自己排队成块，wait 等两者。于是空窗口（`dsl::when` 不成立）不产生争用，
//! 只等积压清完。

use std::collections::{BTreeMap, BTreeSet, HashMap};

use cost_tree::{BlockDag, BlockTimes, CostNode};

use crate::timing::LeafMetrics;
use crate::unison::dsl::{async_scope_of, AsyncStream, CallKind, Recording, Scope, DEFAULT_STREAM};

/// 一个调用排出来的时间（毫秒，从程序开始算）。
#[derive(Clone, Debug, PartialEq)]
pub struct ScheduledCall {
    /// 在 `recording.calls` 里的下标。
    pub call_index: usize,
    /// 在 [`ScheduleResult::streams`] 里的下标；0 是默认 stream。
    pub stream_index: usize,
    pub start_ms: f64,
    pub end_ms: f64,
}

/// 一条 stream 的汇总。
#[derive(Clone, Debug, PartialEq)]
pub struct StreamSummary {
    pub name: String,
    /// 这条 stream 上调用的时长之和（per_rank 区域取最大的 rank）。
    pub busy_ms: f64,
    /// 最后一个调用结束的时刻。
    pub end_ms: f64,
}

/// 每个调用和每条 stream 的时间。
#[derive(Clone, Debug, PartialEq)]
pub struct ScheduleResult {
    /// 所有 stream 结束的最大值。
    pub total_ms: f64,
    /// 第 0 个是默认（计算）stream。
    pub streams: Vec<StreamSummary>,
    /// 默认 stream 上因 wait 空等的时间（暴露的通信；per_rank 区域取最大的 rank）。
    pub exposed_wait_ms: f64,
    /// 每个调用（含恒等和 wait），按录制顺序。wait 的区间是空等的那段，加上它结束的窗口因争用多出的时间。
    pub calls: Vec<ScheduledCall>,
}

/// 程序的块级 DAG，和从块时间得到每个调用起止的步骤。
pub struct ProgramBlocks {
    dag: BlockDag,
    steps: Vec<Step>,
    stream_names: Vec<String>,
}

/// 得到调用起止的一步。
enum Step {
    /// 发射 kernel 的调用（或恒等调用）是第 block 块里的节点 node。
    Call { call_index: usize, stream_index: usize, block: usize, node: usize },
    Wait { call_index: usize, arrival: Arrival, handle_done: Option<Moment>, closes: Option<Moment> },
    Ranks(Vec<Vec<Step>>),
}

/// 默认 stream 走到 wait 的时刻。
enum Arrival {
    At(Moment),
    /// 紧接着上一个 wait。
    AfterPreviousWait,
}

enum Moment {
    /// 第 block 块里节点 node 结束。
    NodeEnd { block: usize, node: usize },
    /// 这些块都结束。
    BlocksEnd(Vec<usize>),
}

// ───── 程序的结构 ─────

/// 一条 stream 上（一个 rank 里）依次发生的事。
enum Item {
    /// 发射 kernel 的调用或恒等调用。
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
                    Scope::Async { .. } => unreachable!("同一个区域里都是 rank"),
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

/// 每个 handle 发出时排在谁后面，每个 wait 让哪些 handle 完成。
#[derive(Default)]
struct Pending {
    /// handle → 发出时同一条 stream 上还没等过的 handle。
    backlog: HashMap<usize, BTreeSet<usize>>,
    /// wait 调用 → 它等完的 handle：自己和排在自己前面的。空 = 不用等（handle 没有调用，或早已等过）。
    completes: HashMap<usize, BTreeSet<usize>>,
}

/// stream 名 → 发出了、还没等过的 handle。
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
                        // 区域之后的时刻不早于任何一个 rank，所以有一个 rank 等过就算等过。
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

// ───── 哪些窗口能编成树 ─────

/// 一串 [`Item`] 里的一个 async 窗口。时刻按"拍"数：连续的发出算同一拍，连续的 wait 算同一拍，每段工作自己一拍，
/// 恒等调用和不用等的 wait 不占拍。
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
    /// 编成 `Parallel` 的窗口。
    tree_windows: HashMap<usize, Window>,
    /// overlap 小于 1、只有积压不满足的窗口（模块注释里的例外）。
    backlogged_windows: HashMap<usize, Window>,
    /// 含切口的 per_rank 区域。
    split_regions: BTreeSet<usize>,
}

impl Classifier<'_> {
    /// 判断这一串里的窗口，返回里面有没有切口。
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
                contended_and_cut = Some((*handle_id, *stream, "没有在同一层 per_rank 里 wait".to_string()));
            }
        }
        if let Some((handle_id, stream, reason)) = contended_and_cut {
            return Err(format!("stream {} 上从 {} 开始的 async 窗口有争用（overlap = {}），必须自成一体，但它{reason}。\
                块之间不表示争用：把发出点和 wait 移到能嵌套的位置，或者用 overlap 为 1 的 stream", stream.name, self.first_call_name(handle_id), stream.overlap));
        }
        Ok(items.iter().any(|item| self.is_cut(item)))
    }

    fn first_call_name(&self, handle_id: usize) -> &str {
        let first = self.recording.calls.iter().find(|call| async_scope_of(call).is_some_and(|(id, _)| id == handle_id));
        &first.expect("async 区域至少有一个调用").name
    }

    /// 这一串里发出、也在这一串里等完的窗口。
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

    /// 除了积压，这个窗口为什么不自成一体。
    fn conflict(&self, items: &[Item], windows: &[Window], in_tree: &[Result<(), String>], index: usize) -> Option<String> {
        let window = &windows[index];
        let verdict_of = |handle_id: usize| windows.iter().position(|other| other.handle_id == handle_id).map(|position| in_tree[position].is_ok());
        for item in &items[window.issue_position + 1..window.wait_position] {
            match item {
                Item::Ranks { region_id, .. } if self.split_regions.contains(region_id) => {
                    return Some("跨过的 dsl::per_rank 区域里有跨越区域边界的发出或 wait".to_string());
                }
                Item::Async { handle_id, .. } if verdict_of(*handle_id) != Some(true) => {
                    return Some(format!("和从 {} 开始的 async 窗口交叉（重叠但不嵌套）", self.first_call_name(*handle_id)));
                }
                Item::Wait { call_index, handle_id } if self.pending.completes[call_index].iter().any(|completed| verdict_of(*completed) != Some(true)) => {
                    return Some(format!("和从 {} 开始的 async 窗口交叉（重叠但不嵌套）", self.first_call_name(*handle_id)));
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
                    Some(format!("和从 {name} 开始的 async 窗口交叉（重叠但不嵌套）"))
                } else if window.stream.name == other.stream.name && !(window.same_beats(other) && window.stream.overlap == other.stream.overlap) {
                    Some(format!("和从 {name} 开始的 async 窗口在同一条 stream 上重叠"))
                } else if window.same_beats(other) && contended && other_contended && window.stream.overlap != other.stream.overlap {
                    Some(format!("和从 {name} 开始的 async 窗口同时发出、同时 wait，overlap 却不同"))
                } else {
                    None
                }
            })
    }

    /// 发出时 stream 上有积压（同时发出、同时 wait、也编成树的不算，它们在同一路里接着排）。
    fn behind_backlog(&self, windows: &[Window], in_tree: &[Result<(), String>], index: usize) -> Option<String> {
        let window = &windows[index];
        self.pending.backlog[&window.handle_id].iter()
            .find(|earlier| !windows.iter().zip(in_tree).any(|(other, verdict)| other.handle_id == **earlier && verdict.is_ok() && other.same_beats(window)))
            .map(|earlier| format!("发出时同一条 stream 上还有从 {} 开始的工作没有等过", self.first_call_name(*earlier)))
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

// ───── 块里的树 ─────

/// 块里的树，叶子是调用。
enum TreePlan {
    /// 发射 kernel 的调用、恒等调用，或不用等的 wait（后两种时长为零）。
    Call(usize),
    Ranks { region_id: usize, ranks: Vec<Vec<TreePlan>> },
    /// 一个或几个同时的 async 窗口。
    Window(WindowPlan),
}

struct WindowPlan {
    overlap: f32,
    /// 每条 async stream 一路，路里按发出顺序是各 handle 的调用。
    branches: Vec<(&'static str, Vec<(usize, Vec<TreePlan>)>)>,
    /// 窗口里默认 stream 上的工作。
    main: Vec<TreePlan>,
    /// 结束窗口的一串 wait（中间可以夹着不占时间的调用，handle 为 None）。几个嵌套的窗口在同一串 wait 里结束时，只记在最外面
    /// 那个上，里面的为空。
    waits: Vec<(usize, Option<usize>)>,
}

/// 正在收集的窗口。
struct OpenWindow {
    wait_beat: usize,
    plan: WindowPlan,
}

impl Classifier<'_> {
    /// 把没有切口的一段编成树。
    fn plan_tree(&self, items: &[Item]) -> Vec<TreePlan> {
        let mut finished = Vec::new();
        let mut open: Vec<OpenWindow> = Vec::new();
        let mut opened_beat = None;
        // 正在进行的一串 wait：（拍, 各 wait）。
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
                Item::Wait { .. } => unreachable!("wait 在上面处理"),
            };
            open.last_mut().map_or(&mut finished, |window| &mut window.plan.main).push(plan);
        }
        Self::close_windows(waits.take(), &mut open, &mut finished);
        assert!(open.is_empty(), "没有切口的一段里，窗口都应该结束");
        finished
    }

    /// 同一拍发出的窗口，由外到内：结束得晚的在外；同时结束的合成一个多路窗口，其中不争用的（overlap 为 1）单独放在外层。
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

    /// 一串 wait 结束：从里到外关掉在这一拍结束的窗口。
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

/// 调用在 cost tree 里所在的结构区域（由外到内）。
#[derive(Clone, Debug, PartialEq)]
pub enum TreeScope {
    /// 一个 async 窗口（或几个同时的）：前几路是 async stream 上的调用，最后一路是窗口里默认 stream 上的调用。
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

// ───── 切块 ─────

/// 程序切好的结构：先由它得到折叠的 cost tree 的结构区域，每个调用的子树铸好之后再编成 DAG。
pub struct BlockPlan {
    steps: Vec<PlannedStep>,
    stream_names: Vec<String>,
}

enum PlannedStep {
    /// 默认 stream 上没有切口的一段。
    Stretch(Vec<TreePlan>),
    Issue { handle_id: usize, stream: &'static str, body: Vec<TreePlan> },
    Wait { call_index: usize, handle_id: usize },
    /// 发出时有积压的争用窗口，到它的 wait 为止。
    BackloggedWindow { stream: &'static str, window: WindowPlan },
    Ranks(Vec<Vec<PlannedStep>>),
}

impl BlockPlan {
    /// 切开 `recording` 的第 program_index 个程序。有争用的窗口不自成一体时返回原因。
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

    /// 单个块、而且每个窗口都在同一层（同一个 micro-batch）里时，每个调用在 cost tree 里的结构区域（下标同 `recording.calls`）：
    /// 按层折叠的一棵树就能表示这个程序的时间。否则返回原因。
    pub fn tree_scopes(&self, recording: &Recording) -> Result<Vec<Vec<TreeScope>>, String> {
        let mut scopes = vec![Vec::new(); recording.calls.len()];
        match self.steps.as_slice() {
            [] => {}
            [PlannedStep::Stretch(tree)] => collect_scopes(recording, tree, &mut Vec::new(), &mut scopes)?,
            _ => return Err("有 async 窗口不自成一体（没有 wait、交叉、跨 per_rank 边界，或同一条 stream 上有积压），程序不止一个块".to_string()),
        }
        Ok(scopes)
    }

    /// 编成 DAG。`call_nodes` 是每个发射 kernel 的调用（`recording.calls` 的下标）的子树，折叠的层共享代表层的 slot，于是相同的层
    /// 编出相同的树，DAG 里只存一份。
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
                    return Err(format!("stream {} 上从 {} 开始的 async 窗口跨层（{} 在另一层）", window.branches[0].0, recording.calls[calls[0]].name,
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
                        let Item::Wait { call_index, .. } = &items[window.wait_position] else { unreachable!("窗口在 wait 处结束") };
                        position = window.wait_position + 1;
                        let branches = vec![(stream.name, vec![(*handle_id, self.plan_tree(body))])];
                        PlannedStep::BackloggedWindow { stream: stream.name,
                            window: WindowPlan { overlap: stream.overlap, branches, main, waits: vec![(*call_index, Some(*handle_id))] } }
                    }
                },
                Item::Wait { call_index, handle_id } => PlannedStep::Wait { call_index: *call_index, handle_id: *handle_id },
                Item::Ranks { ranks, .. } => PlannedStep::Ranks(ranks.iter().map(|rank| self.plan_steps(rank)).collect()),
                Item::Call(_) => unreachable!("调用不是切口"),
            });
        }
        steps
    }
}

/// 每条 stream 接下来的工作要等的块。
#[derive(Clone, Default)]
struct Frontier {
    default_stream: Vec<usize>,
    streams: BTreeMap<&'static str, Vec<usize>>,
    /// 每个 handle 的最后一个块。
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

    /// 在 stream 上发出一块工作：等发出点和这条 stream 上的前一个块。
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
        self.stream_names.iter().position(|name| name == stream).expect("stream 名都登记过")
    }

    /// 返回 (块, 它的树根在 DAG 节点里的下标)。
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

    /// 记下 tree 里每个调用是哪个节点。sum_node 是 [`Self::tree_nodes`] 外面那层 `Sum` 在 DAG 里的下标，stream_index 是这些调用
    /// 所在的 stream。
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

    /// 窗口里各路的调用。返回默认 stream 走到结束这个窗口的 wait 时所在的 `Sum`：窗口的主路；主路以同一串 wait 结束的内层窗口收尾时，
    /// 是最内层那个的主路。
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
        // 争用多出的时间记在最后一个 wait 上。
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

// ───── 求值 ─────

impl ProgramBlocks {
    pub fn dag(&self) -> &BlockDag {
        &self.dag
    }

    fn evaluate(&self, slots: &[LeafMetrics]) -> BlockTimes {
        let mut times = BlockTimes::default();
        self.dag.evaluate(|slot| f64::from(slots[slot].m.time_ms), &mut times);
        times
    }

    /// 总时间（毫秒）。
    pub fn total_ms(&self, slots: &[LeafMetrics]) -> f64 {
        self.evaluate(slots).total_ms
    }

    /// 每个调用的起止和各 stream 的汇总。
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

    /// 每个发射 kernel 的调用（`recording.calls` 的下标）用到的 slot（折叠的层用代表层的 slot），按在子树里出现的顺序。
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
