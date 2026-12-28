//! Golden files: the numbers the hand-written archs gave, frozen so that the DSL programs can be tested against them.
//!
//! A test opens one file (`tests/golden/arch/<name>.json.zst`), gives it what each side computed, and finishes it:
//!
//! ```ignore
//! let mut golden = Golden::open("glm52/tensor_parallel_metrics");
//! golden.original(&context, &hand_written);   // goes away with the hand-written arch
//! golden.check(&context, &dsl);
//! golden.finish();
//! ```
//!
//! [`Golden::original`] holds the hand-written arch to the file and [`Golden::check`] the DSL program, so all three agree. A missing
//! file, a context the file does not have and a context the test no longer reaches are errors. How to record, and how to read what a
//! recording changed: `tests/golden/arch/README.md`.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::arch_comparison::{config_values, exact_totals, slot_multipliers, Evaluated};
use crate::timing::{CostTree, CoverageFlags, LeafMetrics};

/// Records instead of checking. Only an explicit `just update-arch-golden` sets it.
const RECORD: &str = "UPDATE_ARCH_GOLDEN";

/// How many differing contexts, and lines in each, a report prints in full.
const SHOWN_CONTEXTS: usize = 8;
const SHOWN_LINES: usize = 24;

/// Relative difference of a total: both trees add the same terms in f64, in another order.
const TOTAL_TOLERANCE: f64 = 1e-13;
/// Rounding of an iteration's f32 total against the f64 sum of its slots, in units of f32::EPSILON.
const TOTAL_ROUNDING: f64 = 16.0;
/// A sum of a few f32 times in another order.
const F32_SUM_TOLERANCE: f64 = 1e-6;
/// A kind whose layers the hand-written arch merged into one slot differs by the f32 average it took over them.
const MERGED_TOLERANCE: f64 = 8.0 * f32::EPSILON as f64;

// ───────────────────────── the file ─────────────────────────

/// One golden file. Kernels and inputs repeat across evaluations, so they are listed once and referred to by index.
#[derive(Clone, Default, Serialize, Deserialize, PartialEq)]
struct Document {
    /// `<kind> <config as JSON>`.
    kernels: Vec<String>,
    /// The kernel Input as JSON.
    inputs: Vec<String>,
    /// Context → what one iteration ran.
    evaluations: BTreeMap<String, StoredEvaluation>,
    /// Context → (count, kernel) of every slot a model built, run or not.
    built: BTreeMap<String, Vec<(u64, usize)>>,
    /// Context → any other answer (KV layout, weights, accepted inputs, ...).
    answers: BTreeMap<String, Value>,
}

#[derive(Clone, Default, Serialize, Deserialize, PartialEq)]
struct StoredEvaluation {
    /// [time_ms, flops, bytes] of the iteration, summed in f64.
    total: [String; 3],
    /// (count, kernel, input, result) of every kernel that ran.
    runs: Vec<(u64, usize, usize, String)>,
    /// (count, kernel, input) of the slots that did not run.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    idle: Vec<(u64, usize, usize)>,
    /// Kind → [time_ms, flops, bytes], for the kinds compared as a sum.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    summed: BTreeMap<String, [String; 3]>,
}

/// One evaluation with the indices resolved: (kernel, input, result) → count.
#[derive(Default)]
struct Evaluation {
    total: [f64; 3],
    runs: BTreeMap<[String; 3], u64>,
    idle: BTreeMap<[String; 3], u64>,
    summed: BTreeMap<String, [f64; 3]>,
}

impl Document {
    fn evaluation(&self, context: &str) -> Option<Evaluation> {
        let stored = self.evaluations.get(context)?;
        let number = |text: &String| text.parse::<f64>().unwrap();
        Some(Evaluation {
            total: stored.total.each_ref().map(number),
            runs: stored.runs.iter().map(|(count, kernel, input, result)| ([self.kernels[*kernel].clone(), self.inputs[*input].clone(), result.clone()], *count)).collect(),
            idle: stored.idle.iter().map(|(count, kernel, input)| ([self.kernels[*kernel].clone(), self.inputs[*input].clone(), String::new()], *count)).collect(),
            summed: stored.summed.iter().map(|(kind, totals)| (kind.clone(), totals.each_ref().map(number))).collect(),
        })
    }

    fn built(&self, context: &str) -> Option<BTreeMap<String, u64>> {
        Some(self.built.get(context)?.iter().map(|&(count, kernel)| (self.kernels[kernel].clone(), count)).collect())
    }
}

/// Fills a [`Document`]; the maps find the index of a text already listed.
#[derive(Default)]
struct Recorder {
    document: Document,
    kernels: BTreeMap<String, usize>,
    inputs: BTreeMap<String, usize>,
}

fn intern(text: &str, index: &mut BTreeMap<String, usize>, list: &mut Vec<String>) -> usize {
    *index.entry(text.to_string()).or_insert_with(|| {
        list.push(text.to_string());
        list.len() - 1
    })
}

impl Recorder {
    fn evaluation(&mut self, context: &str, evaluation: &Evaluation) {
        let mut stored = StoredEvaluation { total: evaluation.total.map(|value| format!("{value:?}")), ..Default::default() };
        for ([kernel, input, result], count) in &evaluation.runs {
            stored.runs.push((*count, self.kernel(kernel), self.input(input), result.clone()));
        }
        for ([kernel, input, _], count) in &evaluation.idle {
            stored.idle.push((*count, self.kernel(kernel), self.input(input)));
        }
        stored.summed = evaluation.summed.iter().map(|(kind, totals)| (kind.clone(), totals.map(|value| format!("{value:?}")))).collect();
        self.document.evaluations.insert(context.to_string(), stored);
    }

    fn built(&mut self, context: &str, counts: &BTreeMap<String, u64>) {
        let stored = counts.iter().map(|(kernel, count)| (*count, self.kernel(kernel))).collect();
        self.document.built.insert(context.to_string(), stored);
    }

    fn kernel(&mut self, kernel: &str) -> usize {
        intern(kernel, &mut self.kernels, &mut self.document.kernels)
    }

    fn input(&mut self, input: &str) -> usize {
        intern(input, &mut self.inputs, &mut self.document.inputs)
    }
}

fn path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/golden/arch").join(format!("{name}.json.zst"))
}

fn read(name: &str) -> Option<Document> {
    let compressed = std::fs::read(path(name)).ok()?;
    let text = zstd::decode_all(&compressed[..]).unwrap_or_else(|error| panic!("{}: {error}", path(name).display()));
    Some(serde_json::from_slice(&text).unwrap_or_else(|error| panic!("{}: {error}", path(name).display())))
}

fn write(name: &str, document: &Document) {
    let mut encoder = zstd::Encoder::new(Vec::new(), 19).unwrap();
    // The same evaluation comes back tens of megabytes later (another deployment, the same batch).
    encoder.long_distance_matching(true).unwrap();
    serde_json::to_writer(&mut encoder, document).unwrap();
    std::fs::create_dir_all(path(name).parent().unwrap()).unwrap();
    std::fs::write(path(name), encoder.finish().unwrap()).unwrap();
}

// ───────────────────────── one side of the comparison ─────────────────────────

/// A kernel without a profile row runs too: its result is zero, flagged as not covered.
fn ran(metrics: &LeafMetrics) -> bool {
    let measured = &metrics.m;
    [measured.time_ms, measured.flops, measured.bytes].iter().any(|value| *value != 0.0) || !metrics.coverage.is_empty()
}

/// The result of one slot. `{:?}` of an f32 is its shortest text that reads back to the same bits.
fn result_text(metrics: &LeafMetrics, config: &Value) -> String {
    let measured = &metrics.m;
    let mut text = format!("time_ms={:?} flops={:?} bytes={:?} energy_j={:?}", measured.time_ms, measured.flops, measured.bytes, measured.energy_j);
    if metrics.routing_imbalance_ms != 0.0 {
        text += &format!(" routing_imbalance_ms={:?}", metrics.routing_imbalance_ms);
    }
    if let Some(backend) = config["backends"].get(usize::from(metrics.backend_index)).and_then(Value::as_str) {
        text += &format!(" backend={backend}");
    }
    let flags: Vec<&str> = CoverageFlags::NAMES.iter().enumerate().filter(|(bit, _)| metrics.coverage.bits() & (1 << bit) != 0).map(|(_, name)| *name).collect();
    if !flags.is_empty() {
        text += &format!(" coverage={}", flags.join("+"));
    }
    text
}

fn kernel_text(kind: &str, config: &Value) -> String {
    format!("{kind} {}", config_values(config))
}

/// How a file compares its evaluations.
#[derive(Clone, Copy, Default)]
struct Rules {
    ignored_idle: IgnoredIdle,
    merged_kinds: &'static [&'static str],
}

/// The slots that did not run whose Inputs are left out.
#[derive(Clone, Copy, Default)]
enum IgnoredIdle {
    #[default]
    None,
    /// Of these kinds, where the golden file has an Input of zero rows.
    ZeroRows(&'static [&'static str]),
    All,
}

fn evaluation(evaluated: &Evaluated, rules: Rules) -> Evaluation {
    let mut evaluation = Evaluation { total: exact_totals(&evaluated.tree.root, &evaluated.slots), ..Default::default() };
    for (((slot, count), metrics), input) in evaluated.tree.slots.iter().zip(slot_multipliers(&evaluated.tree)).zip(&evaluated.slots).zip(&evaluated.inputs) {
        if count == 0 {
            continue;
        }
        if rules.merged_kinds.contains(&slot.kind.as_str()) {
            let totals = evaluation.summed.entry(slot.kind.clone()).or_default();
            let values = [metrics.m.time_ms, metrics.m.flops, metrics.m.bytes];
            totals.iter_mut().zip(values).for_each(|(total, value)| *total += count as f64 * f64::from(value));
            continue;
        }
        let (runs, kernel, input) = (ran(metrics), kernel_text(&slot.kind, &slot.kernel_config), input.to_string());
        if runs {
            *evaluation.runs.entry([kernel, input, result_text(metrics, &slot.kernel_config)]).or_insert(0) += count;
        } else if !matches!(rules.ignored_idle, IgnoredIdle::All) {
            *evaluation.idle.entry([kernel, input, String::new()]).or_insert(0) += count;
        }
    }
    evaluation
}

/// (kind, config) → how often one iteration visits it, for every slot of a tree.
fn built_kernels(tree: &CostTree) -> BTreeMap<String, u64> {
    let mut counts = BTreeMap::new();
    for (slot, count) in tree.slots.iter().zip(slot_multipliers(tree)) {
        *counts.entry(kernel_text(&slot.kind, &slot.kernel_config)).or_insert(0) += count;
    }
    counts
}

// ───────────────────────── telling two sides apart ─────────────────────────

fn relative(expected: f64, actual: f64) -> f64 {
    if expected == actual { 0.0 } else { (actual - expected).abs() / expected.abs().max(actual.abs()) }
}

/// `path: golden → now` of every JSON field that differs.
fn json_differences(path: &str, expected: &Value, actual: &Value, lines: &mut Vec<String>) {
    match (expected, actual) {
        (Value::Object(expected), Value::Object(actual)) => {
            let names: BTreeSet<&String> = expected.keys().chain(actual.keys()).collect();
            for name in names {
                json_differences(&format!("{path}.{name}"), expected.get(name).unwrap_or(&Value::Null), actual.get(name).unwrap_or(&Value::Null), lines);
            }
        }
        (Value::Array(expected), Value::Array(actual)) if expected.len() == actual.len() => {
            expected.iter().zip(actual).enumerate().for_each(|(index, (expected, actual))| json_differences(&format!("{path}[{index}]"), expected, actual, lines));
        }
        _ if expected == actual => {}
        _ => lines.push(format!("{}: {} → {}", path.trim_start_matches('.'), clip(&expected.to_string()), clip(&actual.to_string()))),
    }
}

fn text_differences(expected: &str, actual: &str) -> Vec<String> {
    let mut lines = Vec::new();
    let parse = |text: &str| serde_json::from_str(text).unwrap_or(Value::Null);
    json_differences("", &parse(expected), &parse(actual), &mut lines);
    lines
}

/// `field golden → now (+1.2%)` of every field of a result that differs.
fn result_differences(expected: &str, actual: &str) -> Vec<String> {
    let fields = |text: &str| text.split(' ').filter_map(|field| field.split_once('=')).map(|(name, value)| (name.to_string(), value.to_string())).collect::<BTreeMap<_, _>>();
    let (expected, actual) = (fields(expected), fields(actual));
    let names: BTreeSet<&String> = expected.keys().chain(actual.keys()).collect();
    names.into_iter().filter(|name| expected.get(*name) != actual.get(*name)).map(|name| {
        let text = |side: &BTreeMap<String, String>| side.get(name).cloned().unwrap_or_else(|| "none".to_string());
        let number = |side: &BTreeMap<String, String>| side.get(name).and_then(|value| value.parse::<f64>().ok());
        let change = match (number(&expected), number(&actual)) {
            (Some(expected), Some(actual)) if expected != 0.0 => format!(" ({:+.3}%)", 100.0 * (actual / expected - 1.0)),
            _ => String::new(),
        };
        format!("{name} {} → {}{change}", text(&expected), text(&actual))
    }).collect()
}

fn clip(text: &str) -> String {
    const LONGEST: usize = 260;
    if text.chars().count() <= LONGEST { text.to_string() } else { format!("{}…", text.chars().take(LONGEST).collect::<String>()) }
}

fn split_kernel(kernel: &str) -> (&str, &str) {
    kernel.split_once(' ').unwrap_or((kernel, ""))
}

/// The entries whose counts differ, as one line per kernel: which one, how many more or fewer, and the fields that changed. An entry
/// only one side has is matched to the closest entry only the other side has: same kernel and input, same kernel, then same kind.
fn count_differences(expected: &BTreeMap<[String; 3], u64>, actual: &BTreeMap<[String; 3], u64>) -> Vec<String> {
    let mut lines = Vec::new();
    let mut gone: Vec<(&[String; 3], u64)> = Vec::new();
    for (key, &count) in expected {
        match actual.get(key) {
            Some(&now) if now == count => {}
            Some(&now) => lines.push(format!("×{count} → ×{now}  {}  input={}", clip(&key[0]), clip(&key[1]))),
            None => gone.push((key, count)),
        }
    }
    let mut new: Vec<(&[String; 3], u64)> = actual.iter().filter(|(key, _)| !expected.contains_key(*key)).map(|(key, &count)| (key, count)).collect();
    let kind = |key: &[String; 3]| split_kernel(&key[0]).0.to_string();
    let closeness: [&dyn Fn(&[String; 3], &[String; 3]) -> bool; 3] =
        [&|left, right| left[0] == right[0] && left[1] == right[1], &|left, right| left[0] == right[0], &|left, right| kind(left) == kind(right)];
    for close in closeness {
        gone.retain(|&(before, count)| {
            let Some(index) = new.iter().position(|(after, _)| close(before, after)) else { return true };
            let (after, now) = new.remove(index);
            let mut changes = Vec::new();
            if count != now {
                changes.push(format!("×{count} → ×{now}"));
            }
            changes.extend(text_differences(split_kernel(&before[0]).1, split_kernel(&after[0]).1).into_iter().map(|line| format!("config {line}")));
            changes.extend(text_differences(&before[1], &after[1]).into_iter().map(|line| format!("input {line}")));
            changes.extend(result_differences(&before[2], &after[2]));
            lines.push(format!("{}  input={}\n        {}", clip(&before[0]), clip(&before[1]), changes.join("\n        ")));
            false
        });
    }
    lines.extend(gone.iter().map(|(key, count)| format!("missing ×{count}  {}  input={}  {}", clip(&key[0]), clip(&key[1]), key[2])));
    lines.extend(new.iter().map(|(key, count)| format!("extra ×{count}  {}  input={}  {}", clip(&key[0]), clip(&key[1]), key[2])));
    lines
}

/// Takes the slots [`Golden::ignoring_zero_row_inputs_of`] leaves out, as many on both sides.
fn without_zero_rows(kinds: &[&str], expected: &mut BTreeMap<[String; 3], u64>, actual: &mut BTreeMap<[String; 3], u64>) {
    let has_rows = |input: &str| !matches!(serde_json::from_str(input), Ok(Value::Object(fields)) if fields.values().all(|value| *value == 0));
    let zero_rows: Vec<[String; 3]> = expected.keys().filter(|[kernel, input, _]| kinds.contains(&split_kernel(kernel).0) && !has_rows(input)).cloned().collect();
    for key in zero_rows {
        let mut left = expected.remove(&key).unwrap();
        for (_, count) in actual.iter_mut().filter(|(other, _)| other[0] == key[0] && !expected.contains_key(*other)) {
            let taken = left.min(*count);
            (left, *count) = (left - taken, *count - taken);
        }
        actual.retain(|_, count| *count > 0);
        if left > 0 {
            expected.insert(key, left);
        }
    }
}

fn evaluation_differences(rules: Rules, expected: &Evaluation, actual: &Evaluation) -> Vec<String> {
    let mut lines = count_differences(&expected.runs, &actual.runs);
    let (mut expected_idle, mut actual_idle) = (expected.idle.clone(), actual.idle.clone());
    if let IgnoredIdle::ZeroRows(kinds) = rules.ignored_idle {
        without_zero_rows(kinds, &mut expected_idle, &mut actual_idle);
    }
    lines.extend(count_differences(&expected_idle, &actual_idle).into_iter().map(|line| format!("(did not run) {line}")));
    let kinds: BTreeSet<&String> = expected.summed.keys().chain(actual.summed.keys()).collect();
    let totals = kinds.into_iter().map(|kind| {
        let of = |side: &Evaluation| side.summed.get(kind).copied().unwrap_or_default();
        (format!("sum of {kind}"), of(expected), of(actual))
    });
    let tolerance = if expected.summed.is_empty() { TOTAL_TOLERANCE } else { MERGED_TOLERANCE };
    for (what, expected, actual) in totals.chain([("total".to_string(), expected.total, actual.total)]) {
        for (index, metric) in ["time_ms", "flops", "bytes"].iter().enumerate() {
            if relative(expected[index], actual[index]) > tolerance {
                lines.push(format!("{what}: {metric} {:?} → {:?} ({:+.4}%)", expected[index], actual[index], 100.0 * (actual[index] / expected[index] - 1.0)));
            }
        }
    }
    lines
}

fn built_differences(expected: &BTreeMap<String, u64>, actual: &BTreeMap<String, u64>) -> Vec<String> {
    let entries = |side: &BTreeMap<String, u64>| side.iter().map(|(kernel, count)| ([kernel.clone(), "{}".to_string(), String::new()], *count)).collect();
    count_differences(&entries(expected), &entries(actual))
}

/// Fractions as the shortest text that reads back to the same f64: serde_json's own float parser may land one ulp off.
fn exact_floats(value: Value) -> Value {
    match value {
        Value::Number(number) if number.is_f64() => Value::String(number.to_string()),
        Value::Array(values) => values.into_iter().map(exact_floats).collect(),
        Value::Object(fields) => fields.into_iter().map(|(name, value)| (name, exact_floats(value))).collect(),
        other => other,
    }
}

fn answer_differences(expected: &Value, actual: &Value) -> Vec<String> {
    let mut lines = Vec::new();
    json_differences("", expected, actual, &mut lines);
    lines
}

// ───────────────────────── the test's handle ─────────────────────────

/// One golden file a test records or checks. Differences are collected and reported together by [`Golden::finish`].
pub struct Golden {
    name: String,
    rules: Rules,
    /// The file on disk; when recording, only to report what changed.
    stored: Option<Document>,
    recorder: Option<Recorder>,
    seen: BTreeSet<String>,
    failures: Vec<(String, Vec<String>)>,
    /// The largest rounding of an f32 total seen, as [`TOTAL_ROUNDING`] counts it.
    most_rounding: f64,
    finished: bool,
}

impl Golden {
    pub fn open(name: &str) -> Self {
        let recording = std::env::var_os(RECORD).is_some_and(|value| value == "1");
        let stored = read(name);
        assert!(recording || stored.is_some(), "{} does not exist: record it with `just update-arch-golden` (tests/golden/arch/README.md)", path(name).display());
        Golden { name: name.to_string(), rules: Rules::default(), stored, recorder: recording.then(Recorder::default), seen: BTreeSet::new(), failures: Vec::new(), most_rounding: 0.0, finished: false }
    }

    /// Leaves out the slots that did not run, for an arch whose placeholder Input there the DSL program does not reproduce.
    pub fn ignoring_idle_slots(mut self) -> Self {
        self.rules.ignored_idle = IgnoredIdle::All;
        self
    }

    /// Of the slots of these kinds that did not run, leaves out those the hand-written arch gives an Input of zero rows: the DSL
    /// program gives the rows the branch would have had.
    pub fn ignoring_zero_row_inputs_of(mut self, kinds: &'static [&'static str]) -> Self {
        self.rules.ignored_idle = IgnoredIdle::ZeroRows(kinds);
        self
    }

    /// Compares these kinds by their sum: the hand-written arch merges several layers into one averaged slot, the DSL program does not.
    pub fn summing(mut self, merged_kinds: &'static [&'static str]) -> Self {
        self.rules.merged_kinds = merged_kinds;
        self
    }

    /// The file the values are held to: the one on disk, or the one being recorded.
    fn reference(&self) -> &Document {
        self.recorder.as_ref().map(|recorder| &recorder.document).or(self.stored.as_ref()).unwrap()
    }

    fn report(&mut self, side: &str, context: &str, lines: Vec<String>) {
        if !lines.is_empty() {
            self.failures.push((format!("{side}: {context}"), lines));
        }
    }

    /// Holds one value to the reference. A recording takes the first value given for a context: the hand-written arch's while there
    /// is one, the DSL program's after.
    fn hold<T>(&mut self, side: &str, section: &str, context: &str, value: T, stored: impl Fn(&Document) -> Option<T>, record: impl FnOnce(&mut Recorder, &T), differences: impl Fn(&T, &T) -> Vec<String>) {
        self.seen.insert(named(section, context));
        match stored(self.reference()) {
            Some(expected) => self.report(side, context, differences(&expected, &value)),
            None => match &mut self.recorder {
                Some(recorder) => record(recorder, &value),
                None => self.report(side, context, vec!["the golden file does not have this context".to_string()]),
            },
        }
    }

    fn hold_evaluation(&mut self, side: &str, context: &str, evaluated: &Evaluated) {
        let value = evaluation(evaluated, self.rules);
        let rules = self.rules;
        self.check_f32_total(side, context, &value, evaluated);
        self.hold(side, EVALUATION, context, value, |document| document.evaluation(context), |recorder, value| recorder.evaluation(context, value), |expected, actual| evaluation_differences(rules, expected, actual));
    }

    /// The f32 total the model returns is the f64 one up to rounding, so the totals of two models are within twice this.
    fn check_f32_total(&mut self, side: &str, context: &str, value: &Evaluation, evaluated: &Evaluated) {
        let returned = [evaluated.total.m.time_ms, evaluated.total.m.flops, evaluated.total.m.bytes].map(f64::from);
        let steps = |index: usize| relative(value.total[index], returned[index]) / f64::from(f32::EPSILON);
        self.most_rounding = (0..3).map(steps).fold(self.most_rounding, f64::max);
        let lines = (0..3).filter(|&index| steps(index) > TOTAL_ROUNDING)
            .map(|index| format!("the returned total [time_ms, flops, bytes][{index}] is {}, its slots add up to {}", returned[index], value.total[index])).collect();
        self.report(side, context, lines);
    }

    /// What the hand-written arch ran.
    pub fn original(&mut self, context: &str, evaluated: &Evaluated) {
        self.hold_evaluation(ORIGINAL, context, evaluated);
    }

    /// What the DSL program ran.
    pub fn check(&mut self, context: &str, evaluated: &Evaluated) {
        self.hold_evaluation(DSL, context, evaluated);
    }

    /// Every kernel the hand-written arch builds, whether or not a batch runs it.
    pub fn original_kernels(&mut self, context: &str, tree: &CostTree) {
        let counts = built_kernels(tree);
        self.hold(ORIGINAL, BUILT, context, counts, |document| document.built(context), |recorder, value| recorder.built(context, value), built_differences);
    }

    /// Every kernel the DSL program builds: the same ones, as often.
    pub fn check_kernels(&mut self, context: &str, tree: &CostTree) {
        let counts = built_kernels(tree);
        self.hold(DSL, BUILT, context, counts, |document| document.built(context), |recorder, value| recorder.built(context, value), built_differences);
    }

    /// For a hand-written arch that also builds slots it never runs: the DSL program builds no other kernel. Kinds compared by their sum are
    /// left out.
    pub fn check_no_other_kernels(&mut self, context: &str, tree: &CostTree) {
        let counts = built_kernels(tree);
        let merged_kinds = self.rules.merged_kinds;
        self.hold(DSL, BUILT, context, counts, |document| document.built(context), |recorder, value| recorder.built(context, value), |expected, actual| {
            actual.iter().filter(|(kernel, _)| !merged_kinds.contains(&split_kernel(kernel).0)).filter_map(|(kernel, count)| match expected.get(kernel) {
                None => Some(format!("extra ×{count}  {}", clip(kernel))),
                Some(_) => None,
            }).collect()
        });
    }

    /// Anything else the hand-written arch answers.
    pub fn original_answer(&mut self, context: &str, answer: impl Serialize) {
        self.hold_answer(ORIGINAL, context, answer);
    }

    pub fn check_answer(&mut self, context: &str, answer: impl Serialize) {
        self.hold_answer(DSL, context, answer);
    }

    fn hold_answer(&mut self, side: &str, context: &str, answer: impl Serialize) {
        self.hold(side, ANSWER, context, exact_floats(serde_json::to_value(answer).unwrap()), |document| document.answers.get(context).cloned(),
            |recorder, value| { recorder.document.answers.insert(context.to_string(), value.clone()); }, answer_differences);
    }

    /// Times a model adds up in f32, in its own order.
    pub fn original_times(&mut self, context: &str, times_ms: &[f64]) {
        self.hold_times(ORIGINAL, context, times_ms);
    }

    pub fn check_times(&mut self, context: &str, times_ms: &[f64]) {
        self.hold_times(DSL, context, times_ms);
    }

    fn hold_times(&mut self, side: &str, context: &str, times_ms: &[f64]) {
        let close = |expected: &Value, actual: &Value| relative(expected.as_f64().unwrap(), actual.as_f64().unwrap()) <= F32_SUM_TOLERANCE;
        self.hold(side, ANSWER, context, Value::from(times_ms), |document| document.answers.get(context).cloned(),
            |recorder, value| { recorder.document.answers.insert(context.to_string(), value.clone()); }, |expected, actual| {
                let same = matches!((expected, actual), (Value::Array(expected), Value::Array(actual)) if expected.len() == actual.len() && expected.iter().zip(actual).all(|(expected, actual)| close(expected, actual)));
                if same { Vec::new() } else { answer_differences(expected, actual) }
            });
    }

    /// Panics with every difference found; a recording without any is written. Every test ends with it.
    pub fn finish(mut self) {
        self.finished = true;
        if self.recorder.is_none() {
            let stored = self.stored.as_ref().unwrap();
            let unvisited: Vec<String> = stored.contexts().filter(|context| !self.seen.contains(context)).collect();
            for context in unvisited {
                self.failures.push((context, vec!["the test no longer reaches this context of the golden file".to_string()]));
            }
        }
        if !self.failures.is_empty() {
            let shown: Vec<String> = self.failures.iter().take(SHOWN_CONTEXTS).map(|(context, lines)| format!("── {context}\n{}", shown_lines(lines))).collect();
            panic!("golden {}: {} of {} comparisons differ (golden → now){}\n{}\nIf the change is intended: tests/golden/arch/README.md", self.name, self.failures.len(), self.seen.len(),
                if self.failures.len() > SHOWN_CONTEXTS { format!(", the first {SHOWN_CONTEXTS}") } else { String::new() }, shown.join("\n"));
        }
        if let Some(recorder) = &self.recorder {
            print_changes(&self.name, self.stored.as_ref(), &recorder.document);
            if self.stored.as_ref() != Some(&recorder.document) {
                write(&self.name, &recorder.document);
            }
        } else {
            println!("golden {}: {} comparisons agree, f32 totals within {:.1} epsilon", self.name, self.seen.len(), self.most_rounding);
        }
    }
}

const ORIGINAL: &str = "hand-written arch";
const DSL: &str = "DSL program";

const EVALUATION: &str = "evaluation";
const BUILT: &str = "kernels";
const ANSWER: &str = "answer";

fn named(section: &str, context: &str) -> String {
    format!("{section} of {context}")
}

impl Drop for Golden {
    fn drop(&mut self) {
        assert!(self.finished || std::thread::panicking(), "golden {}: the test did not call finish()", self.name);
    }
}

impl Document {
    fn contexts(&self) -> impl Iterator<Item = String> + '_ {
        let names = |section, contexts: Vec<&String>| contexts.into_iter().map(|context| named(section, context)).collect::<Vec<_>>();
        [names(EVALUATION, self.evaluations.keys().collect()), names(BUILT, self.built.keys().collect()), names(ANSWER, self.answers.keys().collect())].into_iter().flatten()
    }
}

fn shown_lines(lines: &[String]) -> String {
    let more = lines.len().saturating_sub(SHOWN_LINES);
    let mut text = lines.iter().take(SHOWN_LINES).map(|line| format!("    {line}")).collect::<Vec<_>>().join("\n");
    if more > 0 {
        text += &format!("\n    … {more} more");
    }
    text
}

/// What a recording changes in the file it replaces: every context, then per kernel kind how many runs changed and by how much.
fn print_changes(name: &str, before: Option<&Document>, after: &Document) {
    let Some(before) = before else {
        println!("golden {name}: new, {} evaluations, {} kernel lists, {} answers", after.evaluations.len(), after.built.len(), after.answers.len());
        return;
    };
    let mut changed: Vec<(String, Vec<String>)> = Vec::new();
    let mut kinds: BTreeMap<String, u64> = BTreeMap::new();
    let mut note = |section: &str, context: &str, lines: Vec<String>| {
        if !lines.is_empty() {
            changed.push((named(section, context), lines));
        }
    };
    let both = |before: Vec<&String>, after: Vec<&String>| before.into_iter().chain(after).cloned().collect::<BTreeSet<String>>();
    for context in both(before.evaluations.keys().collect(), after.evaluations.keys().collect()) {
        note(EVALUATION, &context, match (before.evaluation(&context), after.evaluation(&context)) {
            (Some(before), Some(after)) => {
                for [kernel, ..] in after.runs.iter().filter(|(key, count)| before.runs.get(*key) != Some(count)).map(|(key, _)| key) {
                    *kinds.entry(split_kernel(kernel).0.to_string()).or_insert(0) += 1;
                }
                evaluation_differences(Rules::default(), &before, &after)
            }
            (before, _) => one_sided(before.is_some()),
        });
    }
    for context in both(before.built.keys().collect(), after.built.keys().collect()) {
        note(BUILT, &context, match (before.built(&context), after.built(&context)) {
            (Some(before), Some(after)) => built_differences(&before, &after),
            (before, _) => one_sided(before.is_some()),
        });
    }
    for context in both(before.answers.keys().collect(), after.answers.keys().collect()) {
        note(ANSWER, &context, match (before.answers.get(&context), after.answers.get(&context)) {
            (Some(before), Some(after)) => answer_differences(before, after),
            (before, _) => one_sided(before.is_some()),
        });
    }
    println!("golden {name}: {} of {} contexts changed; changed runs by kernel kind: {kinds:?}", changed.len(), before.contexts().chain(after.contexts()).collect::<BTreeSet<_>>().len());
    changed.iter().for_each(|(context, lines)| println!("── {context}\n{}", shown_lines(lines)));
}

fn one_sided(removed: bool) -> Vec<String> {
    vec![if removed { "removed" } else { "added" }.to_string()]
}
