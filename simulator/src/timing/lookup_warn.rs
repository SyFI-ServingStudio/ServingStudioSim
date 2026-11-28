//! Run-time warnings for kernel timing lookups that leave measured data.
//!
//! Every L1 cost query goes through [`Kernel::eval`](crate::timing::kernels::engine::Kernel),
//! and every answer carries [`CoverageFlags`]. A lookup outside the profiled
//! grid (or one that leaned on a masked cell, or found no data at all) sets
//! `EXTRAPOLATED` / `NO_COVERAGE`, but those bits only reach the `cost_log`
//! column, which nobody reads by default. A sweep grid that a config bound cuts
//! short (`mega_moe`'s `cut_at_capacity` at `max_tokens_per_rank`) then prices
//! every larger batch at the edge row with no visible sign.
//!
//! This module turns those flags into warnings. The hot path pays one byte
//! compare per lookup (`coverage != EMPTY`); only a flagged lookup enters the
//! `#[cold]` [`LookupSite::note`], which bumps relaxed atomics and, the first
//! time a `(kernel site, axis, side)` or `(site, masked/no-coverage)` key
//! fires, classifies it and logs one `WARN` line naming the kernel, backend,
//! requested coordinate vs the grid range, what the cache did (held the edge =
//! clamp, extended a line = extrapolate, ...) and how to fix it.
//!
//! [`summary`] gives the end-of-run tally (one line per key with its count and
//! the farthest coordinate requested); [`write_json`] writes it to
//! `<log_dir>/raw/lookup_warnings.json` for the analyzer and reports.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use crate::timing::cache::interp::CoverageFlags;

/// What a flagged lookup did, as reported in warnings and the JSON summary.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum LookupKind {
    /// Off the grid, and the answer equals the nearest edge point's: the
    /// input was priced as if it were the edge shape.
    Clamp,
    /// Off the grid, and the answer differs from the edge point's: a line,
    /// slope, bandwidth hold or launch split carried it past the data.
    Extrapolate,
    /// Inside the grid, but a bracketing cell was masked/dropped, so the
    /// answer is a renormalized blend of the surviving neighbours.
    MaskedCell,
    /// No backend had any data: the lookup was priced at zero.
    NoCoverage,
}

impl LookupKind {
    pub fn as_str(self) -> &'static str {
        match self {
            LookupKind::Clamp => "clamp",
            LookupKind::Extrapolate => "extrapolate",
            LookupKind::MaskedCell => "masked_cell",
            LookupKind::NoCoverage => "no_coverage",
        }
    }
}

/// Static facts about one kernel instance, gathered once on its first flagged
/// lookup (the hot path never builds this).
pub struct SiteInfo {
    /// `KernelSpec::KIND`.
    pub kernel: &'static str,
    /// The profile.db table the rows come from (`KernelSpec::profile_kind`).
    pub profile_kind: &'static str,
    /// Role name the kernel was built under (e.g. `decode.moe.mega`).
    pub name: String,
    pub gpu: String,
    /// Cache-coordinate labels, one per grid axis.
    pub axis_names: Vec<String>,
    /// `(min, max)` of each grid axis (identical for every backend).
    pub bounds: Vec<(f64, f64)>,
    /// Config fields that look like bounds feeding the grid
    /// (`max_tokens_per_rank=8192`, `max_model_len=...`), for the fix hint.
    pub config_bounds: Vec<String>,
}

/// Per-key counters. `extreme` holds the farthest coordinate requested on an
/// axis-side key (largest for `high`, smallest for `low`) as order-preserving
/// bits, so it updates with one `fetch_max`.
struct KeyStats {
    count: AtomicU64,
    extreme: AtomicU64,
    first: OnceLock<FirstFire>,
}

impl KeyStats {
    fn new() -> Self {
        Self {
            count: AtomicU64::new(0),
            extreme: AtomicU64::new(0),
            first: OnceLock::new(),
        }
    }
}

/// What the first lookup on a key looked like, kept for the summary.
#[derive(Clone, Debug)]
struct FirstFire {
    kind: LookupKind,
    backend: &'static str,
    policy: String,
    message: String,
}

/// One kernel instance's lookup-warning state. Shared (via the global
/// registry) by every `Kernel` built with the same kind, role, GPU and config,
/// so a role built in several pools warns once.
pub struct LookupSite {
    info: SiteInfo,
    /// Keys `2*axis` (below the grid) and `2*axis+1` (above), then
    /// `masked`, then `no_coverage`.
    keys: Vec<KeyStats>,
}

/// How the selected backend answers off-grid; filled by the engine on the
/// cold path for the warning text.
pub struct FireContext {
    pub backend: &'static str,
    /// Human description of the backend's off-grid policy.
    pub policy: String,
    /// The time the lookup returned.
    pub got_ms: f32,
    /// The selected backend's time at the input clamped into the grid.
    pub edge_ms: Option<f32>,
    /// Per axis, for an input past its top: the two measured points
    /// `((prev, ms), (last, ms))` a last-segment extension used.
    pub segments: Vec<Option<((f64, f32), (f64, f32))>>,
}

fn sortable(x: f64) -> u64 {
    let bits = x.to_bits();
    if bits >> 63 == 0 {
        bits | (1 << 63)
    } else {
        !bits
    }
}

fn unsortable(bits: u64) -> f64 {
    if bits >> 63 == 1 {
        f64::from_bits(bits & !(1 << 63))
    } else {
        f64::from_bits(!bits)
    }
}

fn fmt_num(x: f64) -> String {
    if x.fract() == 0.0 && x.abs() < 1e15 {
        format!("{}", x as i64)
    } else {
        format!("{x:.4}")
    }
}

impl LookupSite {
    pub fn new(info: SiteInfo) -> Self {
        let keys = (0..info.bounds.len() * 2 + 2)
            .map(|_| KeyStats::new())
            .collect();
        Self { info, keys }
    }

    pub fn info(&self) -> &SiteInfo {
        &self.info
    }

    fn masked_key(&self) -> usize {
        self.info.bounds.len() * 2
    }

    fn no_coverage_key(&self) -> usize {
        self.info.bounds.len() * 2 + 1
    }

    /// Record one flagged lookup at cache coordinates `coords`. `context` is
    /// called only when a key fires for the first time (to describe the
    /// backend's policy and read the edge value). Returns how many warnings
    /// this call emitted (0 on every repeat).
    #[cold]
    #[inline(never)]
    pub fn note(
        &self,
        coords: &[f64],
        coverage: CoverageFlags,
        context: impl FnOnce() -> FireContext,
    ) -> usize {
        // Keys this lookup hits, on the stack (no allocation per flagged lookup).
        let mut fired = [0usize; 18];
        let mut n_fired = 0usize;
        let mut push = |key: usize| {
            if n_fired < fired.len() {
                fired[n_fired] = key;
                n_fired += 1;
            }
        };
        let mut off_grid = false;
        if coverage.contains(CoverageFlags::NO_COVERAGE) {
            push(self.no_coverage_key());
        }
        for (axis, (&x, &(lo, hi))) in coords.iter().zip(&self.info.bounds).enumerate() {
            if x > hi {
                let key = &self.keys[2 * axis + 1];
                key.extreme.fetch_max(sortable(x), Ordering::Relaxed);
                push(2 * axis + 1);
                off_grid = true;
            } else if x < lo {
                let key = &self.keys[2 * axis];
                // Smallest wins: store the negation's sortable form.
                key.extreme.fetch_max(sortable(-x), Ordering::Relaxed);
                push(2 * axis);
                off_grid = true;
            }
        }
        if !off_grid
            && coverage.contains(CoverageFlags::EXTRAPOLATED)
            && !coverage.contains(CoverageFlags::NO_COVERAGE)
        {
            push(self.masked_key());
        }
        let mut emitted = 0;
        let mut context = Some(context);
        let mut ctx: Option<FireContext> = None;
        for &key_index in &fired[..n_fired] {
            let key = &self.keys[key_index];
            key.count.fetch_add(1, Ordering::Relaxed);
            if key.first.get().is_some() {
                continue;
            }
            if ctx.is_none() {
                ctx = context.take().map(|f| f());
            }
            let ctx = ctx.as_ref().expect("context taken once");
            let first = self.describe(key_index, coords, ctx);
            if key.first.set(first.clone()).is_ok() {
                tracing::warn!("{}", first.message);
                emitted += 1;
            }
        }
        emitted
    }

    fn describe(&self, key_index: usize, coords: &[f64], ctx: &FireContext) -> FirstFire {
        let info = &self.info;
        let coords_text = coords
            .iter()
            .enumerate()
            .map(|(i, x)| format!("{}={}", self.axis_name(i), fmt_num(*x)))
            .collect::<Vec<_>>()
            .join(", ");
        let ranges = info
            .bounds
            .iter()
            .enumerate()
            .map(|(i, (lo, hi))| {
                format!("{}∈[{}, {}]", self.axis_name(i), fmt_num(*lo), fmt_num(*hi))
            })
            .collect::<Vec<_>>()
            .join(", ");
        let got = ctx.got_ms;
        let head = format!(
            "[lookup-warning] kernel {} role '{}' backend={} gpu='{}'",
            info.kernel, info.name, ctx.backend, info.gpu
        );
        let bounds_hint = if info.config_bounds.is_empty() {
            String::new()
        } else {
            format!(
                "; config bounds feeding this grid: {}",
                info.config_bounds.join(", ")
            )
        };
        let (kind, message) = if key_index == self.no_coverage_key() {
            (
                LookupKind::NoCoverage,
                format!(
                    "{head}: NO COVERAGE at ({coords_text}), priced 0 ms. Grid: {ranges}. \
                     Fix: profile the missing `{}` rows for this config on '{}'.",
                    info.profile_kind, info.gpu
                ),
            )
        } else if key_index == self.masked_key() {
            (
                LookupKind::MaskedCell,
                format!(
                    "{head}: lookup at ({coords_text}) leaned on a masked/dropped grid cell; \
                     priced {got:.4} ms from a renormalized blend of the surviving neighbours \
                     (substitution). Grid: {ranges}. Fix: if the shape is physically reachable, \
                     profile the dropped `{}` rows (or unmask them in infeasible_mask).",
                    info.profile_kind
                ),
            )
        } else {
            let axis = key_index / 2;
            let above = key_index % 2 == 1;
            let (lo, hi) = info.bounds[axis];
            let edge_value = if above { hi } else { lo };
            let edge_time = ctx.edge_ms;
            let clamped = edge_time.is_some_and(|edge| {
                (edge - got).abs() <= 1e-3 * edge.abs().max(got.abs()).max(1e-9)
            });
            let kind = if clamped {
                LookupKind::Clamp
            } else {
                LookupKind::Extrapolate
            };
            let what = match (kind, edge_time) {
                (LookupKind::Clamp, Some(edge)) => format!(
                    "CLAMPED: priced {got:.4} ms = the edge point's {edge:.4} ms, as if \
                     {}={}",
                    self.axis_name(axis),
                    fmt_num(edge_value)
                ),
                (_, Some(edge)) => format!(
                    "EXTRAPOLATED: priced {got:.4} ms vs {edge:.4} ms at the edge {}={} \
                     ({:.2}x)",
                    self.axis_name(axis),
                    fmt_num(edge_value),
                    if edge > 0.0 { got / edge } else { f32::NAN }
                ),
                (_, None) => format!("EXTRAPOLATED: priced {got:.4} ms"),
            };
            let what = match ctx.segments.get(axis).copied().flatten() {
                Some(((x0, t0), (x1, t1))) if above => format!(
                    "{what}; linear from the last two measured points {}={} ({t0:.4} ms) and \
                     {}={} ({t1:.4} ms)",
                    self.axis_name(axis),
                    fmt_num(x0),
                    self.axis_name(axis),
                    fmt_num(x1)
                ),
                _ => what,
            };
            let fix = if above {
                format!(
                    "Fix: extend the `{}` sweep axis '{}' past {} (profile rows up to at least \
                     that value on '{}', and raise the config bound that cuts the grid){}",
                    info.kernel,
                    self.axis_name(axis),
                    fmt_num(coords[axis]),
                    info.gpu,
                    bounds_hint
                )
            } else {
                format!(
                    "Fix: extend the `{}` sweep axis '{}' down to {} (profile the smaller rows on \
                     '{}'){}",
                    info.kernel,
                    self.axis_name(axis),
                    fmt_num(coords[axis]),
                    info.gpu,
                    bounds_hint
                )
            };
            (
                kind,
                format!(
                    "{head}: input off the profiled grid: {}={} is {} the grid {} {} \
                     (full input {coords_text}; grid {ranges}). {what}. Off-grid policy: {}. \
                     {fix}. (Further hits on this key are counted in the end-of-run summary \
                     and raw/lookup_warnings.json.)",
                    self.axis_name(axis),
                    fmt_num(coords[axis]),
                    if above { "above" } else { "below" },
                    if above { "max" } else { "min" },
                    fmt_num(edge_value),
                    ctx.policy
                ),
            )
        };
        FirstFire {
            kind,
            backend: ctx.backend,
            policy: ctx.policy.clone(),
            message,
        }
    }

    fn axis_name(&self, axis: usize) -> String {
        self.info
            .axis_names
            .get(axis)
            .cloned()
            .unwrap_or_else(|| format!("axis{axis}"))
    }

    /// Number of distinct keys that have warned (for tests and the summary).
    pub fn warned_keys(&self) -> usize {
        self.keys
            .iter()
            .filter(|key| key.first.get().is_some())
            .count()
    }

    /// One summary entry per key that fired.
    pub fn entries(&self) -> Vec<SummaryEntry> {
        let n_axes = self.info.bounds.len();
        self.keys
            .iter()
            .enumerate()
            .filter_map(|(index, key)| {
                let first = key.first.get()?;
                let (axis, side, edge, farthest) = if index < 2 * n_axes {
                    let axis = index / 2;
                    let above = index % 2 == 1;
                    let raw = unsortable(key.extreme.load(Ordering::Relaxed));
                    let farthest = if above { raw } else { -raw };
                    let (lo, hi) = self.info.bounds[axis];
                    (
                        Some(self.axis_name(axis)),
                        Some(if above { "above" } else { "below" }),
                        Some(if above { hi } else { lo }),
                        Some(farthest),
                    )
                } else {
                    (None, None, None, None)
                };
                Some(SummaryEntry {
                    kernel: self.info.kernel,
                    profile_kind: self.info.profile_kind,
                    role: self.info.name.clone(),
                    gpu: self.info.gpu.clone(),
                    backend: first.backend,
                    kind: first.kind,
                    axis,
                    side,
                    grid_edge: edge,
                    farthest_requested: farthest,
                    count: key.count.load(Ordering::Relaxed),
                    policy: first.policy.clone(),
                    config_bounds: self.info.config_bounds.clone(),
                    first_warning: first.message.clone(),
                })
            })
            .collect()
    }
}

/// One `(site, key)` row of the end-of-run summary / `lookup_warnings.json`.
#[derive(Clone, Debug, serde::Serialize)]
pub struct SummaryEntry {
    pub kernel: &'static str,
    pub profile_kind: &'static str,
    pub role: String,
    pub gpu: String,
    pub backend: &'static str,
    pub kind: LookupKind,
    pub axis: Option<String>,
    pub side: Option<&'static str>,
    pub grid_edge: Option<f64>,
    pub farthest_requested: Option<f64>,
    pub count: u64,
    pub policy: String,
    pub config_bounds: Vec<String>,
    pub first_warning: String,
}

type Registry = Mutex<HashMap<String, Arc<LookupSite>>>;

fn registry() -> &'static Registry {
    static REGISTRY: OnceLock<Registry> = OnceLock::new();
    REGISTRY.get_or_init(|| Mutex::new(HashMap::new()))
}

/// The shared site for `key` (kind + role + GPU + config hash), created from
/// `info` on first use. Called once per kernel instance, on its first flagged
/// lookup.
pub fn site(key: String, info: impl FnOnce() -> SiteInfo) -> Arc<LookupSite> {
    let mut map = registry().lock().unwrap_or_else(|e| e.into_inner());
    Arc::clone(
        map.entry(key)
            .or_insert_with(|| Arc::new(LookupSite::new(info()))),
    )
}

/// Every key that fired this run, most hits first.
pub fn summary() -> Vec<SummaryEntry> {
    let map = registry().lock().unwrap_or_else(|e| e.into_inner());
    let mut entries: Vec<SummaryEntry> = map.values().flat_map(|site| site.entries()).collect();
    entries.sort_by(|a, b| {
        b.count
            .cmp(&a.count)
            .then_with(|| a.kernel.cmp(b.kernel))
            .then_with(|| a.role.cmp(&b.role))
    });
    entries
}

/// Log the end-of-run tally: one `WARN` line per fired key (or one `INFO`
/// line saying every lookup stayed on measured data).
pub fn log_summary() -> Vec<SummaryEntry> {
    let entries = summary();
    if entries.is_empty() {
        tracing::info!("[lookup-summary] every kernel lookup stayed inside its profiled grid");
        return entries;
    }
    let total: u64 = entries.iter().map(|e| e.count).sum();
    tracing::warn!(
        "[lookup-summary] {} distinct kernel lookup keys left measured data ({} lookups in total); \
         affected costs are clamped/extrapolated, see raw/lookup_warnings.json",
        entries.len(),
        total
    );
    for e in &entries {
        let where_ = match (&e.axis, e.side, e.grid_edge, e.farthest_requested) {
            (Some(axis), Some(side), Some(edge), Some(far)) => format!(
                " {axis} {side} grid edge {} (farthest requested {})",
                fmt_num(edge),
                fmt_num(far)
            ),
            _ => String::new(),
        };
        tracing::warn!(
            "[lookup-summary]   {:>10} x {} {} '{}' backend={}{}{}",
            e.count,
            e.kind.as_str().to_uppercase(),
            e.kernel,
            e.role,
            e.backend,
            where_,
            if e.config_bounds.is_empty() {
                String::new()
            } else {
                format!(" [{}]", e.config_bounds.join(", "))
            }
        );
    }
    entries
}

/// Write `<log_dir>/raw/lookup_warnings.json` (always, so an empty list
/// positively says "no lookup left the grid").
pub fn write_json(log_dir: &std::path::Path, entries: &[SummaryEntry]) -> anyhow::Result<()> {
    let raw = log_dir.join("raw");
    std::fs::create_dir_all(&raw)?;
    let doc = serde_json::json!({
        "schema_version": 1,
        "total_lookups": entries.iter().map(|e| e.count).sum::<u64>(),
        "entries": entries,
    });
    std::fs::write(
        raw.join("lookup_warnings.json"),
        serde_json::to_string_pretty(&doc)?,
    )?;
    Ok(())
}

/// Config fields whose name marks them as a bound on a grid axis, as
/// `name=value` strings, from a `describe_config` / `identity` JSON.
pub fn config_bounds(config: &serde_json::Value) -> Vec<String> {
    let mut out = Vec::new();
    if let Some(fields) = config.as_object() {
        for (name, value) in fields {
            let lower = name.to_ascii_lowercase();
            let is_bound = ["max_", "budget", "capacity", "limit", "capture", "_cap"]
                .iter()
                .any(|needle| lower.contains(needle));
            if !is_bound {
                continue;
            }
            let text = match value {
                serde_json::Value::Number(n) => n.to_string(),
                serde_json::Value::String(s) => s.clone(),
                serde_json::Value::Bool(b) => b.to_string(),
                // A `Dim` serializes as an object with its value.
                serde_json::Value::Object(map) => match map.get("value") {
                    Some(v) => v.to_string(),
                    None => continue,
                },
                _ => continue,
            };
            out.push(format!("{name}={text}"));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn site_1d() -> LookupSite {
        LookupSite::new(SiteInfo {
            kernel: "test_kernel",
            profile_kind: "test_kernel",
            name: "role".into(),
            gpu: "gpu".into(),
            axis_names: vec!["num_tokens".into()],
            bounds: vec![(1.0, 8192.0)],
            config_bounds: vec!["max_tokens_per_rank=8192".into()],
        })
    }

    #[test]
    fn sortable_round_trips_and_orders() {
        for x in [-3.5, -0.0, 0.0, 1.0, 8192.0, 1e9] {
            assert_eq!(unsortable(sortable(x)), x);
        }
        assert!(sortable(-1.0) < sortable(0.0));
        assert!(sortable(2.0) < sortable(16384.0));
    }

    #[test]
    fn repeat_hits_count_but_warn_once() {
        let site = site_1d();
        let mut emitted = 0;
        for x in [16384.0, 12288.0, 32768.0] {
            emitted += site.note(&[x], CoverageFlags::EXTRAPOLATED, || FireContext {
                backend: "b",
                policy: "p".into(),
                got_ms: 1.6,
                edge_ms: Some(1.6),
                segments: vec![None],
            });
        }
        assert_eq!(emitted, 1);
        let entries = site.entries();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].kind, LookupKind::Clamp);
        assert_eq!(entries[0].count, 3);
        assert_eq!(entries[0].farthest_requested, Some(32768.0));
        assert!(entries[0]
            .first_warning
            .contains("max_tokens_per_rank=8192"));
    }

    #[test]
    fn config_bounds_picks_bound_like_fields() {
        let bounds = config_bounds(&serde_json::json!({
            "max_tokens_per_rank": 8192, "hidden_size": 4096, "max_model_len": {"value": 1024}
        }));
        assert_eq!(
            bounds,
            vec!["max_tokens_per_rank=8192", "max_model_len=1024"]
        );
    }
}
