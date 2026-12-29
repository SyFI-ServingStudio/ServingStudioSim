//! Warnings for kernel timing lookups that leave measured data.
//!
//! Every L1 cost query goes through [`Kernel::eval`](crate::kernels::Kernel),
//! and every answer carries [`CoverageFlags`]. A lookup past the profiled grid,
//! one that leaned on a masked cell, one past the cells its backend's code can
//! run (reach), or one no backend covers sets `EXTRAPOLATED` / `NO_COVERAGE`,
//! which otherwise only reach the `cost_log` column. This module turns them
//! into warnings.
//!
//! The hot path pays one compare per lookup (`coverage` non-empty); only a
//! flagged lookup enters the `#[cold]` [`LookupSite::note`], which bumps relaxed
//! atomics and, the first time a `(kernel site, axis, side)`, `(site, masked)`,
//! `(site, reach)` or `(site, no coverage)` key fires, logs one `WARN` naming the kernel,
//! backend, requested coordinate against the grid range and what the cache did.
//! [`log_summary`] gives the end-of-run tally and [`write_json`] writes it to
//! `<log_dir>/raw/lookup_warnings.json`.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use crate::cache::interp::CoverageFlags;

/// What a flagged lookup did.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum LookupKind {
    /// Off the grid, answered with the nearest edge point's value.
    Clamp,
    /// Off the grid, answered with a value carried past the data (a line, a
    /// slope, a held bandwidth or a launch split).
    Extrapolate,
    /// Inside the grid, but a bracketing cell was masked or dropped: read past
    /// the plane of the surviving neighbours, or their average.
    MaskedCell,
    /// No backend had data: a placeholder zero, which ends a run.
    NoCoverage,
    /// The selected backend's code cannot run the grid cells around the input
    /// (`KernelSpec::backend_runs`), and no backend that can reached it: an
    /// extrapolation from the cells it runs.
    Reach,
}

/// Facts about one kernel instance, gathered on its first flagged lookup.
pub struct SiteInfo {
    /// `KernelSpec::KIND`.
    pub kernel: &'static str,
    /// The profile.db table the rows come from.
    pub profile_kind: &'static str,
    /// Role name the kernel was built under.
    pub role: String,
    pub gpu: String,
    /// One label per cache axis.
    pub axis_names: Vec<String>,
    /// `(min, max)` of each cache axis.
    pub bounds: Vec<(f64, f64)>,
}

/// What the engine knows about a lookup when one of its keys first fires.
pub struct FireContext {
    pub backend: &'static str,
    /// Whether any listed backend's code can run the input.
    pub runs: bool,
    /// The backend's off-grid rule, in words.
    pub policy: String,
    /// The time the lookup returned.
    pub got_ms: f32,
    /// The selected backend's time at the input clamped into the grid.
    pub edge_ms: Option<f32>,
}

struct Key {
    count: AtomicU64,
    /// Farthest coordinate requested (largest above, smallest below), as
    /// order-preserving bits so one `fetch_max` updates it.
    extreme: AtomicU64,
    first: OnceLock<First>,
}

#[derive(Clone)]
struct First {
    kind: LookupKind,
    backend: &'static str,
    policy: String,
    message: String,
}

/// One kernel instance's warning state, shared through the registry by every
/// `Kernel` built with the same kind, role, GPU and config.
pub struct LookupSite {
    info: SiteInfo,
    /// `2 * axis` below the grid, `2 * axis + 1` above, then masked, then no
    /// coverage, then reach.
    keys: Vec<Key>,
}

/// `x`'s bits, ordered as `x` is.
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
        let keys = (0..info.bounds.len() * 2 + 3)
            .map(|_| Key {
                count: AtomicU64::new(0),
                extreme: AtomicU64::new(0),
                first: OnceLock::new(),
            })
            .collect();
        Self { info, keys }
    }

    fn masked_key(&self) -> usize {
        self.info.bounds.len() * 2
    }

    fn no_coverage_key(&self) -> usize {
        self.info.bounds.len() * 2 + 1
    }

    fn reach_key(&self) -> usize {
        self.info.bounds.len() * 2 + 2
    }

    fn axis_name(&self, axis: usize) -> &str {
        self.info.axis_names.get(axis).map_or("axis", String::as_str)
    }

    /// Count one flagged lookup at cache coordinates `coords`; `beyond_reach`
    /// says the selected backend's code cannot run the cells around it.
    /// `context` runs only when a key fires for the first time. Returns the
    /// warnings emitted.
    #[cold]
    #[inline(never)]
    pub fn note(
        &self,
        coords: &[f64],
        coverage: CoverageFlags,
        beyond_reach: bool,
        context: impl FnOnce() -> FireContext,
    ) -> usize {
        let mut fired = Vec::new();
        if coverage.contains(CoverageFlags::NO_COVERAGE) {
            fired.push(self.no_coverage_key());
        } else if beyond_reach {
            fired.push(self.reach_key());
        }
        let mut off_grid = false;
        for (axis, (&x, &(lo, hi))) in coords.iter().zip(&self.info.bounds).enumerate() {
            let (key, extreme) = if x > hi {
                (2 * axis + 1, x)
            } else if x < lo {
                (2 * axis, -x)
            } else {
                continue;
            };
            self.keys[key].extreme.fetch_max(sortable(extreme), Ordering::Relaxed);
            fired.push(key);
            off_grid = true;
        }
        if !off_grid
            && !beyond_reach
            && coverage.contains(CoverageFlags::EXTRAPOLATED)
            && !coverage.contains(CoverageFlags::NO_COVERAGE)
        {
            fired.push(self.masked_key());
        }
        let mut context = Some(context);
        let mut ctx = None;
        let mut emitted = 0;
        for key_index in fired {
            let key = &self.keys[key_index];
            key.count.fetch_add(1, Ordering::Relaxed);
            if key.first.get().is_some() {
                continue;
            }
            let ctx: &FireContext = ctx.get_or_insert_with(|| (context.take().unwrap())());
            if key.first.set(self.describe(key_index, coords, ctx)).is_ok() {
                tracing::warn!("{}", key.first.get().unwrap().message);
                emitted += 1;
            }
        }
        emitted
    }

    fn describe(&self, key_index: usize, coords: &[f64], ctx: &FireContext) -> First {
        let info = &self.info;
        let at = coords
            .iter()
            .enumerate()
            .map(|(i, &x)| format!("{}={}", self.axis_name(i), fmt_num(x)))
            .collect::<Vec<_>>()
            .join(", ");
        let grid = info
            .bounds
            .iter()
            .enumerate()
            .map(|(i, &(lo, hi))| format!("{} in [{}, {}]", self.axis_name(i), fmt_num(lo), fmt_num(hi)))
            .collect::<Vec<_>>()
            .join(", ");
        let head = format!(
            "[lookup-warning] kernel {} role '{}' backend={} gpu='{}'",
            info.kernel, info.role, ctx.backend, info.gpu
        );
        let got = ctx.got_ms;
        let (kind, message) = if key_index == self.no_coverage_key() {
            let remedy = if ctx.runs {
                format!("no coverage at ({at}), priced 0 ms (grid {grid}); profile the missing `{}` rows", info.profile_kind)
            } else {
                format!(
                    "no listed backend can run ({at}), priced 0 ms (grid {grid}): the size is past \
                     the kernel's own limit, no row is missing ({}); list a `{}` backend that runs it",
                    ctx.policy, info.profile_kind
                )
            };
            (LookupKind::NoCoverage, format!("{head}: {remedy}"))
        } else if key_index == self.reach_key() {
            (
                LookupKind::Reach,
                format!(
                    "{head}: ({at}) is beyond the cells this backend's code can run, priced \
                     {got:.4} ms by {} (grid {grid}); list a backend that runs `{}` there",
                    ctx.policy, info.profile_kind
                ),
            )
        } else if key_index == self.masked_key() {
            (
                LookupKind::MaskedCell,
                format!(
                    "{head}: ({at}) leans on a masked grid cell, priced {got:.4} ms from the \
                     surviving neighbours (grid {grid})"
                ),
            )
        } else {
            let axis = key_index / 2;
            let above = key_index % 2 == 1;
            let edge = if above { info.bounds[axis].1 } else { info.bounds[axis].0 };
            let clamped = ctx
                .edge_ms
                .is_some_and(|e| (e - got).abs() <= 1e-3 * e.abs().max(got.abs()).max(1e-9));
            let kind = if clamped { LookupKind::Clamp } else { LookupKind::Extrapolate };
            let what = match ctx.edge_ms {
                Some(_) if clamped => format!("held the edge, {got:.4} ms"),
                Some(e) => format!("priced {got:.4} ms against {e:.4} ms at the edge"),
                None => format!("priced {got:.4} ms"),
            };
            (
                kind,
                format!(
                    "{head}: {}={} is {} the grid's {} {} ({at}; grid {grid}); {what} by {}. \
                     Profile `{}` rows out to it to measure it",
                    self.axis_name(axis),
                    fmt_num(coords[axis]),
                    if above { "above" } else { "below" },
                    if above { "max" } else { "min" },
                    fmt_num(edge),
                    ctx.policy,
                    info.profile_kind
                ),
            )
        };
        First {
            kind,
            backend: ctx.backend,
            policy: ctx.policy.clone(),
            message,
        }
    }

    /// One entry per key that fired.
    pub fn entries(&self) -> Vec<Entry> {
        let axes = self.info.bounds.len();
        self.keys
            .iter()
            .enumerate()
            .filter_map(|(index, key)| {
                let first = key.first.get()?;
                let side = (index < 2 * axes).then(|| {
                    let axis = index / 2;
                    let above = index % 2 == 1;
                    let raw = unsortable(key.extreme.load(Ordering::Relaxed));
                    let (lo, hi) = self.info.bounds[axis];
                    AxisSide {
                        axis: self.axis_name(axis).to_string(),
                        side: if above { "above" } else { "below" },
                        grid_edge: if above { hi } else { lo },
                        farthest_requested: if above { raw } else { -raw },
                    }
                });
                Some(Entry {
                    kernel: self.info.kernel,
                    profile_kind: self.info.profile_kind,
                    role: self.info.role.clone(),
                    gpu: self.info.gpu.clone(),
                    backend: first.backend,
                    kind: first.kind,
                    side,
                    count: key.count.load(Ordering::Relaxed),
                    policy: first.policy.clone(),
                    first_warning: first.message.clone(),
                })
            })
            .collect()
    }
}

/// Where an off-grid key left the grid.
#[derive(Clone, Debug, serde::Serialize)]
pub struct AxisSide {
    pub axis: String,
    pub side: &'static str,
    pub grid_edge: f64,
    pub farthest_requested: f64,
}

/// One `(site, key)` row of `lookup_warnings.json`.
#[derive(Clone, Debug, serde::Serialize)]
pub struct Entry {
    pub kernel: &'static str,
    pub profile_kind: &'static str,
    pub role: String,
    pub gpu: String,
    pub backend: &'static str,
    pub kind: LookupKind,
    #[serde(flatten)]
    pub side: Option<AxisSide>,
    pub count: u64,
    pub policy: String,
    pub first_warning: String,
}

type Registry = Mutex<HashMap<String, Arc<LookupSite>>>;

fn registry() -> &'static Registry {
    static REGISTRY: OnceLock<Registry> = OnceLock::new();
    REGISTRY.get_or_init(Default::default)
}

/// The shared site for `key`, created from `info` on first use.
pub fn site(key: String, info: impl FnOnce() -> SiteInfo) -> Arc<LookupSite> {
    let mut map = registry().lock().unwrap_or_else(|e| e.into_inner());
    Arc::clone(map.entry(key).or_insert_with(|| Arc::new(LookupSite::new(info()))))
}

/// Every key that fired in this process, most hits first.
pub fn summary() -> Vec<Entry> {
    let map = registry().lock().unwrap_or_else(|e| e.into_inner());
    let mut entries: Vec<Entry> = map.values().flat_map(|site| site.entries()).collect();
    sort_entries(&mut entries);
    entries
}

/// Most hits first, then kernel and role; the serialized entry breaks the
/// remaining ties, so the order never depends on the registry's `HashMap`
/// iteration order (two sites can share a role, one site several keys).
fn sort_entries(entries: &mut [Entry]) {
    entries.sort_by_cached_key(|e| {
        (std::cmp::Reverse(e.count), e.kernel, e.role.clone(), serde_json::to_string(e).unwrap_or_default())
    });
}

/// Log the end-of-run tally, one line per fired key, and return it.
pub fn log_summary() -> Vec<Entry> {
    let entries = summary();
    if entries.is_empty() {
        tracing::info!("[lookup-summary] every kernel lookup stayed on measured data");
        return entries;
    }
    tracing::warn!(
        "[lookup-summary] {} kernel lookup keys left measured data ({} lookups); see \
         raw/lookup_warnings.json",
        entries.len(),
        entries.iter().map(|e| e.count).sum::<u64>()
    );
    for e in &entries {
        let side = e.side.as_ref().map_or(String::new(), |s| {
            format!(
                " {} {} grid edge {} (farthest {})",
                s.axis,
                s.side,
                fmt_num(s.grid_edge),
                fmt_num(s.farthest_requested)
            )
        });
        tracing::warn!(
            "[lookup-summary] {:>10} x {:?} {} '{}' backend={}{side}",
            e.count,
            e.kind,
            e.kernel,
            e.role,
            e.backend
        );
    }
    entries
}

/// Write `<log_dir>/raw/lookup_warnings.json`, also when empty: an empty list
/// says no lookup left measured data.
pub fn write_json(log_dir: &std::path::Path, entries: &[Entry]) -> anyhow::Result<()> {
    let raw = log_dir.join("raw");
    std::fs::create_dir_all(&raw)?;
    let doc = serde_json::json!({
        "schema_version": 1,
        "total_lookups": entries.iter().map(|e| e.count).sum::<u64>(),
        "entries": entries,
    });
    std::fs::write(raw.join("lookup_warnings.json"), serde_json::to_string_pretty(&doc)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn site_1d() -> LookupSite {
        LookupSite::new(SiteInfo {
            kernel: "test_kernel",
            profile_kind: "test_kernel",
            role: "role".into(),
            gpu: "gpu".into(),
            axis_names: vec!["num_tokens".into()],
            bounds: vec![(1.0, 8192.0)],
        })
    }

    fn context(got_ms: f32, edge_ms: f32) -> impl FnOnce() -> FireContext {
        move || FireContext {
            backend: "b",
            runs: true,
            policy: "p".into(),
            got_ms,
            edge_ms: Some(edge_ms),
        }
    }

    /// Entries tied on count, kernel and role still come out in one order,
    /// whatever order the registry handed them over in.
    #[test]
    fn summary_order_is_total() {
        let site = site_1d();
        site.note(&[0.5], CoverageFlags::EXTRAPOLATED, false, context(1.0, 1.0));
        site.note(&[9000.0], CoverageFlags::EXTRAPOLATED, false, context(3.0, 2.0));
        let entries = site.entries();
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].count, entries[1].count);
        let mut forward = entries.clone();
        let mut backward: Vec<Entry> = entries.into_iter().rev().collect();
        sort_entries(&mut forward);
        sort_entries(&mut backward);
        let json = |v: &[Entry]| serde_json::to_string(v).unwrap();
        assert_eq!(json(&forward), json(&backward));
    }

    #[test]
    fn sortable_round_trips_and_orders() {
        for x in [-3.5, -0.0, 0.0, 1.0, 8192.0, 1e9] {
            assert_eq!(unsortable(sortable(x)), x);
        }
        assert!(sortable(-1.0) < sortable(0.0));
        assert!(sortable(2.0) < sortable(16384.0));
    }

    /// Repeat hits on one key count but warn once, and the entry keeps the
    /// farthest request on each side.
    #[test]
    fn repeat_hits_count_but_warn_once() {
        let site = site_1d();
        let emitted: usize = [16384.0, 12288.0, 32768.0]
            .into_iter()
            .map(|x| site.note(&[x], CoverageFlags::EXTRAPOLATED, false, context(1.6, 1.6)))
            .sum();
        assert_eq!(emitted, 1);
        assert_eq!(site.note(&[0.5], CoverageFlags::EXTRAPOLATED, false, context(0.1, 0.2)), 1);
        let entries = site.entries();
        assert_eq!(entries.len(), 2);
        let above = entries.iter().find(|e| e.count == 3).unwrap();
        assert_eq!(above.kind, LookupKind::Clamp);
        assert_eq!(above.side.as_ref().unwrap().farthest_requested, 32768.0);
        let below = entries.iter().find(|e| e.count == 1).unwrap();
        assert_eq!(below.kind, LookupKind::Extrapolate);
        assert_eq!(below.side.as_ref().unwrap().side, "below");
        assert_eq!(below.side.as_ref().unwrap().farthest_requested, 0.5);
    }

    /// Inside the grid, an extrapolated answer leaned on a masked cell; no
    /// coverage is its own key.
    #[test]
    fn masked_and_uncovered_lookups_have_their_own_keys() {
        let site = site_1d();
        site.note(&[64.0], CoverageFlags::EXTRAPOLATED, false, context(1.0, 1.0));
        site.note(&[64.0], CoverageFlags::NO_COVERAGE, false, context(0.0, 0.0));
        let kinds: Vec<LookupKind> = site.entries().iter().map(|e| e.kind).collect();
        assert_eq!(kinds, [LookupKind::MaskedCell, LookupKind::NoCoverage]);
    }

    /// A size no kernel takes must not send the reader to profile it.
    #[test]
    fn a_size_no_backend_runs_is_not_called_a_missing_row() {
        let message = |runs| {
            let site = site_1d();
            site.note(&[64.0], CoverageFlags::NO_COVERAGE, false, || FireContext { runs, ..context(0.0, 0.0)() });
            site.keys.iter().find_map(|key| key.first.get()).unwrap().message.clone()
        };
        assert!(message(true).contains("profile the missing"));
        assert!(message(false).contains("no listed backend can run") && !message(false).contains("profile the missing"));
    }

    /// An answer from beyond the backend's runnable cells is its own `reach`
    /// key, not a masked cell; past the grid it also counts on the axis side.
    #[test]
    fn a_lookup_beyond_reach_has_its_own_key() {
        let site = site_1d();
        site.note(&[64.0], CoverageFlags::EXTRAPOLATED, true, context(1.0, 1.0));
        site.note(&[16384.0], CoverageFlags::EXTRAPOLATED, true, context(2.0, 1.0));
        let entries = site.entries();
        let kinds: Vec<LookupKind> = entries.iter().map(|e| e.kind).collect();
        assert_eq!(kinds, [LookupKind::Extrapolate, LookupKind::Reach]);
        assert_eq!(entries[1].count, 2);
    }
}
