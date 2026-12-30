//! What each kernel says its price past the measured range rests on (`KernelSpec::PAST_GRID`), checked against profile.db.
//!
//! `tests/golden/arch/past_grid_configs.json.zst` holds, for every kernel and backend the arch goldens build, up to eight of the configs
//! they build it with. Each table predicts its own outermost points (`CacheProbe::held_out`). The errors go to `past_grid.json` beside
//! it, which says, per backend and axis side, how far off nine of ten predictions stay and in which direction the middle one errs.

use std::collections::BTreeMap;

use kernel::kernels::engine::KernelQueryEntry;
use kernel::kernels::Basis;
use kernel::PerfApiBridge;
use serde_json::{json, Value};

/// A kernel's trend is trusted while nine of ten predictions are within this factor.
const TRUSTED: f64 = 1.5;

#[test]
#[ignore = "needs profile.db and the Python perf_api: just test-arch-golden past_grid"]
fn kernels_say_truly_what_their_price_past_the_grid_rests_on() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/golden/arch/");
    let packed = std::fs::File::open(format!("{root}past_grid_configs.json.zst")).unwrap();
    let configs: BTreeMap<String, Vec<Value>> = serde_json::from_reader(zstd::Decoder::new(packed).unwrap()).unwrap();
    let bridge = PerfApiBridge::new().unwrap();

    let mut kernels: Vec<&KernelQueryEntry> = inventory::iter::<KernelQueryEntry>.into_iter().collect();
    kernels.sort_by_key(|entry| entry.kind);
    let (mut found, mut wrong) = (serde_json::Map::new(), Vec::new());
    for entry in kernels {
        let mut ratios: BTreeMap<String, Vec<f64>> = BTreeMap::new();
        for config in configs.get(entry.kind).into_iter().flatten() {
            let kernel = (entry.build)(config.clone(), &bridge).unwrap_or_else(|error| panic!("{}: {error:#}", entry.kind));
            let backend = config["backends"][0].as_str().unwrap();
            prices_stay_sane_past_the_grid(entry.kind, kernel.as_ref());
            for tried in kernel.held_out() {
                let axis = (entry.describe)(config.clone()).unwrap().2.get(tried.axis).copied().unwrap_or("axis");
                let side = if tried.above { "above" } else { "below" };
                ratios.entry(format!("{backend} {axis} {side}")).or_default().push(tried.ratio);
            }
        }
        let mut worst: f64 = 0.0;
        let errors: serde_json::Map<String, Value> = ratios
            .into_iter()
            .map(|(name, mut ratios)| {
                ratios.sort_by(f64::total_cmp);
                let middle = ratios[ratios.len() / 2];
                let mut factors: Vec<f64> = ratios.iter().map(|ratio| ratio.max(1.0 / ratio)).collect();
                factors.sort_by(f64::total_cmp);
                let most = factors[(factors.len() * 9).div_ceil(10) - 1];
                worst = worst.max(most);
                let round = |x: f64| (x * 100.0).round() / 100.0;
                (name, json!({"within": round(most), "middle": round(middle), "tried": factors.len()}))
            })
            .collect();
        let shown = match (errors.is_empty(), worst <= TRUSTED) {
            (true, _) => Basis::Untested,
            (_, true) => Basis::HeldOut,
            _ => Basis::Rough,
        };
        if entry.basis.is_some_and(|said| said != shown) {
            wrong.push(format!("{} says {:?}, its tables show {shown:?}", entry.kind, entry.basis.unwrap()));
        }
        found.insert(entry.kind.to_string(), json!({"basis": entry.basis.map_or(json!("its own rule"), |_| json!(shown)), "errors": errors}));
    }

    let path = format!("{root}past_grid.json");
    let lines: Vec<String> = found.iter().map(|(kind, value)| format!("{}: {value}", json!(kind))).collect();
    let text = format!("{{\n{}\n}}\n", lines.join(",\n"));
    if std::env::var_os("UPDATE_ARCH_GOLDEN").is_some() {
        std::fs::write(&path, &text).unwrap();
    }
    assert!(wrong.is_empty(), "{} kernels:\n{}", wrong.len(), wrong.join("\n"));
    assert_eq!(std::fs::read_to_string(&path).unwrap_or_default(), text, "past_grid.json is out of date: just update-arch-golden past_grid");
}

/// Past every side of the table, from its first, middle and last points: a finite price above zero, and above the grid not less than
/// the edge. 5% less passes: twice the rows with the busiest rank unchanged is a different skew, in a table that is read by skew.
fn prices_stay_sane_past_the_grid(kind: &str, kernel: &dyn kernel::CacheProbe) {
    let axes = kernel.grid_axes();
    for at in [0.0, 0.5, 1.0] {
        let inside: Vec<f64> = axes.iter().map(|axis| axis[((axis.len() - 1) as f64 * at) as usize]).collect();
        let edge = |axis: usize, x: f64| {
            let mut point = inside.clone();
            point[axis] = x;
            kernel.eval_coords(&point).unwrap()
        };
        for (axis, points) in axes.iter().enumerate() {
            let (low, high) = (points[0], points[points.len() - 1]);
            let last = edge(axis, high);
            for x in [0.0, low / 64.0, low / 2.0, high * 2.0, high * 64.0] {
                let past = edge(axis, x);
                if past.coverage.contains(kernel::CoverageFlags::NO_COVERAGE) {
                    continue;
                }
                let time = past.m.time_ms;
                assert!(time.is_finite() && time > 0.0, "{kind}: {time} ms at {x} on axis {axis} from {inside:?}");
                assert!(x <= high || time >= 0.95 * last.m.time_ms, "{kind}: {time} ms at {x} on axis {axis} from {inside:?}, below the edge at {} ms", last.m.time_ms);
            }
        }
    }
}
