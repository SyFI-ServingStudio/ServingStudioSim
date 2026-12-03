//! Hardware peaks from `gpu/spec.json` — the R5 "hardware limit" rung (compute,
//! HBM, and the one-way interconnect for communication leaves) — and the entry's
//! measured `sustained` rates, the R4a "sustained limit" rung.
//! [`DtypeClass`] also keys R4a's and R4b's measured GEMM rates.
//!
//! R5 divides each leaf's active throughput unit by the matching spec-sheet
//! peak. Unlocked analysis reuses R3's grid regime; locked-batch analysis uses
//! the leaf's current operating-point regime. The R4b→R5 gap is therefore the
//! profiled↔hardware maturity gap under the chosen batching assumption.
//!
//! The catalog JSON is parsed in exactly one place: [`crate::hardware::resolve_gpu`].
//! This module is a thin adapter that maps the shared `ResolvedGpu` (Option fields)
//! onto the `GpuSpec` shape the fold needs. Adapter semantics are explicit here:
//!
//! - `gpu/spec.json` JSON `null` (unsupported dtype for that GPU) maps to `0.0`,
//!   meaning "no hardware ceiling, R5 leaf degrades to R4b".
//! - `peak_tflops` falls back to bf16 for an unrecognized dtype (the common
//!   training/inference default) — the UI resolver, by contrast, keeps `None` for
//!   unknown dtypes and never defaulted GPUs.

use std::path::Path;

use crate::hardware::resolve_gpu;

/// The peak rates the R5 ceiling needs for one GPU model.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct GpuSpec {
    fp4_tflops: f64,
    fp8_tflops: f64,
    bf16_tflops: f64,
    fp16_tflops: f64,
    fp32_tflops: f64,
    int8_tops: f64,
    pub mem_bandwidth_gbps: f64,
    /// Back-to-back GEMM TFLOP/s by [`DtypeClass`] (best dtype string of the
    /// class) and large-copy GB/s, from the entry's `sustained` block (`0` =
    /// not measured).
    sustained_tflops_by_class: [f64; DtypeClass::COUNT],
    pub sustained_copy_gbps: f64,
    /// One-way interconnect GB/s (the catalog's bidirectional
    /// `interconnect_bandwidth_gbps` halved): a communication leaf's R5 rate.
    pub interconnect_one_way_gbps: f64,
}

/// The tensor-core precision a dtype string runs at. R5 picks its spec-sheet
/// peak by class, and the achievable rung its best measured GEMM by class, so
/// `fp8_e4m3` and `mxfp8_e4m3` share one fp8 ceiling.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum DtypeClass {
    Fp4,
    Fp8,
    Int8,
    Fp16,
    Fp32,
    /// bf16 / bfloat16 and anything unrecognized (the common default).
    Bf16,
}

impl DtypeClass {
    const COUNT: usize = 6;

    fn index(self) -> usize {
        self as usize
    }

    pub(crate) fn of(dtype: &str) -> Self {
        let d = dtype.to_ascii_lowercase();
        if d.contains("fp4") || d.contains("e2m1") {
            Self::Fp4
        } else if d.contains("fp8") || d.contains("e4m3") || d.contains("e5m2") {
            Self::Fp8
        } else if d.contains("int8") {
            Self::Int8
        } else if d.contains("fp16") || d.contains("half") {
            Self::Fp16
        } else if d.contains("fp32") || d.contains("float32") || d.contains("tf32") {
            Self::Fp32
        } else {
            Self::Bf16
        }
    }
}

impl GpuSpec {
    /// Dense compute peak (TFLOP/s) for a leaf's compute `dtype`. Falls back to
    /// bf16 (the common training/inference default) for an unrecognized dtype, and
    /// to `0.0` — meaning "no hardware ceiling, R5 leaf degrades to R4b" — when the
    /// matched spec entry lacks that field (e.g. an fp8 kernel on a pre-fp8 GPU).
    pub fn peak_tflops(&self, dtype: &str) -> f64 {
        match DtypeClass::of(dtype) {
            DtypeClass::Fp4 => self.fp4_tflops,
            DtypeClass::Fp8 => self.fp8_tflops,
            DtypeClass::Int8 => self.int8_tops,
            DtypeClass::Fp16 => self.fp16_tflops,
            DtypeClass::Fp32 => self.fp32_tflops,
            DtypeClass::Bf16 => self.bf16_tflops,
        }
    }

    /// Whether the entry carries any `sustained` measurement.
    pub fn has_sustained(&self) -> bool {
        self.sustained_copy_gbps > 0.0 || self.sustained_tflops_by_class.iter().any(|&t| t > 0.0)
    }

    /// Measured back-to-back GEMM TFLOP/s for `dtype`'s class; `0.0` = none.
    pub fn sustained_tflops(&self, dtype: &str) -> f64 {
        self.sustained_tflops_by_class[DtypeClass::of(dtype).index()]
    }
}

#[cfg(test)]
impl GpuSpec {
    /// Sibling modules' tests need a spec with real peaks. The fields stay
    /// private so production code can only obtain one from `gpu/spec.json`.
    pub(super) fn for_test(bf16_tflops: f64, mem_bandwidth_gbps: f64) -> Self {
        Self {
            bf16_tflops,
            mem_bandwidth_gbps,
            ..Default::default()
        }
    }
}

/// Resolve the run's `gpu_name` to a `gpu/spec.json` entry via the shared
/// exact `name`/`aliases` resolver. Returns the matched canonical spec name (for
/// the report, so the resolution is auditable) + its peaks. `None` when the
/// file is absent/unparseable or no alias matches — R5 then collapses onto R4b (no
/// hardware-gap bucket) with a logged caveat pointing at the missing alias.
pub(crate) fn load_gpu_spec(repo_root: &Path, gpu_name: &str) -> Option<(String, GpuSpec)> {
    let resolved = resolve_gpu(repo_root, gpu_name)?;
    let mut sustained_tflops_by_class = [0.0f64; DtypeClass::COUNT];
    for (dtype, tflops) in &resolved.sustained_tflops {
        let best = &mut sustained_tflops_by_class[DtypeClass::of(dtype).index()];
        *best = (*best).max(*tflops);
    }
    let spec = GpuSpec {
        fp4_tflops: resolved.fp4_tflops.unwrap_or(0.0),
        fp8_tflops: resolved.fp8_tflops.unwrap_or(0.0),
        bf16_tflops: resolved.bf16_tflops.unwrap_or(0.0),
        fp16_tflops: resolved.fp16_tflops.unwrap_or(0.0),
        fp32_tflops: resolved.fp32_tflops.unwrap_or(0.0),
        int8_tops: resolved.int8_tops.unwrap_or(0.0),
        mem_bandwidth_gbps: resolved.mem_bandwidth_gbps.unwrap_or(0.0),
        sustained_tflops_by_class,
        sustained_copy_gbps: resolved.sustained_copy_gbps.unwrap_or(0.0),
        interconnect_one_way_gbps: resolved.one_way_gbps().unwrap_or(0.0),
    };
    Some((resolved.canonical_name, spec))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_the_real_spec_by_alias() {
        // The shipped gpu/spec.json is two dirs up from analyzer/rust at build time;
        // resolve against the repo root the way the subject does (current dir).
        let root = std::env::current_dir().unwrap();
        // analyzer/rust is the crate dir under `cargo test`; hop to the repo root.
        let repo = root
            .ancestors()
            .find(|p| p.join("gpu/spec.json").is_file())
            .expect("find gpu/spec.json above the crate dir");
        let (name, spec) = load_gpu_spec(repo, "NVIDIA H200").expect("H200 alias resolves");
        assert_eq!(name, "H200-SXM-141GB");
        assert_eq!(spec.peak_tflops("fp8_e4m3"), 1979.0);
        assert_eq!(spec.peak_tflops("bf16"), 990.0);
        assert_eq!(spec.mem_bandwidth_gbps, 4800.0);
        // A bare "H200" is an alias too; an unknown name does not resolve.
        assert!(load_gpu_spec(repo, "H200").is_some());
        assert!(load_gpu_spec(repo, "Totally Made Up GPU").is_none());
    }

    #[test]
    fn sustained_rates_are_keyed_by_dtype_class() {
        let repo = tempfile::tempdir().unwrap();
        std::fs::create_dir(repo.path().join("gpu")).unwrap();
        std::fs::write(
            repo.path().join("gpu/spec.json"),
            r#"{"gpus": [{"name": "X", "bf16_tflops": 2250, "mem_bandwidth_gbps": 8000,
                "sustained": {"tflops": {"bf16": 1372, "fp8_e4m3": 2497, "mxfp8_e4m3": 2400},
                              "copy_gbps": 6500}},
                         {"name": "Y", "bf16_tflops": 990}]}"#,
        )
        .unwrap();
        let (_, spec) = load_gpu_spec(repo.path(), "X").unwrap();
        assert!(spec.has_sustained());
        assert_eq!(spec.sustained_tflops("bfloat16"), 1372.0);
        // Both fp8 strings share one class; the class keeps its best.
        assert_eq!(spec.sustained_tflops("mxfp8_e4m3"), 2497.0);
        assert_eq!(spec.sustained_tflops("nvfp4_e2m1"), 0.0);
        assert_eq!(spec.sustained_copy_gbps, 6500.0);
        let (_, unmeasured) = load_gpu_spec(repo.path(), "Y").unwrap();
        assert!(!unmeasured.has_sustained());
    }

    #[test]
    fn dtype_maps_to_the_right_peak() {
        let s = GpuSpec {
            fp4_tflops: 9000.0,
            fp8_tflops: 1979.0,
            bf16_tflops: 990.0,
            int8_tops: 1979.0,
            ..Default::default()
        };
        assert_eq!(s.peak_tflops("fp8_e4m3"), 1979.0);
        assert_eq!(s.peak_tflops("nvfp4"), 9000.0);
        assert_eq!(s.peak_tflops("bf16"), 990.0);
        assert_eq!(s.peak_tflops("unknown"), 990.0);
        assert_eq!(s.peak_tflops("int8"), 1979.0);
    }
}
