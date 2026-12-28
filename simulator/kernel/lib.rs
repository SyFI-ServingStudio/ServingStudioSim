//! L1 Rust timing layer: Python bridge, cache fitting, and per-kind kernels.

// The derive macros emit `::kernel::...` paths; this makes them resolve inside this crate too.
extern crate self as kernel;

pub mod backend_defaults;
pub mod bridge;
pub mod cache;
pub mod cost_tree;
pub mod dims;
pub mod expert_demand;
pub mod expert_placement;
pub mod kernels;
pub mod lookup_warn;
pub mod result;
pub mod routing;
pub mod slot_input;
pub mod sweep;
pub mod token_corpus;

pub use backend_defaults::BackendDefaults;
pub use bridge::{
    BackendOverrideGuard, BuildError, DType, KernelEnum, KernelMissing, PerfApiBridge,
};
pub use cache::interp::{CoverageFlags, LeafMetrics, Metrics4};
pub use cache::PeakRates;
pub use cost_tree::{
    ContentionRule, CostManifest, CostManifestDoc, CostManifestSection, CostNode, CostTree,
    CostTreeBuilder, Evaluator, FlatCostNode, LeafDesc, SlotOrigin,
};
pub use dims::Dim;
pub use expert_demand::ExpertDemand;
pub use kernels::engine::KernelConfig;
pub use result::{CacheProbe, Probe};
pub use slot_input::{AttnPrefillLog, Dflash2DraftAttnLog, GdnCausalConvPrefillLog, SlotInput};
pub use sweep::{Axis, Coords, SweepCoords, SweepGrid};
// Re-export derive macros under the same names as their traits so users only
// import `crate::{SweepCoords, KernelConfig}` once for both `impl`
// and `#[derive(...)]`.
pub use timing_kernel_derive::{KernelConfig, SweepCoords};
