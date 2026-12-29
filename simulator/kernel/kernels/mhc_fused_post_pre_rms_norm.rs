//! Fused mHC post/pre block with fused RMSNorm.
//!
//! Backends share the args and the per-token work (see the Python kind):
//! `vllm_tilelang` is vLLM's TileLang call, `deepgemm_mega` is the one-launch
//! DeepGEMM `mega_mhc` with the shifted collapse, and
//! `deepgemm_mega_nonshifted` is that launch collapsing with its own pre mix.
//!
//! `deepgemm_mega` picks its K-split count on the host from `num_tokens`. On
//! B200 at hidden 5120 it measured 40 splits up to T=192, 27 up to T=320, 20 up
//! to T=448 and 16 above, and the time steps at each change. The shared token
//! axis has no point between 128 and 256 or between 384 and 512, so linear
//! interpolation would smear each step over a whole cell. Configs that name
//! this backend therefore add the last T before each switch, the first T after
//! it, and one probe step (8) on either side.
//!
//! Past T=448 the 16-split launch also steps by ~10 us each time its work
//! spills into another wave: every 64-token block runs 16 splits on B200's 148
//! SMs, so wave k ends at T = 64 * floor(148 * k / 16) (576, 1152, 1728, ...).
//! Up to T=4096, where one extra wave still adds 10-50%, the grid holds the
//! last T of each wave and T+1. Above that a step is at most ~12% and the
//! 256-token spacing keeps the error within a few percent.
//!
//! `deepgemm_mega_nonshifted` is the same launch without the shifted collapse.
//! On B200 at hidden 4096 it measured 64 splits up to T=128, 32 up to 256, 22
//! up to 384 and 16 above (steps of 6-8%), and the 16-split launch steps at
//! the same wave ends (+2-5 us each, 26% at T=577). Its configs get those
//! split points plus the shared wave points.
//!
//! `cuda_one_launch` has a grid of its own ([`one_launch_grid`]): its waves are
//! another length, and no other backend steps where it does.

use crate::bridge::{ArgsPayload, KernelKind, INDEX_32BIT_ELEMENTS};
use crate::cache::CacheKind;
use crate::kernels::engine::{Basis, BackendGrid, KernelSpec, PastGrid, register_kernel};
use crate::kernels::mhc_pre_rms_norm::{infeasible_mask, 
    enumerate, sweep_grid, MhcRmsNormKernelConfig, MhcRmsNormKernelInput,
};
use crate::sweep::{Axis, SweepGrid};

/// Grid for the fused boundary: the shared mHC token grid plus T=17.
///
/// vLLM's `mhc_fused_post_pre_tilelang` switches launch path at
/// `num_tokens <= 16` (2 launches: small-FMA fused + big_fuse) versus
/// T > 16 (3 launches: post + tf32 prenorm GEMM + big_fuse). The switch is a
/// ~+2.2 us step (B200: 10.25 us at T=16, 12.46 us at T=17). Without T=17 the
/// 1D linear cache interpolates 17..31 across the step and under-predicts
/// T=17 by ~17%. T=16 and T=17 bracket the step exactly.
fn tilelang_sweep_grid() -> SweepGrid {
    SweepGrid::new(vec![Axis::chain([
        Axis::pow2(0, 4),
        Axis::values([17]),
        Axis::token_axis(),
    ])])
}

const DEEPGEMM_MEGA: &str = "deepgemm_mega";

/// Last token count of each `mega_mhc` K-split specialization (40/27/20), the
/// first token count of the next one, and one probe step (8) on either side,
/// plus 256 inside the 27-split range. The time jumps between T and T+1.
pub(crate) const DEEPGEMM_MEGA_SPLIT_POINTS: [u32; 13] = [
    184, 192, 193, 200, 256, 312, 320, 321, 328, 440, 448, 449, 456,
];

/// Last token count of each 16-split wave up to T=4096 and the first of the
/// next wave; the time jumps between the two.
pub(crate) const DEEPGEMM_MEGA_WAVE_POINTS: [u32; 14] = [
    576, 577, 1152, 1153, 1728, 1729, 2368, 2369, 2944, 2945, 3520, 3521, 4096, 4097,
];

const DEEPGEMM_MEGA_NONSHIFTED: &str = "deepgemm_mega_nonshifted";

/// Non-shifted `mega_mhc` at hidden 4096: the last token count of each K-split
/// specialization (64/32/22), the first of the next one, and one probe step
/// (8) on either side.
const DEEPGEMM_MEGA_NONSHIFTED_SPLIT_POINTS: [u32; 12] =
    [120, 128, 129, 136, 248, 256, 257, 264, 376, 384, 385, 392];

/// The shared MHC token grid, plus the K-split and wave points of each
/// `mega_mhc` backend that is a candidate. Only those backends' configs get
/// the extra rows. Other backends use `tilelang_sweep_grid`. The `mega_mhc`
/// rows are measured on the shared mHC grid, without the TileLang T=17 point.
fn fused_sweep_grid(config: &MhcRmsNormKernelConfig) -> SweepGrid {
    let shifted = config.backends.contains(&DEEPGEMM_MEGA);
    let nonshifted = config.backends.contains(&DEEPGEMM_MEGA_NONSHIFTED);
    if !shifted && !nonshifted {
        return tilelang_sweep_grid();
    }
    let base = sweep_grid();
    let mut axis = Axis::chain([
        base.axes()[0].clone(),
        Axis::values(DEEPGEMM_MEGA_WAVE_POINTS),
    ]);
    if shifted {
        axis = Axis::chain([axis, Axis::values(DEEPGEMM_MEGA_SPLIT_POINTS)]);
    }
    if nonshifted {
        axis = Axis::chain([axis, Axis::values(DEEPGEMM_MEGA_NONSHIFTED_SPLIT_POINTS)]);
    }
    axis.sort_by(f64::total_cmp);
    axis.dedup();
    SweepGrid::new(vec![axis])
}

pub(crate) const CUDA_ONE_LAUNCH: &str = "cuda_one_launch";

/// Tokens in one wave of the one-launch kernel: 7 clusters of 16 CTAs, each
/// taking a tile of at most 32 tokens (`csrc/mhc_one_launch_large.cu`). 7 is what
/// `cudaOccupancyMaxActiveClusters` answers on B200, the only GPU the kernel is
/// measured on. It is not the SM count over 16 (a cluster stays inside one GPC),
/// so `gpu/spec.json` cannot give it for another GPU.
const ONE_LAUNCH_WAVE_TOKENS: u32 = 7 * 32;

/// Waves whose end the one-launch grid brackets. Each adds about 14.5 us, so
/// past nine a step is under a tenth of the time.
const ONE_LAUNCH_WAVES: u32 = 9;

/// The one-launch kernel's own grid, for both kinds it serves: the shared mHC
/// token grid and both sides of its first wave edges.
pub(crate) fn one_launch_grid(
    infeasible: impl FnOnce(&SweepGrid) -> Vec<bool>,
    enumerate: impl FnOnce(&SweepGrid) -> Vec<ArgsPayload>,
) -> BackendGrid {
    let grid = SweepGrid::new(vec![Axis::sorted([
        sweep_grid().axes()[0].clone(),
        Axis::wave_edges(ONE_LAUNCH_WAVE_TOKENS, ONE_LAUNCH_WAVES),
    ])]);
    let infeasible = infeasible(&grid);
    let specs = enumerate(&grid)
        .into_iter()
        .enumerate()
        .map(|(cell, spec)| (infeasible.get(cell) != Some(&true)).then_some(spec))
        .collect();
    BackendGrid {
        grid,
        axis_names: &["num_tokens"],
        cache_kind: CacheKind::Cache1DLinear,
        specs,
    }
}

pub struct MhcFusedPostPreRmsNormSpec;

impl KernelSpec for MhcFusedPostPreRmsNormSpec {
    type Config = MhcRmsNormKernelConfig;
    type Input = MhcRmsNormKernelInput;

    const KIND: KernelKind = "mhc_fused_post_pre_rms_norm";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::HeldOut);

    fn sweep_grid(config: &Self::Config) -> SweepGrid {
        fused_sweep_grid(config)
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache1DLinear
    }

    fn backend_grid(config: &Self::Config, backend: &'static str) -> Option<BackendGrid> {
        (backend == CUDA_ONE_LAUNCH)
            .then(|| {
                one_launch_grid(
                    |grid| Self::infeasible_mask(config, grid),
                    |grid| enumerate(config, grid, backend),
                )
            })
    }

    fn infeasible_mask(config: &Self::Config, grid: &SweepGrid) -> Vec<bool> {
        infeasible_mask(&config.hidden_size, config.hc_mult, config.hidden_dtype, grid)
    }

    /// `deepgemm_mega` returns wrong rows at 524,288 x 5120 elements per stream,
    /// past 2^31, and right ones at half of that (B200).
    fn backend_runs(_config: &Self::Config, backend: &'static str, spec: &ArgsPayload) -> bool {
        backend != "deepgemm_mega"
            || spec.uint("num_tokens") * spec.uint("hidden_size") < INDEX_32BIT_ELEMENTS / 2
    }

    fn enumerate(
        config: &Self::Config,
        grid: &SweepGrid,
        backend: &'static str,
    ) -> Vec<ArgsPayload> {
        enumerate(config, grid, backend)
    }
}

register_kernel!(MhcFusedPostPreRmsNormKernel, MhcFusedPostPreRmsNormSpec);

#[cfg(test)]
mod tests {
    use super::MhcFusedPostPreRmsNormSpec;
    use crate::bridge::DType;
    use crate::kernels::engine::KernelSpec;
    use crate::kernels::mhc_pre_rms_norm::MhcRmsNormKernelConfig;

    fn config(backend: &'static str, gpu: &str, hidden: u32) -> MhcRmsNormKernelConfig {
        MhcRmsNormKernelConfig {
            backends: vec![backend],
            gpu_name: gpu.to_string(),
            hidden_size: hidden.into(),
            hc_mult: 4,
            hidden_dtype: DType::Bf16,
        }
    }

    /// Catches a grid that interpolates across a `mega_mhc` K-split or wave step
    /// (the cache would smear the 192->193 jump over 128..256, or the 576->577
    /// wave jump over 512..640) or that is unsorted.
    #[test]
    fn deepgemm_mega_grid_brackets_each_k_split_and_wave_step() {
        let cfg = config("deepgemm_mega", "NVIDIA B200", 5120);
        let grid = MhcFusedPostPreRmsNormSpec::sweep_grid(&cfg);
        let axis = &grid.axes()[0];
        assert!(
            axis.windows(2).all(|w| w[0] < w[1]),
            "axis must be strictly increasing"
        );
        for t in [
            184.0, 192.0, 193.0, 200.0, 256.0, 312.0, 320.0, 321.0, 328.0, 440.0, 448.0, 449.0,
            456.0, 576.0, 577.0, 1728.0, 1729.0, 2368.0, 2369.0, 3520.0, 3521.0, 4097.0,
        ] {
            assert!(axis.contains(&t), "missing K-split or wave point {t}");
        }
        assert_eq!(axis.len(), 95);
        let payloads = MhcFusedPostPreRmsNormSpec::enumerate(&cfg, &grid, "deepgemm_mega");
        let p = &payloads[axis.iter().position(|&t| t == 192.0).unwrap()];
        let mut keys: Vec<_> = p.fields().keys().map(String::as_str).collect();
        keys.sort();
        assert_eq!(
            keys,
            [
                "backend",
                "hc_mult",
                "hidden_dtype",
                "hidden_size",
                "num_tokens"
            ]
        );
        assert_eq!(p.fields()["num_tokens"], 192);
        assert_eq!(p.fields()["hidden_size"], 5120);
    }

    /// Catches a grid that interpolates across a non-shifted `mega_mhc`
    /// K-split step (128->129, 256->257, 384->385 at hidden 4096) or a 16-split
    /// wave step, or that carries the shifted backend's 5120 split points.
    #[test]
    fn deepgemm_mega_nonshifted_grid_brackets_its_own_steps() {
        let cfg = config("deepgemm_mega_nonshifted", "NVIDIA B200", 4096);
        let grid = MhcFusedPostPreRmsNormSpec::sweep_grid(&cfg);
        let axis = &grid.axes()[0];
        assert!(axis.windows(2).all(|w| w[0] < w[1]));
        for t in [
            120.0, 128.0, 129.0, 136.0, 248.0, 256.0, 257.0, 264.0, 376.0, 384.0, 385.0, 392.0,
            576.0, 577.0, 1152.0, 1153.0, 2944.0, 2945.0, 4096.0, 4097.0,
        ] {
            assert!(axis.contains(&t), "missing K-split or wave point {t}");
        }
        assert!(!axis.contains(&193.0) && !axis.contains(&17.0));
        assert_eq!(axis.len(), 92);
    }

    /// Catches a one-launch grid that interpolates across a 224-token wave edge,
    /// or one whose points leak into the kind's grid, where every other backend
    /// would need rows for them.
    #[test]
    fn one_launch_brackets_its_waves_on_its_own_grid() {
        let mut cfg = config("vllm_tilelang", "NVIDIA B200", 4096);
        cfg.backends.push("cuda_one_launch");
        let own = MhcFusedPostPreRmsNormSpec::backend_grid(&cfg, "cuda_one_launch").unwrap();
        let axis = &own.grid.axes()[0];
        assert!(axis.windows(2).all(|w| w[0] < w[1]));
        for last in [224.0, 448.0, 1120.0, 2016.0] {
            assert!(axis.windows(2).any(|w| w == [last, last + 1.0]), "{last}");
        }
        assert_eq!(own.specs.len(), axis.len());
        assert!(MhcFusedPostPreRmsNormSpec::backend_grid(&cfg, "vllm_tilelang").is_none());
        assert_eq!(MhcFusedPostPreRmsNormSpec::sweep_grid(&cfg), super::tilelang_sweep_grid());
    }

    /// Catches the K-split points leaking into the TileLang config, whose
    /// profiled rows would then read as missing.
    #[test]
    fn vllm_tilelang_keeps_its_own_grid() {
        let cfg = config("vllm_tilelang", "NVIDIA H200", 4096);
        assert_eq!(
            MhcFusedPostPreRmsNormSpec::sweep_grid(&cfg),
            super::tilelang_sweep_grid()
        );
    }

    /// Catches losing the grid points that bracket the T<=16 / T>16 launch
    /// path switch, which would make the cache interpolate across the step.
    #[test]
    fn sweep_brackets_the_small_fma_path_switch() {
        let config = config("vllm_tilelang", "NVIDIA B200", 4096);
        let payloads = MhcFusedPostPreRmsNormSpec::enumerate(
            &config,
            &MhcFusedPostPreRmsNormSpec::sweep_grid(&config),
            "vllm_tilelang",
        );
        let tokens: Vec<u64> = payloads
            .iter()
            .map(|p| p.fields()["num_tokens"].as_u64().unwrap())
            .collect();
        let i16 = tokens.iter().position(|&t| t == 16).unwrap();
        assert_eq!(tokens[i16 + 1], 17);
        assert_eq!(tokens[i16 + 2], 32);
        assert!(tokens.windows(2).all(|w| w[0] < w[1]));
    }
}
