//! Gated DeltaNet prefill: the causal convolution over the packed queries, keys
//! and values, and the preparation of its output for the delta rule, in one
//! launch. Runs one warp per head and chunk of 16, 32 or 64 tokens, the length
//! picked by the token total, plus one spare chunk per sequence. The axes are
//! therefore the token total and the sequence count; how the tokens are split
//! over the sequences does not matter.

use crate::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::cache::{CacheKind, Extrapolation};
use crate::kernels::engine::{register_kernel, Basis, KernelSpec, PastGrid};
use crate::sweep::{Axis, SweepGrid};
use crate::{Dim, KernelConfig, SweepCoords};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct GdnPrefillConvPrepKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    pub num_qk_heads: Dim,
    pub num_value_heads: Dim,
    pub head_dim: Dim,
    #[compute_dtype]
    pub dtype: DType,
}

#[derive(Clone, SweepCoords, serde::Serialize, serde::Deserialize)]
pub struct GdnPrefillConvPrepKernelInput {
    pub num_tokens: u32,
    pub num_sequences: u32,
}

pub struct GdnPrefillConvPrepSpec;

impl KernelSpec for GdnPrefillConvPrepSpec {
    type Config = GdnPrefillConvPrepKernelConfig;
    type Input = GdnPrefillConvPrepKernelInput;

    const KIND: KernelKind = "gdn_prefill_conv_prep";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::HeldOut);

    /// The chunk length changes after 512 and after 2048 tokens; both sides are measured.
    fn sweep_grid(_config: &Self::Config) -> SweepGrid {
        let tokens = Axis::chain([
            Axis::pow2(0, 9),
            Axis::values([513, 768, 1024, 1536, 2048, 2049, 3072, 4096, 6144, 8192, 12_288, 16_384]),
        ]);
        SweepGrid::new(vec![tokens, Axis::pow2(0, 7)])
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache2DLinear(Extrapolation::Product)
    }

    /// Every sequence has at least one token.
    fn infeasible_mask(_config: &Self::Config, grid: &SweepGrid) -> Vec<bool> {
        grid.expand_2d(|num_tokens, num_sequences| num_sequences > num_tokens)
    }

    fn enumerate(
        config: &Self::Config,
        grid: &SweepGrid,
        backend: &'static str,
    ) -> Vec<ArgsPayload> {
        grid.expand_2d(|num_tokens, num_sequences| {
            ArgsPayload::new()
                .with("backend", backend)
                .with("num_tokens", num_tokens as u32)
                .with("num_sequences", num_sequences as u32)
                .with("num_qk_heads", config.num_qk_heads.get())
                .with("num_value_heads", config.num_value_heads.get())
                .with("head_dim", config.head_dim.get())
                .with("dtype", config.dtype.as_str())
        })
    }
}

register_kernel!(GdnPrefillConvPrepKernel, GdnPrefillConvPrepSpec);
