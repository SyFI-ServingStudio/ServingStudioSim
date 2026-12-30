//! Fused Q normalization/RoPE and packed KV insert.

use crate::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::cache::{CacheKind, Extrapolation};
use crate::kernels::engine::{Basis, KernelSpec, PastGrid, register_kernel};
use crate::sweep::{Axis, Coords, MAX_PROFILE_ALLOCATION_BYTES, SweepGrid};
use crate::{Dim, KernelConfig, SweepCoords};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct QnormRopeKvInsertKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    pub num_heads: u32,
    pub padded_heads: u32,
    pub head_dim: Dim,
    pub rope_dim: Dim,
    pub block_size: u32,
    pub rms_eps_bits: u64,
    #[compute_dtype]
    pub input_dtype: DType,
    #[kv_dtype]
    pub kv_dtype: DType,
    pub cache_dtype: String,
    pub cache_layout: String,
    pub scale_format: String,
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct QnormRopeKvInsertKernelInput {
    pub num_tokens: u32,
    pub num_insert_tokens: u32,
}

impl SweepCoords for QnormRopeKvInsertKernelInput {
    fn coords(&self) -> Coords {
        assert!(self.num_tokens > 0 && self.num_insert_tokens <= self.num_tokens);
        Coords::new([
            f64::from(self.num_tokens),
            f64::from(self.num_insert_tokens) / f64::from(self.num_tokens),
        ])
    }
    fn coord_field_names() -> &'static [&'static str] {
        &["num_tokens", "insert_fraction"]
    }
}

pub struct QnormRopeKvInsertSpec;

impl KernelSpec for QnormRopeKvInsertSpec {
    type Config = QnormRopeKvInsertKernelConfig;
    type Input = QnormRopeKvInsertKernelInput;
    const KIND: KernelKind = "qnorm_rope_kv_insert";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::HeldOut);

    fn validate_config(config: &Self::Config) -> anyhow::Result<()> {
        // head_dim and rope_dim are the kernel's own (kHeadDim, kRopeDim in vLLM's
        // fused_deepseek_v4_qnorm_rope_kv_insert_kernel.cu). It also runs other head counts and pages; no row was measured at them.
        let dims = (config.head_dim.get(), config.rope_dim.get());
        anyhow::ensure!(dims == (512, 64), "the kernel is compiled for (head_dim, rope_dim) (512, 64), got {dims:?}");
        let launch = (config.num_heads, config.padded_heads, config.block_size);
        anyhow::ensure!(launch == (64, 64, 256), "(num_heads, padded_heads, block_size) is measured at (64, 64, 256) only, got {launch:?}");
        // A runtime scalar that does not change the launch, but part of the rows' key.
        let eps = f64::from_bits(config.rms_eps_bits);
        anyhow::ensure!(eps == 1.0e-6, "rms_eps is measured at 1e-6 only, got {eps}");
        Ok(())
    }

    fn sweep_grid(_config: &Self::Config) -> SweepGrid {
        // From 1024 rows on the op launches its reduced-grid kernel
        // (`NUM_TOKEN_CUTOFF` in fused_deepseek_v4_qnorm_rope_kv_insert_kernel.cu).
        let mut tokens = Axis::chain([
            Axis::pow2(0, 9),
            Axis::values([1023, 1024, 1025]),
            Axis::token_axis(),
        ]);
        tokens.sort_by(f64::total_cmp);
        tokens.dedup();
        SweepGrid::new(vec![tokens, vec![0.0, 0.25, 0.5, 0.75, 1.0]])
    }

    fn cache_kind(_: &'static str) -> CacheKind {
        CacheKind::Cache2DLinear(Extrapolation::Sum)
    }

    fn infeasible_mask(config: &Self::Config, grid: &SweepGrid) -> Vec<bool> {
        // An input of (512 + 64) bf16 per head and as many bytes of normalized
        // and roped query out, for 64 heads.
        let row_bytes = f64::from(config.num_heads * (config.head_dim.get() + config.rope_dim.get()))
            * 2.0
            * f64::from(config.input_dtype.size_bytes());
        grid.expand_2d(|tokens, fraction| {
            (tokens * fraction).fract() != 0.0
                || tokens * row_bytes > MAX_PROFILE_ALLOCATION_BYTES
        })
    }

    fn enumerate(
        config: &Self::Config,
        grid: &SweepGrid,
        backend: &'static str,
    ) -> Vec<ArgsPayload> {
        grid.expand_2d(|tokens, fraction| {
            ArgsPayload::new()
                .with("backend", backend)
                .with("num_tokens", tokens as u32)
                .with("num_insert_tokens", (tokens * fraction).round() as u32)
                .with("num_heads", config.num_heads)
                .with("padded_heads", config.padded_heads)
                .with("head_dim", config.head_dim.get())
                .with("rope_dim", config.rope_dim.get())
                .with("block_size", config.block_size)
                .with("rms_eps", f64::from_bits(config.rms_eps_bits))
                .with("input_dtype", config.input_dtype.as_str())
                .with("cache_dtype", config.cache_dtype.clone())
                .with("cache_layout", config.cache_layout.clone())
                .with("scale_format", config.scale_format.clone())
        })
    }
}

register_kernel!(QnormRopeKvInsertKernel, QnormRopeKvInsertSpec);

#[cfg(test)]
mod tests {
    use super::QnormRopeKvInsertKernelInput;
    use crate::SweepCoords;

    #[test]
    fn dp_padding_is_preserved_as_insert_fraction() {
        let input = QnormRopeKvInsertKernelInput {
            num_tokens: 128,
            num_insert_tokens: 96,
        };
        assert_eq!(&*input.coords(), &[128.0, 0.75]);
    }
}
