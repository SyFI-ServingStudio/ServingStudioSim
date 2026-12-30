//! Raw embedding row gather from a large per-head-partitioned table.
//!
//! One call of the fork's per-layer n-gram (PLE) table lookup: it copies
//! `num_tokens * num_heads` rows of `head_dim` table elements, unchanged, into
//! a device staging buffer. With `residency = host_uva` (the production
//! `cpu_offload=True` default) the table is in pinned host memory and the fork's
//! `_lookup_ple_embedding_from_pinned_kernel` reads it over UVA, one program per
//! row; `device` is the HBM table read by `F.embedding` (`cpu_offload=False`).
//! Dequantization is not part of this kind: the per-tensor scale is applied by
//! separate elementwise launches. (`engram_lookup` is the block-scaled,
//! dequantizing variant with a different launch and output.)
//!
//! Overlap is not modeled here. Production issues the host lookup on a side
//! stream before layer 0 and joins it at the consuming layer; the composition
//! above this kernel decides how much of it is hidden.
//!
//! `table_rows` is an exact identity, never interpolated: the uniform random
//! gather's TLB and page footprint grows with the table size.

use crate::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::cache::CacheKind;
use crate::kernels::engine::{Basis, KernelSpec, PastGrid, register_kernel};
use crate::sweep::{Axis, SweepGrid};
use crate::{KernelConfig, SweepCoords};

const RESIDENCIES: [&str; 2] = ["host_uva", "device"];
/// The one residency each backend runs on: the fork's pinned lookup reads a
/// host table over UVA, `F.embedding` an HBM one.
const BACKEND_RESIDENCY: [(&str, &str); 4] = [("vllm_triton", "host_uva"), ("torch", "device"), ("sglang_triton", "device"), ("torch_sglang", "device")];

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct EmbeddingRowGatherKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    /// Ids per token, one per disjoint table range.
    pub num_heads: u32,
    /// Table elements per row.
    pub head_dim: u32,
    /// Table length (exact identity: sets the gather footprint).
    pub table_rows: u64,
    /// `host_uva` (pinned host over UVA) or `device` (HBM).
    pub residency: String,
    #[compute_dtype]
    pub weight_dtype: DType,
    /// Range the ids come from, when it is wider than the table: a vocabulary shard gets every token and writes zeros for the ids of the
    /// other ranks. Unset, and absent from the row's key: `table_rows`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id_rows: Option<u64>,
}

#[derive(SweepCoords, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct EmbeddingRowGatherKernelInput {
    /// Rows of the [tokens, heads] id tensor (scheduled tokens).
    pub num_tokens: u32,
}

pub struct EmbeddingRowGatherSpec;

impl KernelSpec for EmbeddingRowGatherSpec {
    type Config = EmbeddingRowGatherKernelConfig;
    type Input = EmbeddingRowGatherKernelInput;
    const KIND: KernelKind = "embedding_row_gather";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::HeldOut);

    fn validate_config(config: &Self::Config) -> anyhow::Result<()> {
        anyhow::ensure!(config.num_heads >= 1, "num_heads must be positive");
        anyhow::ensure!(config.head_dim >= 1, "head_dim must be positive");
        anyhow::ensure!(
            config.table_rows >= u64::from(config.num_heads),
            "table_rows must be at least num_heads, got {}",
            config.table_rows
        );
        anyhow::ensure!(
            RESIDENCIES.contains(&config.residency.as_str()),
            "residency must be one of {RESIDENCIES:?}, got {}",
            config.residency
        );
        if let Some(id_rows) = config.id_rows {
            anyhow::ensure!(id_rows > config.table_rows, "id_rows {id_rows}: leave it unset unless ids reach past the {} table_rows", config.table_rows);
        }
        for backend in &config.backends {
            let runs_on = BACKEND_RESIDENCY.iter().find(|(name, _)| name == backend).map(|(_, residency)| *residency);
            anyhow::ensure!(
                runs_on == Some(config.residency.as_str()),
                "embedding_row_gather backend {backend} does not run with residency {}",
                config.residency
            );
        }
        Ok(())
    }

    fn sweep_grid(_config: &Self::Config) -> SweepGrid {
        // PyTorch's `F.embedding` (index_select) takes a slower small-index
        // path for at most 16 ids, i.e. num_tokens * num_heads <= 16. The grid
        // has both sides of that switch at one head (16, 17: a ~5x step) and
        // at 16 heads (1, 2). At 2, 4 and 8 heads it has none past the switch,
        // so the cell above it (8-16, 4-8, 2-4 tokens) smears the step.
        SweepGrid::new(vec![Axis::values([
            1, 2, 4, 8, 16, 17, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048,
            3072, 4096, 6144, 8192, 12288, 16384, 32768,
        ])])
    }

    fn cache_kind(_: &'static str) -> CacheKind {
        CacheKind::Cache1DLinear
    }

    fn enumerate(
        config: &Self::Config,
        grid: &SweepGrid,
        backend: &'static str,
    ) -> Vec<ArgsPayload> {
        grid.expand_1d(|tokens| {
            let row = ArgsPayload::new()
                .with("backend", backend)
                .with("num_tokens", tokens as u32)
                .with("num_heads", config.num_heads)
                .with("head_dim", config.head_dim)
                .with("table_rows", config.table_rows)
                .with("residency", config.residency.clone())
                .with("weight_dtype", config.weight_dtype.as_str());
            match config.id_rows {
                Some(id_rows) => row.with("id_rows", id_rows),
                None => row,
            }
        })
    }
}

register_kernel!(EmbeddingRowGatherKernel, EmbeddingRowGatherSpec);

#[cfg(test)]
mod tests {
    use super::*;

    fn config(residency: &str) -> EmbeddingRowGatherKernelConfig {
        EmbeddingRowGatherKernelConfig {
            backends: vec!["vllm_triton"],
            gpu_name: "NVIDIA B200".to_string(),
            num_heads: 16,
            head_dim: 160,
            table_rows: 320_001_536,
            residency: residency.to_string(),
            weight_dtype: DType::Fp8E4m3,
            id_rows: None,
        }
    }

    /// Catches a payload that rounds the exact table size (it sets the gather
    /// footprint) or emits a field the Python args schema would reject.
    #[test]
    fn payload_forwards_exact_table_rows_and_matches_python_args() {
        let cfg = config("host_uva");
        let grid = EmbeddingRowGatherSpec::sweep_grid(&cfg);
        let payloads = EmbeddingRowGatherSpec::enumerate(&cfg, &grid, "vllm_triton");
        assert_eq!(payloads.len(), 26);
        let fields = payloads[8].fields();
        let keys: Vec<_> = fields.keys().map(String::as_str).collect();
        assert_eq!(
            keys,
            [
                "backend",
                "head_dim",
                "num_heads",
                "num_tokens",
                "residency",
                "table_rows",
                "weight_dtype"
            ]
        );
        assert_eq!(fields["num_tokens"], 64);
        assert_eq!(fields["table_rows"], 320_001_536u64);
    }

    #[test]
    fn rejects_unknown_residency() {
        let error = EmbeddingRowGatherSpec::validate_config(&config("managed")).unwrap_err();
        assert!(error.to_string().contains("residency"), "{error}");
    }

    /// Catches a deployment pairing the pinned-host lookup with an HBM table
    /// (or `F.embedding` with a host one): the profiler has no such row.
    #[test]
    fn rejects_a_backend_on_the_other_residency() {
        let error = EmbeddingRowGatherSpec::validate_config(&config("device")).unwrap_err();
        assert!(error.to_string().contains("does not run with residency device"), "{error}");
    }
}
