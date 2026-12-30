//! Engram n-gram row lookup (FP8 rows + UE8M0 scales -> BF16).
//!
//! One launch of the fork's `_engram_lookup_kernel`
//! (`ParallelEngramEmbedding.lookup`) for one Engram layer: it gathers
//! `num_tokens * local_heads` rows of `head_dim` FP8 bytes plus
//! `head_dim / quant_block_size` UE8M0 scale bytes, dequantizes, and writes
//! BF16 rows to a device staging buffer. With `residency = host_uva` (the
//! production `cpu_offload=True` default) the tables sit in pinned host memory,
//! are read over UVA, and the launch uses the half-SM background grid;
//! `device` is the HBM table with the full-SM grid.
//!
//! Overlap is not modeled here. Production issues the two Engram layers'
//! lookups right after the n-gram hash kernel at the start of the forward, each
//! on its own per-layer prefetch side stream, so the two run concurrently. They
//! share the host link and TLBs, so a concurrent pair takes about the sum of two
//! isolated lookups (722 us span vs 2 x ~305 us at T=2048). The L3 composition,
//! not this kernel, applies that sum and combines the pair with the main path
//! (forward start to the layer-1 Engram consumer) by max.
//!
//! `table_rows` is an exact identity, never interpolated: the random gather is
//! TLB-bound, so time grows with the table footprint (about 3.6x at T=2048 from
//! a 1 GiB to the 23.6 GiB production table, flattening past 16 GiB). Profile
//! the rank's exact `part_num_embeddings`.

use crate::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::cache::CacheKind;
use crate::kernels::engine::{Basis, KernelSpec, PastGrid, register_kernel};
use crate::sweep::{Axis, SweepGrid};
use crate::{KernelConfig, SweepCoords};

/// The runner's only row geometry (`engram_lookup` runner): 256 FP8 values, 32
/// per scale.
const HEAD_DIM: u32 = 256;
const QUANT_BLOCK_SIZE: u32 = 32;
/// Hash columns of the whole table, `(max_ngram - 1) * n_heads`, at the largest
/// measured config; a rank never owns more.
const MAX_LOCAL_HEADS: u32 = 24;
/// The runner's largest pinned table (400M rows, 98 GiB).
const MAX_TABLE_ROWS: u64 = 400_000_000;
const RESIDENCIES: [&str; 5] = ["host_uva", "host_shared", "host_whole_anonymous", "host_private", "device"];

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct EngramLookupKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    /// Hash columns this rank owns (`part_n_hash_cols`).
    pub local_heads: u32,
    pub head_dim: u32,
    pub quant_block_size: u32,
    /// Rows of this rank's table slice (`part_num_embeddings`).
    /// Exact identity: sets the gather's TLB footprint.
    pub table_rows: u64,
    /// `host_uva` (pinned host, half-SM grid), `host_shared` (one table for all ranks of the host), `host_whole_anonymous` (the
    /// whole table in one process's own memory) or `host_private` (a table per rank), all three on huge pages with the full grid, or `device` (HBM, full grid).
    pub residency: String,
    #[compute_dtype]
    pub weight_dtype: DType,
    /// Hash columns of the ids given to the call, when it also gets those of other ranks and writes zero rows for them. Unset, and absent
    /// from the row's key: `local_heads`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hash_heads: Option<u32>,
    /// Largest token count of one call. Bounds the token axis only; unset, the axis runs to 16,384.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens_per_rank: Option<u32>,
}

#[derive(SweepCoords, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct EngramLookupKernelInput {
    /// Rows of the hash-id tensor this launch reads (scheduled tokens).
    pub num_tokens: u32,
}

pub struct EngramLookupSpec;

impl KernelSpec for EngramLookupSpec {
    type Config = EngramLookupKernelConfig;
    type Input = EngramLookupKernelInput;
    const KIND: KernelKind = "engram_lookup";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::Rough);

    fn validate_config(config: &Self::Config) -> anyhow::Result<()> {
        // The measured domain, not the kernel's: each constant above names the model or table it comes from.
        anyhow::ensure!(
            (1..=MAX_LOCAL_HEADS).contains(&config.local_heads),
            "local_heads is measured in 1..={MAX_LOCAL_HEADS}, got {}",
            config.local_heads
        );
        anyhow::ensure!(config.head_dim == HEAD_DIM, "head_dim is measured at {HEAD_DIM} only, got {}", config.head_dim);
        anyhow::ensure!(
            config.quant_block_size == QUANT_BLOCK_SIZE,
            "quant_block_size is measured at {QUANT_BLOCK_SIZE} only, got {}",
            config.quant_block_size
        );
        anyhow::ensure!(
            (u64::from(config.local_heads)..=MAX_TABLE_ROWS).contains(&config.table_rows),
            "table_rows must be at least local_heads and is measured up to {MAX_TABLE_ROWS}, got {}",
            config.table_rows
        );
        anyhow::ensure!(
            RESIDENCIES.contains(&config.residency.as_str()),
            "residency must be one of {RESIDENCIES:?}, got {}",
            config.residency
        );
        if let Some(hash_heads) = config.hash_heads {
            anyhow::ensure!(
                (config.local_heads + 1..=MAX_LOCAL_HEADS).contains(&hash_heads),
                "hash_heads {hash_heads}: leave it unset unless the call gets the ids of more than its own {} columns, at most {MAX_LOCAL_HEADS}",
                config.local_heads
            );
        }
        // The kernel dequantizes fp8 rows with UE8M0 scales.
        anyhow::ensure!(config.weight_dtype == DType::Fp8E4m3, "engram_lookup reads fp8_e4m3 tables, not {}", config.weight_dtype.as_str());
        Ok(())
    }

    fn sweep_grid(config: &Self::Config) -> SweepGrid {
        let tokens = Axis::values([
            1, 2, 4, 8, 16, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 3072,
            4096, 6144, 8192, 12288, 16384,
        ]);
        SweepGrid::new(vec![Axis::through(tokens, config.max_tokens_per_rank.unwrap_or(u32::MAX))])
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
                .with("local_heads", config.local_heads)
                .with("head_dim", config.head_dim)
                .with("quant_block_size", config.quant_block_size)
                .with("table_rows", config.table_rows)
                .with("residency", config.residency.clone())
                .with("weight_dtype", config.weight_dtype.as_str());
            match config.hash_heads {
                Some(hash_heads) => row.with("hash_heads", hash_heads),
                None => row,
            }
        })
    }
}

register_kernel!(EngramLookupKernel, EngramLookupSpec);

#[cfg(test)]
mod tests {
    use super::*;

    fn config(residency: &str) -> EngramLookupKernelConfig {
        EngramLookupKernelConfig {
            backends: vec!["vllm_triton"],
            gpu_name: "NVIDIA B200".to_string(),
            local_heads: 6,
            head_dim: 256,
            quant_block_size: 32,
            table_rows: 96_000_564,
            residency: residency.to_string(),
            weight_dtype: DType::Fp8E4m3,
            hash_heads: None,
            max_tokens_per_rank: None,
        }
    }

    /// Catches a payload that rounds the exact table size (it sets the TLB
    /// footprint) or leaks a field the Python args schema would reject.
    #[test]
    fn payload_forwards_exact_table_rows_and_matches_python_args() {
        let cfg = config("host_uva");
        let grid = EngramLookupSpec::sweep_grid(&cfg);
        let payloads = EngramLookupSpec::enumerate(&cfg, &grid, "vllm_triton");
        assert_eq!(payloads.len(), 24);
        let fields = payloads[6].fields();
        let keys: Vec<_> = fields.keys().map(String::as_str).collect();
        assert_eq!(
            keys,
            [
                "backend",
                "head_dim",
                "local_heads",
                "num_tokens",
                "quant_block_size",
                "residency",
                "table_rows",
                "weight_dtype"
            ]
        );
        assert_eq!(fields["num_tokens"], 48);
        assert_eq!(fields["table_rows"], 96_000_564u64);
        assert_eq!(fields["residency"], "host_uva");
    }

    /// Catches a key change of existing rows, and a per-rank table that is keyed as if it got only its own ids.
    #[test]
    fn a_rank_that_gets_all_ids_says_so_and_stops_at_its_largest_call() {
        let config = EngramLookupKernelConfig { hash_heads: Some(24), max_tokens_per_rank: Some(2048), ..config("host_private") };
        EngramLookupSpec::validate_config(&config).unwrap();
        let rows = EngramLookupSpec::enumerate(&config, &EngramLookupSpec::sweep_grid(&config), "sglang_triton");
        let last = rows.last().unwrap();
        assert_eq!([last.uint("num_tokens"), last.uint("local_heads"), last.uint("hash_heads")], [2048, 6, 24]);
        assert!(EngramLookupSpec::validate_config(&EngramLookupKernelConfig { hash_heads: Some(6), ..config }).is_err());
    }

    /// The runner only places tables in pinned host memory or HBM.
    #[test]
    fn rejects_unknown_residency() {
        let error = EngramLookupSpec::validate_config(&config("managed")).unwrap_err();
        assert!(error.to_string().contains("residency"), "{error}");
    }
}
