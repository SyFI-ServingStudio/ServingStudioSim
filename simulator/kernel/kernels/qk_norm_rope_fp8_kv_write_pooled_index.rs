//! The attention prologue of a shared-K/V MQA layer with a pooled-key block
//! indexer, in one launch: the shared-K/V form of `qk_norm_rope_fp8_kv_write`
//! (per-head RMSNorm, partial NeoX RoPE, fp8 queries, the fp8 shared vector
//! into the paged cache) plus the indexer's key path (index-key RMSNorm and
//! RoPE, softmax pooling of every `index_pool_tokens` rows, the NVFP4 store of
//! each completed `index_block_tokens` block, the open block's rows to the
//! request's ring) for decode requests and prefill pieces alike. The Python
//! `QkNormRopeFp8KvWritePooledIndexArgs` dataclass owns the schema.
//!
//! Two axes: the launch's rows and the requests they belong to (each request
//! runs its own index blocks; the profile splits the rows evenly). Rows and
//! requests add -> `Cache2DLinear(Sum)`; cells with more requests than
//! rows are infeasible.

use crate::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::cache::{CacheKind, Extrapolation};
use crate::kernels::draft_rows::DRAFT_ROW_AXIS;
use crate::kernels::engine::{Basis, KernelSpec, PastGrid, register_kernel};
use crate::sweep::{Axis, SweepGrid};
use crate::{Dim, KernelConfig, SweepCoords};

/// Rows below [`DRAFT_ROW_AXIS`]'s 8 (one to four decode rows on a TP rank) and
/// past its 8192 (prefill chunks).
const SMALL_ROW_POINTS: [u32; 3] = [1, 2, 4];
const PREFILL_ROW_POINTS: [u32; 3] = [16384, 32768, 65536];

/// Requests (decode/verify requests plus prefill pieces) of one launch.
const REQUEST_POINTS: [u32; 11] = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024];

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct QkNormRopeFp8KvWritePooledIndexKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    pub num_qo_heads: Dim,
    pub head_dim: Dim,
    pub rope_dim: u32,
    pub page_size: u32,
    #[compute_dtype]
    pub input_dtype: DType,
    #[kv_dtype]
    pub kv_dtype: DType,
    pub index_head_dim: u32,
    pub index_rope_dim: u32,
    /// Rows pooled into one stored index key.
    pub index_pool_tokens: u32,
    /// Tokens of a selection block; its pooled keys are stored when it completes.
    pub index_block_tokens: u32,
    pub index_page_tokens: u32,
    pub index_dtype: DType,
}

#[derive(Clone, Debug, SweepCoords, serde::Serialize, serde::Deserialize)]
pub struct QkNormRopeFp8KvWritePooledIndexKernelInput {
    /// Rows of the launch (every request's).
    pub num_tokens: u32,
    /// Decode/verify requests plus prefill pieces the rows belong to.
    pub num_requests: u32,
}

pub struct QkNormRopeFp8KvWritePooledIndexSpec;

fn row_axis() -> Vec<f64> {
    SMALL_ROW_POINTS
        .iter()
        .chain(&DRAFT_ROW_AXIS)
        .chain(&PREFILL_ROW_POINTS)
        .map(|&n| f64::from(n))
        .collect()
}

impl KernelSpec for QkNormRopeFp8KvWritePooledIndexSpec {
    type Config = QkNormRopeFp8KvWritePooledIndexKernelConfig;
    type Input = QkNormRopeFp8KvWritePooledIndexKernelInput;

    const KIND: KernelKind = "qk_norm_rope_fp8_kv_write_pooled_index";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::HeldOut);

    fn sweep_grid(_config: &Self::Config) -> SweepGrid {
        SweepGrid::new(vec![row_axis(), Axis::values(REQUEST_POINTS)])
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        // The main branch scales with rows, the index branch's block count with
        // rows / block + a few blocks per request: the axes add.
        CacheKind::Cache2DLinear(Extrapolation::Sum)
    }

    fn infeasible_mask(_config: &Self::Config, grid: &SweepGrid) -> Vec<bool> {
        // Every request has at least one row.
        grid.expand_2d(|num_tokens, num_requests| num_requests > num_tokens)
    }

    fn enumerate(
        config: &Self::Config,
        grid: &SweepGrid,
        backend: &'static str,
    ) -> Vec<ArgsPayload> {
        grid.expand_2d(|num_tokens, num_requests| {
            ArgsPayload::new()
                .with("backend", backend)
                .with("num_tokens", num_tokens as u32)
                .with("num_requests", num_requests as u32)
                .with("num_qo_heads", config.num_qo_heads.get())
                .with("head_dim", config.head_dim.get())
                .with("rope_dim", config.rope_dim)
                .with("page_size", config.page_size)
                .with("input_dtype", config.input_dtype.as_str())
                .with("kv_dtype", config.kv_dtype.as_str())
                .with("index_head_dim", config.index_head_dim)
                .with("index_rope_dim", config.index_rope_dim)
                .with("index_pool_tokens", config.index_pool_tokens)
                .with("index_block_tokens", config.index_block_tokens)
                .with("index_page_tokens", config.index_page_tokens)
                .with("index_dtype", config.index_dtype.as_str())
        })
    }
}

register_kernel!(QkNormRopeFp8KvWritePooledIndexKernel, QkNormRopeFp8KvWritePooledIndexSpec);

#[cfg(test)]
mod tests {
    use super::{
        QkNormRopeFp8KvWritePooledIndexKernelConfig, QkNormRopeFp8KvWritePooledIndexKernelInput,
        QkNormRopeFp8KvWritePooledIndexSpec,
    };
    use crate::bridge::DType;
    use crate::kernels::engine::KernelSpec;
    use crate::SweepCoords;

    fn config() -> QkNormRopeFp8KvWritePooledIndexKernelConfig {
        QkNormRopeFp8KvWritePooledIndexKernelConfig {
            backends: vec!["cuda_one_launch"],
            gpu_name: "NVIDIA B300".to_string(),
            num_qo_heads: 128.into(),
            head_dim: 256.into(),
            rope_dim: 64,
            page_size: 16,
            input_dtype: DType::Bf16,
            kv_dtype: DType::Fp8E4m3,
            index_head_dim: 128,
            index_rope_dim: 64,
            index_pool_tokens: 4,
            index_block_tokens: 16,
            index_page_tokens: 128,
            index_dtype: DType::Nvfp4E2m1,
        }
    }

    /// Catches a payload that drops or renames a field of the Python args
    /// dataclass (the bridge would reject it, or read another row).
    #[test]
    fn enumerate_forwards_every_wire_field() {
        let cfg = config();
        let grid = QkNormRopeFp8KvWritePooledIndexSpec::sweep_grid(&cfg);
        let payloads =
            QkNormRopeFp8KvWritePooledIndexSpec::enumerate(&cfg, &grid, "cuda_one_launch");
        let mut keys: Vec<_> = payloads[0].fields().keys().map(String::as_str).collect();
        keys.sort();
        assert_eq!(
            keys,
            [
                "backend",
                "head_dim",
                "index_block_tokens",
                "index_dtype",
                "index_head_dim",
                "index_page_tokens",
                "index_pool_tokens",
                "index_rope_dim",
                "input_dtype",
                "kv_dtype",
                "num_qo_heads",
                "num_requests",
                "num_tokens",
                "page_size",
                "rope_dim"
            ]
        );
        assert_eq!(payloads[0].fields()["index_dtype"], serde_json::json!("nvfp4_e2m1"));
    }

    /// Catches the grid profiling launches with more requests than rows, or
    /// losing the decode (1-4 rows) and prefill (65536 rows) ends.
    #[test]
    fn grid_keeps_requests_within_rows() {
        let cfg = config();
        let grid = QkNormRopeFp8KvWritePooledIndexSpec::sweep_grid(&cfg);
        assert_eq!(grid.axes()[0].first(), Some(&1.0));
        assert_eq!(grid.axes()[0].last(), Some(&65536.0));
        assert_eq!(grid.axes()[1].last(), Some(&1024.0));
        let mask = QkNormRopeFp8KvWritePooledIndexSpec::infeasible_mask(&cfg, &grid);
        let payloads =
            QkNormRopeFp8KvWritePooledIndexSpec::enumerate(&cfg, &grid, "cuda_one_launch");
        assert_eq!(mask.len(), payloads.len());
        let mut feasible = 0;
        for (p, &skip) in payloads.iter().zip(&mask) {
            let t = p.fields()["num_tokens"].as_u64().unwrap();
            let r = p.fields()["num_requests"].as_u64().unwrap();
            assert_eq!(skip, r > t);
            feasible += usize::from(!skip);
        }
        // The spec count per (GPU, heads) the profile fill sends.
        assert_eq!(feasible, 202);
        let input = QkNormRopeFp8KvWritePooledIndexKernelInput {
            num_tokens: 4104,
            num_requests: 9,
        };
        assert_eq!(&*input.coords(), &[4104.0, 9.0]);
    }
}
