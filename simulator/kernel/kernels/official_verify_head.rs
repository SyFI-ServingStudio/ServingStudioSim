//! A single verify-head, gather or control launch in an official MSA decode step.

use crate::bridge::{de_backends, ArgsPayload, KernelKind};
use crate::cache::CacheKind;
use crate::kernels::official_target_attention::TP7_BATCH_SEGMENTS;
use crate::kernels::engine::{Basis, KernelSpec, PastGrid, register_kernel};
use crate::sweep::{Axis, SweepGrid};
use crate::{KernelConfig, SweepCoords};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct OfficialVerifyHeadKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    pub stack: String,
    pub operation: String,
    pub rank: u32,
    pub min_batch_size: u32,
    pub max_batch_size: u32,
    pub graph_capacity: u32,
    pub verify_width: u32,
    pub hidden_size: u32,
    pub vocab_size: u32,
}

#[derive(Clone, SweepCoords, serde::Serialize, serde::Deserialize)]
pub struct OfficialVerifyHeadKernelInput {
    pub batch_size: u32,
}

pub struct OfficialVerifyHeadSpec;

impl KernelSpec for OfficialVerifyHeadSpec {
    type Config = OfficialVerifyHeadKernelConfig;
    type Input = OfficialVerifyHeadKernelInput;
    const KIND: KernelKind = "official_verify_head";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::Untested);

    fn validate_config(c: &Self::Config) -> anyhow::Result<()> {
        let single = c.min_batch_size == 1 && c.max_batch_size == 1;
        let segment_valid = TP7_BATCH_SEGMENTS.iter().any(|&(lo, hi)| {
            c.min_batch_size == lo
                && lo <= c.max_batch_size
                && c.max_batch_size == c.graph_capacity
                && c.graph_capacity <= hi
        });
        let role = c.operation.as_str();
        let permitted = match c.stack.as_str() {
            "dcp8" => {
                single
                    && matches!(
                        role,
                        "head_norm"
                            | "head_finish_pdl"
                            | "head_persistent"
                            | "embedding_gather"
                            | "advance_emit_next_anchor"
                            | "inject_acceptance"
                    )
            }
            "tp7_batch" => {
                segment_valid
                    && (matches!(role, "head_norm" | "head_finish_pdl" | "gather_embeddings")
                        || (single && role == "head_persistent")
                        || (!single && matches!(role, "head_gemm" | "gather_tokens")))
            }
            _ => false,
        };
        anyhow::ensure!(
            permitted
                && segment_valid
                && c.rank < 8
                && c.verify_width > 0
                && c.hidden_size > 0
                && c.vocab_size > 0,
            "invalid MSA verify-head dispatch or geometry"
        );
        Ok(())
    }

    fn sweep_grid(c: &Self::Config) -> SweepGrid {
        let mut batches = vec![c.min_batch_size, c.max_batch_size];
        batches.dedup();
        SweepGrid::new(vec![Axis::values(batches)])
    }

    fn cache_kind(_: &'static str) -> CacheKind {
        CacheKind::Cache1DLinear
    }

    fn enumerate(c: &Self::Config, grid: &SweepGrid, backend: &'static str) -> Vec<ArgsPayload> {
        grid.expand_1d(|b| {
            ArgsPayload::new()
                .with("backend", backend)
                .with("stack", c.stack.clone())
                .with("operation", c.operation.clone())
                .with("rank", c.rank)
                .with("batch_size", b as u32)
                .with("graph_capacity", c.graph_capacity)
                .with("verify_width", c.verify_width)
                .with("hidden_size", c.hidden_size)
                .with("vocab_size", c.vocab_size)
        })
    }
}

register_kernel!(OfficialVerifyHeadKernel, OfficialVerifyHeadSpec);

#[cfg(test)]
mod tests {
    use super::*;

    fn config(stack: &str, operation: &str, lo: u32, hi: u32) -> OfficialVerifyHeadKernelConfig {
        OfficialVerifyHeadKernelConfig {
            backends: vec!["minimax_msa_v2_sm103"],
            gpu_name: "B300-SXM-288GB".into(),
            stack: stack.into(),
            operation: operation.into(),
            rank: 3,
            min_batch_size: lo,
            max_batch_size: hi,
            graph_capacity: hi,
            verify_width: 8,
            hidden_size: 7168,
            vocab_size: 200064,
        }
    }

    /// A segment's grid spans its own captured request range; the score launch
    /// is the persistent kernel for one request and a GEMM for several.
    #[test]
    fn segments_sweep_their_request_range_and_pick_the_score_launch() {
        let c = config("tp7_batch", "head_gemm", 9, 16);
        OfficialVerifyHeadSpec::validate_config(&c).unwrap();
        let grid = OfficialVerifyHeadSpec::sweep_grid(&c);
        let specs = OfficialVerifyHeadSpec::enumerate(&c, &grid, "minimax_msa_v2_sm103");
        let batches: Vec<_> = specs
            .iter()
            .map(|s| s.fields()["batch_size"].clone())
            .collect();
        assert_eq!(batches, [9, 16]);
        assert_eq!(specs[0].fields()["graph_capacity"], 16);
        assert!(
            OfficialVerifyHeadSpec::validate_config(&config("tp7_batch", "head_gemm", 1, 1))
                .is_err()
        );
        assert!(OfficialVerifyHeadSpec::validate_config(&config(
            "tp7_batch",
            "head_persistent",
            1,
            1
        ))
        .is_ok());
        assert!(
            OfficialVerifyHeadSpec::validate_config(&config("dcp8", "gather_tokens", 1, 1))
                .is_err()
        );
        assert!(
            OfficialVerifyHeadSpec::validate_config(&config("tp7_batch", "head_norm", 9, 17))
                .is_err()
        );
    }
}
