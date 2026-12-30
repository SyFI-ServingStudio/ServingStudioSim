//! MSA DSpark commit, per-layer and Markov-head graph nodes on one TP8 rank.
//! Multi-request layer zero receives QKV from the commit kernel. In the single
//! path the attention and FFN launches are distinct at every layer.

use crate::bridge::{de_backends, ArgsPayload, KernelKind};
use crate::cache::{CacheKind, Extrapolation};
use crate::kernels::engine::{Basis, KernelSpec, PastGrid, register_kernel};
use crate::sweep::{Axis, SweepGrid};
use crate::{KernelConfig, SweepCoords};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct OfficialDsparkKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    pub path: String,
    pub role: String,
    pub rank: u32,
    pub draft_rows: u32,
    pub draft_layers: u32,
    pub sliding_window: u32,
    pub hidden_size: u32,
    pub intermediate_size: u32,
    pub num_attention_heads: u32,
    pub num_key_value_heads: u32,
    pub head_dim: u32,
    pub markov_rank: u32,
    pub feature_layers: u32,
    pub vocab_size: u32,
}

#[derive(Clone, Debug, SweepCoords, serde::Serialize, serde::Deserialize)]
pub struct OfficialDsparkKernelInput {
    pub batch_size: u32,
    /// Commit rows, window-clipped context tokens, or zero for a fixed role.
    /// Heterogeneous requests contribute their arithmetic mean after clipping.
    pub work_per_request: f64,
}

pub struct OfficialDsparkSpec;

impl KernelSpec for OfficialDsparkSpec {
    type Config = OfficialDsparkKernelConfig;
    type Input = OfficialDsparkKernelInput;
    const KIND: KernelKind = "official_dspark";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::Rough);

    fn validate_config(c: &Self::Config) -> anyhow::Result<()> {
        anyhow::ensure!(c.rank < 8, "DSpark requires a TP8 rank");
        let is_batch = match c.path.as_str() {
            "dcp8" | "tp7_paged" => false,
            "tp7_batch" => true,
            _ => anyhow::bail!("unknown DSpark path {}", c.path),
        };
        let supported = match c.role.as_str() {
            "commit" | "markov_head" => true,
            "layer_first" | "layer" => is_batch,
            "attention_first" | "attention" | "ffn" => !is_batch,
            _ => false,
        };
        anyhow::ensure!(supported, "unknown role {} for {}", c.role, c.path);
        let min = 1 + u32::from(c.path == "dcp8");
        anyhow::ensure!(
            c.draft_rows > 0 && c.sliding_window.saturating_sub(c.draft_rows) >= min,
            "DSpark window must fit the draft block and attention history"
        );
        anyhow::ensure!(
            [
                c.draft_layers,
                c.hidden_size,
                c.intermediate_size,
                c.num_attention_heads,
                c.num_key_value_heads,
                c.head_dim,
                c.markov_rank,
                c.feature_layers,
                c.vocab_size
            ]
            .iter()
            .all(|v| *v > 0),
            "DSpark dimensions must be positive"
        );
        Ok(())
    }

    fn sweep_grid(c: &Self::Config) -> SweepGrid {
        // Endpoints of the release's multi-request dispatch segments.
        let batch = if c.path == "tp7_batch" {
            Axis::values([2, 4, 5, 8, 9, 16, 17, 32, 33, 64])
        } else {
            Axis::values([1])
        };
        let work = match c.role.as_str() {
            "commit" => {
                let width = c.draft_rows + 1;
                let mut counts = vec![1, width / 2, width];
                if c.path != "dcp8" {
                    counts.push(0);
                }
                counts.sort_unstable();
                counts.dedup();
                Axis::values(counts)
            }
            "markov_head" | "ffn" => Axis::values([0]),
            _ => {
                // Independent grid cases run the initial token, 16-token and
                // 512-token histories, then the full window. The DCP verify
                // retires the full verification block in these probes; TP7
                // drafts first. Choose actual measured coordinates on both paths.
                let max = c.sliding_window - c.draft_rows;
                let advance = if c.path == "dcp8" {
                    c.draft_rows + 1
                } else {
                    0
                };
                let mut points = vec![max];
                points.extend([1u32, 16, 512].map(|past| past.saturating_add(advance).min(max)));
                points.sort_unstable();
                points.dedup();
                Axis::values(points)
            }
        };
        SweepGrid::new(vec![batch, work])
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache2DLinear(Extrapolation::Sum)
    }

    fn enumerate(c: &Self::Config, grid: &SweepGrid, backend: &'static str) -> Vec<ArgsPayload> {
        grid.expand_2d(|b, work| {
            ArgsPayload::new()
                .with("backend", backend)
                .with("rank", c.rank)
                .with("path", c.path.clone())
                .with("role", c.role.clone())
                .with("batch_size", b as u32)
                .with("work_per_request", work)
                .with("draft_rows", c.draft_rows)
                .with("draft_layers", c.draft_layers)
                .with("sliding_window", c.sliding_window)
                .with("hidden_size", c.hidden_size)
                .with("intermediate_size", c.intermediate_size)
                .with("num_attention_heads", c.num_attention_heads)
                .with("num_key_value_heads", c.num_key_value_heads)
                .with("head_dim", c.head_dim)
                .with("markov_rank", c.markov_rank)
                .with("feature_layers", c.feature_layers)
                .with("vocab_size", c.vocab_size)
        })
    }
}

register_kernel!(OfficialDsparkKernel, OfficialDsparkSpec);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn feasible_sweep_for_every_graph_role() {
        let mut c: OfficialDsparkKernelConfig = serde_json::from_value(serde_json::json!({
            "backends":["minimax_msa_v2_sm103"],"gpu_name":"NVIDIA B300","path":"","role":"","rank":7,
            "draft_rows":7,"draft_layers":5,"sliding_window":2048,"hidden_size":7168,
            "intermediate_size":20480,"num_attention_heads":128,"num_key_value_heads":1,
            "head_dim":256,"markov_rank":256,"feature_layers":5,"vocab_size":200064
        })).unwrap();
        for path in ["dcp8", "tp7_paged", "tp7_batch"] {
            c.path = path.into();
            let roles = if path == "tp7_batch" {
                vec!["commit", "layer_first", "layer", "markov_head"]
            } else {
                vec![
                    "commit",
                    "attention_first",
                    "attention",
                    "ffn",
                    "markov_head",
                ]
            };
            for role in roles {
                c.role = role.into();
                OfficialDsparkSpec::validate_config(&c).unwrap();
                let grid = OfficialDsparkSpec::sweep_grid(&c);
                let payloads = OfficialDsparkSpec::enumerate(&c, &grid, c.backends[0]);
                assert!(payloads.len() <= 500);
                let batch = &grid.axes()[0];
                assert_eq!(
                    *batch.first().unwrap(),
                    if path == "tp7_batch" { 2. } else { 1. }
                );
                assert_eq!(
                    *batch.last().unwrap(),
                    if path == "tp7_batch" { 64. } else { 1. }
                );
                let work = &grid.axes()[1];
                let (low, high) = match role {
                    "commit" => (if path == "dcp8" { 1. } else { 0. }, 8.),
                    "ffn" | "markov_head" => (0., 0.),
                    _ => (if path == "dcp8" { 9. } else { 1. }, 2041.),
                };
                assert_eq!((work[0], *work.last().unwrap()), (low, high));
                assert_eq!(payloads[0].fields().len(), 17);
            }
        }
    }
}
