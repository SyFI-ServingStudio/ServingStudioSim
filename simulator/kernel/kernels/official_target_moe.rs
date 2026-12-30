//! The official MSA stack's persistent verify FFN: residual/norm, router, shared/routed projections and peer reduction.
//! Each batch control point names *observed* distinct-expert counts from an independent shape grid.
//! DCP has fixed B=1 and uses prefix history as its other axis: the preceding attention/index
//! launch overlaps this node through PDL. TP7 uses the active batch axis. Both expose the
//! measured hardware duration and its incremental contribution to the same-rank busy union.

use crate::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::cache::{CacheKind, Extrapolation};
use crate::kernels::engine::{KernelSpec, OffGrid, PastGrid, register_kernel};
use crate::sweep::{Axis, Coords, SweepGrid};
use crate::{Dim, KernelConfig, SweepCoords};

/// Rows of one request in a verify step (`rows = 8 x batch_size`,
/// `profiling/kernels/official_target_moe.py`).
const VERIFY_WIDTH: u32 = 8;

#[derive(Clone, Debug, Hash, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct OfficialMoeDemandPoint {
    pub batch_size: u32,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub history_tokens: u32,
    /// Sorted, observed distinct counts; every batch uses the same number of support levels.
    pub distinct_experts: Vec<u32>,
}

fn is_zero(value: &u32) -> bool {
    *value == 0
}

impl OfficialMoeDemandPoint {
    fn coordinate(&self) -> u32 {
        if self.history_tokens == 0 {
            self.batch_size
        } else {
            self.history_tokens
        }
    }
}

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct OfficialTargetMoeKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    pub hidden_size: Dim,
    pub intermediate_size: Dim,
    pub num_experts: Dim,
    pub top_k: u32,
    #[compute_dtype]
    pub input_dtype: DType,
    pub weight_format: DType,
    pub stack: String,
    pub rank_role: String,
    pub tail: bool,
    pub routing_grid: Vec<OfficialMoeDemandPoint>,
}

#[derive(Clone, Debug, SweepCoords, serde::Serialize, serde::Deserialize)]
pub struct OfficialTargetMoeKernelInput {
    pub batch_size: u32,
    #[serde(default)]
    pub history_tokens: u32,
    pub distinct_experts: u32,
}

pub struct OfficialTargetMoeSpec;

fn route_coordinate(points: &[OfficialMoeDemandPoint], coordinate: u32, demand: u32) -> f64 {
    let upper = points.partition_point(|p| p.coordinate() < coordinate);
    let hi = &points[upper.min(points.len() - 1)];
    let lo = &points[upper.saturating_sub(1)];
    let fraction = if coordinate >= hi.coordinate() || lo.coordinate() == hi.coordinate() {
        1.0
    } else {
        f64::from(coordinate - lo.coordinate()) / f64::from(hi.coordinate() - lo.coordinate())
    };
    let at = |i: usize| {
        let low = f64::from(lo.distinct_experts[i]);
        low + fraction * (f64::from(hi.distinct_experts[i]) - low)
    };
    let count = hi.distinct_experts.len();
    let d = f64::from(demand);
    if d < at(0) {
        return -1.0;
    }
    if d > at(count - 1) {
        return count as f64;
    }
    if at(0) == at(count - 1) {
        return (count / 2) as f64;
    }
    for i in 1..count {
        let right = at(i);
        if d <= right {
            if d == right {
                return i as f64;
            }
            let left = at(i - 1);
            return (i - 1) as f64 + (d - left) / (right - left);
        }
    }
    unreachable!("in-range demand has a supporting interval")
}

impl KernelSpec for OfficialTargetMoeSpec {
    type Config = OfficialTargetMoeKernelConfig;
    type Input = OfficialTargetMoeKernelInput;
    const KIND: KernelKind = "official_target_moe";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::ByInput(Self::off_grid);

    fn validate_config(c: &Self::Config) -> anyhow::Result<()> {
        let limit = match (c.stack.as_str(), c.rank_role.as_str()) {
            ("dcp8", "all") => 1,
            ("tp7_batch", "index" | "attention") => 64,
            _ => anyhow::bail!("unsupported official FFN stack/rank role"),
        };
        anyhow::ensure!(
            c.input_dtype == DType::Bf16
                && matches!(c.weight_format, DType::Mxfp8E4m3 | DType::Nvfp4E2m1),
            "unsupported FFN operand dtype"
        );
        anyhow::ensure!(
            c.top_k > 0 && c.top_k <= c.num_experts.get() && !c.routing_grid.is_empty(),
            "valid router geometry and an independent routing grid are required"
        );
        anyhow::ensure!(
            c.routing_grid
                .windows(2)
                .all(|v| v[0].coordinate() < v[1].coordinate()),
            "routing grid context or batch must be strictly increasing"
        );
        for p in &c.routing_grid {
            let levels = &p.distinct_experts;
            anyhow::ensure!(
                !levels.is_empty()
                    && levels.len() == c.routing_grid[0].distinct_experts.len()
                    && (p.history_tokens != 0) == (c.routing_grid[0].history_tokens != 0)
                    && (p.history_tokens == 0 || c.stack == "dcp8")
                    && p.batch_size > 0
                    && p.batch_size <= limit
                    && c.top_k <= levels[0]
                    && levels.windows(2).all(|pair| pair[0] <= pair[1])
                    && levels[levels.len() - 1]
                        <= c.num_experts.get().min(VERIFY_WIDTH * p.batch_size * c.top_k),
                "out-of-domain routing point {p:?}"
            );
            if c.weight_format == DType::Mxfp8E4m3 {
                anyhow::ensure!(
                    !c.tail && levels.iter().all(|&d| d == c.top_k),
                    "dense-as-MoE has exactly top_k active experts"
                );
            }
        }
        Ok(())
    }

    fn sweep_grid(c: &Self::Config) -> SweepGrid {
        let shapes = c.routing_grid.iter().map(|p| p.coordinate());
        let count = c.routing_grid[0].distinct_experts.len() as u32;
        let levels = if c
            .routing_grid
            .iter()
            .all(|p| p.distinct_experts.first() == p.distinct_experts.last())
        {
            vec![count / 2]
        } else {
            (0..count).collect()
        };
        SweepGrid::new(vec![Axis::values(shapes), Axis::values(levels)])
    }

    fn cache_kind(_: &'static str) -> CacheKind {
        CacheKind::Cache2DLinear(Extrapolation::Product)
    }

    fn cache_coords(c: &Self::Config, v: &Self::Input) -> Coords {
        let coordinate = if c.routing_grid[0].history_tokens > 0 {
            v.history_tokens
        } else {
            v.batch_size
        };
        Coords::new([
            f64::from(coordinate),
            route_coordinate(&c.routing_grid, coordinate, v.distinct_experts),
        ])
    }

    fn enumerate(c: &Self::Config, grid: &SweepGrid, backend: &'static str) -> Vec<ArgsPayload> {
        grid.expand_2d(|shape, level| {
            let shape = shape as u32;
            let i = c
                .routing_grid
                .binary_search_by_key(&shape, |p| p.coordinate())
                .expect("shape axis from independent routing grid");
            let point = &c.routing_grid[i];
            let mut args = ArgsPayload::new()
                .with("backend", backend)
                .with("hidden_size", c.hidden_size.get())
                .with("intermediate_size", c.intermediate_size.get())
                .with("num_experts", c.num_experts.get())
                .with("top_k", c.top_k)
                .with("input_dtype", c.input_dtype.as_str())
                .with("weight_format", c.weight_format.as_str())
                .with("stack", c.stack.clone())
                .with("rank_role", c.rank_role.clone())
                .with("tail", c.tail)
                .with("batch_size", point.batch_size)
                .with("distinct_experts", point.distinct_experts[level as usize]);
            if point.history_tokens > 0 {
                args = args.with("history_tokens", point.history_tokens);
            }
            args
        })
    }
}

impl OfficialTargetMoeSpec {
    // Only the actually measured D range is supported by the grid at a given B. An outside
    // query uses the nearest boundary with EXTRAPOLATED coverage, not an unconstrained slope.
    fn off_grid(_: &<Self as KernelSpec>::Config, _grid: &SweepGrid, _: &<Self as KernelSpec>::Input, _: &'static str) -> OffGrid<<Self as KernelSpec>::Input> {
        OffGrid::Edge
    }
}

register_kernel!(OfficialTargetMoeKernel, OfficialTargetMoeSpec);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixed_batch_dcp_projects_demand_between_two_physical_histories() {
        let points = [
            OfficialMoeDemandPoint {
                batch_size: 1,
                history_tokens: 8,
                distinct_experts: vec![4, 10, 18],
            },
            OfficialMoeDemandPoint {
                batch_size: 1,
                history_tokens: 24,
                distinct_experts: vec![4, 14, 30],
            },
        ];
        assert_eq!(route_coordinate(&points, 16, 12), 1.0);
        assert_eq!(route_coordinate(&points, 16, 18), 1.5);
    }

    #[test]
    fn irregular_batch_support_points_project_physical_d_and_flag_edges() {
        let points = [
            OfficialMoeDemandPoint {
                batch_size: 2,
                history_tokens: 0,
                distinct_experts: vec![12, 22, 42],
            },
            OfficialMoeDemandPoint {
                batch_size: 4,
                history_tokens: 0,
                distinct_experts: vec![14, 32, 62],
            },
        ];
        assert_eq!(route_coordinate(&points, 2, 22), 1.);
        assert_eq!(route_coordinate(&points, 3, 20), 0.5);
        assert_eq!(route_coordinate(&points, 20, 62), 2.);
        assert_eq!(route_coordinate(&points, 3, 70), 3.);
        let five = [OfficialMoeDemandPoint {
            batch_size: 2,
            history_tokens: 0,
            distinct_experts: vec![4, 12, 12, 24, 32],
        }];
        assert_eq!(route_coordinate(&five, 2, 18), 2.5);
        let dense = [OfficialMoeDemandPoint {
            batch_size: 2,
            history_tokens: 0,
            distinct_experts: vec![4, 4, 4],
        }];
        assert_eq!(route_coordinate(&dense, 2, 5), 3.);
        assert_eq!(route_coordinate(&dense, 2, 4), 1.);
    }
}
