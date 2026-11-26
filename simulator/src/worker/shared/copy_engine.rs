//! The copy engine's price for one batch of copies, for any worker-side
//! mover: balanced retention's peer pull, a phase-switched server's KDA state
//! gather and prefix pulls, a host tier's reads and writes.
//!
//! One [`CopyEngine`] prices one [`CopyRoute`] on one GPU type from the
//! measured `copy_engine_batch` L1 kernel: `N` pieces of `P` bytes in one
//! `cuMemcpyBatchAsync`, the time the issuer waits for it. A batch whose
//! pieces differ in size is priced at their mean size: the kernel's cost is a
//! fixed part plus a part per piece plus a part per byte, which the mean keeps.

use std::fmt;
use std::sync::Arc;

use anyhow::Context;

use crate::common::Time;
use crate::timing::kernels::{
    CopyEngineBatchKernel, CopyEngineBatchKernelConfig, CopyEngineBatchKernelInput, CopyRoute,
};
use crate::timing::PerfApiBridge;

/// The profiled backend: the CUDA driver's `cuMemcpyBatchAsync`.
const BACKEND: &str = "cuda_driver";

/// One route's batch price. Cheap to clone (the kernel is shared).
#[derive(Clone)]
pub struct CopyEngine {
    route: CopyRoute,
    cost: Cost,
}

#[derive(Clone)]
enum Cost {
    Measured(Arc<CopyEngineBatchKernel>),
    /// `fixed + pieces · per_piece + bytes / bytes_per_us`: the unit-test seam
    /// (the measured kernel needs the perf-api bridge and `profile.db`).
    #[cfg(test)]
    Linear {
        fixed: Time,
        us_per_piece: f64,
        bytes_per_us: f64,
    },
}

impl CopyEngine {
    /// The measured `route` on `gpu_name`.
    pub fn profiled(
        route: CopyRoute,
        gpu_name: &str,
        bridge: &PerfApiBridge,
    ) -> anyhow::Result<Self> {
        let kernel = CopyEngineBatchKernel::build(
            format!("copy_engine_batch.{}", route.as_str()),
            CopyEngineBatchKernelConfig {
                backends: vec![BACKEND],
                gpu_name: gpu_name.to_string(),
                route,
            },
            bridge,
        )
        .with_context(|| {
            format!(
                "building copy_engine_batch ({}) on {gpu_name}",
                route.as_str()
            )
        })?;
        Ok(Self {
            route,
            cost: Cost::Measured(Arc::new(kernel)),
        })
    }

    /// A linear price, for tests.
    #[cfg(test)]
    pub(crate) fn linear(fixed: Time, us_per_piece: f64, bytes_per_us: f64) -> Self {
        Self {
            route: CopyRoute::PeerPull,
            cost: Cost::Linear {
                fixed,
                us_per_piece,
                bytes_per_us,
            },
        }
    }

    pub fn route(&self) -> CopyRoute {
        self.route
    }

    /// One batch of `pieces` copies moving `bytes` in all (each piece
    /// `bytes / pieces`, rounded up); zero for an empty batch.
    pub fn batch(&self, pieces: u64, bytes: u64) -> Time {
        if pieces == 0 || bytes == 0 {
            return Time::ZERO;
        }
        match &self.cost {
            Cost::Measured(kernel) => {
                let leaf = kernel.eval(&CopyEngineBatchKernelInput {
                    num_pieces: pieces,
                    piece_bytes: bytes.div_ceil(pieces),
                });
                Time::from_ms(f64::from(leaf.m.time_ms).max(0.0))
            }
            #[cfg(test)]
            Cost::Linear {
                fixed,
                us_per_piece,
                bytes_per_us,
            } => {
                let us = pieces as f64 * us_per_piece + bytes as f64 / bytes_per_us;
                *fixed + Time::from_ns((us * 1e3).round() as u64)
            }
        }
    }
}

impl fmt::Debug for CopyEngine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let source = match &self.cost {
            Cost::Measured(kernel) => format!("copy_engine_batch on {}", kernel.config.gpu_name),
            #[cfg(test)]
            Cost::Linear { .. } => "linear (test)".to_string(),
        };
        f.debug_struct("CopyEngine")
            .field("route", &self.route)
            .field("cost", &source)
            .finish()
    }
}

impl PartialEq for CopyEngine {
    /// Same route and same source (the same kernel, or equal test constants).
    fn eq(&self, other: &Self) -> bool {
        self.route == other.route
            && match (&self.cost, &other.cost) {
                (Cost::Measured(a), Cost::Measured(b)) => Arc::ptr_eq(a, b),
                #[cfg(test)]
                (
                    Cost::Linear {
                        fixed: f0,
                        us_per_piece: p0,
                        bytes_per_us: b0,
                    },
                    Cost::Linear {
                        fixed: f1,
                        us_per_piece: p1,
                        bytes_per_us: b1,
                    },
                ) => f0 == f1 && p0 == p1 && b0 == b1,
                #[cfg(test)]
                _ => false,
            }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_empty_batch_is_free() {
        let engine = CopyEngine::linear(Time::from_us(20), 1.0, 1e3);
        assert_eq!(engine.batch(0, 0), Time::ZERO);
        assert_eq!(engine.batch(4, 0), Time::ZERO);
        assert_eq!(engine.batch(4, 4_000), Time::from_us(20) + Time::from_us(8));
    }
}
