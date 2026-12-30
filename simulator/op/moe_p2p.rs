//! Point-to-point MoE exchange: the steps of dispatch / combine → L1 `p2p_intra` (within an NVLink domain) and `p2p_inter`
//! (across domains).
//!
//! A step's message size is the bytes the busiest rank sends or receives. [`simulate_moe_comm`] simulates its curve over the token count at
//! build time from the routing distribution.

use std::sync::{Arc, OnceLock};

use crate::compound::moe_p2p_sim::simulate_moe_comm;
use crate::compound::moe_p2p::{BottleneckCurve, MoeNetConfig, P2pTier, SIM_SEED, SIM_TRIALS, SIM_T_GRID};
use kernel::kernels::{P2pInterKernel, P2pInterKernelInput, P2pInterSpec, P2pIntraKernel, P2pIntraKernelInput, P2pIntraSpec};
use kernel::{BackendDefaults, BuildError, CostNode, CostTreeBuilder, Evaluator, KernelConfig, LeafMetrics, PerfApiBridge, Probe};
use language::batch::{IterationBatch, RowCountSource};
use language::dsl::{self, Extent, NewOutput, Tensor};
use crate::{BuiltOp, OpDescription};

/// One EP group's exchange: its config and the curves simulated from it (one simulation shared by dispatch, combine, all layers
/// and all programs).
pub struct PointToPointExchange {
    /// backends and gpu_name are ignored here; the deployment and the recording fill them in.
    pub config: MoeNetConfig,
    curves: OnceLock<Vec<BottleneckCurve>>,
}

impl PointToPointExchange {
    pub fn new(config: MoeNetConfig) -> Arc<Self> {
        Arc::new(PointToPointExchange { config, curves: OnceLock::new() })
    }

    fn curves(&self) -> &[BottleneckCurve] {
        self.curves.get_or_init(|| {
            let config = &self.config;
            simulate_moe_comm(config.routing.ppm(), config.top_k, &config.net_params(), config.placement, &SIM_T_GRID, SIM_TRIALS, SIM_SEED).to_vec()
        })
    }
}

/// Sends activations to the ranks that hold a selected expert, by the routing distribution. inputs are the DP groups' activations
/// [rows, hidden]. Returns the activations each EP rank receives [Tokens, hidden], where Tokens is the calling batch's: the
/// tokens of all DP groups.
pub fn moe_p2p_dispatch(name: &str, inputs: &[Tensor], exchange: &Arc<PointToPointExchange>) -> Vec<Tensor> {
    record(name, inputs, exchange, Direction::Dispatch, exchange.config.ep_size)
}

/// Sends the EP ranks' partial outputs back and reduces them. Returns output_count outputs, one per DP group [the group's Tokens, hidden].
pub fn moe_p2p_combine(name: &str, inputs: &[Tensor], exchange: &Arc<PointToPointExchange>, output_count: u32) -> Vec<Tensor> {
    record(name, inputs, exchange, Direction::Combine, output_count)
}

fn record(name: &str, inputs: &[Tensor], exchange: &Arc<PointToPointExchange>, direction: Direction, output_count: u32) -> Vec<Tensor> {
    let input_info = dsl::tensor_info(inputs[0]);
    let hidden = input_info.last_fixed_dimension().clone();
    assert_eq!(hidden.get(), exchange.config.h, "{name}: the activation must be as wide as the exchange config's hidden");
    let op_description = MoeP2pOpDescription {
        exchange: exchange.clone(),
        gpu_name: dsl::gpu_name(),
        direction,
    };
    // After dispatch every EP rank holds all tokens; after combine each DP group holds only its own.
    let rows = |index: u32| match direction {
        Direction::Dispatch => Extent::BatchRows(RowCountSource::Tokens),
        Direction::Combine => dsl::rank_rows(RowCountSource::Tokens, index),
    };
    let outputs = (0..output_count).map(|index| NewOutput {
        name: format!("{name}.output.{index}"),
        shape: vec![rows(index), Extent::Fixed(hidden.clone())],
        dtype: input_info.dtype,
    }).collect();
    dsl::record_op(name, Box::new(op_description), inputs.to_vec(), outputs, vec![])
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Direction {
    Dispatch,
    Combine,
}

impl Direction {
    /// (slot name, index of the curve returned by `simulate_moe_comm`), in execution order.
    fn steps(self) -> &'static [(&'static str, usize)] {
        match self {
            Direction::Dispatch => &[("dispatch_inter", 0), ("dispatch_intra", 1)],
            Direction::Combine => &[("combine_intra_reduce", 2), ("combine_inter_reduce", 3), ("combine_inter_bcast", 4), ("combine_intra_fanout", 5)],
        }
    }
}

struct MoeP2pOpDescription {
    exchange: Arc<PointToPointExchange>,
    gpu_name: String,
    direction: Direction,
}

impl OpDescription for MoeP2pOpDescription {
    fn fold_key(&self) -> String {
        format!("moe_p2p {:?} {:?}", self.direction, self.exchange.config)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let config = MoeNetConfig { backends: Vec::new(), gpu_name: self.gpu_name.clone(), ..self.exchange.config.clone() };
        let (mut intra, mut inter) = (config.p2p_intra_config(), config.p2p_inter_config());
        intra.backends = backend_defaults.backends_for::<P2pIntraSpec>(call_name, intra.compute_dtype())?;
        inter.backends = backend_defaults.backends_for::<P2pInterSpec>(call_name, inter.compute_dtype())?;
        let curves = self.exchange.curves();
        Ok(Box::new(BuiltMoeP2pOp {
            intra: P2pIntraKernel::build(format!("{name}.intra"), intra, bridge)?,
            inter: P2pInterKernel::build(format!("{name}.inter"), inter, bridge)?,
            steps: self.direction.steps().iter().map(|&(step, curve)| (format!("{name}.{step}"), curves[curve].clone())).collect(),
        }))
    }
}

struct BuiltMoeP2pOp {
    intra: P2pIntraKernel,
    inter: P2pInterKernel,
    steps: Vec<(String, BottleneckCurve)>,
}

impl BuiltOp for BuiltMoeP2pOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        CostNode::Sum(self.steps.iter().map(|(name, curve)| match curve.tier {
            P2pTier::IntraDomain => builder.leaf(name.clone(), self.intra.kind(), self.intra.describe_config()),
            P2pTier::InterDomain => builder.leaf(name.clone(), self.inter.kind(), self.inter.describe_config()),
        }).collect())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let tokens = u64::from(batch.resolve_row_count(RowCountSource::Tokens));
        for (_, curve) in &self.steps {
            let message_size_bytes = curve.bottleneck(tokens);
            // A step with no bytes to send does not launch (a single NVLink domain has no cross-domain steps).
            let launches = active && message_size_bytes > 0;
            match curve.tier {
                P2pTier::IntraDomain => {
                    let input = P2pIntraKernelInput { message_size_bytes };
                    let metrics = if launches { self.intra.eval(&input) } else { LeafMetrics::ZERO };
                    evaluator.push(metrics, || input.into());
                }
                P2pTier::InterDomain => {
                    let input = P2pInterKernelInput { message_size_bytes };
                    let metrics = if launches { self.inter.eval(&input) } else { LeafMetrics::ZERO };
                    evaluator.push(metrics, || input.into());
                }
            }
        }
    }
    fn launches_slot(&self, batch: &IterationBatch, slot: usize) -> bool {
        self.steps[slot].1.bottleneck(u64::from(batch.resolve_row_count(RowCountSource::Tokens))) > 0
    }
}
