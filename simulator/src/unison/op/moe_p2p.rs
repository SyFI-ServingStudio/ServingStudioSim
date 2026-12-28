//! 点对点 MoE 交换：dispatch / combine 各步 → L1 `p2p_intra`（NVLink 域内）和 `p2p_inter`（跨域）。
//!
//! 每一步的消息大小 = 最忙的 rank 收发的字节，随 token 数的曲线由 [`simulate_moe_comm`] 在编译时按路由分布模拟出来
//! （和 `crate::op::moe::{MoeDispatchOp, MoeCombineOp}` 同一条曲线、同样的 slot）。

use std::sync::{Arc, OnceLock};

use crate::unison::op::compound::moe_p2p_sim::simulate_moe_comm;
use crate::unison::op::compound::moe_p2p::{BottleneckCurve, MoeNetConfig, P2pTier, SIM_SEED, SIM_TRIALS, SIM_T_GRID};
use crate::timing::kernels::{P2pInterKernel, P2pInterKernelInput, P2pInterSpec, P2pIntraKernel, P2pIntraKernelInput, P2pIntraSpec};
use crate::timing::{BackendDefaults, BuildError, CostNode, CostTreeBuilder, Evaluator, KernelConfig, LeafMetrics, PerfApiBridge, Probe};
use crate::unison::batch::{IterationBatch, RowCountSource};
use crate::unison::dsl::{self, Extent, NewOutput, Tensor};
use crate::unison::op::{BuiltOp, OpDescription};

/// 一个 EP 组的交换：配置，和按它模拟出的各步曲线（dispatch、combine、每层、每个程序共用一次模拟）。
pub struct PointToPointExchange {
    /// backends 和 gpu_name 由部署 / 录制填，这里忽略。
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

/// 按路由分布把激活发到有命中专家的 rank。inputs 是各 DP 组的激活 [rows, hidden]；返回每个 EP rank 收到的激活
/// [Tokens, hidden]（Tokens 是调用处的批次的，即全部 DP 组的 token）。
pub fn moe_p2p_dispatch(name: &str, inputs: &[Tensor], exchange: &Arc<PointToPointExchange>) -> Vec<Tensor> {
    record(name, inputs, exchange, Direction::Dispatch, exchange.config.ep_size)
}

/// 把各 EP rank 的部分输出送回并归约。返回每个 DP 组的输出 [这个组的 Tokens, hidden]，共 output_count 份。
pub fn moe_p2p_combine(name: &str, inputs: &[Tensor], exchange: &Arc<PointToPointExchange>, output_count: u32) -> Vec<Tensor> {
    record(name, inputs, exchange, Direction::Combine, output_count)
}

fn record(name: &str, inputs: &[Tensor], exchange: &Arc<PointToPointExchange>, direction: Direction, output_count: u32) -> Vec<Tensor> {
    let input_info = dsl::tensor_info(inputs[0]);
    let hidden = input_info.last_fixed_dimension().clone();
    assert_eq!(hidden.get(), exchange.config.h, "{name}: 激活宽度应为交换配置的 hidden");
    let op_description = MoeP2pOpDescription {
        exchange: exchange.clone(),
        gpu_name: dsl::gpu_name(),
        direction,
    };
    // dispatch 之后每个 EP rank 手里是全部 token；combine 之后每个 DP 组只有自己的。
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
    /// (slot 名, `simulate_moe_comm` 返回的第几条曲线)，按执行顺序。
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
            // 没有字节要传的一步不发射（例如单个 NVLink 域没有跨域步骤）。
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
}
