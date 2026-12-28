//! KDA context-parallel traffic: what a KDA layer moves when a whole-layer
//! context-parallel chunk ([`crate::arch::DsaCpScope::Layer`]) runs its
//! segments on their own ranks.
//!
//! Per KDA layer, for each such chunk:
//!
//! ```text
//! all ranks        state exchange: tree scan of the segments' state maps
//!                  (`kda_cp_state_exchange`), each rank receiving the state
//!                  its segment starts from
//! last -> owner    the chunk's final state (one request's state, one layer)
//!                  over NVLink (`p2p_intra`); nothing when the last segment
//!                  is the owner's
//! ```
//!
//! Several chunks in one step run their exchanges and returns one after
//! another (one slot each, summed).

use std::sync::Arc;

use crate::common::Fabric;
use crate::timing::bridge::DType;
use crate::timing::kernels::{
    KdaCpStateExchangeKernel, KdaCpStateExchangeKernelConfig, KdaCpStateExchangeKernelInput,
    P2pIntraKernel, P2pIntraKernelConfig, P2pIntraKernelInput,
};
use crate::timing::{
    BuildError, CostNode, CostTreeBuilder, Evaluator, LeafMetrics, PerfApiBridge, Probe,
};
use crate::unison::op::compound::Op;

const SCAN_BACKENDS: &[&str] = &["symm_mem_tree"];
const P2P_BACKENDS: &[&str] = &["nccl"];

#[derive(Clone, Debug)]
pub struct KdaCpExchangeConfig {
    pub exchange: KdaCpStateExchangeKernelConfig,
    pub state_return: P2pIntraKernelConfig,
    /// KDA heads of one request's state (the whole layer: no KDA TP inside a
    /// context-parallel segment).
    pub num_heads: u32,
    /// One request's state of one KDA layer, at the pool dtype.
    pub state_bytes: u64,
}

impl KdaCpExchangeConfig {
    pub fn new(
        gpu_name: &str,
        ranks: u32,
        num_heads: u32,
        head_dim: u32,
        state_bytes: u64,
    ) -> Self {
        Self {
            exchange: KdaCpStateExchangeKernelConfig {
                backends: SCAN_BACKENDS.to_vec(),
                gpu_name: gpu_name.to_string(),
                num_gpus: ranks,
                head_dim: head_dim.into(),
                dtype: DType::Fp32,
            },
            state_return: P2pIntraKernelConfig {
                backends: P2P_BACKENDS.to_vec(),
                gpu_name: gpu_name.to_string(),
                fabric: Fabric::Nvlink,
                max_message_bytes: None,
            },
            num_heads,
            state_bytes,
        }
    }
}

/// One step's whole-layer chunks, the same in every KDA layer.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct KdaCpTraffic {
    /// Whole-layer chunks: one state exchange each.
    pub exchanges: u32,
    /// Those whose last segment is not on the owner: one state return each.
    pub returns: u32,
}

/// One KDA layer's state exchange and state return.
pub struct KdaCpLayerExchange {
    exchange: Op<KdaCpStateExchangeKernel>,
    state_return: Op<P2pIntraKernel>,
    num_heads: u32,
    state_bytes: u64,
}

impl KdaCpLayerExchange {
    /// The leaves are `<prefix>.kda_cp_{state_exchange, state_return}`.
    pub fn build(
        prefix: &str,
        config: &KdaCpExchangeConfig,
        bridge: &PerfApiBridge,
    ) -> Result<Self, BuildError> {
        Ok(Self {
            exchange: atomic(
                format!("{prefix}.kda_cp_state_exchange"),
                config.exchange.clone(),
                KdaCpStateExchangeKernel::build,
                bridge,
            )?,
            state_return: atomic(
                format!("{prefix}.kda_cp_state_return"),
                config.state_return.clone(),
                P2pIntraKernel::build,
                bridge,
            )?,
            num_heads: config.num_heads,
            state_bytes: config.state_bytes,
        })
    }

    pub fn compile(&self, builder: &mut CostTreeBuilder) -> Vec<CostNode> {
        vec![
            self.exchange.compile(builder),
            self.state_return.compile(builder),
        ]
    }

    pub fn eval(&self, traffic: &KdaCpTraffic, ev: &mut Evaluator) {
        repeat(
            &self.exchange,
            KdaCpStateExchangeKernelInput {
                num_heads: self.num_heads,
            },
            traffic.exchanges,
            ev,
        );
        repeat(
            &self.state_return,
            P2pIntraKernelInput {
                message_size_bytes: self.state_bytes,
            },
            traffic.returns,
            ev,
        );
    }
}

/// `count` calls of `op` at `input` one after another, as one slot (zero for
/// none).
fn repeat<K>(op: &Op<K>, input: K::Input, count: u32, ev: &mut Evaluator)
where
    K: Probe,
    K::Input: Clone + Into<crate::timing::SlotInput>,
{
    let mut total = LeafMetrics::ZERO;
    if count > 0 {
        let one = op.kernel.eval(&input);
        for _ in 0..count {
            total.add_fanin(one);
        }
    }
    ev.push(total, || input.into());
}

fn atomic<K, C, F>(
    name: String,
    config: C,
    build_kernel: F,
    bridge: &PerfApiBridge,
) -> Result<Op<K>, BuildError>
where
    K: Probe,
    F: FnOnce(String, C, &PerfApiBridge) -> Result<K, BuildError>,
{
    let kernel = build_kernel(name.clone(), config, bridge)?;
    Ok(Op::new(name, Arc::new(kernel)))
}
