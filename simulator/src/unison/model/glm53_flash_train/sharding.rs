//! FSDP parameter shards: a one-dimensional shard [elements / shard count] (bf16) is resident, and is all-gathered into the full weight
//! (an ordinary temporary tensor) before use.
//!
//! Two shard groups, set by the deployment:
//! - dense group: non-expert parameters (attention, dense MLP, shared expert, router, embedding, lm_head, final norm), sharded in the CP
//!   group (dense_fsdp × cp ranks, NVLink within a node);
//! - expert group: each EP rank's local experts are sharded again by eFSDP (expert_fsdp ranks, across EP groups, usually across nodes).
//!
//! [`ShardingPlan::all_gather`] and [`ShardingPlan::reduce_scatter`] choose by the group's fabric: across nodes (infiniband) the ops priced
//! by `p2p_inter` (see `op::all_gather_parameters_across_nodes`), within a node the L1 `all_gather` / `reduce_scatter`.
//!
//! The element count must be divisible by the shard count. A recording cannot return an error, so a violation is noted and the shard is
//! rounded down; after creating the parameters, build records no program if there are errors and returns `BuildError::InvalidProgram`.

use std::cell::RefCell;

use crate::common::Fabric;
use crate::timing::bridge::DType;
use crate::timing::Dim;
use crate::unison::dsl::{self, Tensor};
use crate::unison::op::{self, CommunicationGroup};

/// A sharded parameter: the resident one-dimensional shard and its full shape.
#[derive(Clone, Debug)]
pub struct ShardedParameter {
    pub shard: Tensor,
    pub full_shape: Vec<Dim>,
}

impl ShardedParameter {
    pub fn full_element_count(&self) -> u64 {
        self.full_shape.iter().map(|dim| u64::from(dim.get())).product()
    }
}

/// The two shard groups and the sharding errors found while recording.
pub struct ShardingPlan {
    pub dense_group: CommunicationGroup,
    pub expert_group: CommunicationGroup,
    /// The GPU whose `p2p_inter` curve prices groups across nodes (see `Glm53FlashTrainDeployment::cross_node_profile_gpu`).
    pub cross_node_profile_gpu: String,
    errors: RefCell<Vec<String>>,
}

impl ShardingPlan {
    pub fn new(dense_group: CommunicationGroup, expert_group: CommunicationGroup, cross_node_profile_gpu: &str) -> Self {
        ShardingPlan { dense_group, expert_group, cross_node_profile_gpu: cross_node_profile_gpu.to_string(), errors: RefCell::new(Vec::new()) }
    }

    /// FSDP all-gather of these shards: ring over `p2p_inter` when the group spans nodes, L1 `all_gather` within a node.
    pub fn all_gather(&self, name: &str, shards: &[(Tensor, Vec<Dim>)], group: CommunicationGroup) -> Vec<Tensor> {
        match group.fabric {
            Fabric::Infiniband => op::all_gather_parameters_across_nodes(name, shards, group, &self.cross_node_profile_gpu),
            _ => op::all_gather_parameters(name, shards, group),
        }
    }

    /// FSDP reduce-scatter of full gradients into the shards' gradient buffers: `p2p_inter` ring across nodes, else L1 `reduce_scatter`.
    pub fn reduce_scatter(&self, name: &str, full_gradients: &[Tensor], shards: &[Tensor], group: CommunicationGroup) {
        match group.fabric {
            Fabric::Infiniband => op::reduce_scatter_gradients_across_nodes(name, full_gradients, shards, group, &self.cross_node_profile_gpu),
            _ => op::reduce_scatter_gradients(name, full_gradients, shards, group),
        }
    }

    /// Non-expert parameter: sharded in the dense group.
    pub fn dense_parameter(&self, name: &str, full_shape: Vec<Dim>) -> ShardedParameter {
        self.sharded(name, full_shape, self.dense_group.rank_count)
    }

    /// Local expert parameter of one EP rank (first dimension is the local expert count): sharded in the expert group.
    pub fn expert_parameter(&self, name: &str, full_shape: Vec<Dim>) -> ShardedParameter {
        self.sharded(name, full_shape, self.expert_group.rank_count)
    }

    fn sharded(&self, name: &str, full_shape: Vec<Dim>, shard_count: u32) -> ShardedParameter {
        let elements: u64 = full_shape.iter().map(|dim| u64::from(dim.get())).product();
        if elements % u64::from(shard_count) != 0 {
            self.errors.borrow_mut().push(format!("{name}: {elements} elements are not divisible by {shard_count} shards"));
        }
        let shard_elements = u32::try_from(elements / u64::from(shard_count))
            .unwrap_or_else(|_| panic!("{name}: a shard of {} elements exceeds the range of Dim (u32)", elements / u64::from(shard_count)));
        let shard = dsl::parameter(&format!("{name}.shard"), vec![Dim::lit(shard_elements)], DType::Bf16);
        ShardedParameter { shard, full_shape }
    }

    pub fn take_errors(&self) -> Vec<String> {
        self.errors.take()
    }
}

/// All-gather arguments of a list of sharded parameters: (shard, full shape).
pub fn gather_list(parameters: &[&ShardedParameter]) -> Vec<(Tensor, Vec<Dim>)> {
    parameters.iter().map(|parameter| (parameter.shard, parameter.full_shape.clone())).collect()
}

/// The shard tensors (targets of a reduce-scatter, parameters of the optimizer).
pub fn shard_ids(parameters: &[&ShardedParameter]) -> Vec<Tensor> {
    parameters.iter().map(|parameter| parameter.shard).collect()
}
