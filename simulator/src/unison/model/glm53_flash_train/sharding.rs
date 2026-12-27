//! FSDP 的参数分片：常驻的是一维的分片 [元素数 / 分片数]（bf16），用之前 all-gather 成完整权重（普通临时张量）。
//!
//! 两个分片组（部署决定）：
//! - 稠密组：非专家参数（attention、dense MLP、共享专家、router、embedding、lm_head、final norm）在 CP 组内切
//!   （dense_fsdp × cp 个 rank，节点内 NVLink）；
//! - 专家组：每个 EP rank 的本地专家再按 eFSDP 切（expert_fsdp 个 rank，跨 EP 组，一般跨节点）。
//!
//! 组跨节点（fabric infiniband）时 all-gather / reduce-scatter 用 `p2p_inter` 计价的跨节点 op（见
//! `op::all_gather_parameters_across_nodes`），节点内的照旧用 L1 `all_gather` / `reduce_scatter`：由 [`ShardingPlan::all_gather`]
//! 和 [`ShardingPlan::reduce_scatter`] 按组的 fabric 选。
//!
//! 切分按元素数整除检查：不整除的参数记成错误（录制里不能返回错误，所以先记下来，分片按向下取整建好）；建完参数后 build
//! 发现有错误就不录程序，报 `BuildError::InvalidProgram`。

use std::cell::RefCell;

use crate::common::Fabric;
use crate::timing::bridge::DType;
use crate::timing::Dim;
use crate::unison::dsl::{self, Tensor};
use crate::unison::op::{self, CommunicationGroup};

/// 一个分片参数：常驻的一维分片和它的完整 shape。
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

/// 两个分片组和录制中发现的切分错误。
pub struct ShardingPlan {
    pub dense_group: CommunicationGroup,
    pub expert_group: CommunicationGroup,
    /// 跨节点的组查哪块 GPU 的 `p2p_inter` 曲线（部署参数，见 `Glm53FlashTrainDeployment::cross_node_profile_gpu`）。
    pub cross_node_profile_gpu: String,
    errors: RefCell<Vec<String>>,
}

impl ShardingPlan {
    pub fn new(dense_group: CommunicationGroup, expert_group: CommunicationGroup, cross_node_profile_gpu: &str) -> Self {
        ShardingPlan { dense_group, expert_group, cross_node_profile_gpu: cross_node_profile_gpu.to_string(), errors: RefCell::new(Vec::new()) }
    }

    /// FSDP all-gather 这些分片：组跨节点时用 ring over `p2p_inter` 计价，节点内用 L1 `all_gather`。
    pub fn all_gather(&self, name: &str, shards: &[(Tensor, Vec<Dim>)], group: CommunicationGroup) -> Vec<Tensor> {
        match group.fabric {
            Fabric::Infiniband => op::all_gather_parameters_across_nodes(name, shards, group, &self.cross_node_profile_gpu),
            _ => op::all_gather_parameters(name, shards, group),
        }
    }

    /// FSDP reduce-scatter 完整梯度进这些分片的梯度缓冲：组跨节点时用 ring over `p2p_inter` 计价，节点内用 L1 `reduce_scatter`。
    pub fn reduce_scatter(&self, name: &str, full_gradients: &[Tensor], shards: &[Tensor], group: CommunicationGroup) {
        match group.fabric {
            Fabric::Infiniband => op::reduce_scatter_gradients_across_nodes(name, full_gradients, shards, group, &self.cross_node_profile_gpu),
            _ => op::reduce_scatter_gradients(name, full_gradients, shards, group),
        }
    }

    /// 非专家参数：在稠密组内切。
    pub fn dense_parameter(&self, name: &str, full_shape: Vec<Dim>) -> ShardedParameter {
        self.sharded(name, full_shape, self.dense_group.rank_count)
    }

    /// 一个 EP rank 的本地专家参数（第一维是本地专家数）：在专家组内切。
    pub fn expert_parameter(&self, name: &str, full_shape: Vec<Dim>) -> ShardedParameter {
        self.sharded(name, full_shape, self.expert_group.rank_count)
    }

    fn sharded(&self, name: &str, full_shape: Vec<Dim>, shard_count: u32) -> ShardedParameter {
        let elements: u64 = full_shape.iter().map(|dim| u64::from(dim.get())).product();
        if elements % u64::from(shard_count) != 0 {
            self.errors.borrow_mut().push(format!("{name}：{elements} 个元素不能被 {shard_count} 个分片整除"));
        }
        let shard_elements = u32::try_from(elements / u64::from(shard_count))
            .unwrap_or_else(|_| panic!("{name}：分片 {} 个元素超过 Dim（u32）的范围", elements / u64::from(shard_count)));
        let shard = dsl::parameter(&format!("{name}.shard"), vec![Dim::lit(shard_elements)], DType::Bf16);
        ShardedParameter { shard, full_shape }
    }

    pub fn take_errors(&self) -> Vec<String> {
        self.errors.take()
    }
}

/// 一组分片参数 all-gather 的入参：(分片, 完整 shape)。
pub fn gather_list(parameters: &[&ShardedParameter]) -> Vec<(Tensor, Vec<Dim>)> {
    parameters.iter().map(|parameter| (parameter.shard, parameter.full_shape.clone())).collect()
}

/// 分片的 Tensor 列表（reduce-scatter 的目标、optimizer 的参数）。
pub fn shard_ids(parameters: &[&ShardedParameter]) -> Vec<Tensor> {
    parameters.iter().map(|parameter| parameter.shard).collect()
}
