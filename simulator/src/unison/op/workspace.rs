//! The memory a kernel needs beyond its operands ([`BuiltOp::workspace`](super::BuiltOp::workspace)).
//!
//! Each op declares its own, per backend, next to its other methods, from the engine's source. Only the listing
//! ([`crate::unison::listing`]) reads the declarations; pricing never does.

use crate::unison::batch::IterationBatch;

/// How long a workspace is needed.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum WorkspaceKind {
    /// Only while the call runs: the same bytes may serve any other call before and after.
    DuringLaunch,
    /// Its content may be lost between calls, but not its address: a CUDA graph or the engine holds the pointer.
    FixedAddress,
    /// Its content is kept across calls.
    Persistent,
}

impl WorkspaceKind {
    pub fn as_str(self) -> &'static str {
        match self {
            WorkspaceKind::DuringLaunch => "during_launch",
            WorkspaceKind::FixedAddress => "fixed_address",
            WorkspaceKind::Persistent => "persistent",
        }
    }
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Workspace {
    pub name: &'static str,
    pub bytes: u64,
    pub kind: WorkspaceKind,
    /// Calls with one key use one buffer, as large as the largest of them asks for. None for a call's own.
    pub share_key: Option<&'static str>,
    /// The kernel reads it before writing it and expects zeros: whoever provides the buffer clears it before every launch.
    pub zero_on_entry: bool,
}

impl Workspace {
    pub fn during_launch(name: &'static str, bytes: u64) -> Self {
        Workspace { name, bytes, kind: WorkspaceKind::DuringLaunch, share_key: None, zero_on_entry: false }
    }
    /// One buffer for every call that names it.
    pub fn shared(name: &'static str, bytes: u64, kind: WorkspaceKind) -> Self {
        Workspace { name, bytes, kind, share_key: Some(name), zero_on_entry: false }
    }
    pub fn zeroed(self) -> Self {
        Workspace { zero_on_entry: true, ..self }
    }
}

/// What a workspace depends on that neither the recording nor the batch says.
#[derive(Clone, Copy, Default, Debug)]
pub struct WorkspaceParams {
    /// Tokens per tile of the fused MoE kernel, which FlashInfer's autotuner picks per shape.
    pub moe_tile_tokens: Option<u32>,
}

/// One launched slot of an op.
pub struct WorkspaceQuery<'a> {
    pub batch: &'a IterationBatch,
    pub slot: usize,
    pub backend: &'a str,
    pub params: WorkspaceParams,
}

/// Against the formulas evaluated by hand for GLM-5.3-Flash on a B200, 512 rows.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::Fabric;
    use crate::timing::expert_demand::ExpertDemand;
    use crate::timing::kernels::{AllReduceFusionKernelConfig, MhcRmsNormKernelConfig, Nvfp4FusedMoeKernelConfig};
    use crate::timing::DType;
    use crate::unison::op::{communication::mnnvl_all_reduce_workspace, mhc::split_k_workspace, moe::trtllm_moe_workspace};

    const GPU: &str = "NVIDIA B200";

    #[test]
    fn fused_moe_needs_its_tile() {
        let config = Nvfp4FusedMoeKernelConfig {
            backends: Vec::new(),
            gpu_name: GPU.into(),
            hidden_size: 4096.into(),
            intermediate_size: 2048.into(),
            num_experts: 288.into(),
            num_local_experts: 288.into(),
            top_k: 8,
            input_dtype: DType::Bf16,
            weight_format: DType::Fp8E4m3,
            activation_format: None,
            group_size: 128,
            routing_method: "deepseek_v3".into(),
            n_group: 1,
            topk_group: 1,
            routed_scaling_numerator: 5,
            routed_scaling_denominator: 2,
            expert_demand: ExpertDemand::Popularity { layerwise_global_ppm: Vec::new() },
            folded_rank_position: 0,
            gated_activation: None,
            extra_token_points: Vec::new(),
        };
        let batch = IterationBatch::default();
        let bytes = |backend: &str, moe_tile_tokens| {
            let query = WorkspaceQuery { batch: &batch, slot: 0, backend, params: WorkspaceParams { moe_tile_tokens } };
            trtllm_moe_workspace(&config, &query, 512).map(|workspaces| workspaces[0].bytes)
        };
        assert_eq!(bytes("flashinfer_trtllm_fp8_block_sm100", Some(32)), Some(189_313_536));
        assert_eq!(bytes("flashinfer_trtllm_fp8_block_sm100", None), None);
        assert_eq!(bytes("another", Some(32)), None);
    }

    #[test]
    fn split_k_follows_the_sm_count() {
        let config = MhcRmsNormKernelConfig { backends: Vec::new(), gpu_name: GPU.into(), hidden_size: 4096.into(), hc_mult: 4, hidden_dtype: DType::Bf16 };
        // 148 SMs over ceil(rows / 64) CTAs: 18 splits, then one.
        for (rows, splits) in [(512, 18), (16384, 1)] {
            assert_eq!(split_k_workspace(&config, rows), Some(vec![Workspace::during_launch("split_k", splits * u64::from(rows) * 25 * 4)]));
        }
    }

    #[test]
    fn all_reduce_buffers_are_known_for_the_default_limit_only() {
        let bytes = |num_gpus, backend: &str| {
            let config = AllReduceFusionKernelConfig { backends: Vec::new(), gpu_name: GPU.into(), num_gpus, hidden_dim: 4096, dtype: DType::Bf16, fabric: Fabric::Nvlink, fused_token_limit: None };
            mnnvl_all_reduce_workspace(&config, backend).map(|workspaces| workspaces[0].bytes)
        };
        assert_eq!(bytes(4, "flashinfer_mnnvl"), Some(3 * 2 * (32 << 20)));
        assert_eq!(bytes(8, "flashinfer_mnnvl"), None);
        assert_eq!(bytes(4, "flashinfer_trtllm"), None);
    }
}
