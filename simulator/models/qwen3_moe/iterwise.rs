//! Whole-iteration deployments: attention runs as ep / attn_tp DP groups, and the FFN is EP over all GPUs.

use crate::config::MoeModelCfg;
use crate::config::Qwen3MoeParallel;
use crate::config::Qwen3MoeFp8Parallel;
use crate::config::Qwen3VllmMoeParallel;
use common::Fabric;
use op::compound::moe_p2p::{MoeNetConfig, Placement};
use kernel::bridge::DType;
use kernel::kernels::{
    AllReduceResidualRmsNormSpec, AllReduceSpec, ElementwiseSpec, FlashinferAttnDecodeSpec, FlashinferAttnPrefillSpec, Fp8BlockQuantSpec, Fp8BlockscaleGroupedGemmSpec,
    Fp8PerTokenGroupQuantSpec, GroupedGemmSpec, KvCacheAppendSpec, MoeFinalizeRoutingSpec, P2pInterSpec, P2pIntraSpec, RmsNormSpec, SiluAndMulSpec, SingleGemmSpec,
};
use kernel::routing::RoutingDistribution;
use kernel::{BackendDefaults, BuildError, PerfApiBridge};
use language::batch::RowCountSource;
use language::compile::{CompiledProgram, LayerFolding};
use language::dsl::{self, program, Approximation, Extent, Tensor};
use model_shared::iterwise::{gqa_kv_cache_layout, one_batch_per_group, IdleRank, UnisonIterwiseModel};
use model_shared::grouped_experts::ExpertKernels;
use crate::experts::ExpertPlacement;
use crate::model::{Deployment, Qwen3Moe};
use op::{self, CommunicationGroup, PointToPointExchange};

/// Default candidate backends of every kernel. The deployment gives the communication backends.
pub fn backend_defaults(communication: &[&'static str]) -> BackendDefaults {
    BackendDefaults::new()
        .kind::<RmsNormSpec>(&["flashinfer"])
        .kind::<ElementwiseSpec>(&["triton"])
        // vLLM's expert activation is always the custom op (`fused_moe/activation.py`, `apply_moe_activation`).
        .kind::<SiluAndMulSpec>(&["vllm_cuda"])
        .kind_with_dtype::<SingleGemmSpec>(DType::Bf16, &["torch", "torch_linear"])
        .kind_with_dtype::<SingleGemmSpec>(DType::Fp8E4m3, &["deepgemm"])
        .kind_with_dtype::<GroupedGemmSpec>(DType::Bf16, &["torch"])
        .kind_with_dtype::<GroupedGemmSpec>(DType::Fp8E4m3, &["deepgemm"])
        .kind::<Fp8PerTokenGroupQuantSpec>(&["vllm_cuda"])
        .kind::<Fp8BlockQuantSpec>(&["flashinfer_trtllm"])
        .kind::<Fp8BlockscaleGroupedGemmSpec>(&["flashinfer_trtllm"])
        .kind::<MoeFinalizeRoutingSpec>(&["flashinfer_trtllm"])
        .kind::<AllReduceResidualRmsNormSpec>(&["flashinfer_trtllm"])
        // FlashInfer's implementation is registered as fa2 / fa3; prefill and decode share one set.
        .kind::<FlashinferAttnPrefillSpec>(&["fa2", "fa3"])
        .kind::<FlashinferAttnDecodeSpec>(&["fa2", "fa3"])
        .kind::<KvCacheAppendSpec>(&["vllm_cuda"])
        .kind::<AllReduceSpec>(communication)
        .kind::<P2pIntraSpec>(communication)
        .kind::<P2pInterSpec>(communication)
}

/// bf16.
pub fn build_bf16(model_name: String, model: &MoeModelCfg, parallel: &Qwen3MoeParallel, routing: &RoutingDistribution, bridge: &PerfApiBridge)
    -> Result<UnisonIterwiseModel, BuildError> {
    assert!(!model.fp8, "the bf16 deployment does not take fp8 weights");
    let Qwen3MoeParallel { attn_tp_size, ep_size, hp_size, nvl_num_gpu, gpu_name } = parallel;
    build(model_name, model, &Parallel { attn_tp_size: *attn_tp_size, ep_size: *ep_size, hp_size: *hp_size, nvl_num_gpu: *nvl_num_gpu, gpu_name }, routing, Engine::PointToPoint, bridge)
}

/// fp8 with DeepGEMM kernels.
pub fn build_fp8(model_name: String, model: &MoeModelCfg, parallel: &Qwen3MoeFp8Parallel, routing: &RoutingDistribution, bridge: &PerfApiBridge)
    -> Result<UnisonIterwiseModel, BuildError> {
    assert!(model.fp8, "the fp8 deployment needs fp8 weights");
    let Qwen3MoeFp8Parallel { attn_tp_size, ep_size, hp_size, nvl_num_gpu, gpu_name } = parallel;
    build(model_name, model, &Parallel { attn_tp_size: *attn_tp_size, ep_size: *ep_size, hp_size: *hp_size, nvl_num_gpu: *nvl_num_gpu, gpu_name }, routing, Engine::PointToPoint, bridge)
}

/// vLLM's fp8, without DP.
/// Follows the vLLM fork at 4492fff9a, the commit pinned when it was written (2026-08-04).
pub fn build_vllm_fp8(model_name: String, model: &MoeModelCfg, parallel: &Qwen3VllmMoeParallel, routing: &RoutingDistribution, bridge: &PerfApiBridge)
    -> Result<UnisonIterwiseModel, BuildError> {
    assert!(model.fp8, "the vLLM deployment needs fp8 weights");
    let Qwen3VllmMoeParallel { attn_tp_size, ep_size, hp_size, nvl_num_gpu, gpu_name } = parallel;
    assert_eq!((attn_tp_size, *hp_size), (ep_size, 1), "vLLM has no DP: the attention group is the EP group, and hp=1");
    build(model_name, model, &Parallel { attn_tp_size: *attn_tp_size, ep_size: *ep_size, hp_size: *hp_size, nvl_num_gpu: *nvl_num_gpu, gpu_name }, routing, Engine::Vllm, bridge)
}

struct Parallel<'a> {
    attn_tp_size: u16,
    ep_size: u16,
    hp_size: u16,
    nvl_num_gpu: u16,
    gpu_name: &'a str,
}

/// How the engine runs a layer.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Engine {
    /// A separate all-reduce and norm after attention; expert outputs are sent back point to point and reduced.
    PointToPoint,
    /// vLLM: all-reduce + residual + norm fused into one kernel; expert outputs are all-reduced in the EP group.
    Vllm,
}

struct Forward<'a> {
    network: Qwen3Moe<'a>,
    engine: Engine,
}

impl Forward<'_> {
    #[program("forward")]
    fn forward(&self) {
        let embedded = self.network.embed();
        let logits = match self.engine {
            Engine::PointToPoint => self.point_to_point(embedded),
            Engine::Vllm => self.vllm(embedded),
        };
        dsl::output_port("logits", vec![logits]);
    }

    fn point_to_point(&self, embedded: Tensor) -> Tensor {
        let network = &self.network;
        // Each DP group's own rows, after the rows of the groups before it.
        let mut hidden = network.each_dp_group(|_| dsl::view_with_rows(embedded, RowCountSource::Tokens, "embedding.group_rows"));
        for (index, layer) in network.layers.iter().enumerate() {
            hidden = dsl::in_layer(index, || {
                let attended = network.each_dp_group(|group| network.attention(layer, hidden[group as usize]));
                let routed = network.each_dp_group(|group| network.normalize_and_route("moe_router", layer, attended[group as usize]));
                let expert_outputs = network.run_experts(layer, &routed);
                network.combine_point_to_point(&expert_outputs)
            });
        }
        let every_group = vec![Extent::BatchRows(RowCountSource::Tokens), Extent::Fixed(hidden[0].last_dim())];
        let hidden = op::approximate_view("dp_group", hidden[0], every_group, hidden[0].dtype(),
            Approximation::PriceOnly("every DP group runs its own final norm and lm_head; they are priced once on the rows of all groups"));
        network.final_norm_and_lm_head(hidden, RowCountSource::Requests)
    }

    /// There is one DP group, on all rows. Each all-reduce also normalizes for what comes next, so only the first layer has a norm of its own.
    fn vllm(&self, embedded: Tensor) -> Tensor {
        let network = &self.network;
        let mut hidden = network.first_input_norm(embedded);
        for (index, layer) in network.layers.iter().enumerate() {
            hidden = dsl::in_layer(index, || {
                let attended = network.attention_with_fused_norm(layer, hidden);
                let expert_outputs = network.run_experts(layer, &[network.route("moe_router", layer, attended.normed)]);
                network.finalize_and_all_reduce(layer, &expert_outputs, attended.residual, network.norm_before_layer(index + 1))
            });
        }
        network.lm_head(hidden.normed, RowCountSource::Requests)
    }
}

fn build(model_name: String, model: &MoeModelCfg, parallel: &Parallel, routing: &RoutingDistribution, engine: Engine, bridge: &PerfApiBridge)
    -> Result<UnisonIterwiseModel, BuildError> {
    let expert_kernels = match engine {
        Engine::PointToPoint => ExpertKernels::GroupedGemm,
        Engine::Vllm => ExpertKernels::BlockScaleFp8,
    };
    assert!(parallel.ep_size % parallel.attn_tp_size == 0, "ep {} should be a multiple of attention tp {}", parallel.ep_size, parallel.attn_tp_size);
    assert_eq!(routing.num_experts(), model.num_experts.get(), "the routing distribution and the model have different expert counts");
    let attention_dp_groups = parallel.ep_size / parallel.attn_tp_size;
    let deployment = Deployment {
        attention_parallel: CommunicationGroup { rank_count: u32::from(parallel.attn_tp_size), fabric: Fabric::Nvlink },
        attention_dp_groups: u32::from(attention_dp_groups),
        exchange: PointToPointExchange::new(MoeNetConfig {
            backends: Vec::new(),
            gpu_name: String::new(),
            dtype: model.dtype,
            intra_fabric: Fabric::Nvlink,
            inter_fabric: Fabric::Infiniband,
            ep_size: u32::from(parallel.ep_size),
            nvl_num_gpu: u32::from(parallel.nvl_num_gpu),
            h: model.hidden.get(),
            top_k: model.top_k,
            routing: routing.clone(),
            placement: Placement::ReplicatedHeadParallel { hp_size: u32::from(parallel.hp_size) },
        }),
        experts: ExpertPlacement::new(routing.ppm(), parallel.ep_size, model.top_k, expert_kernels),
    };
    let recording = dsl::record(parallel.gpu_name, || {
        dsl::provide_row_counts(&[super::experts::ROUTED_ROWS]);
        Forward { network: Qwen3Moe::new(model, &deployment, model.num_layers), engine }.forward();
    });
    let mut backends = backend_defaults(&["nvshmem"]);
    if engine == Engine::Vllm {
        // vLLM's EP all-reduce goes through NCCL; the attention TP all-reduce is priced as nvshmem.
        backends = backends.call("moe_combine_allreduce", &["nccl"]);
    }
    let forward = CompiledProgram::build(&recording, "forward", &model_name, LayerFolding::AllIdentical, &backends, bridge)?;
    let experts = deployment.experts;
    Ok(UnisonIterwiseModel {
        name: model_name,
        forward,
        batch_rule: Box::new(move |input| Ok(experts.with_expert_ranks(one_batch_per_group(input, attention_dp_groups, IdleRank::DummyDecode)?))),
        kv_cache_layout: gqa_kv_cache_layout(model.num_layers, model.num_kv_heads.get(), model.head_dim.get(), model.kv_dtype, parallel.attn_tp_size),
        weight_layout: None,
        gpus_per_replica: parallel.ep_size,
        attention_dp_groups,
        logs_decode_kv_lens: false,
    })
}
