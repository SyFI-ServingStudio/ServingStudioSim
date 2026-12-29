//! [`crate::programs::tensor_parallel::program_tests`] for the SGLang deployment.

use common::Fabric;
use kernel::bridge::DType;
use kernel::{BuildError, Dim, PerfApiBridge};
use language::compile::LayerFolding;
use language::dsl;
use model_shared::iterwise::UnisonIterwiseModel;
use op::{self, CommunicationGroup, FusedAllReduceLimit};

use crate::config::Glm52MtpMode;
use crate::programs::sglang_tensor_parallel::rules::Glm52SglangNvfp4TpDsaMoeParallel;
use crate::programs::sglang_tensor_parallel;
use crate::programs::tensor_parallel::program_tests::{gemm_shape, launches};
use crate::tests::{model_cfg, Routing, BODY_LAYERS, GPU};

fn unison(gpu_name: &str, tp_size: u16, max_model_len: u32, mtp_mode: Glm52MtpMode) -> Result<UnisonIterwiseModel, BuildError> {
    let parallel = Glm52SglangNvfp4TpDsaMoeParallel { tp_size, max_model_len, gpu_name: gpu_name.to_string() };
    let demand = Routing::Uniform.demand(0..BODY_LAYERS, 1, 1);
    sglang_tensor_parallel::build("glm".to_string(), &model_cfg(), &parallel, &demand, mtp_mode, LayerFolding::AllIdentical, &PerfApiBridge::structure_only())
}

#[test]
fn builds_measured_tps_and_refuses_the_rest() {
    for gpu_name in ["NVIDIA B200", "NVIDIA H200"] {
        for tp_size in [2, 4, 8] {
            assert!(unison(gpu_name, tp_size, 131_072, Glm52MtpMode::Off).is_ok(), "{gpu_name} tp{tp_size}");
        }
    }
    for tp_size in [0, 1, 3, 6, 16] {
        let error = unison(GPU, tp_size, 131_072, Glm52MtpMode::Off).err().unwrap().to_string();
        assert!(error.contains("tp_size"), "{error}");
    }
    for max_model_len in [1, 8_192, 32_768, 524_289, 1_048_576] {
        assert!(unison(GPU, 4, max_model_len, Glm52MtpMode::Off).is_ok(), "{max_model_len}");
    }
    // The checkpoint has 1_048_576 positions.
    for max_model_len in [0, 1_048_577] {
        assert!(unison(GPU, 4, max_model_len, Glm52MtpMode::Off).is_err(), "{max_model_len}");
    }
}

/// The MTP head is split like the main one.
#[test]
fn both_lm_heads_split_the_vocabulary() {
    for tp_size in [2_u16, 4, 8] {
        let model = unison(GPU, tp_size, 8_192, Glm52MtpMode::FullIndex).unwrap();
        let tree = model.forward.tree();
        for call in ["lm_head", "mtp.lm_head"] {
            assert_eq!(gemm_shape(tree, call), (154_880 / u64::from(tp_size), 6144), "tp{tp_size} {call}");
        }
        assert_eq!(launches(tree, |kind, config| kind == "single_gemm" && config["n"] == 154_880), 0);
    }
}

/// SGLang fuses the all-reduce with the next norm up to its own batch limit of 2048 tokens; vLLM's 1 MiB message limit is 85 rows of
/// 6144 bf16 values.
#[test]
fn every_fused_all_reduce_is_limited_by_sglang_tokens() {
    let model = unison(GPU, 8, 131_072, Glm52MtpMode::Off).unwrap();
    // After the embedding, then after the attention and the FFN of each of the 78 layers.
    for (kind, times) in [("all_reduce_fusion", 1), ("all_reduce_residual_rms_norm", 78 * 2)] {
        assert_eq!(launches(model.forward.tree(), |slot_kind, _| slot_kind == kind), times, "{kind}");
        assert_eq!(launches(model.forward.tree(), |slot_kind, config| slot_kind == kind && config["fused_token_limit"] == 2_048), times, "{kind}");
    }
    dsl::record(GPU, || {
        let max_rows = |limit| op::fused_all_reduce_norm_max_rows(&Dim::lit(6144), DType::Bf16, CommunicationGroup { rank_count: 8, fabric: Fabric::Nvlink }, limit);
        assert_eq!((max_rows(FusedAllReduceLimit::Rows(2_048)), max_rows(FusedAllReduceLimit::VllmMessageSize)), (2_048, 85));
    });
}
