//! Two more deployments of the Llama-3 dense model in [`crate::dense_tp`]:
//! - [`build_local`]: one GPU;
//! - [`build_dp_attention_tp_ffn`]: attention runs as ffn_tp / attn_tp independent DP groups of attn_tp GPUs each, and the FFN is TP
//!   over all GPUs.

use crate::config::DenseParallel;
use crate::config::DpAttnTpFfnParallel;
use crate::config::ModelCfg;
use kernel::{BuildError, Dim, PerfApiBridge};
use language::compile::{CompiledProgram, LayerFolding};
use language::dsl;
use model_shared::iterwise::{gqa_kv_cache_layout, one_batch_per_group, UnisonIterwiseModel};
use crate::dense_tp::{backend_defaults, Llama3Dense};

pub fn build_local(model_name: String, model: &ModelCfg, parallel: &DenseParallel, bridge: &PerfApiBridge) -> Result<UnisonIterwiseModel, BuildError> {
    build(model_name, model, 1, 1, &parallel.gpu_name, bridge)
}

pub fn build_dp_attention_tp_ffn(model_name: String, model: &ModelCfg, parallel: &DpAttnTpFfnParallel, bridge: &PerfApiBridge) -> Result<UnisonIterwiseModel, BuildError> {
    build(model_name, model, parallel.attn_tp_size, parallel.ffn_tp_size, &parallel.gpu_name, bridge)
}

fn build(model_name: String, model: &ModelCfg, attention_tp: u16, ffn_tp: u16, gpu_name: &str, bridge: &PerfApiBridge) -> Result<UnisonIterwiseModel, BuildError> {
    let (attention_tp_size, ffn_tp_size) = (Dim::param("attn_tp", u32::from(attention_tp)), Dim::param("ffn_tp", u32::from(ffn_tp)));
    let recording = dsl::record(gpu_name, || Llama3Dense::new(model, &attention_tp_size, &ffn_tp_size).forward());
    let forward = CompiledProgram::build(&recording, "forward", &model_name, LayerFolding::AllIdentical, &backend_defaults(), bridge)?;
    let attention_dp_groups = ffn_tp / attention_tp;
    Ok(UnisonIterwiseModel {
        name: model_name,
        forward,
        batch_rule: Box::new(move |input| one_batch_per_group(input, attention_dp_groups)),
        kv_cache_layout: gqa_kv_cache_layout(model.num_layers, model.num_kv_heads.get(), model.head_dim.get(), model.kv_dtype, attention_tp),
        weight_layout: None,
        gpus_per_replica: ffn_tp,
        attention_dp_groups,
        logs_decode_kv_lens: false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use contract::IterwiseUnifiedModel;
    use model_testing::test_support::{contexts, group, iteration, median_eval_us, missing_profile_rows};

    /// The public preset deploys 4 / 8; the others are edge cases of the same shape.
    const TP_SIZES: [(u16, u16); 4] = [(4, 8), (1, 8), (2, 4), (8, 8)];
    const GPU: &str = "NVIDIA H200";

    fn model() -> ModelCfg {
        ModelCfg::llama3_8b()
    }

    fn deployments(bridge: &PerfApiBridge) -> Vec<(String, UnisonIterwiseModel)> {
        let local = build_local("llama".to_string(), &model(), &DenseParallel { gpu_name: GPU.to_string() }, bridge).unwrap();
        let mut deployments = vec![("one GPU".to_string(), local)];
        for (attn_tp_size, ffn_tp_size) in TP_SIZES {
            let parallel = DpAttnTpFfnParallel { attn_tp_size, ffn_tp_size, gpu_name: GPU.to_string() };
            let model = build_dp_attention_tp_ffn("llama".to_string(), &model(), &parallel, bridge).unwrap();
            deployments.push((format!("attn_tp={attn_tp_size} ffn_tp={ffn_tp_size}"), model));
        }
        deployments
    }

    /// With several DP groups one all-reduce over the FFN's ranks sums attention's shards and brings the groups' rows together.
    #[test]
    fn dp_groups_meet_in_one_all_reduce() {
        for (deployment, model) in deployments(&PerfApiBridge::structure_only()) {
            let tree = model.forward.tree();
            let has = |call: &str| tree.slots.iter().any(|slot| slot.name.ends_with(call));
            let groups = model.attention_dp_groups;
            assert_eq!(has("attn_block.gather_allreduce"), groups > 1, "{deployment}");
            assert!(groups == 1 || !has("attn_block.tp_allreduce"), "{deployment}");
        }
    }

    #[test]
    #[ignore = "needs profile.db and the Python perf_api"]
    fn llama3_dense_missing_profile_rows() {
        println!("missing rows: {:?}", missing_profile_rows(|bridge| drop(deployments(bridge))));
    }

    #[test]
    #[ignore = "timing; run with --release"]
    fn llama3_dense_eval_time() {
        let mixed = [group(&[(4096, 512), (0, 300)], &contexts(24, 1000)), group(&[], &contexts(31, 700))];
        for (deployment, model) in deployments(&PerfApiBridge::new().unwrap()) {
            let batch = iteration(model.num_attn_dp_groups(), &mixed);
            println!("{deployment}: {:.2} us", median_eval_us(&model, &batch));
        }
    }
}
