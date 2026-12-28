//! Two more deployments of the Llama-3 dense model in [`super::llama3_dense_tp`]:
//! - [`build_local`]: one GPU;
//! - [`build_dp_attention_tp_ffn`]: attention runs as ffn_tp / attn_tp independent DP groups of attn_tp GPUs each, and the FFN is TP
//!   over all GPUs.

use crate::unison::model::llama3_config::DenseParallel;
use crate::unison::model::llama3_config::DpAttnTpFfnParallel;
use crate::unison::model::llama3_config::ModelCfg;
use crate::timing::{BuildError, Dim, PerfApiBridge};
use crate::unison::compile::{CompiledProgram, LayerFolding};
use crate::unison::dsl;
use crate::unison::model::iterwise::{gqa_kv_cache_layout, one_batch_per_group, UnisonIterwiseModel};
use crate::unison::model::llama3_dense_tp::{backend_defaults, Llama3Dense};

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
    use crate::contract::{ArchGroupInput, IterwiseUnifiedModel};
    use crate::unison::model::arch_comparison::{contexts, group, iteration, iterwise_answers, median_eval_us, missing_profile_rows, Evaluated};
    use crate::unison::model::golden::Golden;

    /// The public preset deploys 4 / 8; the others are edge cases of the same shape.
    const TP_SIZES: [(u16, u16); 4] = [(4, 8), (1, 8), (2, 4), (8, 8)];
    const GPU: &str = "NVIDIA H200";

    fn model() -> ModelCfg {
        ModelCfg::llama3_8b()
    }

    fn deployments(bridge: &PerfApiBridge) -> Vec<(String, UnisonIterwiseModel)> {
        let local = build_local("llama".to_string(), &model(), &DenseParallel { gpu_name: GPU.to_string() }, bridge).unwrap();
        let mut deployments = vec![("单卡".to_string(), local)];
        for (attn_tp_size, ffn_tp_size) in TP_SIZES {
            let parallel = DpAttnTpFfnParallel { attn_tp_size, ffn_tp_size, gpu_name: GPU.to_string() };
            let model = build_dp_attention_tp_ffn("llama".to_string(), &model(), &parallel, bridge).unwrap();
            deployments.push((format!("attn_tp={attn_tp_size} ffn_tp={ffn_tp_size}"), model));
        }
        deployments
    }

    fn batches() -> Vec<(&'static str, Vec<ArchGroupInput>)> {
        vec![
            ("decode", vec![group(&[], &contexts(64, 512)), group(&[], &contexts(40, 900))]),
            ("prefill", vec![group(&[(0, 2048), (0, 700)], &[]), group(&[(8192, 1024)], &[])]),
            ("混合", vec![group(&[(4096, 512), (0, 300)], &contexts(24, 1000)), group(&[], &contexts(31, 700))]),
            ("短 append", vec![group(&[(6000, 1), (9000, 3)], &contexts(17, 2000))]),
            ("一个 rank 空", vec![group(&[(0, 900)], &contexts(8, 4000)), group(&[], &[])]),
            ("单 token", vec![group(&[], &[100])]),
        ]
    }

    #[test]
    fn kernels_and_layouts_match_golden() {
        let mut golden = Golden::open("llama3_dense/kernels_and_layouts_match_original_arch");
        for (deployment, model) in deployments(&PerfApiBridge::structure_only()) {
            golden.check_kernels(&deployment, model.forward.tree());
            golden.check_answer(&deployment, iterwise_answers(&model));
        }
        golden.finish();
    }

    #[test]
    #[ignore = "需要 profile.db 和 Python perf_api"]
    fn llama3_dense_metrics_match_golden() {
        let mut golden = Golden::open("llama3_dense/llama3_dense_metrics_match_original_arch");
        let bridge = PerfApiBridge::new().unwrap();
        for (deployment, model) in deployments(&bridge) {
            for (name, groups) in batches() {
                let batch = iteration(model.num_attn_dp_groups(), &groups);
                let context = format!("{deployment} {name}");
                golden.check(&context, &Evaluated::iterwise(&model, model.forward.tree().clone(), &batch));
            }
        }
        golden.finish();
    }

    #[test]
    #[ignore = "需要 profile.db 和 Python perf_api"]
    fn llama3_dense_missing_profile_rows() {
        println!("缺行：{:?}", missing_profile_rows(|bridge| drop(deployments(bridge))));
    }

    #[test]
    #[ignore = "计时，用 --release"]
    fn llama3_dense_eval_time() {
        for (deployment, model) in deployments(&PerfApiBridge::new().unwrap()) {
            let batch = iteration(model.num_attn_dp_groups(), &batches()[2].1);
            println!("{deployment}: {:.2} us", median_eval_us(&model, &batch));
        }
    }
}
