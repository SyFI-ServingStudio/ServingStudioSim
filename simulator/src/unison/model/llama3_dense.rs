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
    use crate::arch::{llama3_dense, llama3_dp_attn_tp_ffn};
    use crate::timing::CostTree;
    use crate::unison::model::arch_comparison::{contexts, group, iteration, iterwise_answers, median_eval_us, missing_profile_rows, Evaluated};
    use crate::unison::model::golden::Golden;

    /// The public preset deploys 4 / 8; the others are edge cases of the same shape.
    const TP_SIZES: [(u16, u16); 4] = [(4, 8), (1, 8), (2, 4), (8, 8)];
    const GPU: &str = "NVIDIA H200";

    fn model() -> ModelCfg {
        ModelCfg::llama3_8b()
    }

    fn build_local_pair(bridge: &PerfApiBridge) -> (Box<dyn IterwiseUnifiedModel>, CostTree, UnisonIterwiseModel) {
        let parallel = DenseParallel { gpu_name: GPU.to_string() };
        let before = llama3_dense::build("llama".to_string(), llama3_dense::resolve_configs(&llama3_dense::build_configs(&model(), &parallel)), bridge).unwrap();
        let tree = before.cost_tree();
        (Box::new(before), tree, build_local("llama".to_string(), &model(), &parallel, bridge).unwrap())
    }

    fn build_dp_pair(attn_tp_size: u16, ffn_tp_size: u16, bridge: &PerfApiBridge) -> (Box<dyn IterwiseUnifiedModel>, CostTree, UnisonIterwiseModel) {
        let parallel = DpAttnTpFfnParallel { attn_tp_size, ffn_tp_size, gpu_name: GPU.to_string() };
        let configs = llama3_dp_attn_tp_ffn::build_configs(&model(), &parallel);
        let before = llama3_dp_attn_tp_ffn::build("llama".to_string(), llama3_dp_attn_tp_ffn::resolve_configs(&configs), bridge).unwrap();
        let tree = before.cost_tree();
        (Box::new(before), tree, build_dp_attention_tp_ffn("llama".to_string(), &model(), &parallel, bridge).unwrap())
    }

    fn pairs(bridge: &PerfApiBridge) -> Vec<(String, Box<dyn IterwiseUnifiedModel>, CostTree, UnisonIterwiseModel)> {
        let (before, tree, after) = build_local_pair(bridge);
        let mut pairs = vec![("单卡".to_string(), before, tree, after)];
        for (attention_tp, ffn_tp) in TP_SIZES {
            let (before, tree, after) = build_dp_pair(attention_tp, ffn_tp, bridge);
            pairs.push((format!("attn_tp={attention_tp} ffn_tp={ffn_tp}"), before, tree, after));
        }
        pairs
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
    fn kernels_and_layouts_match_original_arch() {
        let mut golden = Golden::open("llama3_dense/kernels_and_layouts_match_original_arch");
        for (deployment, before, tree, after) in pairs(&PerfApiBridge::structure_only()) {
            golden.original_kernels(&deployment, &tree);
            golden.check_kernels(&deployment, after.forward.tree());
            golden.original_answer(&deployment, iterwise_answers(&*before));
            golden.check_answer(&deployment, iterwise_answers(&after));
        }
        golden.finish();
    }

    #[test]
    #[ignore = "需要 profile.db 和 Python perf_api"]
    fn llama3_dense_metrics_match_original_arch() {
        let mut golden = Golden::open("llama3_dense/llama3_dense_metrics_match_original_arch");
        let bridge = PerfApiBridge::new().unwrap();
        for (deployment, before, tree, after) in pairs(&bridge) {
            for (name, groups) in batches() {
                let batch = iteration(before.num_attn_dp_groups(), &groups);
                let context = format!("{deployment} {name}");
                golden.original(&context, &Evaluated::iterwise(&*before, tree.clone(), &batch));
                golden.check(&context, &Evaluated::iterwise(&after, after.forward.tree().clone(), &batch));
            }
        }
        golden.finish();
    }

    #[test]
    #[ignore = "需要 profile.db 和 Python perf_api"]
    fn llama3_dense_missing_profile_rows() {
        println!("缺行：{:?}", missing_profile_rows(|bridge| drop(pairs(bridge))));
    }

    #[test]
    #[ignore = "计时，用 --release"]
    fn llama3_dense_eval_time() {
        for (deployment, before, _, after) in pairs(&PerfApiBridge::new().unwrap()) {
            let batch = iteration(before.num_attn_dp_groups(), &batches()[2].1);
            println!("{deployment}: 原 {:.2} us，DSL {:.2} us", median_eval_us(&*before, &batch), median_eval_us(&after, &batch));
        }
    }
}
