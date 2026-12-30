//! What the golden files compare of an AFD side.

use serde_json::json;

use contract::{ArchGroupInput, AttnArchInput, AttnLayerwiseModel, FfnArchInput, FfnLayerwiseModel};
use kernel::CostManifestDoc;

use crate::golden::Golden;
use crate::limits::StepLimits;
use crate::test_support::{contexts, group, section_evaluated, tree_from};

pub fn batches() -> Vec<(&'static str, Vec<ArchGroupInput>)> {
    vec![
        ("decode", vec![group(&[], &contexts(64, 512)), group(&[], &contexts(40, 900))]),
        ("prefill", vec![group(&[(0, 2048), (0, 700)], &[]), group(&[(8192, 1024)], &[])]),
        ("混合", vec![group(&[(4096, 512), (0, 300)], &contexts(24, 1000)), group(&[], &contexts(31, 700))]),
        ("短 append", vec![group(&[(6000, 1), (9000, 3)], &contexts(17, 2000))]),
        ("一个 rank 空", vec![group(&[(0, 900)], &contexts(8, 4000)), group(&[], &[])]),
        ("单 token", vec![group(&[], &[100])]),
    ]
}

fn attention_answers(model: &dyn AttnLayerwiseModel) -> serde_json::Value {
    json!({
        "num_layers": model.num_layers(),
        "gpus_per_replica": model.gpus_per_replica(),
        "num_attn_dp_groups": model.num_attn_dp_groups(),
        "num_attn_shards": model.num_attn_shards(),
        "attn_to_ffn_bytes_per_token": model.attn_to_ffn_bytes_per_token(),
        "kv_cache_layout": model.kv_cache_layout(),
    })
}

fn ffn_answers(model: &dyn FfnLayerwiseModel) -> serde_json::Value {
    json!({
        "num_layers": model.num_layers(),
        "gpus_per_replica": model.gpus_per_replica(),
        "num_dp_groups": model.num_dp_groups(),
        "ffn_to_attn_bytes_per_token": model.ffn_to_attn_bytes_per_token(),
    })
}

/// The kernels of each section of an AFD side.
fn compare_sections(golden: &mut Golden, context: &str, document: &CostManifestDoc) {
    golden.check_answer(&format!("{context} sections"), document.sections.iter().map(|section| section.section.clone()).collect::<Vec<_>>());
    for section in &document.sections {
        golden.check_kernels(&format!("{context} {}", section.section), &tree_from(section.manifest.clone()));
    }
}

/// Everything the attention side of an AFD deployment answers, on steps within `limits`.
pub fn compare_attention_side(golden: &mut Golden, context: &str, model: &dyn AttnLayerwiseModel, limits: &StepLimits) {
    golden.check_answer(context, attention_answers(model));
    let document = model.cost_log_manifest();
    compare_sections(golden, context, &document);
    for (name, groups) in batches() {
        limits.assert_admit(name, &groups[..1]);
        let batch = AttnArchInput { groups: groups[..1].to_vec() };
        golden.check(&format!("{context} {name}"),
            &section_evaluated(&document.sections[0].manifest, |slots, scratch, inputs| model.attn_cost_with_inputs(0, &batch, slots, scratch, inputs)));
    }
}

/// [`compare_attention_side`] of an FFN side, whose worker limits nothing.
pub fn compare_ffn_side(golden: &mut Golden, context: &str, model: &dyn FfnLayerwiseModel) {
    golden.check_answer(context, ffn_answers(model));
    let document = model.cost_log_manifest();
    compare_sections(golden, context, &document);
    let last = model.num_layers() as usize - 1;
    for tokens in [[64, 40], [2748, 1024], [917, 0]] {
        let batch = FfnArchInput { tokens_per_group: (0..usize::from(model.num_dp_groups())).map(|group| tokens[group % 2]).collect() };
        let context = format!("{context} {tokens:?}");
        let section = |index: usize| &document.sections[index].manifest;
        golden.check(&format!("{context} prologue"), &section_evaluated(section(0), |slots, scratch, inputs| model.prologue_cost_with_inputs(&batch, slots, scratch, inputs)));
        golden.check(&format!("{context} pre_attn"), &section_evaluated(section(1), |slots, scratch, inputs| model.pre_attn_cost_with_inputs(0, &batch, slots, scratch, inputs)));
        golden.check(&format!("{context} post_attn"), &section_evaluated(section(2), |slots, scratch, inputs| model.post_attn_cost_with_inputs(0, &batch, slots, scratch, inputs)));
        golden.check(&format!("{context} last post_attn"), &section_evaluated(section(3), |slots, scratch, inputs| model.post_attn_cost_with_inputs(last, &batch, slots, scratch, inputs)));
        golden.check(&format!("{context} epilogue"), &section_evaluated(section(4), |slots, scratch, inputs| model.epilogue_cost_with_inputs(&batch, slots, scratch, inputs)));
    }
}
