//! [`crate::programs::tensor_parallel::program_tests`] for the pipeline deployment.

use engine::contract::IterwiseUnifiedModel;
use engine::timing::{BuildError, CostTree, LeafMetrics, PerfApiBridge};
use engine::unison::compile::LayerFolding;
use model_testing::test_support::{group, iteration};
use engine::model::pipeline::Pipeline;

use crate::programs::pipeline::{self, Batches, Glm52VllmNvfp4PpParallel};
use crate::programs::tensor_parallel::program_tests::launches;
use crate::tests::{model_cfg, Routing, BODY_LAYERS, GPU};

fn unison(pp_size: u16, max_model_len: u32) -> Result<Pipeline<Batches>, BuildError> {
    let parallel = Glm52VllmNvfp4PpParallel { pp_size, max_model_len, gpu_name: GPU.to_string() };
    pipeline::build("glm".to_string(), &model_cfg(), &parallel, &Routing::Uniform.demand(0..BODY_LAYERS, 1, 1), LayerFolding::AllIdentical, &PerfApiBridge::structure_only())
}

#[test]
fn input_validation_matches_the_ep_graph() {
    let model = unison(4, 131_072).unwrap();
    let batch = |groups: &[(u32, u32)]| {
        let mut batch = iteration(groups.len() as u16, &groups.iter().map(|&prefill| group(&[prefill], &[])).collect::<Vec<_>>());
        batch.tokens_per_source_rank.clear();
        batch
    };
    let one = batch(&[(0, 4_096)]);
    assert!(model.check_input(&one).is_ok());
    assert!(model.stages()[2].check_input(&one).is_ok());
    assert!(model.check_input(&batch(&[(0, 8), (0, 8)])).is_err());
    assert!(model.check_input(&batch(&[(131_000, 4_096)])).is_err());
}

#[test]
fn refuses_stage_counts_and_contexts() {
    // At least two stages, at most one per layer of the 78.
    for pp_size in [0, 1, 79] {
        let error = unison(pp_size, 131_072).err().unwrap().to_string();
        assert!(error.contains("pp_size"), "{error}");
    }
    for max_model_len in [0, 1_048_577] {
        assert!(unison(4, max_model_len).is_err(), "{max_model_len}");
    }
}

/// The stages are the whole network cut between layers: no collective, the embedding on the first, the head on the last, and slots,
/// time and KV that add up.
#[test]
fn stages_add_up_to_the_whole_model() {
    let model_layers = model_cfg();
    for pp_size in [4, 8] {
        let model = unison(pp_size, 131_072).unwrap();
        let (tree, stages) = (model.cost_tree(), model.stages());
        assert_eq!(stages.len(), usize::from(pp_size));
        assert_eq!(launches(tree, |kind, _| kind.starts_with("all_reduce")), 0);
        // Which slot is which: the stage's own name in front.
        let calls = |stage: usize| -> Vec<&str> { stages[stage].forward.tree().slots.iter().map(|slot| slot.name.split_once(&format!("stage{stage}.")).unwrap().1).collect() };
        for stage in 0..stages.len() {
            let has = |call: &str| calls(stage).contains(&call);
            assert_eq!(has("embedding"), stage == 0, "stage {stage}: {:?}", calls(stage));
            assert_eq!((has("lm_head"), has("final_norm")), (stage + 1 == stages.len(), stage + 1 == stages.len()), "stage {stage}: {:?}", calls(stage));
        }
        let names = |tree: &CostTree| tree.slots.iter().map(|slot| slot.name.clone()).collect::<Vec<_>>();
        assert_eq!(names(tree), stages.iter().flat_map(|stage| names(stage.forward.tree())).collect::<Vec<_>>());

        // A different time in neighbouring slots; small integers, so f32 sums are exact.
        let times: Vec<LeafMetrics> = (0..tree.n_slots()).map(|slot| {
            let mut metrics = LeafMetrics::ZERO;
            metrics.m.time_ms = ((slot * 7) % 5 + 1) as f32;
            metrics
        }).collect();
        let total = |tree: &CostTree, slots: &[LeafMetrics]| CostTree::aggregate(&tree.flatten(), slots, &mut Vec::new()).m.time_ms;
        let mut first = 0;
        let stage_times: f32 = stages.iter().map(|stage| {
            let slots = &times[first..first + stage.forward.n_slots()];
            first += slots.len();
            total(stage.forward.tree(), slots)
        }).sum();
        assert_eq!(total(tree, &times), stage_times);

        // A 576 B latent per layer, a 132 B index key per full-index layer.
        let stage_bytes: Vec<u64> = stages.iter().map(|stage| {
            let index_layers = model_layers.full_index_layers.iter().filter(|layer| stage.layers.contains(layer)).count() as u64;
            let expected = stage.layers.len() as u64 * 576 + index_layers * 132;
            assert_eq!(stage.kv_cache_layout.per_token_bytes(), expected, "{:?}", stage.layers);
            expected
        }).collect();
        assert_eq!(model.kv_cache_layout().per_token_bytes(), stage_bytes.iter().sum::<u64>());
        assert_eq!(model.pipeline_kv_cache_layout().per_token_bytes(), *stage_bytes.iter().max().unwrap());
        // The residual stream and the pending sublayer output, bf16.
        assert_eq!(model.activation_bytes_per_token(), 2 * 6144 * 2);
        if pp_size == 4 {
            assert_eq!(stages[1].layers, 19..39);
            assert_eq!(model.pipeline_kv_cache_layout().per_token_bytes(), 20 * 576 + 5 * 132);
        }
    }
}
