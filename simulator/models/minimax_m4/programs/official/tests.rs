//! What the official graphs launch and refuse, without profile.db.

use super::*;
use model_testing::test_support::config_file;
use serde_json::{json, Value};

use crate::tests::{evaluate_speculative, Group};

fn build_official(stack: OfficialStack, max_requests: u32, pool_pages: Option<u64>) -> UnisonOfficialModel {
    let router_bias = (stack == OfficialStack::Tp7Batch).then_some(0.0);
    let plan = Plan { stack, max_context: 1 << 20, max_requests, pool_pages, router_bias, request_block_popularity_file: None };
    build("m4", "B300-SXM-288GB", &config_file("minimax_m4.json"), &config_file("minimax_m4_dspark.json"), plan, 7, &PerfApiBridge::structure_only().answering_misses()).unwrap()
}

/// One step of an official engine: one-row appends after these prefixes, and decode requests as (history, rows, committed rows).
fn official_step(appends: &[u32], decodes: &[(u32, u32, u32)]) -> SpeculativeArchInput {
    let mut group = Group { prefills: appends.iter().map(|&prefix| (prefix, 1)).collect(), decodes: decodes.iter().map(|&(history, rows, _)| (history + rows, rows)).collect() }.speculative();
    group.decode_requests.iter_mut().zip(decodes).for_each(|(request, decode)| request.committed_rows = decode.2);
    SpeculativeArchInput { draft_tokens: 7, groups: vec![group], tokens_per_source_rank: vec![], drafts_unused: false, dsa_cp: Vec::new() }
}

/// Eight verify rows per request at most, one-row appends after a prefix, one group, and the engine's own draft width.
#[test]
fn the_official_engines_refuse_what_they_have_no_graph_for() {
    for (stack, max_requests, pool_pages) in [(OfficialStack::Dcp8, 1, None), (OfficialStack::Tp7Batch, 64, Some(5125))] {
        let model = build_official(stack, max_requests, pool_pages);
        // The shortest history, a verify cut short by the context limit, and an append.
        for step in [official_step(&[], &[(1, 8, 8)]), official_step(&[], &[(1 << 20, 1, 1)]), official_step(&[900], &[])] {
            assert_eq!(model.check_input(&step), Ok(()));
        }
        let mut prefill = official_step(&[], &[(5, 8, 1)]);
        prefill.groups[0].prefill_chunk_pairs.push((100, 64));
        let mut wrong_width = official_step(&[], &[(5, 8, 1)]);
        wrong_width.draft_tokens = 5;
        let mut two_groups = official_step(&[], &[(5, 8, 1)]);
        two_groups.groups.push(two_groups.groups[0].clone());
        let too_many = official_step(&[], &vec![(3000, 8, 1); max_requests as usize + 1]);
        for refused in [prefill, wrong_width, two_groups, too_many, official_step(&[], &[]), official_step(&[0], &[]), official_step(&[], &[((1 << 20) + 1, 8, 1)]), official_step(&[], &[(5, 9, 1)]),
            official_step(&[], &[(5, 4, 5)])] {
            assert!(model.check_input(&refused).is_err(), "{refused:?}");
        }
    }
}

/// The draft graphs of the official engine: what each launches on one rank, and the work of each launch.
#[test]
fn official_draft_graphs_launch_what_the_vendor_compiles() {
    // What one step launches on every rank, in order: path, role, requests, work per request.
    let launches = |model: &UnisonOfficialModel, input: &SpeculativeArchInput| {
        let evaluated = evaluate_speculative(model, input);
        let on_rank = |rank: u32| -> Vec<Value> {
            evaluated.tree.slots.iter().zip(&evaluated.inputs).filter(|(slot, input)| slot.kind == "official_dspark" && slot.kernel_config["rank"] == rank && input["batch_size"] != 0)
                .map(|(slot, input)| json!([slot.kernel_config["path"], slot.kernel_config["role"], input["batch_size"], input["work_per_request"]])).collect()
        };
        let first = on_rank(0);
        assert!((1..8).all(|rank| on_rank(rank) == first));
        first
    };
    // Commit works on the rows it retires, attention on the draft's context, the FFN and the Markov head on neither.
    let paged = |path: &str, commit: f64, context: f64| {
        let mut expected = vec![json!([path, "commit", 1, commit])];
        for layer in 0..5 {
            expected.push(json!([path, if layer == 0 { "attention_first" } else { "attention" }, 1, context]));
            expected.push(json!([path, "ffn", 1, 0.0]));
        }
        expected.push(json!([path, "markov_head", 1, 0.0]));
        expected
    };
    // The window is 2048 tokens, 7 of them the draft's own rows, so a context counts at most 2041.
    // TP7 drafts before it verifies: it retires the rows of the previous step, none for a first step, and sees the old context.
    let batched = build_official(OfficialStack::Tp7Batch, 64, Some(5125));
    let (commit, context) = ((0.0 + 3.0) / 2.0, (4.0 + 2041.0) / 2.0);
    let mut expected = vec![json!(["tp7_batch", "commit", 2, commit]), json!(["tp7_batch", "layer_first", 2, context])];
    expected.extend(vec![json!(["tp7_batch", "layer", 2, context]); 4]);
    expected.push(json!(["tp7_batch", "markov_head", 2, 0.0]));
    assert_eq!(launches(&batched, &official_step(&[4], &[(10_000, 8, 3)])), expected);
    // A single request takes the paged graph of the same engine.
    assert_eq!(launches(&batched, &official_step(&[], &[(10_000, 8, 3)])), paged("tp7_paged", 3.0, 2041.0));
    // DCP8 drafts after it verifies: it retires this step's rows and sees the context with them.
    let decode_context_parallel = build_official(OfficialStack::Dcp8, 1, None);
    assert_eq!(launches(&decode_context_parallel, &official_step(&[], &[(4, 8, 7)])), paged("dcp8", 7.0, 11.0));
    assert_eq!(launches(&decode_context_parallel, &official_step(&[], &[(10_000, 8, 6)])), paged("dcp8", 6.0, 2041.0));
}

