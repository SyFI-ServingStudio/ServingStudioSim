//! The bytes a pipeline's stages send each other.

use crate::programs::pipeline::Pipeline;
use crate::programs::whole_model::launch_tests::{group, input, model_cfg, uniform_demand, GPU};
use crate::rules::engram_fetch::EngramFetch;
use crate::rules::pipeline::{CutHandoff, DeepseekV41VllmPpParallel};
use crate::rules::vllm::vllm_default_cudagraph_capture_sizes;
use contract::IterwiseUnifiedModel;
use kernel::PerfApiBridge;
use language::config_constants::ConfigConstants;

fn contiguous(partition: &[u32]) -> DeepseekV41VllmPpParallel {
    DeepseekV41VllmPpParallel {
        pp_size: partition.len() as u16,
        layer_partition: partition.to_vec(),
        gpu_name: GPU.into(),
        max_model_len: 1_048_576,
        decoder_swa_bounded_replay: true,
        max_num_batched_tokens: 8192,
        max_num_seqs: 64,
        cudagraph_capture_sizes: vllm_default_cudagraph_capture_sizes(2048),
        stage_layers: Vec::new(),
        cut_handoff: CutHandoff::V1,
        deepinfer: None,
    }
}

/// GPU 0 holds layers 0-9 and 20-back, GPU 1 holds 10-19 and back-39.
fn folded(back: u32, cut_handoff: CutHandoff) -> DeepseekV41VllmPpParallel {
    DeepseekV41VllmPpParallel { stage_layers: vec![vec![(0, 10), (20, back)], vec![(10, 20), (back, 40)]], cut_handoff, ..contiguous(&[20, 20]) }
}

/// What each boundary carries, counted by hand. A row's state is 4 streams x 5120 x bf16 + 4 fp32 scalars = 40,976 B; a compressed KV
/// record is 288 B (NVFP4), an index key 132 B, a sliding-window record 528 B; the layer's top-k is 512 x 4 B a row, layer 20's
/// candidates 2048 x 4 B.
#[test]
fn hop_bytes_are_the_hand_counted_records() {
    let bridge = PerfApiBridge::structure_only();
    let build = |parallel: DeepseekV41VllmPpParallel| Pipeline::build("v41", &model_cfg(), &parallel, &uniform_demand(), &ConfigConstants::default(), EngramFetch::Uva, &bridge).unwrap();
    let prefill = |back_pass| input(vec![group(&[(0, 4096)], &[])], back_pass);
    let sent = |partition: &[u32], stage: usize| build(contiguous(partition)).stages()[stage].send_bytes(&prefill(None));
    // Between KV-sharing groups: the state of 4096 rows.
    assert_eq!(sent(&[8, 32], 0), Some(167_837_696));
    // Inside [2, 7]: 4096 x (40,976 + 2048) and layer 2's 2048 new ratio-2 records x 288.
    assert_eq!(sent(&[5, 35], 0), Some(176_816_128));
    // Past the cut: the 128 replayed rows x (40,976 + 8192), and layer 20's 4096 records x (288 + 132).
    assert_eq!(sent(&[24, 16], 0), Some(8_013_824));
    // Stage 5 ends at 17 (reuses layer 14's top-k), stage 6 at 24, and the last stage sends nothing.
    let split = [1, 2, 4, 3, 4, 3, 7, 16];
    assert_eq!([sent(&split, 5), sent(&split, 6), sent(&split, 7)], [Some(176_816_128), Some(8_013_824), None]);

    // GPU 1 returns the 128 kept rows' state, the 128 window records below them and layer 20's 4096 entries.
    let fold = build(folded(30, CutHandoff::V3));
    assert!(fold.stages()[0].check_input(&prefill(None)).is_err(), "a fold runs prefill only with a back pass");
    let batch = prefill(Some(vec![vec![(10_000, 128), (20_000, 100)]]));
    assert!(fold.stages().iter().all(|stage| stage.check_input(&batch).is_ok()));
    assert_eq!(fold.stages()[1].return_bytes(&batch), Some(7_032_832));
    // A step with only a back pass (what the stash's probe prices).
    assert!(fold.check_input(&input(vec![group(&[], &[])], Some(vec![vec![(1000, 128)]]))).is_ok());
}
