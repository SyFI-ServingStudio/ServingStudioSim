//! Structure tests of the GLM-5.3-Flash training model (`structure_only`, no profile.db): recording and compiling, slots per kind,
//! consistency check, memory account and printed summary tables; a dry run lists the rows profile.db lacks (`#[ignore]`).

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use super::model::*;
use crate::unison::model::glm53_flash_config::Glm53FlashModelCfg;
use crate::timing::bridge::DType;
use crate::timing::{BuildError, CostNode, CostTree, LeafMetrics, PerfApiBridge};
use crate::unison::compile::{CompiledProgram, LayerFolding, ScheduleResult};
use crate::unison::dsl::{Extent, Recording, Stash};
use crate::unison::report;
use crate::unison::trace;

const EXPERT_GRIDS: [(u32, u32); 2] = [(4, 16), (8, 8)];
const SEQUENCE_LENGTHS: [u32; 2] = [131072, 262144];

fn model_cfg() -> Glm53FlashModelCfg {
    repository_model_cfg().unwrap()
}

/// 64 B200: dense grid (dense_replicate, dense_fsdp, cp) = (8, 1, 8), expert grid (expert_fsdp, ep) from the arguments.
fn deployment(expert_fsdp_size: u32, expert_parallel_size: u32, sequence_length: u32) -> Glm53FlashTrainDeployment {
    Glm53FlashTrainDeployment::b200_64_gpus(expert_fsdp_size, expert_parallel_size, sequence_length)
}

fn build_with(expert_fsdp_size: u32, expert_parallel_size: u32, sequence_length: u32, folding: LayerFolding, bridge: &PerfApiBridge)
    -> UnisonGlm53FlashTrainModel {
    build("glm53_train".to_string(), &model_cfg(), &deployment(expert_fsdp_size, expert_parallel_size, sequence_length), folding, bridge)
        .unwrap_or_else(|error| panic!("({expert_fsdp_size}, {expert_parallel_size}) 序列 {sequence_length} 构建失败：{error:?}"))
}

/// How often each slot counts in one execution: the product of all enclosing Scales.
fn slot_multipliers(tree: &CostTree) -> Vec<u32> {
    fn walk(node: &CostNode, factor: u32, multipliers: &mut Vec<u32>) {
        match node {
            CostNode::Leaf(slot) => multipliers[*slot] = factor,
            CostNode::Sum(children) | CostNode::Max { children, .. } | CostNode::Parallel { children, .. } => {
                children.iter().for_each(|child| walk(child, factor, multipliers))
            }
            CostNode::Scale { n, child } => walk(child, factor * n, multipliers),
            CostNode::Labeled { child, .. } => walk(child, factor, multipliers),
        }
    }
    let mut multipliers = vec![0; tree.n_slots()];
    walk(&tree.root, 1, &mut multipliers);
    multipliers
}

/// Per L1 kind: (slots, executions after applying Scale).
fn kind_counts(tree: &CostTree) -> BTreeMap<String, (u32, u32)> {
    let mut counts = BTreeMap::new();
    for (slot, multiplier) in tree.slots.iter().zip(slot_multipliers(tree)) {
        let entry = counts.entry(slot.kind.to_string()).or_insert((0, 0));
        entry.0 += 1;
        entry.1 += multiplier;
    }
    counts
}

#[test]
fn the_kernels_of_a_step_are_listed() {
    let (_, runs) = crate::unison::listing::collect(None, Default::default(), || {
        let model = build_with(4, 16, SEQUENCE_LENGTHS[0], LayerFolding::AdjacentIdentical, &PerfApiBridge::structure_only());
        let batch = model.micro_batch();
        [model.forward_program(), model.backward_program(), model.optimizer_program()].map(|program| program.eval(&batch, &mut Vec::new(), &mut Vec::new()))
    });
    crate::unison::listing::assert_lists(&runs, &["forward", "backward", "optimizer"]);
}

#[test]
fn records_and_compiles_both_expert_grids() {
    let bridge = PerfApiBridge::structure_only();
    for (expert_fsdp_size, expert_parallel_size) in EXPERT_GRIDS {
        for sequence_length in SEQUENCE_LENGTHS {
            for folding in [LayerFolding::AdjacentIdentical, LayerFolding::AllIdentical] {
                let model = build_with(expert_fsdp_size, expert_parallel_size, sequence_length, folding, &bridge);
                for (program, compiled) in [("forward", model.forward_program()), ("backward", model.backward_program()), ("optimizer", model.optimizer_program())] {
                    assert!(compiled.n_slots() > 0, "({expert_fsdp_size}, {expert_parallel_size}) {sequence_length} {folding:?} {program} 没有 slot");
                }
            }
        }
    }
}

// ───────────────────────── Slot counts ─────────────────────────
//
// Layer types (45 layers): attention is KDA (K, 34 layers) or DSA (D, layers 3, 7, …, 43, 11 layers); the FFN is dense (d, layers 0–2)
// or MoE (m, layers 3–44, 42 layers).
//
// AllIdentical folding (layers with the same call sequence form a group, one set of slots per group):
// - forward layer i = wait for layer i's all-gather + start layer i+1's (dense, plus experts if the next layer is MoE; layer 44 starts the
//   head's) + compute layer i, so groups follow (this layer, next layer): {0,1} (Kd, Kd), {2} (Kd, Dm), {3,7,…,43} (Dm, Km) 11 layers,
//   {4,5,8,9,…,40,41} (Km, Km) 20 layers, {6,10,…,42} (Km, Dm) 10 layers, {44} (Km, head). 6 groups.
// - backward layer i = wait + start layer i−1's all-gather + recompute and backward of layer i + start this layer's reduce-scatter, so
//   groups follow (previous layer, this layer): {0} (none, Kd), {1,2} (Kd, Kd), {3} (Kd, Dm), {4,8,…,40,44} (Dm, Km) 11 layers,
//   {5,6,9,10,…,41,42} (Km, Km) 20 layers, {7,11,…,43} (Km, Dm) 10 layers. 6 groups.
//
// Calls per layer:
// - KDA forward: 1 CP all-gather of segment final states. DSA forward: 2 all-gathers, indexer keys and latent KV.
// - MoE forward: 2 moe_alltoall (dispatch, combine); 2 grouped_gemm (gate_up, down).
// - backward first recomputes the layer (all forward calls again), then: KDA adds an all-gather of the segments' initial-state gradients
//   and a kda_chunk_train_backward; DSA adds a reduce-scatter of the latent KV gradient and a dsa_sparse_mla_train_backward; MoE adds 2
//   moe_alltoall (backward of combine / dispatch), 2 grouped_gemm (dgrad) and 2 grouped_gemm_wgrad.
//
// Groups across nodes are priced by p2p_inter (the eFSDP group in both grids; EP16 spans two nodes, EP8 stays in one):
// - expert all-gather / reduce-scatter: one slot per call, executed once per ring step, eFSDP − 1 ((4,16) 3 steps, (8,8) 7 steps);
// - each EP16 all-to-all is two leaves: p2p_inter (across nodes) + moe_alltoall (within a node);
// - the dense all-reduce over replicas (8 ranks across nodes): 2·(8 − 1) = 14 steps per call.

/// forward, (slots, executions).
const FORWARD: [(&str, u32, u32); 6] = [
    // Slots: 2 outside layers (embedding, prologue layer 0) + per group {0,1} 2 (dense prefetch + state), {2} 2, DSA group 3 (2 + dense
    //   prefetch), (Km,Km) 2, (Km,Dm) 2, {44} 2 (state + the head's all-gather) = 2 + 13 = 15.
    // Executions: 2 outside layers + head 1 + dense prefetch 44 (layers 1–44) + KDA state 34 + DSA 22 = 103.
    ("all_gather", 2 + 2 + 2 + 3 + 2 + 2 + 2, 3 + 44 + 34 + 2 * 11),
    // Slots: 2 in each of the 4 MoE groups; executions: 2 in each of 42 layers.
    ("moe_alltoall", 4 * 2, 42 * 2),
    ("grouped_gemm", 4 * 2, 42 * 2),
    // Kinds of the attention cores; forward has no reduce_scatter.
    ("kda_chunk_prefill", 5, 34),
    ("dsa_sparse_mla_attention", 1, 11),
    ("reduce_scatter", 0, 0),
];

/// backward, (slots, executions).
const BACKWARD: [(&str, u32, u32); 8] = [
    // Slots: 2 outside layers (the head's all-gather, dense prefetch of layer 44) + per group [dense all-gather of the previous layer +
    //   recomputed CP all-gathers (K 1, D 2) + KDA state gradient 1]: {0} 0+2, {1,2} 1+2, {3} 1+2, (Dm,Km) 1+2, (Km,Km) 1+2, (Km,Dm) 1+2
    //   = 2 + 17 = 19. The expert all-gathers are in p2p_inter.
    // Executions: 2 outside layers + 44 dense all-gathers of layer i−1 + 56 recomputed CP (34 + 22) + 34 KDA state gradients = 136.
    ("all_gather", 2 + 2 + 2 + 2 + 3 + 3 + 3 + 2, 2 + 44 + 56 + 34),
    // Slots: 2 outside layers (head, embedding) + per group [this layer's dense + DSA's KV gradient 1]: {0} 1, {1,2} 1, {3} 1+1, (Dm,Km) 1,
    //   (Km,Km) 1, (Km,Dm) 1+1 = 2 + 8 = 10. The expert reduce-scatters are in p2p_inter.
    // Executions: 45 dense layers + head 1 + 11 KV gradients + embedding 1 = 58.
    ("reduce_scatter", 2 + 1 + 1 + 2 + 1 + 1 + 2, 45 + 1 + 11 + 1),
    // Slots: 4 in each of the 4 MoE groups ({3}, (Dm,Km), (Km,Km), (Km,Dm)), recompute 2 + backward 2; executions: 4 in each of 42 layers.
    ("moe_alltoall", 4 * 4, 42 * 4),
    // Recompute 2 + dgrad 2 (which reuses grouped_gemm).
    ("grouped_gemm", 4 * 4, 42 * 4),
    // Once for gate_up and once for down.
    ("grouped_gemm_wgrad", 4 * 2, 42 * 2),
    // 4 KDA groups: {0}, {1,2}, (Dm,Km), (Km,Km).
    ("kda_chunk_train_backward", 4, 34),
    // 2 DSA groups: {3}, (Km,Dm).
    ("dsa_sparse_mla_train_backward", 2, 11),
    // The recomputed forward is also in the backward program.
    ("kda_chunk_prefill", 4, 34),
];

/// optimizer: 1 gradient norm all-reduce; 1 gradient all-reduce over replicas (across nodes, p2p_inter ring: 2·(8 − 1) = 14 steps); l2norm
/// and Adam once per layer plus once for lm_head (46), folded by element count into 4 slots (Kd layers 0–2, Dm, Km, the lm_head chunk).
const OPTIMIZER: [(&str, u32, u32); 4] = [("all_reduce", 1, 1), ("p2p_inter", 1, 14), ("multi_tensor_adam", 4, 46), ("multi_tensor_l2norm", 4, 46)];

/// p2p_inter (slots, executions), executions including ring steps. forward and backward depend on the grid:
/// - expert all-gather, eFSDP − 1 steps each: forward 4 slots (the groups whose next layer is MoE: {2}, (Dm,Km), (Km,Km), (Km,Dm)), 42
///   calls; backward 4 slots (layer 44 outside layers + the three groups whose previous layer is MoE), 42 calls;
/// - expert reduce-scatter (backward): 4 slots for the 4 MoE groups, 42 calls of eFSDP − 1 steps;
/// - cross-node part of the EP16 all-to-all: forward 4 MoE groups × 2 = 8 slots, 84 calls; backward × 4 (recompute 2 + backward 2) = 16,
///   168.
fn p2p_inter_counts(expert_fsdp_size: u32, expert_parallel_size: u32) -> ((u32, u32), (u32, u32)) {
    let ring_steps = expert_fsdp_size - 1;
    let ep_across_nodes = expert_parallel_size > 8;
    let (forward_alltoall, backward_alltoall) = if ep_across_nodes { ((4 * 2, 42 * 2), (4 * 4, 42 * 4)) } else { ((0, 0), (0, 0)) };
    let forward = (4 + forward_alltoall.0, 42 * ring_steps + forward_alltoall.1);
    let backward = (4 + 4 + backward_alltoall.0, 2 * 42 * ring_steps + backward_alltoall.1);
    (forward, backward)
}

fn assert_counts(actual: &BTreeMap<String, (u32, u32)>, expected: &[(&str, u32, u32)], context: &str) {
    for (kind, slots, executions) in expected {
        assert_eq!(actual.get(*kind).copied().unwrap_or((0, 0)), (*slots, *executions), "{context} {kind}（slot 数, 执行次数）");
    }
}

#[test]
fn slot_counts_per_kind() {
    let bridge = PerfApiBridge::structure_only();
    for (expert_fsdp_size, expert_parallel_size) in EXPERT_GRIDS {
        let model = build_with(expert_fsdp_size, expert_parallel_size, 131072, LayerFolding::AllIdentical, &bridge);
        let context = format!("({expert_fsdp_size}, {expert_parallel_size})");
        assert_counts(&kind_counts(model.forward_program().tree()), &FORWARD, &format!("{context} forward"));
        assert_counts(&kind_counts(model.backward_program().tree()), &BACKWARD, &format!("{context} backward"));
        let optimizer = kind_counts(model.optimizer_program().tree());
        assert_counts(&optimizer, &OPTIMIZER, &format!("{context} optimizer"));
        assert_eq!(optimizer.len(), OPTIMIZER.len(), "{context} optimizer 只有这四种 kind");
        let (forward_p2p, backward_p2p) = p2p_inter_counts(expert_fsdp_size, expert_parallel_size);
        assert_eq!(kind_counts(model.forward_program().tree())["p2p_inter"], forward_p2p, "{context} forward p2p_inter（slot 数, 执行次数）");
        assert_eq!(kind_counts(model.backward_program().tree())["p2p_inter"], backward_p2p, "{context} backward p2p_inter（slot 数, 执行次数）");
    }
}

/// Executions do not depend on folding (AdjacentIdentical merges only adjacent identical layers, such as the (Km, Km) layers 4 and 5).
#[test]
fn executions_do_not_depend_on_folding() {
    let bridge = PerfApiBridge::structure_only();
    let executions = |tree: &CostTree| kind_counts(tree).into_iter().map(|(kind, (_, executions))| (kind, executions)).collect::<BTreeMap<_, _>>();
    let all = build_with(4, 16, 131072, LayerFolding::AllIdentical, &bridge);
    let adjacent = build_with(4, 16, 131072, LayerFolding::AdjacentIdentical, &bridge);
    assert_eq!(executions(all.forward_program().tree()), executions(adjacent.forward_program().tree()));
    assert_eq!(executions(all.backward_program().tree()), executions(adjacent.backward_program().tree()));
    assert_eq!(executions(all.optimizer_program().tree()), executions(adjacent.optimizer_program().tree()));
    println!("forward slot：AllIdentical {}，AdjacentIdentical {}；backward slot：{}，{}", all.forward_program().n_slots(),
        adjacent.forward_program().n_slots(), all.backward_program().n_slots(), adjacent.backward_program().n_slots());
}

// ───────────────────────── Consistency check ─────────────────────────

/// The only errors: DSA's four indexer parameters have no gradient (forward only, see dsa.rs). No warnings (backward reads all the stash).
#[test]
fn consistency_check_reports_only_indexer_parameters() {
    let bridge = PerfApiBridge::structure_only();
    let model_config = model_cfg();
    let dsa_layers: Vec<u32> = (0..model_config.num_layers).filter(|layer| !model_config.kda_layers.contains(layer)).collect();
    assert_eq!(dsa_layers.len(), 11);
    let expected: BTreeSet<String> = dsa_layers.iter()
        .flat_map(|layer| ["wq_b", "wk_weights", "head_weights", "kpool_gate_score"].map(|name|
            format!("backward：参数 layers.{layer}.dsa.indexer.{name}.weight.shard 有 0 次梯度写入（应为 1）")))
        .collect();
    for (expert_fsdp_size, expert_parallel_size) in EXPERT_GRIDS {
        let model = build_with(expert_fsdp_size, expert_parallel_size, 131072, LayerFolding::AllIdentical, &bridge);
        let result = report::check(model.recording());
        let errors: BTreeSet<String> = result.errors.iter().cloned().collect();
        assert_eq!(errors, expected, "({expert_fsdp_size}, {expert_parallel_size})");
        assert!(result.warnings.is_empty(), "警告：{:#?}", result.warnings);
    }
}

// ───────────────────────── Memory ─────────────────────────
//
// Parameter elements per layer (full, before sharding):
// - KDA (64 heads × 128): in_proj (3·8192 + 64 + 2·128)·4096 = 24896·4096 = 101,974,016; f_b_proj, g_b_proj 8192·128 = 1,048,576 each;
//   o_proj 4096·8192 = 33,554,432. Sum 137,625,600.
// - DSA (with gradient): fused_qkv_a (1536 + 512)·4096 = 8,388,608; q_b_proj 64·256·1536 = 25,165,824; q_absorb 64·512·256 = 8,388,608;
//   v_up 64·256·512 = 8,388,608; o_proj 4096·64·256 = 67,108,864. Sum 117,440,512.
// - DSA indexer (no gradient): wq_b 32·128·1536 = 6,291,456; wk_weights (128 + 32)·4096 = 655,360; head_weights 32·4096 = 131,072;
//   kpool_gate_score 128·4096 = 524,288. Sum 7,602,176.
// - dense MLP: 3·12288·4096 = 150,994,944.
// - dense part of MoE: router 288·4096 = 1,179,648; shared expert 3·2048·4096 = 25,165,824. Sum 26,345,472.
// - MoE experts: 3·2048·4096 = 25,165,824 each; 288 spread over 64 ranks (ep × expert_fsdp = 64) give
//   288·25,165,824 / 64 = 113,246,208 per rank and layer (the same in both grids).
// - embedding, lm_head 154880·4096 = 634,388,480 each; final norm 4096. Sum 1,268,781,056.
const KDA_PARAMETERS: u64 = 137_625_600;
const DSA_TRAINED_PARAMETERS: u64 = 117_440_512;
const DSA_INDEXER_PARAMETERS: u64 = 7_602_176;
const DENSE_MLP_PARAMETERS: u64 = 150_994_944;
const MOE_DENSE_PARAMETERS: u64 = 26_345_472;
const EXPERT_PARAMETERS_PER_RANK_PER_LAYER: u64 = 113_246_208;
const HEAD_PARAMETERS: u64 = 1_268_781_056;

/// Dense parameters are sharded in the CP group (8 ranks). With gradient, per rank:
/// (34·137,625,600 + 11·117,440,512 + 3·150,994,944 + 42·26,345,472 + 1,268,781,056) / 8 = 8,799,391,744 / 8 = 1,099,923,968;
/// with experts, 42·113,246,208 = 4,756,340,736, the sum is 5,856,264,704. indexer per rank: 11·7,602,176 / 8 = 10,452,992.
fn trained_parameters_per_rank() -> u64 {
    let dense = 34 * KDA_PARAMETERS + 11 * DSA_TRAINED_PARAMETERS + 3 * DENSE_MLP_PARAMETERS + 42 * MOE_DENSE_PARAMETERS + HEAD_PARAMETERS;
    dense / 8 + 42 * EXPERT_PARAMETERS_PER_RANK_PER_LAYER
}

fn indexer_parameters_per_rank() -> u64 {
    11 * DSA_INDEXER_PARAMETERS / 8
}

fn within_one_percent(actual: u64, expected: u64) -> bool {
    (actual as f64 - expected as f64).abs() <= 0.01 * expected as f64
}

#[test]
fn resident_memory_matches_hand_count() {
    assert_eq!(trained_parameters_per_rank(), 5_856_264_704);
    assert_eq!(indexer_parameters_per_rank(), 10_452_992);
    let bridge = PerfApiBridge::structure_only();
    for (expert_fsdp_size, expert_parallel_size) in EXPERT_GRIDS {
        let model = build_with(expert_fsdp_size, expert_parallel_size, 131072, LayerFolding::AllIdentical, &bridge);
        let recording = model.recording();
        let programs: Vec<usize> = ["forward", "backward", "optimizer"].iter().map(|name| recording.program_index(name)).collect();
        let [parameters, gradients, optimizer_states] = report::resident_bytes(recording, &programs);
        let context = format!("({expert_fsdp_size}, {expert_parallel_size})");
        let trained = trained_parameters_per_rank();
        // bf16 parameters (with indexer) ≈ 10.93 GiB; fp32 gradient buffers (trained only) ≈ 21.82 GiB; fp32 master + exp_avg + exp_avg_sq
        // ≈ 65.45 GiB.
        assert!(within_one_percent(parameters, (trained + indexer_parameters_per_rank()) * 2), "{context} bf16 参数 {parameters}");
        assert!(within_one_percent(gradients, trained * 4), "{context} fp32 梯度缓冲 {gradients}");
        assert!(within_one_percent(optimizer_states, trained * 3 * 4), "{context} fp32 Adam 状态 {optimizer_states}");
    }
}

// ───────────────────────── Fake durations: schedule by stream ─────────────────────────

/// Fake duration: one fixed value per L1 kind, see `unison::trace::placeholder_kind_time_ms`.
fn fake_kind_time_ms(kind: &str) -> f32 {
    crate::unison::trace::placeholder_kind_time_ms(kind)
}

/// FSDP communication slots (parameter all-gather, gradient reduce-scatter, all-reduce over replicas), recognized by name. The CP
/// all-gather / reduce-scatter and the gradient norm all-reduce are on the compute stream and do not count.
fn is_fsdp_communication(slot_name: &str) -> bool {
    [".dense_all_gather", ".expert_all_gather", "embedding.all_gather", ".dense_reduce_scatter", ".expert_reduce_scatter",
        "embedding.reduce_scatter", "replica_grad_all_reduce"].iter().any(|pattern| slot_name.contains(pattern))
}

/// Fake duration of each slot; FSDP communication is multiplied by communication_scale.
fn fake_slots(compiled: &CompiledProgram, communication_scale: f32) -> Vec<LeafMetrics> {
    compiled.tree().slots.iter().map(|slot| {
        let mut metrics = LeafMetrics::ZERO;
        let base = fake_kind_time_ms(&slot.kind);
        metrics.m.time_ms = if is_fsdp_communication(&slot.name) { base * communication_scale } else { base };
        metrics
    }).collect()
}

fn fake_schedule(compiled: &CompiledProgram, communication_scale: f32) -> ScheduleResult {
    compiled.schedule_from_slots(&fake_slots(compiled, communication_scale))
}

fn gathered_weight_bytes(live: &[(String, u64, bool)]) -> u64 {
    live.iter().filter(|(name, _, _)| name.contains(".dense_all_gather.") || name.contains(".expert_all_gather.")).map(|(_, bytes, _)| bytes).sum()
}

/// Full fp32 gradients written by wgrad and others (temporary tensors before the reduce-scatter): (name, bytes).
fn full_gradients<'a>(recording: &Recording, live: &'a [(String, u64, bool)]) -> Vec<&'a (String, u64, bool)> {
    let fp32_gradient_names: BTreeSet<&str> = recording.tensors.iter()
        .filter(|value| value.is_gradient && value.dtype == DType::Fp32 && value.view.is_none() && value.shape.iter().all(|extent| matches!(extent, Extent::Fixed(_))))
        .map(|value| value.name.as_str())
        .collect();
    live.iter().filter(|(name, _, _)| fp32_gradient_names.contains(name.as_str())).collect()
}

/// Peak by time inside forward layer 5 (KDA + MoE, as is the next layer): the full weights of this layer (all-gather started by layer 4,
/// freed only at this layer's reshard) and of layer 6 (started when this layer begins) are alive together. bf16 per layer: dense
/// (137,625,600 + 26,345,472)·2 = 327,942,144 bytes, experts (288 / ep)·25,165,824·2 bytes (EP16 905,969,664, EP8 1,811,939,328).
/// The prefetch is on an async stream, where memory in recording order (`report::layer_memory`) is only approximate, so the peak comes
/// from the schedule (`report::scheduled_layer_memory`).
#[test]
fn forward_layer_peak_holds_two_full_layers_of_weights() {
    let bridge = PerfApiBridge::structure_only();
    for (expert_fsdp_size, expert_parallel_size) in EXPERT_GRIDS {
        let model = build_with(expert_fsdp_size, expert_parallel_size, 131072, LayerFolding::AllIdentical, &bridge);
        let recording = model.recording();
        let batch = model.micro_batch();
        let forward = recording.program_index("forward");
        let schedule = fake_schedule(model.forward_program(), 1.0);
        let layer_peak = report::scheduled_layer_memory(recording, forward, None, 5, &batch, &schedule);
        assert_eq!(layer_peak.accuracy, report::MemoryAccuracy::Reliable);
        let gathered_weights = gathered_weight_bytes(&layer_peak.live_at_peak);
        let layer_weights = (KDA_PARAMETERS + MOE_DENSE_PARAMETERS) * 2 + u64::from(288 / expert_parallel_size) * 25_165_824 * 2;
        assert_eq!(model.layer_communication[5].dense_gather_bytes + model.layer_communication[5].expert_gather_bytes, layer_weights);
        let context = format!("({expert_fsdp_size}, {expert_parallel_size})");
        assert!(within_one_percent(gathered_weights, 2 * layer_weights), "{context} 第 5 层峰值处的完整权重 {gathered_weights}，应为两层 {}", 2 * layer_weights);
        let whole = report::scheduled_memory(recording, forward, &batch, &schedule);
        println!("{context} forward 第 5 层峰值 {:.2} GiB（{:.1} ms，在 {}），其中完整权重 {:.2} GiB；整个 forward 的峰值 {:.2} GiB（在 {}）",
            report::gib(layer_peak.peak), layer_peak.peak_time_ms, report::describe_call(recording, layer_peak.peak_call), report::gib(gathered_weights),
            report::gib(whole.peak), report::describe_call(recording, whole.peak_call));
    }
}

/// Peak by time inside backward layer 5: full weights of this layer and those prefetched for layer 4, plus the full fp32 gradients alive.
/// With fake durations (communication ×1) a reduce-scatter is shorter than a layer's backward: layer 6's gradients are freed before layer
/// 5's peak, which holds only its own. With slow communication (×10, an MoE layer's reduce-scatter takes 120 ms, longer than its backward)
/// they queue: gradients of layer 6 (and of layers above it) overlap layer 5's compute, and the peak by time exceeds the recording-order
/// one.
#[test]
fn backward_layer_peak_holds_weights_and_concurrent_gradients() {
    let bridge = PerfApiBridge::structure_only();
    for (expert_fsdp_size, expert_parallel_size) in EXPERT_GRIDS {
        let model = build_with(expert_fsdp_size, expert_parallel_size, 131072, LayerFolding::AllIdentical, &bridge);
        let recording = model.recording();
        let batch = model.micro_batch();
        let backward = recording.program_index("backward");
        let context = format!("({expert_fsdp_size}, {expert_parallel_size})");
        let layer_weights = (KDA_PARAMETERS + MOE_DENSE_PARAMETERS) * 2 + u64::from(288 / expert_parallel_size) * 25_165_824 * 2;
        let sequential_peak = report::layer_memory(recording, backward, 5, &batch).peak;
        for communication_scale in [1.0, 10.0] {
            let schedule = fake_schedule(model.backward_program(), communication_scale);
            let layer_peak = report::scheduled_layer_memory(recording, backward, None, 5, &batch, &schedule);
            let gathered_weights = gathered_weight_bytes(&layer_peak.live_at_peak);
            assert!(within_one_percent(gathered_weights, 2 * layer_weights), "{context} 通信×{communication_scale} backward 第 5 层峰值处的完整权重 \
                {gathered_weights}，应为两层 {}", 2 * layer_weights);
            let gradients = full_gradients(recording, &layer_peak.live_at_peak);
            let gradient_bytes: u64 = gradients.iter().map(|(_, bytes, _)| bytes).sum();
            let from_layer = |layer: usize| gradients.iter().filter(|(name, _, _)| name.starts_with(&format!("layers.{layer}."))).map(|(_, bytes, _)| bytes).sum::<u64>();
            assert!(from_layer(5) > 0, "{context} 峰值处应有本层的完整梯度");
            if communication_scale > 1.0 {
                assert!(from_layer(6) > 0, "{context} 通信慢时第 6 层的完整梯度应还在 reduce-scatter 上");
                assert!(layer_peak.peak > sequential_peak, "{context} 按时间的峰值应高于按顺序的");
            }
            println!("{context} 通信×{communication_scale} backward 第 5 层峰值 {:.2} GiB（顺序时间线 {:.2}；{:.1} ms，在 {}）：完整权重 {:.2} GiB，\
                完整 fp32 梯度 {:.2} GiB（第 5 层 {:.2}，第 6 层 {:.2}）", report::gib(layer_peak.peak), report::gib(sequential_peak), layer_peak.peak_time_ms,
                report::describe_call(recording, layer_peak.peak_call), report::gib(gathered_weights), report::gib(gradient_bytes),
                report::gib(from_layer(5)), report::gib(from_layer(6)));
        }
    }
}

/// All-reduce over replicas in train_step: 45 layers + head = 46 calls, each a ring of 2·(8 − 1) = 14 steps.
const REPLICA_ALL_REDUCE_STEPS: u32 = 46 * 14;

/// train_step compiles for micro_batch_count = 1 and 4. AllIdentical merges the identical parts of the micro-batches (layers, embedding,
/// head), so slots do not depend on micro_batch_count; executions scale with it, except the optimizer and all-reduce over replicas.
#[test]
fn train_step_folds_micro_batches() {
    let bridge = PerfApiBridge::structure_only();
    for (expert_fsdp_size, expert_parallel_size) in EXPERT_GRIDS {
        let context = format!("({expert_fsdp_size}, {expert_parallel_size})");
        let build_steps = |micro_batch_count: u32| {
            let deployment = Glm53FlashTrainDeployment { micro_batch_count, ..deployment(expert_fsdp_size, expert_parallel_size, 131072) };
            build("glm53_train".to_string(), &model_cfg(), &deployment, LayerFolding::AllIdentical, &bridge).unwrap()
        };
        let (single, four) = (build_steps(1), build_steps(4));
        assert_eq!(single.train_step_program().n_slots(), four.train_step_program().n_slots(), "{context} slot 数应与 micro-batch 数无关");
        let (single_counts, four_counts) = (kind_counts(single.train_step_program().tree()), kind_counts(four.train_step_program().tree()));
        assert_eq!(single_counts.keys().collect::<Vec<_>>(), four_counts.keys().collect::<Vec<_>>());
        for (kind, (slots, executions)) in &single_counts {
            let (four_slots, four_executions) = four_counts[kind];
            assert_eq!(*slots, four_slots, "{context} {kind} slot 数");
            let expected = match kind.as_str() {
                // Once per step: the two optimizer kernels and the gradient norm all-reduce.
                "multi_tensor_adam" | "multi_tensor_l2norm" | "all_reduce" => *executions,
                // In p2p_inter the all-reduce over replicas runs once per step (last micro-batch: 45 layers + head, 14 steps each); the
                // rest (expert all-gather / reduce-scatter, EP16 all-to-all) runs once per micro-batch.
                "p2p_inter" => 4 * (executions - REPLICA_ALL_REDUCE_STEPS) + REPLICA_ALL_REDUCE_STEPS,
                _ => 4 * executions,
            };
            assert_eq!(four_executions, expected, "{context} {kind} 执行次数（1 个 micro-batch {executions} 次）");
        }
        assert_eq!(single_counts["all_reduce"].1, 1, "{context} 只有梯度范数的 all-reduce（跨副本的在 p2p_inter 里）");
        // With one micro-batch, train_step = the forward + backward + optimizer programs, except that the separate optimizer program does
        // the all-reduce over replicas in one call.
        let separate: BTreeMap<String, u32> = [single.forward_program(), single.backward_program(), single.optimizer_program()].iter()
            .flat_map(|compiled| kind_counts(compiled.tree()))
            .fold(BTreeMap::new(), |mut total, (kind, (_, executions))| {
                *total.entry(kind).or_insert(0) += executions;
                total
            });
        for (kind, (_, executions)) in &single_counts {
            // The optimizer program's single all-reduce over replicas is 14 steps; train_step makes 46 calls, one per layer plus head.
            let expected = if kind == "p2p_inter" { separate[kind] - 14 + REPLICA_ALL_REDUCE_STEPS } else { separate[kind] };
            assert_eq!(*executions, expected, "{context} {kind}：train_step(1) 与三个程序之和");
        }
        println!("{context} train_step slot 数 {}（micro_batch_count 1 和 4 相同）；forward + backward + optimizer 三个程序共 {} 个 slot",
            single.train_step_program().n_slots(),
            single.forward_program().n_slots() + single.backward_program().n_slots() + single.optimizer_program().n_slots());
    }
}

/// The step with fake durations: total time, busy time of each stream, exposed communication (default stream idle in a wait). Direction:
/// doubling FSDP communication time increases the exposed communication and does not shorten the step.
#[test]
fn print_schedule_with_fake_durations() {
    let bridge = PerfApiBridge::structure_only();
    println!("假时长（ms，每个 kind 一个固定值，见 fake_kind_time_ms）下的 step；通信倍率乘在 FSDP 的 all-gather / reduce-scatter / 跨副本 all-reduce 上");
    println!("{:<10} {:>4} {:>6} {:>10} {:>10} {:>12} {:>12} {:>10} {:>10}", "(eFSDP,EP)", "mb", "通信×", "step ms", "计算忙", "all-gather忙",
        "RS+AR 忙", "暴露通信", "串行和");
    for (expert_fsdp_size, expert_parallel_size) in EXPERT_GRIDS {
        for micro_batch_count in [1, 4] {
            let deployment = Glm53FlashTrainDeployment { micro_batch_count, ..deployment(expert_fsdp_size, expert_parallel_size, 131072) };
            let model = build("glm53_train".to_string(), &model_cfg(), &deployment, LayerFolding::AllIdentical, &bridge).unwrap();
            let mut exposed_by_scale = Vec::new();
            for communication_scale in [1.0, 2.0] {
                let compiled = model.train_step_program();
                let schedule = fake_schedule(compiled, communication_scale);
                let busy = |name: &str| schedule.streams.iter().find(|stream| stream.name == name).map_or(0.0, |stream| stream.busy_ms);
                let serial_sum: f64 = schedule.streams.iter().map(|stream| stream.busy_ms).sum();
                // CostTree's eval adds async calls serially, an upper bound of the schedule.
                assert!(schedule.total_ms <= serial_sum + 1e-6 && schedule.total_ms >= busy("default") - 1e-6);
                println!("({expert_fsdp_size},{expert_parallel_size}){:<5} {micro_batch_count:>4} {communication_scale:>6} {:>10.1} {:>10.1} {:>12.1} {:>12.1} {:>10.1} {:>10.1}", "",
                    schedule.total_ms, busy("default"), busy("fsdp_all_gather"), busy("fsdp_reduce_scatter"), schedule.exposed_wait_ms, serial_sum);
                exposed_by_scale.push((schedule.exposed_wait_ms, schedule.total_ms));
            }
            assert!(exposed_by_scale[1].0 > exposed_by_scale[0].0, "通信加倍，暴露的通信应增加：{exposed_by_scale:?}");
            assert!(exposed_by_scale[1].1 >= exposed_by_scale[0].1, "通信加倍，step 时间不应减少：{exposed_by_scale:?}");
        }
    }
}

/// Full-layer recompute: a layer's stash is only its input [Tokens, 4, 4096] bf16, 45·4·4096·2 = 1,474,560 bytes per token in total.
#[test]
fn stash_is_layer_inputs_only() {
    let bridge = PerfApiBridge::structure_only();
    for sequence_length in SEQUENCE_LENGTHS {
        let model = build_with(4, 16, sequence_length, LayerFolding::AllIdentical, &bridge);
        let batch = model.micro_batch();
        let tokens = u64::from(batch.token_count);
        assert_eq!(tokens, u64::from(sequence_length / 8), "每 rank 的 token 数是 序列长度 / cp");
        let layer_stash = report::storage_bytes(model.recording(), &model.stash().layer_value_ids(), &batch).unwrap();
        assert!(within_one_percent(layer_stash, 45 * 4 * 4096 * 2 * tokens), "序列 {sequence_length}：层 stash {layer_stash}");
    }
}

#[test]
fn invalid_deployments_are_rejected() {
    let bridge = PerfApiBridge::structure_only();
    let model_config = model_cfg();
    let invalid = |deployment: Glm53FlashTrainDeployment| match build("glm53_train".into(), &model_config, &deployment, LayerFolding::AllIdentical, &bridge) {
        Err(BuildError::InvalidProgram { reason, .. }) => reason,
        Err(other) => panic!("应是 InvalidProgram：{other:?}"),
        Ok(_) => panic!("{deployment:?} 应被拒绝"),
    };
    // 288 experts are not divisible by EP64.
    println!("{}", invalid(deployment(1, 64, 131072)));
    // The expert grid has a different rank count from the dense grid.
    println!("{}", invalid(deployment(2, 16, 131072)));
    // CP3: the dense group has 3 ranks, which cannot split KDA in_proj and most dense parameters (the 36 local experts of grid (3, 8) can).
    let reason = invalid(Glm53FlashTrainDeployment { context_parallel_size: 3, expert_fsdp_size: 3, sequence_length: 6 * 1024, ..deployment(3, 8, 131072) });
    assert!(reason.contains("FSDP 切分不整除") && reason.contains("不能被 3 个分片整除"), "{reason}");
    println!("{reason}");
}

// ───────────────────────── Summary ─────────────────────────

/// Activation peaks (GiB) of the first version: prefetch in `parallel`, memory in recording order, cross entropy storing the fp32 softmax.
/// ((eFSDP, EP), sequence, forward, backward). Printed for reference only.
const FIRST_VERSION_PEAKS: [((u32, u32), u32, f64, f64); 4] = [
    ((4, 16), 131072, 36.93, 39.26),
    ((4, 16), 262144, 73.86, 76.19),
    ((8, 8), 131072, 36.93, 40.10),
    ((8, 8), 262144, 73.86, 77.03),
];

/// 2 expert grids × 2 sequence lengths: resident memory, forward / backward activation peaks (first version, recording order, by time),
/// train_step peak by time (fake durations, micro_batch_count 1), stash, and communication bytes per layer and micro-batch (per rank).
#[test]
fn print_memory_and_communication_summary() {
    let bridge = PerfApiBridge::structure_only();
    println!("GLM-5.3-Flash 训练，64 × B200，CP8，稠密 (replicate, fsdp, cp) = (8, 1, 8)；每 rank，激活峰值 GiB（不含常驻）：");
    println!("  第一版 = parallel + 顺序时间线 + fp32 softmax；顺序 = 现在的程序按录制顺序（含 async，近似）；按时间 = schedule（假时长）排出的峰值");
    println!("  bwd 慢通信 = 通信×10 的按时间峰值；CE 段 = forward 分块 cross entropy 那段时间里的按时间峰值");
    println!("{:<10} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>8} {:>8} {:>7} {:>7} {:>6}", "(eFSDP,EP)", "序列", "常驻", "第一版fwd", "顺序fwd", "按时间fwd",
        "第一版bwd", "顺序bwd", "按时间bwd", "bwd慢通信", "step按时间", "CE段", "stash", "CE块");
    for (expert_fsdp_size, expert_parallel_size) in EXPERT_GRIDS {
        for sequence_length in SEQUENCE_LENGTHS {
            let model = build_with(expert_fsdp_size, expert_parallel_size, sequence_length, LayerFolding::AllIdentical, &bridge);
            let recording = model.recording();
            let batch = model.micro_batch();
            let programs: Vec<usize> = ["forward", "backward", "optimizer"].iter().map(|name| recording.program_index(name)).collect();
            let resident: u64 = report::resident_bytes(recording, &programs).iter().sum();
            let forward = report::program_memory(recording, programs[0], &batch);
            let backward = report::program_memory(recording, programs[1], &batch);
            let scheduled_forward = report::scheduled_memory(recording, programs[0], &batch, &fake_schedule(model.forward_program(), 1.0));
            let scheduled_backward = report::scheduled_memory(recording, programs[1], &batch, &fake_schedule(model.backward_program(), 1.0));
            let slow_backward = report::scheduled_memory(recording, programs[1], &batch, &fake_schedule(model.backward_program(), 10.0));
            let forward_schedule = fake_schedule(model.forward_program(), 1.0);
            let cross_entropy_calls: Vec<_> = forward_schedule.calls.iter()
                .filter(|scheduled| ["lm_head", "cross_entropy"].contains(&recording.calls[scheduled.call_index].name.as_str()))
                .collect();
            let cross_entropy_window = (cross_entropy_calls.first().unwrap().start_ms, cross_entropy_calls.last().unwrap().end_ms);
            let cross_entropy = report::scheduled_memory_in_window(recording, programs[0], &batch, &forward_schedule, cross_entropy_window.0, cross_entropy_window.1);
            let train_step = recording.program_index("train_step");
            let scheduled_step = report::scheduled_memory(recording, train_step, &batch, &fake_schedule(model.train_step_program(), 1.0));
            assert_eq!(scheduled_step.accuracy, report::MemoryAccuracy::Reliable);
            assert!(scheduled_backward.peak >= backward.peak, "按时间的峰值不应小于按顺序的峰值");
            let stash = report::storage_bytes(recording, &model.stash().tensor_ids(), &batch).unwrap();
            let (_, _, first_forward, first_backward) = FIRST_VERSION_PEAKS.iter()
                .find(|(grid, length, _, _)| *grid == (expert_fsdp_size, expert_parallel_size) && *length == sequence_length).unwrap();
            println!("({expert_fsdp_size},{expert_parallel_size}){:<5} {:>7} {:>7.2} {:>7.2} {:>7.2} {:>7.2} {:>7.2} {:>7.2} {:>7.2} {:>8.2} {:>8.2} {:>7.2} {:>7.2} {:>6}", "",
                sequence_length, report::gib(resident), first_forward, report::gib(forward.peak), report::gib(scheduled_forward.peak), first_backward,
                report::gib(backward.peak), report::gib(scheduled_backward.peak), report::gib(slow_backward.peak), report::gib(scheduled_step.peak),
                report::gib(cross_entropy.peak), report::gib(stash), model.cross_entropy_chunk_tokens());
            println!("    按时间的峰值在：fwd {}，bwd {}，step {}", report::describe_call(recording, scheduled_forward.peak_call),
                report::describe_call(recording, scheduled_backward.peak_call), report::describe_call(recording, scheduled_step.peak_call));
            println!("    step 峰值时刻最大的几块：{}", scheduled_step.live_at_peak.iter().take(4)
                .map(|(name, bytes, _)| format!("{name} {:.2} GiB", report::gib(*bytes))).collect::<Vec<_>>().join("，"));
        }
    }
    println!("每层每个 micro-batch 的通信（每 rank，MiB）：all-gather 是 bf16 完整权重（forward、backward 各一次），reduce-scatter 是 fp32 完整梯度，");
    println!("all-to-all 是一次 dispatch / combine 的线上字节（行数 = 本地 token × 每 token 的不同目标 rank 数，每行 4096·2 字节；forward 2 次，backward 重算 2 + 反向 2 次）");
    println!("{:<10} {:>7} {:<10} {:>12} {:>12} {:>12} {:>12} {:>14}", "(eFSDP,EP)", "序列", "层", "AG 稠密", "AG 专家", "RS 稠密", "RS 专家", "A2A 每次");
    for (expert_fsdp_size, expert_parallel_size) in EXPERT_GRIDS {
        for sequence_length in SEQUENCE_LENGTHS {
            let model = build_with(expert_fsdp_size, expert_parallel_size, sequence_length, LayerFolding::AllIdentical, &bridge);
            let tokens = model.micro_batch().token_count;
            for (layer, description) in [(0, "0 (KDA+MLP)"), (3, "3 (DSA+MoE)"), (5, "5 (KDA+MoE)")] {
                let communication = &model.layer_communication[layer];
                let alltoall = if communication.is_moe { u64::from(model.expert_parallel.wire_rows(tokens)) * 4096 * 2 } else { 0 };
                println!("({expert_fsdp_size},{expert_parallel_size}){:<5} {:>7} {:<10} {:>12.1} {:>12.1} {:>12.1} {:>12.1} {:>14.1}", "", sequence_length, description,
                    report::mib(communication.dense_gather_bytes), report::mib(communication.expert_gather_bytes),
                    report::mib(communication.dense_reduce_scatter_bytes), report::mib(communication.expert_reduce_scatter_bytes), report::mib(alltoall));
            }
        }
    }
}

// ───────────────────────── dry-run ─────────────────────────

/// Prints the rows this model needs that profile.db lacks (the to-do list on the Python side). Compiling a whole program would fail at the
/// first (kind, backend) not registered in Python, so each distinct op (by fold key) builds separately: registered ones go into the
/// dry-run report (missing rows), unregistered ones are listed apart.
#[test]
#[ignore = "需要 Python perf_api（读 profile.db）：PYTHONPATH=<worktree> cargo test --lib unison -- --ignored"]
fn dry_run_lists_missing_profile_rows() {
    let structure_bridge = PerfApiBridge::structure_only();
    let bridge = PerfApiBridge::new().unwrap();
    bridge.enable_dry_run();
    let mut seen_fold_keys = BTreeSet::new();
    let mut unregistered = Vec::new();
    let backend_defaults = backend_defaults_for_tests();
    for (expert_fsdp_size, expert_parallel_size) in EXPERT_GRIDS {
        for sequence_length in SEQUENCE_LENGTHS {
            let model = build_with(expert_fsdp_size, expert_parallel_size, sequence_length, LayerFolding::AllIdentical, &structure_bridge);
            for call in &model.recording().calls {
                let Some(op_description) = &call.op_description else { continue };
                if !seen_fold_keys.insert(op_description.fold_key()) {
                    continue;
                }
                let program = &model.recording().programs[call.program_index].name;
                if let Err(error) = op_description.build(format!("glm53_train.{}", call.name), &call.name, &backend_defaults, &bridge) {
                    unregistered.push(format!("  {program:<9} {:<44} {error}", call.name));
                }
            }
        }
    }
    let report = bridge.take_dry_run_report();
    println!("GLM-5.3-Flash 训练（两种专家网格 × 序列 131072 / 262144），{} 个不同的 op：", seen_fold_keys.len());
    println!("Python 已注册、profile.db 缺行的（{} 个）：", report.len());
    for row in &report {
        println!("{row}");
    }
    println!("Python 侧没有注册 profiler spec 的（{} 个）：", unregistered.len());
    for line in &unregistered {
        println!("{line}");
    }
}


// ───────────────────────── Timeline: measured and placeholder durations ─────────────────────────

/// Where timelines go: `UNISON_TRACE_DIR`, by default `tmp/unison-trace/` in the workspace root.
fn trace_directory() -> std::path::PathBuf {
    match std::env::var("UNISON_TRACE_DIR") {
        Ok(directory) => std::path::PathBuf::from(directory),
        Err(_) => Path::new(env!("CARGO_MANIFEST_DIR")).join("../tmp/unison-trace"),
    }
}

/// p2p_inter by hand: a step = small-message latency 0.030 ms (profile.db rows from 1 KB to 64 KB are 0.030–0.031 ms) + bytes / 48.7 GB/s
/// (bandwidth of the 256 MB row, 400G NIC).
fn hand_p2p_inter_ms(message_size_bytes: u64) -> f64 {
    0.030 + message_size_bytes as f64 / 48.7e9 * 1e3
}

/// Timelines of the GLM train_step (sequence 131072, micro_batch_count 2) in both expert grids. Each slot takes its measured time if
/// profile.db has it, else a placeholder (`unison::trace`). Writes Chrome trace JSON (open in Perfetto) and prints the step time, busy time
/// of each stream (measured / placeholder), exposed communication, and p2p_inter prices against the hand count.
///
/// Prices against the hand count (per step 0.030 ms + bytes / 48.7 GB/s; 2026-11-25, H200 nccl curve; error = (price − hand) / hand):
/// - eFSDP expert all-gather, 226.5 MB per step (a layer's local experts in bf16 / eFSDP): between the 128 MB and 256 MB rows, −0.4%;
/// - eFSDP expert reduce-scatter, 453.0 MB per step (fp32): above 256 MB, extrapolated with the last slope, −0.9%;
/// - cross-node segment of the EP16 all-to-all, 133.7 MB each (16384 tokens × 0.9965 remote nodes × 8192 bytes): +0.4%;
/// - all-reduce over replicas: head, 79.3 MB per step, +1.6%; layers, 9.0–18.0 MB per step, +8% to +10% (bandwidth still ramps up there:
///   the 16 MB row reaches only 41 GB/s, so the hand count at 48.7 GB/s is optimistic).
#[test]
#[ignore = "需要 Python perf_api（读 profile.db）：PYTHONPATH=<worktree> cargo test --lib glm53_flash_train::tests::export_train_step_traces -- --ignored --nocapture"]
fn export_train_step_traces() {
    let structure_bridge = PerfApiBridge::structure_only();
    let bridge = PerfApiBridge::new().unwrap();
    let directory = trace_directory();
    for (expert_fsdp_size, expert_parallel_size) in [(4, 16), (8, 8)] {
        let deployment = Glm53FlashTrainDeployment { micro_batch_count: 2, ..deployment(expert_fsdp_size, expert_parallel_size, 131072) };
        let model = build("glm53_train".to_string(), &model_cfg(), &deployment, LayerFolding::AllIdentical, &structure_bridge).unwrap();
        let recording = model.recording();
        let compiled = model.train_step_program();
        let batch = model.micro_batch();
        let durations = trace::mixed_durations(compiled, &batch, &bridge, trace::placeholder_kind_time_ms);
        let title = format!("GLM-5.3-Flash train_step，64 × B200，EP{expert_parallel_size} × eFSDP{expert_fsdp_size}，CP8，序列 131072，2 个 micro-batch（每 rank 视角）");
        let (trace_json, schedule, summary) = trace::chrome_trace(recording, "train_step", compiled, &batch, &durations, &title).unwrap();
        let file_name = if expert_parallel_size == 16 { "glm53_train_step.json".to_string() } else { format!("glm53_train_step_ep{expert_parallel_size}_efsdp{expert_fsdp_size}.json") };
        let path = directory.join(file_name);
        trace::write_chrome_trace(&path, &trace_json).unwrap();

        println!("\n=== {title}");
        println!("写到 {}（{:.1} MB）", path.display(), std::fs::metadata(&path).unwrap().len() as f64 / 1e6);
        let measured_slots = durations.sources.iter().filter(|source| **source == trace::DurationSource::Measured).count();
        println!("slot：{} 个，实测 {measured_slots}，占位 {}", durations.sources.len(), durations.sources.len() - measured_slots);
        let mut measured_kinds: BTreeMap<String, usize> = BTreeMap::new();
        for (slot, source) in compiled.tree().slots.iter().zip(&durations.sources) {
            if *source == trace::DurationSource::Measured {
                *measured_kinds.entry(slot.kind.clone()).or_insert(0) += 1;
            }
        }
        println!("实测的 slot 按 kind：{measured_kinds:?}");
        println!("占位的原因（kind，原因 → slot 数）：");
        for ((kind, reason), count) in &durations.placeholder_reasons {
            println!("  {kind:<32} {count:>4}  {}", reason.chars().take(110).collect::<String>());
        }
        println!("step {:.1} ms，暴露的通信（compute 因 wait 空等）{:.1} ms", summary.total_ms, summary.exposed_wait_ms);
        println!("{:<22} {:>10} {:>10} {:>10} {:>8}", "stream", "忙 ms", "实测 ms", "占位 ms", "实测占比");
        for stream in &summary.streams {
            println!("{:<22} {:>10.1} {:>10.1} {:>10.1} {:>7.1}%", stream.name, stream.busy_ms, stream.measured_ms, stream.placeholder_ms,
                100.0 * stream.measured_ms / stream.busy_ms.max(1e-9));
        }

        // Prices of cross-node communication, one line per p2p_inter slot.
        let (inputs, _) = compiled.slot_inputs(&batch);
        let call_slots = compiled.call_slot_indices();
        println!("跨节点通信（p2p_inter，H200 nccl 曲线）：一次调用的计价与手算");
        println!("{:<52} {:>6} {:>12} {:>10} {:>10} {:>10} {:>8}", "调用", "步数", "每步 MB", "每步 ms", "调用 ms", "手算 ms", "误差");
        let mut printed = BTreeSet::new();
        for scheduled in &schedule.calls {
            let call = &recording.calls[scheduled.call_index];
            // Expert all-gather, reduce-scatter and all-to-all of layers 4 and 5 (micro-batch 1), and the all-reduces over replicas, one
            // per message size (dense MLP layers, KDA + MoE, DSA + MoE and head all differ).
            let interesting_layer = call.micro_batch_index.unwrap_or(1) == 1 && matches!(call.layer_index, Some(4) | Some(5));
            if !(interesting_layer || call.name.contains("replica_grad_all_reduce")) {
                continue;
            }
            let Some(slot_indices) = call_slots.get(&scheduled.call_index) else { continue };
            for slot in slot_indices.iter().filter(|slot| compiled.tree().slots[**slot].kind == "p2p_inter") {
                let message_size_bytes = serde_json::to_value(&inputs[*slot]).unwrap()["message_size_bytes"].as_u64().unwrap();
                let description = report::describe_call_name(call);
                // The all-reduce over replicas is recorded outside layers (no layer in its name): dedupe by message size, others by name.
                let first_time = if call.name.contains("replica_grad_all_reduce") {
                    printed.insert(format!("{} {message_size_bytes}", call.name))
                } else {
                    printed.insert(description.clone())
                };
                if !first_time {
                    continue;
                }
                let step_ms = f64::from(durations.slots[*slot].m.time_ms);
                // The call's p2p_inter time = steps × time per step. Steps follow the call name: all-to-all 1, ring all-gather /
                // reduce-scatter eFSDP − 1, all-reduce over replicas 2·(8 − 1).
                let steps = if call.name.starts_with("moe.") {
                    1
                } else if call.name.contains("replica_grad_all_reduce") {
                    14
                } else {
                    expert_fsdp_size - 1
                };
                let priced = f64::from(steps) * step_ms;
                let hand = f64::from(steps) * hand_p2p_inter_ms(message_size_bytes);
                println!("{description:<52} {steps:>6} {:>12.1} {step_ms:>10.3} {priced:>10.2} {hand:>10.2} {:>7.1}%", message_size_bytes as f64 / 1e6,
                    100.0 * (priced - hand) / hand);
                assert_eq!(durations.sources[*slot], trace::DurationSource::Measured, "{description}：p2p_inter 应查到 H200 的实测曲线");
            }
        }
    }
    println!("\n打开方式：https://ui.perfetto.dev → Open trace file（或 chrome://tracing → Load）选上面的 JSON。泳道：layers（层区间）、compute、\
        fsdp_all_gather、fsdp_reduce_scatter；名字前有 \"~ \" 的调用含占位时长；下方两条 counter 是激活和常驻内存（GiB）。");
}
