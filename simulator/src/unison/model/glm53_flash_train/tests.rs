//! GLM-5.3-Flash 训练模型的结构测试（`structure_only`，不读 profile.db）：录制和编译、每个 kind 的 slot 数、一致性检查、
//! 内存账，以及打印的摘要表；dry-run 列出 profile.db 缺的行（`#[ignore]`）。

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

/// 64 张 B200：稠密网格 (dense_replicate, dense_fsdp, cp) = (8, 1, 8)，专家网格 (expert_fsdp, ep) 由参数给。
fn deployment(expert_fsdp_size: u32, expert_parallel_size: u32, sequence_length: u32) -> Glm53FlashTrainDeployment {
    Glm53FlashTrainDeployment::b200_64_gpus(expert_fsdp_size, expert_parallel_size, sequence_length)
}

fn build_with(expert_fsdp_size: u32, expert_parallel_size: u32, sequence_length: u32, folding: LayerFolding, bridge: &PerfApiBridge)
    -> UnisonGlm53FlashTrainModel {
    build("glm53_train".to_string(), &model_cfg(), &deployment(expert_fsdp_size, expert_parallel_size, sequence_length), folding, bridge)
        .unwrap_or_else(|error| panic!("({expert_fsdp_size}, {expert_parallel_size}) 序列 {sequence_length} 构建失败：{error:?}"))
}

/// 每个 slot 在一次执行里算几次：外层所有 Scale 的乘积。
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

/// 每个 L1 kind 的 (slot 数, 乘上 Scale 后的执行次数)。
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

// ───────────────────────── slot 数 ─────────────────────────
//
// 层的种类（45 层）：attention 是 KDA（K）或 DSA（D，第 3、7、…、43 层，共 11 层）；FFN 是 dense（d，第 0–2 层）或
// MoE（m，第 3–44 层，共 42 层）。KDA 共 34 层。
//
// AllIdentical 折叠（层的调用序列相同就归成一组，一组一份 slot）：
// - forward 第 i 层 = wait 第 i 层的 all-gather + 发出第 i+1 层的 all-gather（稠密，下一层是 MoE 时再加专家；第 44 层发出
//   head 的）+ 算第 i 层，所以按 (本层, 下一层) 分组：{0,1} (Kd, Kd)、{2} (Kd, Dm)、{3,7,…,43} (Dm, Km) 11 层、
//   {4,5,8,9,…,40,41} (Km, Km) 20 层、{6,10,…,42} (Km, Dm) 10 层、{44} (Km, head)。共 6 组。
// - backward 第 i 层 = wait + 发出第 i−1 层的 all-gather + 重算并 backward 第 i 层 + 发出本层的 reduce-scatter（第一版把
//   第 i+1 层的 reduce-scatter 推迟到第 i 层，按 (上一层, 本层, 下一层) 分 9 组；现在本层算完就发出，按 (上一层, 本层)
//   分组）：{0} (无, Kd)、{1,2} (Kd, Kd)、{3} (Kd, Dm)、{4,8,…,40,44} (Dm, Km) 11 层、{5,6,9,10,…,41,42} (Km, Km) 20 层、
//   {7,11,…,43} (Km, Dm) 10 层。共 6 组。
//
// 每层的调用：
// - KDA forward：CP 段末状态 all-gather 1 次。DSA forward：indexer key、latent KV 的 all-gather 共 2 次。
// - MoE forward：dispatch、combine 两次 moe_alltoall；gate_up、down 两次 grouped_gemm。
// - backward 每层先整层重算（forward 的全部调用再来一次），再：KDA 多一次段初始状态梯度的 all-gather 和一次
//   kda_chunk_train_backward；DSA 多一次 latent KV 梯度的 reduce-scatter 和一次 dsa_sparse_mla_train_backward；MoE 多
//   combine / dispatch 的 backward 两次 moe_alltoall、两次 grouped_gemm（dgrad）、两次 grouped_gemm_wgrad。
//
// 跨节点的组改用 p2p_inter 计价之后（两种网格的 eFSDP 组都跨节点；EP16 跨两个节点，EP8 在节点内）：
// - 专家的 all-gather / reduce-scatter 从 all_gather / reduce_scatter 里移到 p2p_inter：一次调用一个 slot，执行次数乘 ring
//   的步数 eFSDP − 1（(4,16) 3 步，(8,8) 7 步）；
// - EP16 的每次 all-to-all 是两个 leaf：p2p_inter（跨节点）+ moe_alltoall（节点内），moe_alltoall 的个数不变，p2p_inter 多一个；
// - 稠密的跨副本 all-reduce（副本组 8 个 rank 跨节点）从 all_reduce 移到 p2p_inter：一次调用 2·(8 − 1) = 14 步。

/// forward，(slot 数, 执行次数)。
const FORWARD: [(&str, u32, u32); 6] = [
    // slot：层外 2 个（embedding、序言第 0 层）+ 每组：{0,1} 2（prefetch 稠密 + 状态）、{2} 2、DSA 组 3（2 + prefetch 稠密）、
    //   (Km,Km) 2、(Km,Dm) 2、{44} 2（状态 + head 的 all-gather）= 2 + 13 = 15（专家的 prefetch 移到 p2p_inter 之前是 19）。
    // 执行：层外 2 + head 1 + prefetch 稠密 44（第 1–44 层）+ KDA 状态 34 + DSA 22 = 103（之前多 prefetch 专家 42，145）。
    ("all_gather", 2 + 2 + 2 + 3 + 2 + 2 + 2, 3 + 44 + 34 + 2 * 11),
    // slot：4 个 MoE 组各 2；执行：42 层各 2。
    ("moe_alltoall", 4 * 2, 42 * 2),
    ("grouped_gemm", 4 * 2, 42 * 2),
    // forward 没有新 kind。
    ("kda_chunk_prefill", 5, 34),
    ("dsa_sparse_mla_attention", 1, 11),
    ("reduce_scatter", 0, 0),
];

/// backward，(slot 数, 执行次数)。
const BACKWARD: [(&str, u32, u32); 8] = [
    // slot：层外 3 个（head 的 all-gather、prefetch 第 44 层的稠密和专家）+ 每组 [all-gather 上一层（上一层是 MoE 时多专家）+
    //   重算的 CP all-gather（K 1、D 2）+ KDA 状态梯度 1]：{0} 0+2、{1,2} 1+2、{3} 1+2、(Dm,Km) 2+2、(Km,Km) 2+2、(Km,Dm) 2+2
    //   = 3 + 20 = 23（第一版 9 组 34）。
    // 执行：层外 3 + 第 i−1 层稠密 44 + 专家 41（第 3–43 层）+ 重算 CP 56（34 + 22）+ KDA 状态梯度 34 = 178（不变）。
    // 专家的 all-gather 移到 p2p_inter 之后：层外少 1（第 44 层的专家），上一层是 MoE 的三组（(Dm,Km)、(Km,Km)、(Km,Dm)）各少 1，
    //   23 − 4 = 19；执行少 42（层外 1 + 第 3–43 层 41），178 − 42 = 136。
    ("all_gather", 2 + 2 + 2 + 2 + 3 + 3 + 3 + 2, 2 + 44 + 56 + 34),
    // slot：层外 2 个（head、embedding）+ 每组 [本层稠密 + DSA 的 KV 梯度 1]：{0} 1、{1,2} 1、{3} 1+1、
    //   (Dm,Km) 1、(Km,Km) 1、(Km,Dm) 1+1 = 2 + 8 = 10（专家的 reduce-scatter 移到 p2p_inter 之前 14，第一版 19）。
    // 执行：层稠密 45 + head 1 + KV 梯度 11 + embedding 1 = 58（之前多层专家 42，100）。
    ("reduce_scatter", 2 + 1 + 1 + 2 + 1 + 1 + 2, 45 + 1 + 11 + 1),
    // slot：4 个 MoE 组（{3}、(Dm,Km)、(Km,Km)、(Km,Dm)）各 4（重算 2 + backward 2）；执行：42 层各 4。
    ("moe_alltoall", 4 * 4, 42 * 4),
    // 重算 2 + dgrad 2（复用 grouped_gemm）。
    ("grouped_gemm", 4 * 4, 42 * 4),
    // 新 kind。gate_up、down 各一次。
    ("grouped_gemm_wgrad", 4 * 2, 42 * 2),
    // 新 kind。KDA 组：{0}、{1,2}、(Dm,Km)、(Km,Km) 共 4 组。
    ("kda_chunk_train_backward", 4, 34),
    // 新 kind。DSA 组：{3}、(Km,Dm)。
    ("dsa_sparse_mla_train_backward", 2, 11),
    // 重算的 forward 也在 backward 程序里。
    ("kda_chunk_prefill", 4, 34),
];

/// optimizer：梯度范数 all-reduce 1 次；跨副本梯度 all-reduce 1 次（跨节点，p2p_inter 的 ring：2·(8 − 1) = 14 步）；l2norm 和
/// Adam 每层一段加 lm_head 一段（46 次），按元素数折成 4 个 slot（Kd 的第 0–2 层、Dm、Km、lm_head 段）。
const OPTIMIZER: [(&str, u32, u32); 4] = [("all_reduce", 1, 1), ("p2p_inter", 1, 14), ("multi_tensor_adam", 4, 46), ("multi_tensor_l2norm", 4, 46)];

/// p2p_inter 的 (slot 数, 执行次数)，执行次数含 ring 的步数。forward、backward 依网格而定：
/// - 专家 all-gather：forward 4 个 slot（下一层是 MoE 的四组 {2}、(Dm,Km)、(Km,Km)、(Km,Dm)），42 次；backward 4 个 slot（层外第 44
///   层 + 上一层是 MoE 的三组），42 次；每次 eFSDP − 1 步；
/// - 专家 reduce-scatter（backward）：4 个 MoE 组 4 个 slot，42 次，每次 eFSDP − 1 步；
/// - EP16 的 all-to-all 跨节点部分：forward 4 个 MoE 组 × 2 = 8 个 slot、84 次；backward × 4（重算 2 + 反向 2）= 16 个 slot、168 次。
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

/// 不折叠时执行次数相同（AdjacentIdentical 只合并相邻的同构层：(Km, Km) 的 4、5 层这种）。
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

// ───────────────────────── 一致性检查 ─────────────────────────

/// 唯一的错误是 DSA indexer 的四个参数没有梯度（indexer 只有 forward，见 dsa.rs）；没有警告（stash 全被 backward 读到）。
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

// ───────────────────────── 内存 ─────────────────────────
//
// 每层的参数元素数（完整，未切分）：
// - KDA（64 头 × 128）：in_proj (3·8192 + 64 + 2·128)·4096 = 24896·4096 = 101,974,016；f_b_proj、g_b_proj 各 8192·128
//   = 1,048,576；o_proj 4096·8192 = 33,554,432。合计 137,625,600。
// - DSA（有梯度的）：fused_qkv_a (1536 + 512)·4096 = 8,388,608；q_b_proj 64·256·1536 = 25,165,824；q_absorb 64·512·256
//   = 8,388,608；v_up 64·256·512 = 8,388,608；o_proj 4096·64·256 = 67,108,864。合计 117,440,512。
// - DSA indexer（没有梯度）：wq_b 32·128·1536 = 6,291,456；wk_weights (128 + 32)·4096 = 655,360；head_weights 32·4096
//   = 131,072；kpool_gate_score 128·4096 = 524,288。合计 7,602,176。
// - dense MLP：3·12288·4096 = 150,994,944。
// - MoE 的稠密部分：router 288·4096 = 1,179,648；共享专家 3·2048·4096 = 25,165,824。合计 26,345,472。
// - MoE 的专家：每个专家 3·2048·4096 = 25,165,824；288 个分到 64 个 rank（ep × expert_fsdp = 64），每 rank 一层
//   288·25,165,824 / 64 = 113,246,208（两种网格相同）。
// - embedding、lm_head 各 154880·4096 = 634,388,480；final norm 4096。合计 1,268,781,056。
const KDA_PARAMETERS: u64 = 137_625_600;
const DSA_TRAINED_PARAMETERS: u64 = 117_440_512;
const DSA_INDEXER_PARAMETERS: u64 = 7_602_176;
const DENSE_MLP_PARAMETERS: u64 = 150_994_944;
const MOE_DENSE_PARAMETERS: u64 = 26_345_472;
const EXPERT_PARAMETERS_PER_RANK_PER_LAYER: u64 = 113_246_208;
const HEAD_PARAMETERS: u64 = 1_268_781_056;

/// 稠密参数在 CP 组（8 个 rank）内切。有梯度的每 rank：
/// (34·137,625,600 + 11·117,440,512 + 3·150,994,944 + 42·26,345,472 + 1,268,781,056) / 8 = 8,799,391,744 / 8 = 1,099,923,968；
/// 加上专家 42·113,246,208 = 4,756,340,736，共 5,856,264,704。indexer 每 rank 11·7,602,176 / 8 = 10,452,992。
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
        // bf16 参数（含 indexer）≈ 10.93 GiB；fp32 梯度缓冲（只有有梯度的）≈ 21.82 GiB；fp32 master + exp_avg + exp_avg_sq ≈ 65.45 GiB。
        assert!(within_one_percent(parameters, (trained + indexer_parameters_per_rank()) * 2), "{context} bf16 参数 {parameters}");
        assert!(within_one_percent(gradients, trained * 4), "{context} fp32 梯度缓冲 {gradients}");
        assert!(within_one_percent(optimizer_states, trained * 3 * 4), "{context} fp32 Adam 状态 {optimizer_states}");
    }
}

// ───────────────────────── 假时长：按 stream 排时间 ─────────────────────────

/// 假时长：每个 L1 kind 一个固定值，见 `unison::trace::placeholder_kind_time_ms`（原来在这里，挪过去给时间线的占位用；加了
/// `p2p_inter` 一步 1 ms）。
fn fake_kind_time_ms(kind: &str) -> f32 {
    crate::unison::trace::placeholder_kind_time_ms(kind)
}

/// FSDP 的通信 slot（参数 all-gather、梯度 reduce-scatter、跨副本 all-reduce）：按名字认，CP 的 all-gather / reduce-scatter
/// 和梯度范数的 all-reduce 在计算 stream 上，不算。
fn is_fsdp_communication(slot_name: &str) -> bool {
    [".dense_all_gather", ".expert_all_gather", "embedding.all_gather", ".dense_reduce_scatter", ".expert_reduce_scatter",
        "embedding.reduce_scatter", "replica_grad_all_reduce"].iter().any(|pattern| slot_name.contains(pattern))
}

/// 每个 slot 的假时长；FSDP 通信乘 communication_scale。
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

/// wgrad 等写出的完整 fp32 梯度（reduce-scatter 之前的临时张量）：(名字, 字节)。
fn full_gradients<'a>(recording: &Recording, live: &'a [(String, u64, bool)]) -> Vec<&'a (String, u64, bool)> {
    let fp32_gradient_names: BTreeSet<&str> = recording.tensors.iter()
        .filter(|value| value.is_gradient && value.dtype == DType::Fp32 && value.view.is_none() && value.shape.iter().all(|extent| matches!(extent, Extent::Fixed(_))))
        .map(|value| value.name.as_str())
        .collect();
    live.iter().filter(|(name, _, _)| fp32_gradient_names.contains(name.as_str())).collect()
}

/// forward 第 5 层（KDA + MoE，下一层也是 KDA + MoE）里按时间的峰值：本层的完整权重（第 4 层发出的 all-gather，到本层
/// reshard 才释放）和第 6 层的完整权重（本层开始时发出）同时活着。每层 bf16：稠密 (137,625,600 + 26,345,472)·2 = 327,942,144
/// 字节，专家 (288 / ep)·25,165,824·2 字节（EP16 905,969,664，EP8 1,811,939,328）。
/// 第一版用按录制顺序的时间线（`report::layer_memory`）测同一件事；现在 prefetch 在 async stream 上，顺序时间线只是近似，
/// 改用 schedule 排出的时间（`report::scheduled_layer_memory`），期望值不变。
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

/// backward 第 5 层里按时间的峰值：本层的完整权重和第 4 层 prefetch 来的完整权重（两份），加上同时活着的完整 fp32 梯度。
/// 假时长下（通信×1）reduce-scatter 比一层的 backward 短，第 6 层的完整梯度在第 5 层的峰值之前就释放了，峰值处只有本层的；
/// 通信慢（×10，一层 MoE 的 reduce-scatter 120 ms，比一层 backward 长）时 reduce-scatter 排队，第 6 层（和更早的层）的完整
/// 梯度与第 5 层的计算同时活着，按时间的峰值高于按录制顺序的时间线（第一版就是按录制顺序排的，没有这部分）。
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

/// train_step 的跨副本 all-reduce：45 层 + head 共 46 次，每次 ring 2·(8 − 1) = 14 步。
const REPLICA_ALL_REDUCE_STEPS: u32 = 46 * 14;

/// train_step：micro_batch_count = 1 和 4 都能编译；各 micro-batch 的同构部分（层、embedding、head）由 AllIdentical 折叠合并，
/// slot 数与 micro_batch_count 无关；执行次数按倍数增长，optimizer 和跨副本 all-reduce 每 step 一次。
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
                // 每 step 一次：optimizer 的两种 kernel 和梯度范数的 all-reduce。
                "multi_tensor_adam" | "multi_tensor_l2norm" | "all_reduce" => *executions,
                // p2p_inter 里的跨副本 all-reduce 每 step 一次（最后一个 micro-batch，45 层各一次 + head 一次，各 14 步），其余
                // （专家的 all-gather / reduce-scatter、EP16 的 all-to-all）每个 micro-batch 一次。
                "p2p_inter" => 4 * (executions - REPLICA_ALL_REDUCE_STEPS) + REPLICA_ALL_REDUCE_STEPS,
                _ => 4 * executions,
            };
            assert_eq!(four_executions, expected, "{context} {kind} 执行次数（1 个 micro-batch {executions} 次）");
        }
        assert_eq!(single_counts["all_reduce"].1, 1, "{context} 只有梯度范数的 all-reduce（跨副本的在 p2p_inter 里）");
        // 一个 micro-batch 的 train_step = forward + backward + optimizer 三个程序（all_reduce 除外：单独的 optimizer 程序把跨副本
        // all-reduce 合成一次）。
        let separate: BTreeMap<String, u32> = [single.forward_program(), single.backward_program(), single.optimizer_program()].iter()
            .flat_map(|compiled| kind_counts(compiled.tree()))
            .fold(BTreeMap::new(), |mut total, (kind, (_, executions))| {
                *total.entry(kind).or_insert(0) += executions;
                total
            });
        for (kind, (_, executions)) in &single_counts {
            // 单独的 optimizer 程序把跨副本 all-reduce 合成一次（14 步），train_step 按层 46 次。
            let expected = if kind == "p2p_inter" { separate[kind] - 14 + REPLICA_ALL_REDUCE_STEPS } else { separate[kind] };
            assert_eq!(*executions, expected, "{context} {kind}：train_step(1) 与三个程序之和");
        }
        println!("{context} train_step slot 数 {}（micro_batch_count 1 和 4 相同）；forward + backward + optimizer 三个程序共 {} 个 slot",
            single.train_step_program().n_slots(),
            single.forward_program().n_slots() + single.backward_program().n_slots() + single.optimizer_program().n_slots());
    }
}

/// 假时长下的 step：总时间、各 stream 的忙时间、暴露的通信（默认 stream 因 wait 空等）。方向性：FSDP 通信的时长加倍，暴露的
/// 通信时间增加，step 时间不减。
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
                // CostTree 的 eval 把 async 调用串行相加：它是排时间的上界。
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

/// 整层重算：每层的 stash 只有层输入 [Tokens, 4, 4096] bf16，每 token 45·4·4096·2 = 1,474,560 字节。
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
    // 288 个专家不能被 EP64 整除。
    println!("{}", invalid(deployment(1, 64, 131072)));
    // 专家网格的 rank 数与稠密网格不同。
    println!("{}", invalid(deployment(2, 16, 131072)));
    // CP3：稠密组 3 个 rank，KDA in_proj 等大多数稠密参数不能平分（专家网格 (3, 8) 的 36 个本地专家能平分）。
    let reason = invalid(Glm53FlashTrainDeployment { context_parallel_size: 3, expert_fsdp_size: 3, sequence_length: 6 * 1024, ..deployment(3, 8, 131072) });
    assert!(reason.contains("FSDP 切分不整除") && reason.contains("不能被 3 个分片整除"), "{reason}");
    println!("{reason}");
}

// ───────────────────────── 摘要 ─────────────────────────

/// 第一版（prefetch 在 parallel 里、按录制顺序的时间线、存 fp32 softmax 的 cross entropy）打印的激活峰值，GiB：
/// ((eFSDP, EP), 序列, forward, backward)。留作对照。
const FIRST_VERSION_PEAKS: [((u32, u32), u32, f64, f64); 4] = [
    ((4, 16), 131072, 36.93, 39.26),
    ((4, 16), 262144, 73.86, 76.19),
    ((8, 8), 131072, 36.93, 40.10),
    ((8, 8), 262144, 73.86, 77.03),
];

/// 2 个专家网格 × 2 个序列长度：常驻、forward / backward 的激活峰值（第一版、按录制顺序的近似、按时间的可靠张量）、train_step
/// 的按时间峰值（假时长，micro_batch_count 1）、stash，以及每层每个 micro-batch 的通信字节（每 rank）。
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

/// 打印这个模型在 profile.db 里缺的行：Python 侧的待办清单。整个程序一起编译时，第一个 Python 侧没注册的 (kind, backend)
/// 就会让 build 报错，所以这里把每个不同的 op（按折叠键去重）单独 build：Python 已注册的进 dry-run 报告（缺多少行），
/// 没注册的单列出来。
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


// ───────────────────────── 时间线：实测 / 占位混合时长 ─────────────────────────

/// 时间线写到哪：`UNISON_TRACE_DIR`，默认 workspace 根的 `tmp/unison-trace/`。
fn trace_directory() -> std::path::PathBuf {
    match std::env::var("UNISON_TRACE_DIR") {
        Ok(directory) => std::path::PathBuf::from(directory),
        Err(_) => Path::new(env!("CARGO_MANIFEST_DIR")).join("../tmp/unison-trace"),
    }
}

/// p2p_inter 的手算：每步 = 小消息的延迟 0.030 ms（profile.db 里 1 KB–64 KB 的行都是 0.030–0.031 ms）+ 字节 / 48.7 GB/s
/// （256 MB 那一行的带宽，400G 网卡）。
fn hand_p2p_inter_ms(message_size_bytes: u64) -> f64 {
    0.030 + message_size_bytes as f64 / 48.7e9 * 1e3
}

/// GLM train_step（131072 序列，micro_batch_count 2）在两档专家网格下的时间线：每个 slot 能从 profile.db 查到就用实测，
/// 否则用占位（`unison::trace`）。写 Chrome trace JSON（Perfetto 打开），打印 step 时间、各 stream 忙时间（实测 / 占位）、暴露的通信，
/// 以及跨节点通信（p2p_inter）的计价与手算的对照。
///
/// p2p_inter 计价与手算（每步 0.030 ms + 字节 / 48.7 GB/s）的对照（2026-11-25，wt-unison 的 profile.db，H200 nccl 曲线；
/// 误差 = (计价 − 手算) / 手算）：
/// - eFSDP 的专家 all-gather，每步 226.5 MB（每层本地专家 bf16 / eFSDP）：插值在 128 MB 与 256 MB 两行之间，−0.4%；
/// - eFSDP 的专家 reduce-scatter，每步 453.0 MB（fp32）：超过 256 MB，按末段斜率线性外推，−0.9%；
/// - EP16 all-to-all 的跨节点段，每次 133.7 MB（16384 token × 0.9965 个远端节点 × 8192 字节）：+0.4%；
/// - head 的跨副本 all-reduce，每步 79.3 MB：+1.6%；每层的跨副本 all-reduce，每步 9.0–18.0 MB：+8% 到 +10%（落在网卡带宽爬升段，
///   16 MB 那行只有 41 GB/s，手算按 48.7 GB/s 偏乐观）。
/// 每次运行把对照表打印出来（误差一列）。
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

        // 跨节点通信的计价：micro-batch 0 第 5 层（KDA + MoE）相关的调用和最后的 head 跨副本 all-reduce，每个 p2p_inter slot 一行。
        let (inputs, _) = compiled.slot_inputs(&batch);
        let call_slots = compiled.call_slot_indices();
        println!("跨节点通信（p2p_inter，H200 nccl 曲线）：一次调用的计价与手算");
        println!("{:<52} {:>6} {:>12} {:>10} {:>10} {:>10} {:>8}", "调用", "步数", "每步 MB", "每步 ms", "调用 ms", "手算 ms", "误差");
        let mut printed = BTreeSet::new();
        for scheduled in &schedule.calls {
            let call = &recording.calls[scheduled.call_index];
            // 第 4、5 层的专家 all-gather、reduce-scatter 和 all-to-all（micro-batch 1），以及跨副本 all-reduce（按消息大小去重：
            // 稠密 MLP 层、KDA + MoE、DSA + MoE、head 各不同）。
            let interesting_layer = call.micro_batch_index.unwrap_or(1) == 1 && matches!(call.layer_index, Some(4) | Some(5));
            if !(interesting_layer || call.name.contains("replica_grad_all_reduce")) {
                continue;
            }
            let Some(slot_indices) = call_slots.get(&scheduled.call_index) else { continue };
            for slot in slot_indices.iter().filter(|slot| compiled.tree().slots[**slot].kind == "p2p_inter") {
                let message_size_bytes = serde_json::to_value(&inputs[*slot]).unwrap()["message_size_bytes"].as_u64().unwrap();
                let description = report::describe_call_name(call);
                // 跨副本 all-reduce 录在层外（名字不带层号），按消息大小去重；其余按名字去重。
                let first_time = if call.name.contains("replica_grad_all_reduce") {
                    printed.insert(format!("{} {message_size_bytes}", call.name))
                } else {
                    printed.insert(description.clone())
                };
                if !first_time {
                    continue;
                }
                let step_ms = f64::from(durations.slots[*slot].m.time_ms);
                // 一次调用里 p2p_inter 的部分 = 步数 × 每步；步数由调用名定：all-to-all 1 步，ring all-gather / reduce-scatter
                // eFSDP − 1 步，跨副本 all-reduce 2·(8 − 1) 步。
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
