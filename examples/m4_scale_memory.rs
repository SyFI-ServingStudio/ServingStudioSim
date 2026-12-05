use simulator::arch::ergo_vllm_mxfp4_tp_attn_ep_moe_dspark::ErgoDsparkCfg;
use simulator::arch::minimax_m4_ep_moe_dspark::MinimaxM4ModelCfg;
use std::path::Path;

fn main() -> anyhow::Result<()> {
    let target = MinimaxM4ModelCfg::from_json(Path::new("model/config/minimax_m4.json"))?;
    let draft = ErgoDsparkCfg::from_json(Path::new("model/config/minimax_m4_dspark.json"))?;
    println!("tp,ep,target_weight_bytes,draft_weight_bytes");
    for ep in [8, 16, 32, 64] {
        for tp in [1, 4, 8] {
            println!("{tp},{ep},{},{}", target.per_gpu_weight_bytes(tp, ep), draft.per_gpu_weight_bytes(tp));
        }
    }
    Ok(())
}
