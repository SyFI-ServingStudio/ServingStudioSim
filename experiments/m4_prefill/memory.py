"""Per-GPU memory of PP x (DP attention + EP MoE) MiniMax-M4 stages on B300 (288 GB).

Weights follow MinimaxM4ModelCfg::per_gpu_weight_bytes term by term, restricted to the
layers a stage owns (pp.rs Pipeline::new split): attention/indexer, dense FFN, shared
expert and router are replicated on each of the stage's dp GPUs; routed experts (MXFP4,
17/32 B per element) are split EP=dp; embedding sits on stage 0 and the LM head on the
last stage (BF16, not vocab-split). KV = 0.9 * 288 GB - 16 GB workspace - the heaviest
stage GPU's weights (step1 FINAL.md, capacity formula; PP8 gives 36.158799872 GB).
"""
import json
from pathlib import Path

CFG = json.loads((Path(__file__).resolve().parents[2] / "model/config/minimax_m4.json").read_text())
GB = 1e9


def split(pp, layers=CFG["num_hidden_layers"]):
    base, extra = divmod(layers, pp)
    return [base + (1 if i < extra else 0) for i in range(pp)]


def stage_weights(pp, dp):
    x = CFG
    h = x["hidden_size"]
    attn = (x["num_attention_heads"] * (x["head_dim"] + x["v_head_dim"]) + x["head_dim"]
            + (x["index_n_heads"] + 1) * x["index_head_dim"]) * h
    expert = 3 * x["moe_intermediate_size"] * h
    moe = (x["n_routed_experts"] // dp) * expert * 17 // 32 + x["n_shared_experts"] * expert \
        + x["n_routed_experts"] * h * 2
    dense = 3 * x["intermediate_size"] * h
    out, start = [], 0
    for i, n in enumerate(split(pp)):
        nd = max(0, min(start + n, x["first_k_dense_replace"]) - start)
        w = n * attn + nd * dense + (n - nd) * moe
        if i == 0:
            w += x["vocab_size"] * h * 2
        if i == pp - 1:
            w += x["vocab_size"] * h * 2
        out.append(dict(stage=i, layers=n, dense=nd, moe=n - nd, weights_gb=w / GB))
        start += n
    return out


def kv_budget_gb(pp, dp):
    """Per-GPU KV bytes on the tightest stage GPU (GB)."""
    return 288 * .9 - 16 - max(s["weights_gb"] for s in stage_weights(pp, dp))


if __name__ == "__main__":
    for pp, dp in ((8, 1), (4, 1), (4, 2), (2, 4), (1, 8)):
        st = stage_weights(pp, dp)
        print(f"PP{pp}xDP{dp}: " + ", ".join(f"s{s['stage']} {s['layers']}L({s['dense']}d) {s['weights_gb']:.1f}"
                                            for s in st) + f" | KV budget {kv_budget_gb(pp, dp):.3f} GB")
