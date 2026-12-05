"""Cost-tree weights and target useful FLOPs from cx-ideal price_runs.py / flops.py."""

import json
import numpy as np
from common import RUNTIME

D = ["MoE", "dense GEMM", "attention", "indexer", "draft", "comm", "other", "waiting/idle"]


def category(s):
    n, k = s["name"], s["kind"]
    if ".draft." in n or ".aux_gather." in n:
        return "draft"
    if ".moe_layers.moe." in n:
        return "MoE"
    if ".indexer." in n:
        return "indexer"
    if k == "sparse_shared_kv_mqa_attention":
        return "attention"
    if "gemm" in k:
        return "dense GEMM"
    if (
        any(x in k for x in ("all_reduce", "all_gather", "reduce_scatter"))
        or "batch_sharded_" in n
        and "sample" not in n
    ):
        return "comm"
    return "other"


def weights(sec):
    cats = D
    coeff = np.zeros((len(sec["slots"]), len(cats)))

    def visit(i, w):
        op, v = next(iter(sec["nodes"][i].items()))
        if op == "Leaf":
            coeff[v, cats.index(category(sec["slots"][v]))] += w
            return
        children = range(v["children"]["start"], v["children"]["end"])
        if op == "Scale":
            w *= v["n"]
        elif op in ("Parallel", "Max"):
            assert v["overlap"] == 1
            w /= len(children)
        else:
            assert op == "Sum"
        for j in children:
            visit(j, w)

    visit(0, 1.0)
    return coeff


CFG = json.loads((RUNTIME / "model/config/minimax_m4.json").read_text())
H = CFG["hidden_size"]
F = CFG["moe_intermediate_size"]
L = CFG["num_hidden_layers"]
ND = CFG["first_k_dense_replace"]
NM = L - ND
QH = CFG["num_attention_heads"]
DI = CFG["index_head_dim"]
IH = CFG["index_n_heads"]
HD = CFG["head_dim"]
V = CFG["v_head_dim"]
WINDOW = CFG["sparse_topk_blocks"] * CFG["sparse_block_size"]
NEXP = CFG["n_routed_experts"]
TOP = CFG["num_experts_per_tok"]
VOCAB = CFG["vocab_size"]
QKV = QH * HD + HD + IH * DI + DI
FIELDS = (
    "routed",
    "shared",
    "router",
    "dense_ffn",
    "qkv",
    "o_proj",
    "lm_head",
    "attention",
    "index_logits",
)
BLOCKS = {
    "MoE": ("routed", "shared", "router"),
    "GEMM": ("qkv", "o_proj", "dense_ffn", "lm_head"),
    "attention": ("attention",),
    "indexer": ("index_logits",),
}


def useful(geo, layers=(L, NM, ND, 1)):
    rows, logits, selected, context = geo
    att, moe, dense, head = layers
    return dict(
        zip(
            FIELDS,
            [
                rows * moe * TOP * 6 * H * F,
                rows * moe * CFG["n_shared_experts"] * 6 * H * F,
                rows * moe * 2 * H * NEXP,
                rows * dense * 6 * H * CFG["intermediate_size"],
                rows * att * 2 * H * QKV,
                rows * att * 2 * H * QH * V,
                logits * head * 2 * H * VOCAB,
                selected * att * 2 * QH * (HD + V),
                context / CFG["index_compress_ratio"] * att * 2 * IH * DI,
            ],
        )
    )
