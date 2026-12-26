"""MiniMax-M4 text model, from the released definition (MSA nv_dev E2E_DEFINITIONS.md §1)
and the two configs.

Per target row and layer, projections cost 2h[(H+1)d + (I+1)e + Hv].
For a query with causal length C, the forced current page contains
1+(C-1)%B visible tokens. The other K-1 selected pages are full: attend
min(C,(K-1)B+1+(C-1)%B) keys at 2H(d+v) FLOPs each; the first page is
already among the selected pages. Score floor(C/r) completed index keys at
2Ie each, and pool each arriving key at 4e FLOPs (learned-query dot and
weighted sum). Block max, top-k, RoPE, softmax and normalization are excluded.
A chunk reads at least the first query's selected old vectors (d bytes each)
and all floor(prefix/r) old index vectors (72 B each at e=128, NVFP4). It appends
one shared FP8 KV vector per token and one scaled FP4 key per completed group.
Pending pooling state is excluded as in the config's KV contract. Each Q/K
normalization uses a learned scale shared across heads, an assumption without
a checkpoint. Lookahead shifts the indexer's input, leaving its work unchanged.

Dense SwiGLU costs 6hI, MoE costs 2hE + 6hI(top_k + shared). All E routed
experts count as parameters, only top_k execute. The untied BF16 head costs
2hV per sampled position. BF16 vectors and router, FP8 projection/dense/shared
matrices (MXFP8; scales left out, payload-only minimum), routed weights in the
config's block-scaled FP4 (NVFP4 as released: E4M3 scale per 16).

The separate BF16 DSpark block runs only on staged workloads: five target
hidden vectors feed h*5 -> h, then five layers project context K/V. Each
block_size-row noncausal draft block runs windowed GQA and dense SwiGLU, shares the
target head, and gathers one rank-256 Markov row and projects to V per position.
Stage geometry and weight sharing follow the existing DSpark accountant.
"""

import json
from pathlib import Path

from ..attention.msa2 import MSA2
from ..core import LayerStack, LearnedWeightGroup, Model
from ..ffn.dense import DenseSwiGLU
from ..ffn.moe import MoE
from ..quantization import QuantScheme
from . import dspark

#: Routed-expert FP4 storage -> (compute dtype, scale block): NVFP4 W4A4 with one
#: E4M3 scale per 16 (the released checkpoint).
_EXPERT_GROUP = {"nvfp4": ("fp4", (1, 16))}


def build(raw_config: dict) -> Model:
    c = raw_config
    h = c["hidden_size"]
    attn = MSA2(
        h,
        c["num_attention_heads"],
        c["head_dim"],
        c["v_head_dim"],
        c["index_n_heads"],
        c["index_head_dim"],
        c["index_compress_ratio"],
        c["sparse_block_size"],
        c["sparse_topk_blocks"],
    )
    if c["num_key_value_heads"] != 1 or c["attention_type"] != "msa2":
        raise ValueError("MiniMax-M4 requires shared-vector MSA2")
    dense = DenseSwiGLU(h, c["intermediate_size"])
    moe = MoE(
        h,
        c["moe_intermediate_size"],
        c["n_routed_experts"],
        c["num_experts_per_tok"],
        c["n_shared_experts"] * c["moe_intermediate_size"],
    )
    stop = c["first_k_dense_replace"]
    if not 1 <= stop < c["num_hidden_layers"]:
        raise ValueError("MiniMax-M4 requires initial dense layers followed by MoE layers")
    q = dict(c["quantization_config"])
    routed = q.pop("routed_experts", None)
    if (
        c["kv_cache_dtype"] != "fp8_e4m3"
        or routed not in _EXPERT_GROUP
        or q
        != {
            "attention_projections": "mxfp8",
            "shared_expert": "mxfp8",
            "dense_ffn": "mxfp8",
            "indexer_projections": "mxfp8",
            "index_cache": "nvfp4",
        }
    ):
        raise ValueError("unsupported MiniMax-M4 storage precision")
    stacks = []
    weights = [LearnedWeightGroup("final_norm", h, 1)]
    for tag, layers, ffn in (
        ("first", range(1), dense),
        ("dense", range(1, stop), dense),
        ("moe", range(stop, c["num_hidden_layers"]), moe),
    ):
        if layers:
            stacks.append(LayerStack(attn, ffn, len(layers), tag=tag, layers=tuple(layers)))
            for name in ("input_norm", "post_norm"):
                weights.append(LearnedWeightGroup(f"{tag}.{name}", h, len(layers), stack=tag))
    weights.append(
        LearnedWeightGroup(
            "moe.router_bias",
            moe.num_experts,
            stacks[-1].count,
            "router",
            dtype_bytes=4,
            stack="moe",
        )
    )
    expert_quant = QuantScheme(0.5, *_EXPERT_GROUP[routed], 1, frozenset())
    quant = QuantScheme(
        1,
        "fp8",
        None,
        0,
        frozenset({"mlp.gate", "lm_head", "dspark"}),
        module_schemes=(("mlp.experts", expert_quant),),
    )
    model = Model(
        c["architectures"][0],
        h,
        c["vocab_size"],
        2,
        c["tie_word_embeddings"],
        stacks,
        weights,
        quant=quant,
    )
    config_path = Path(__file__).resolve().parents[2] / "config/minimax_m4_dspark.json"
    draft, norms = dspark.dense_stacks(json.loads(config_path.read_text()), model)
    model.layers.extend(draft)
    model.norm_weights.extend(norms)
    return model
