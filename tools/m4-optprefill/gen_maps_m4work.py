"""Generate MiniMax-M4 semantic location maps from exact manifest location sets.

Usage: python gen_maps.py <variant> <locations.json> <out.json>
locations.json: list of non-communication location names of the deployment.
Rules depend only on the location *name* (never on its shape).
"""
import json, sys

TAG = {"layer_0": "first", "dense_layers": "dense", "moe_layers": "moe"}
DECODE_INDEXER_LEAF = "decode_logits"  # the unfused chain's FP4 logits leaf


def attn_rule(t, leaf, variant):
    r = {
        "in_norm": [f"{t}.input_norm"],
        "post_norm": [f"{t}.post_norm"],
        "qkv_index_proj": [f"{t}.q_proj", f"{t}.kv_proj", f"{t}.index_qk_proj"],
        "q_proj": [f"{t}.q_proj"],
        "owner_proj": [f"{t}.kv_proj", f"{t}.index_qk_proj"],
        "kv_index_proj": [f"{t}.kv_proj", f"{t}.index_qk_proj"],
        "fused_ag": [],
        "fused_rs": [],
        "qk_norm_rope_kv_write": [f"{t}.q_norm", f"{t}.k_norm", f"{t}.kv_cache_append"],
        "indexer.q_quant": [f"{t}.index_q_norm"],
        "indexer.k_compress": [f"{t}.index_pool.prefill", f"{t}.pool_query"],
        "indexer.k_compress_decode": [f"{t}.index_pool.decode"],
        "indexer.k_store": [f"{t}.index_k_norm", f"{t}.index_cache_append"],
        "indexer.logits": [f"{t}.indexer.prefill"],
        "indexer.block_max": [],
        "indexer.block_topk": [],
        "indexer.decode_metadata": [],
        "indexer.decode_logits": [],
        "indexer.decode_block_max": [],
        "indexer.decode_topk": [],
        "indexer.decode_fused": [],
        "attn_decode": [f"{t}.attn.decode"],
        "attn_prefill": [f"{t}.attn.prefill"],
        "o_proj": [f"{t}.o_proj"],
    }
    r[f"indexer.{DECODE_INDEXER_LEAF}"] = [f"{t}.indexer.decode"]
    if variant == "cp":
        # A prefill-only pool compiles no decode leaves; its decode rows are
        # always zero and sit beside their prefill counterparts.
        r["indexer.logits"] = [f"{t}.indexer.prefill", f"{t}.indexer.decode"]
        r["attn_prefill"] = [f"{t}.attn.prefill", f"{t}.attn.decode"]
    return r[leaf]


DRAFT = {
    "fc": ["dspark_context.fc"],
    "hidden_norm": ["dspark_context.hidden_norm"],
    "mask_embedding": [],
    "layers.input_norm": ["dspark_draft.input_norm"],
    "layers.context_kv": ["dspark_context_kv.kv_proj"],
    "layers.context_kv_store": ["dspark_context_kv.k_norm", "dspark_context_kv.kv_cache_append"],
    "layers.qkv_proj": ["dspark_draft.qkv"],
    "layers.qk_norm_rope": ["dspark_draft.q_norm", "dspark_draft.k_norm"],
    "layers.attention": ["dspark_draft.attn"],
    "layers.o_proj": ["dspark_draft.o"],
    "layers.post_norm": ["dspark_draft.post_norm"],
    "layers.gate_up": ["dspark_draft.gate_up"],
    "layers.silu_and_mul": [],
    "layers.down": ["dspark_draft.down"],
    "final_norm": ["dspark_draft.final_norm"],
    "lm_head": ["dspark_draft.lm_head"],
    "markov.markov_w1_gather": ["dspark_markov.markov_embed"],
    "markov.markov_w2": ["dspark_markov.markov_head"],
    "markov.bias_add": [],
    "markov.greedy_argmax": [],
}


def rule(name, variant):
    root, rest = name.split(".", 1)
    group, _, tail = rest.partition(".")
    if group == "prologue":
        return {"embed_lookup": ["embedding"]}[tail]
    if group == "epilogue":
        return {
            "final_norm": ["final_norm"],
            "lm_head": ["lm_head"],
            "batch_sharded_all_to_all": [],
            "batch_sharded_sample": [],
            "batch_sharded_gather": [],
        }[tail]
    if group == "draft":
        return DRAFT[tail]
    if group in TAG:
        sub, _, leaf = tail.partition(".")
        if sub == "attn":
            return attn_rule(TAG[group], leaf, variant)
        if sub == "mlp":
            assert group == "dense_layers", name
            return {
                "gate_up": ["first.gate_up", "dense.gate_up"],
                "down": ["first.down", "dense.down"],
                "silu_and_mul": [],
                "fused_ag": [],
                "fused_rs": [],
            }[leaf]
        if sub == "moe":
            assert group == "moe_layers", name
            # The fused shared expert's work is the routed leaf's (floors.py).
            return {
                "gate": ["moe.router", "moe.router_bias"],
                "mega_moe": [
                    "moe.expert_gate_up",
                    "moe.expert_down",
                    "moe.shared_gate_up",
                    "moe.shared_down",
                ],
            }[leaf]
    raise KeyError(name)


def main():
    variant, locs_path, out_path, mapping_id, arch_types = sys.argv[1:6]
    locs = json.load(open(locs_path))
    doc = {
        "schema_version": 1,
        "mapping_id": mapping_id,
        "arch_types": arch_types.split(","),
        "locations": [{"location": n, "semantics": rule(n, variant)} for n in locs],
    }
    with open(out_path, "w") as f:
        json.dump(doc, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
