"""Target weight formula from MinimaxM4ModelCfg::per_gpu_weight_bytes at EP8."""
import json
from pathlib import Path
def target_budget(tp):
    x=json.loads((Path(__file__).resolve().parents[3]/"model/config/minimax_m4.json").read_text())
    h=x["hidden_size"]; v=x["vocab_size"]; layers=x["num_hidden_layers"]
    head=x["num_attention_heads"]//tp; exp=3*x["moe_intermediate_size"]*h
    attention=layers*h*(head*(x["head_dim"]+x["v_head_dim"])+x["head_dim"]+(1+x["index_n_heads"])*x["index_head_dim"])
    dense=x["first_k_dense_replace"]*3*(x["intermediate_size"]//tp)*h
    moe=(layers-x["first_k_dense_replace"])*((x["n_routed_experts"]//8)*exp*17//32+x["n_shared_experts"]*exp+x["n_routed_experts"]*h*2)
    weights=(4*(v//tp)*h+attention+dense+moe)/1e9
    return 288*.9-16-weights
if __name__=="__main__":
    for g in (8,4,2,1): print(g,target_budget(g))
