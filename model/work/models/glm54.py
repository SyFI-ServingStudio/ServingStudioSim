"""GLM-5.4 text model.work composition (``GlmLoopForConditionalGeneration``).

GLM-5.2's decoder layers with a middle span that runs more than once::

    prelude (26) -> loop span (28) x 2 cycles -> coda (24): 78 layers, 106 visits

A visit is one execution of a layer. Stacks name their *visits* (0..105, the engine's
layer slots) in ``LayerStack.layers``. A later cycle uses the matrices, norms and
experts of the first one, so its stack adds no parameters (``param_count=0``). It is
charged their reads again: the span's other 27 layers run in between, and their
non-routed weights alone (about 5 GB) do not fit in any on-chip cache.

Each cycle has a gate ``beta = sigmoid(w . rms(x) + b)`` on the stream that enters it,
and ends with ``x + beta * (y - x)``. The gate's dot product is a learned matmul with
its own weights per cycle (row ``loop_gate.<cycle>``). Its parameter-free
norm, the sigmoid and the blend are elementwise and carry no row.

Precision is the checkpoint's: MXFP8 linears, NVFP4 routed experts, BF16 for what
``modules_to_not_convert`` lists, and FP32 for the router's selection bias. The KV
rows follow the served cache (``nvfp4_ds_mla``), which the checkpoint does not state.

Not labelled: the vision tower, and the MTP layer (checkpoint layer 78), which runs
only with speculative decoding.
"""

from __future__ import annotations

from ..attention.glm52_dsa import Glm52DsaAttention
from ..attention.glm54_loop_dsa import Glm54DsaAttention, Glm54LaterCycleAttention
from ..core import LayerStack, MatmulGroup, Model, NormWeightGroup, dtype_bytes
from ..ffn.dense import DenseSwiGLU
from ..ffn.moe import MoE
from ..quantization import parse_quantization_config


class _Mla(Glm52DsaAttention):
    """GLM-5.2's matrices under this checkpoint's name for the index head weights."""

    def matmul_groups(self) -> list[MatmulGroup]:
        groups = super().matmul_groups()
        for group in groups:
            if group.name == "indexer.weights_proj":
                group.module = "self_attn.indexer.weights_proj"
        return groups


def nvfp4_latent_row_bytes(latent: int, rope: int) -> float:
    """vLLM's ``nvfp4_ds_mla`` row: E2M1 latent, one E4M3 scale per 16 of its values,
    and unscaled E4M3 RoPE values."""
    if latent % 16:
        raise ValueError(f"an NVFP4 latent needs a multiple of 16 values, got {latent}")
    return latent / 2 + latent / 16 + rope


def _visits(config: dict) -> list[tuple[int, int]]:
    """``(layer, cycle)`` of every visit in order; cycle 0 outside the loop."""
    prelude, span = config["loop_prelude_layers"], config["loop_layers"]
    coda, cycles = config["loop_coda_layers"], config["loop_cycles"]
    layers = config["num_hidden_layers"]
    if span < 1 or cycles < 1 or prelude + span + coda != layers:
        raise ValueError(
            f"GLM-5.4 loop {prelude} + {span} x {cycles} + {coda} does not cover {layers} layers"
        )
    loop = range(prelude, prelude + span)
    return [
        *((layer, 0) for layer in range(prelude)),
        *((layer, cycle) for cycle in range(cycles) for layer in loop),
        *((layer, 0) for layer in range(prelude + span, layers)),
    ]


def _visits_by_kind(config: dict) -> dict[str, tuple[int, ...]]:
    layers = config["num_hidden_layers"]
    mlp, indexer = config["mlp_layer_types"], config["indexer_types"]
    if len(mlp) != layers or len(indexer) != layers:
        raise ValueError("GLM-5.4 layer schedules must each match num_hidden_layers")
    if set(mlp) - {"dense", "sparse"} or set(indexer) - {"full", "shared"}:
        raise ValueError(f"unsupported GLM-5.4 layer types {set(mlp) | set(indexer)}")
    kinds: dict[str, list[int]] = {
        "dense_full_index": [],
        "sparse_full_index": [],
        "sparse_index_share": [],
        "sparse_later_cycle": [],
    }
    for visit, (layer, cycle) in enumerate(_visits(config)):
        attention = (
            "later_cycle" if cycle else {"full": "full_index"}.get(indexer[layer], "index_share")
        )
        kind = f"{mlp[layer]}_{attention}"
        if kind not in kinds:
            raise ValueError(f"GLM-5.4 model.work has no {kind} layers, but layer {layer} is one")
        kinds[kind].append(visit)
    return {kind: tuple(visits) for kind, visits in kinds.items() if visits}


def _check_experts_quantized(config: dict, quant: dict) -> None:
    sparse = [layer for layer, kind in enumerate(config["mlp_layer_types"]) if kind == "sparse"]
    if quant.get("moe_quant_algo") and quant.get("moe_nvfp4_layers", sparse) != sparse:
        raise ValueError("moe_nvfp4_layers must be exactly the sparse layers")


def build(raw_config: dict) -> Model:
    config = raw_config["text_config"]
    quant = raw_config.get("quantization_config") or {}
    _check_experts_quantized(config, quant)
    hidden = config["hidden_size"]
    if config["topk_method"] != "noaux_tc":
        raise ValueError(f"unsupported GLM-5.4 router {config['topk_method']!r}")

    def attention(kind: str) -> Glm54DsaAttention:
        mla = _Mla(
            hidden=hidden,
            num_heads=config["num_attention_heads"],
            q_lora_rank=config["q_lora_rank"],
            kv_lora_rank=config["kv_lora_rank"],
            qk_nope_head_dim=config["qk_nope_head_dim"],
            qk_rope_head_dim=config["qk_rope_head_dim"],
            v_head_dim=config["v_head_dim"],
            index_n_heads=config["index_n_heads"],
            index_head_dim=config["index_head_dim"],
            index_topk=config["index_topk"],
            full_index=kind.endswith("full_index"),
        )
        row_bytes = nvfp4_latent_row_bytes(config["kv_lora_rank"], config["qk_rope_head_dim"])
        if kind.endswith("later_cycle"):
            return Glm54LaterCycleAttention(mla, row_bytes, window=config["loop_swa_window"])
        return Glm54DsaAttention(mla, row_bytes)

    dense = DenseSwiGLU(hidden=hidden, intermediate=config["intermediate_size"])
    moe = MoE(
        hidden=hidden,
        moe_intermediate=config["moe_intermediate_size"],
        num_experts=config["n_routed_experts"],
        top_k=config["num_experts_per_tok"],
        shared_intermediate=config["moe_intermediate_size"] * config["n_shared_experts"],
    )
    stacks = [
        LayerStack(
            attn=attention(kind),
            ffn=dense if kind.startswith("dense") else moe,
            count=len(visits),
            tag=kind,
            layers=visits,
            param_count=0 if kind.endswith("later_cycle") else None,
        )
        for kind, visits in _visits_by_kind(config).items()
    ]

    norms: list[NormWeightGroup] = []
    for stack in stacks:

        def vector(
            name: str, elements: int, stack: LayerStack = stack, **fields
        ) -> NormWeightGroup:
            return NormWeightGroup(
                f"{stack.tag}.{name}",
                elements,
                stack.count,
                param_count=stack.param_count,
                stack=stack.tag,
                **fields,
            )

        norms += [
            vector("input_norm", hidden),
            vector("q_a_norm", config["q_lora_rank"]),
            vector("kv_a_norm", config["kv_lora_rank"]),
            vector("post_norm", hidden),
        ]
        if stack.attn.mla.full_index:
            # A LayerNorm: weight and bias.
            norms.append(vector("indexer_k_norm", 2 * config["index_head_dim"]))
        if stack.ffn is moe:
            experts = config["n_routed_experts"]
            norms.append(vector("router_bias", experts, breakdown="router", dtype_bytes=4))
    norms.append(NormWeightGroup("final_norm", hidden, 1))
    cycles = config["loop_cycles"]
    norms.append(NormWeightGroup("loop_gate_bias", cycles, 1, breakdown="loop_gate"))

    return Model(
        name=raw_config["architectures"][0],
        hidden=hidden,
        vocab=config["vocab_size"],
        weight_dtype_bytes=dtype_bytes(config["dtype"]),
        tie_word_embeddings=raw_config["tie_word_embeddings"],
        layers=stacks,
        norm_weights=norms,
        master_dtype=config["dtype"],
        quant=parse_quantization_config(raw_config),
        between_layer_matmuls=[
            MatmulGroup(
                f"loop_gate.{cycle}",
                n=1,
                k=hidden,
                bucket="loop_gate",
                module=f"language_model.loop_damp_gates.{cycle}",
            )
            for cycle in range(cycles)
        ],
    )
