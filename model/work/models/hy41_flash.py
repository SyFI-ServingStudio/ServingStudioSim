"""Hy4.1-flash (``HYV4FlashForConditionalGeneration``) model.work composition.

Sources: the checkpoint's config and safetensors headers, and SGLang's
``hunyuan_v4_flash.py`` / ``hunyuan_v4_flash_dfly.py``. The text decoder has 42 layers over
four gated residual streams (:mod:`..mixers.ihc`):

- attention (:mod:`..attention.hy41_mla`): 12 pooled-index sparse layers of 32 heads and
  30 sliding-window layers of 64, all gated MLA over a 576-wide latent;
- FFN: layer 0 a dense SwiGLU, the rest a 512-expert top-16 MoE whose experts work on a
  1536-wide latent, beside one shared expert on the full hidden;
- an Engram injection (:mod:`..mixers.engram`) before four layers;
- the DFly draft (:mod:`.dfly`) as a stage, run only when the workload carries it.

Each Engram layer owns a table of its own size, so it is a stack of its own, as is layer
0 (dense, no earlier output to merge). The vision tower is not labelled. Only the routed
experts are NVFP4; the iHC and key-pooling matrices are FP32 and the rest BF16.
"""

from __future__ import annotations

from dataclasses import replace
from fnmatch import fnmatchcase

from ..attention.hy41_mla import Hy41DraftAttention, Hy41IndexPoolAttention, Hy41WindowAttention
from ..core import LayerStack, LearnedWeightGroup, Model, dtype_bytes
from ..ffn.dense import DenseSwiGLU
from ..ffn.moe import MoE
from ..mixers.engram import EngramGatedStreams
from ..mixers.ihc import GatedStreams, GatedStreamsHead
from ..quantization import QuantScheme, parse_quantization_config
from . import dfly

_DSA = "deepseek_sparse_attention"
_TAGS = {_DSA: "dsa", "sliding_attention": "swa"}


def _check(text: dict) -> None:
    layers = text["num_hidden_layers"]
    if (
        len(text["layer_types"]) != layers
        or set(text["layer_types"]) - set(_TAGS)
        or text["layer_types"][0] != _DSA
        or text["mlp_layer_types"] != ["dense"] + ["sparse"] * (layers - 1)
        or min(text["engram_layer_ids"]) < 2
    ):
        raise ValueError("unsupported Hy4.1-flash layer schedule")
    if (
        not text["compressed_indexer_skip_fine_select"]
        or text["compressed_indexer_key_pooling"] != "gated"
        or text["compressed_indexer_group_topk"] * text["compressed_indexer_compress_ratio"]
        != text["index_topk"]
    ):
        raise ValueError("model.work models Hy4.1-flash's one-stage gated IndexPool")
    if not (text["gated_mla"] and text["learnable_sink"] and text["sandwich_norm"]):
        raise ValueError("model.work models Hy4.1-flash's gated MLA with sinks and output norms")
    if text["enable_ihc"] is not True or text["engram_fp8_embedding"]:
        raise ValueError("model.work models Hy4.1-flash's iHC residual and BF16 Engram tables")


def _quant(raw_config: dict, stacks: list[LayerStack]) -> QuantScheme | None:
    """NVFP4 on the routed experts only.

    The checkpoint's ``ignore`` list has inner wildcards (``model.layers.*.self_attn*``),
    which the shared parser leaves to the builder: match it against every module path.
    """
    quant = raw_config.get("quantization_config")
    if quant is None:
        return None
    for stack in stacks:
        owners = [f"model.layers.{layer}" for layer in stack.layers or ()] or ["model"]
        mixer = stack.mixer.matmul_groups() if stack.mixer else []
        for group in (
            *stack.attn.matmul_groups(),
            *stack.ffn.matmul_groups(),
            *stack.extra_matmuls,
            *mixer,
        ):
            for owner in owners:
                path = f"{owner}.{group.module}"
                ignored = any(fnmatchcase(path, pattern) for pattern in quant["ignore"])
                if ignored == group.routed:
                    raise ValueError(f"{path}: model.work expects only routed experts in NVFP4")
    routed_only = {key: value for key, value in quant.items() if key != "ignore"}
    routed_only["routed_experts_only"] = True
    return parse_quantization_config({"quantization_config": routed_only})


def build(raw_config: dict) -> Model:
    text = raw_config["text_config"]
    _check(text)
    hidden, streams = text["hidden_size"], text["hc_mult"]
    master = raw_config["dtype"]

    def mla(prefix: str = "") -> dict:
        """The MLA geometry under a key prefix: ``swa_`` for the window layers' heads."""
        return {
            "hidden": hidden,
            "num_heads": text[f"{prefix}num_attention_heads"],
            "q_lora_rank": text["q_lora_rank"],
            "kv_lora_rank": text["kv_lora_rank"],
            "qk_nope_head_dim": text[f"{prefix}qk_nope_head_dim"],
            "qk_rope_head_dim": text[f"{prefix}qk_rope_head_dim"],
            "v_head_dim": text[f"{prefix}v_head_dim"],
        }

    selection = {
        "pool": text["compressed_indexer_compress_ratio"],
        "groups": text["compressed_indexer_group_topk"],
    }
    attention = {
        _DSA: Hy41IndexPoolAttention(
            **mla(),
            **selection,
            index_n_heads=text["compressed_indexer_num_attention_heads"],
            index_head_dim=text["compressed_indexer_head_dim"],
        ),
        "sliding_attention": Hy41WindowAttention(**mla("swa_"), window=text["sliding_window"]),
    }
    dense = DenseSwiGLU(hidden, text["intermediate_size"])
    moe = MoE(
        hidden=hidden,
        moe_intermediate=text["moe_intermediate_size"],
        num_experts=text["n_routed_experts"],
        top_k=text["num_experts_per_tok"],
        shared_intermediate=text["n_shared_experts"] * text["moe_intermediate_size"],
        routed_hidden=text["routed_expert_hidden_size"],
    )
    mixer = GatedStreams(hidden, streams)
    types = text["layer_types"]
    engram_layers = [layer_id - 1 for layer_id in text["engram_layer_ids"]]

    layers = [
        LayerStack(
            attention[types[0]],
            dense,
            1,
            tag="dsa_dense",
            mixer=replace(mixer, first_layer=True),
            layers=(0,),
        )
    ]
    for layer in engram_layers:
        # One prime-sized vocabulary per n-gram order and head.
        sizes = sum(text["engram_layer_head_vocab_sizes"][str(layer + 1)], [])
        engram = EngramGatedStreams(
            hidden,
            streams,
            heads=len(sizes),
            head_dim=text["engram_n_embed_per_ngram"] // text["engram_n_head_per_ngram"],
            table_rows=sum(sizes),
        )
        tag = f"{_TAGS[types[layer]]}_engram{layer}"
        layers.append(
            LayerStack(attention[types[layer]], moe, 1, tag=tag, mixer=engram, layers=(layer,))
        )
    for kind, tag in _TAGS.items():
        rest = tuple(
            layer
            for layer, layer_kind in enumerate(types)
            if layer_kind == kind and layer and layer not in engram_layers
        )
        layers.append(
            LayerStack(attention[kind], moe, len(rest), tag=tag, mixer=mixer, layers=rest)
        )

    head = GatedStreamsHead(hidden, streams)
    weights = [
        # The FP32 correction bias chooses experts; it is read every token.
        LearnedWeightGroup(
            f"{stack.tag}.router_bias",
            moe.num_experts,
            stack.count,
            "router",
            dtype_bytes=4,
            stack=stack.tag,
        )
        for stack in layers
        if stack.ffn is moe
    ]
    weights += [*head.weight_groups(), LearnedWeightGroup("final_norm", hidden, 1)]
    draft, draft_weights = dfly.stacks(
        raw_config,
        Hy41DraftAttention(
            **mla(), **selection, sink_dtype_bytes=2.0, module_prefix=dfly.MODULE_PREFIX
        ),
    )
    layers += draft
    return Model(
        name=raw_config["architectures"][0],
        hidden=hidden,
        vocab=text["vocab_size"],
        weight_dtype_bytes=dtype_bytes(master),
        tie_word_embeddings=text["tie_word_embeddings"],
        layers=layers,
        norm_weights=[*weights, *draft_weights],
        master_dtype=master,
        quant=_quant(raw_config, layers),
        epilogue=[head],
    )
