"""Dispatch a raw HF ``config.json`` to its min-work builder by ``architectures[0]``.

This is the same key HF/vLLM use to pick a model implementation. The architecture
string is the model's *structure*; the config numbers are *data*, so one builder
covers every checkpoint of a family (e.g. all ``Qwen3MoeForCausalLM`` sizes). An
unregistered architecture is a hard error — that doubles as the "we have not labeled
this model yet" guard, so the analyzer refuses rather than silently mislabels.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

from .core import Model
from .models import (
    deepseek_v41,
    ergo,
    glm52,
    glm53_flash,
    glm54,
    hy41_flash,
    inkling,
    llama3,
    mimo_v2,
    minimax_m4,
    qwen3_6,
    qwen3_6_moe,
    qwen3_moe,
    qwen4_exp,
)

# architecture string -> builder. Add a row when you add a model file.
REGISTRY: dict[str, Callable[[dict], Model]] = {
    "LlamaForCausalLM": llama3.build,
    "MistralForCausalLM": llama3.build,  # also (GQA, dense)
    "Qwen3MoeForCausalLM": qwen3_moe.build,
    "Qwen3_5ForConditionalGeneration": qwen3_6.build,  # Qwen3.5/3.6 hybrid (linear+full)
    "Qwen3_5MoeForConditionalGeneration": qwen3_6_moe.build,
    "GlmMoeDsaForCausalLM": glm52.build,
    # GLM-5.3-Flash: KDA/DSA hybrid over an mHC residual; text decoder only.
    "Glm5NextForConditionalGeneration": glm53_flash.build,
    # GLM-5.4: GLM-5.2's layers with a middle span that runs twice; text decoder only.
    "GlmLoopForConditionalGeneration": glm54.build,
    "DeepseekV41ForCausalLM": deepseek_v41.build,
    # Hy4.1-flash: gated MLA (pooled-index sparse / sliding window) over a gated
    # four-stream residual, Engram, latent MoE, DFly draft as a stage; text decoder only.
    "HYV4FlashForConditionalGeneration": hy41_flash.build,
    # Inkling (Small and large): relative-position SWA/global attention, short
    # convolutions, sink-expert MoE; text decoder only.
    "InklingForConditionalGeneration": inkling.build,
    # MiMo-V2 (Flash): GA/SWA hybrid with asymmetric QK/V heads and SWA sinks, dense
    # layer 0 then MXFP4 MoE; text decoder only.
    "MiMoV2ForCausalLM": mimo_v2.build,
    # MiniMax-M4: MSA2 sparse attention (one shared FP8 K/V vector, FP4 pooled
    # indexer), four dense layers then MoE, dense DSpark proposer as staged stacks.
    "MiniMaxM4ForCausalLM": minimax_m4.build,
    # Qwen3.8-Flash-Next: GDN/QSA hybrid over gated hyper-connections, per-layer
    # n-gram embedding, MoE with a gated shared expert, one MTP layer; text only.
    "Qwen4ExpForConditionalGeneration": qwen4_exp.build,
    # Amazon-FMR/Ergo: 48 SWA-512 (BF16 KV) + 16 Global NoPE (FP8 KV), L0 non-gated
    # ReLU² dense + L1..63 MXFP4 routed & BF16 shared MegaMoE.
    "ErgoForCausalLM": ergo.build,
}


class UnknownArchitecture(KeyError):
    """Raised when a config's architecture has no registered min-work builder."""


def build_model(raw_config: dict) -> Model:
    architectures = raw_config.get("architectures") or []
    if len(architectures) != 1:
        raise ValueError(f"expected exactly one architecture, got {architectures!r}")
    architecture = architectures[0]
    builder = REGISTRY.get(architecture)
    if builder is None:
        raise UnknownArchitecture(
            f"{architecture} has no min-work builder; add one under work/models/ and "
            f"register it in work/registry.py (see skill impl-add-model-work-label)"
        )
    return builder(raw_config)


def load_model(config_path: str | Path) -> Model:
    """Load a HF ``config.json`` and dispatch to its builder."""
    with open(config_path) as handle:
        raw_config = json.load(handle)
    return build_model(raw_config)
