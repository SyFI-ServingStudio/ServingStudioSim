"""Amazon-FMR/Ergo (``ErgoForCausalLM``): hybrid SWA-512 / Global-NoPE + non-gated ReLU² MoE.

Verified against ``model/config/ergo_mxfp4.json`` and the live vLLM 8xB200 server log:

- **Attention schedule** (``num_hidden_layers = 64``, ``global_attention_every_n_layers = 4``):
  - 48 local SWA-512 layers (indices ``0..63`` where ``i % 4 != 3``) with **BF16 KV cache**
    (``2.0 B/elem``, ``--kv-cache-dtype-skip-layers sliding_window``).
  - 16 global NoPE layers (indices ``3, 7, ..., 63``) with **FP8 KV cache**
    (``1.0 B/elem`` under quantized serving, ``2.0 B/elem`` if unquantized).
  - All QKV / O projections remain BF16.
- **FFN (non-gated 2-matrix ReLU²: ``up_proj`` + ``down_proj``, NOT 3-matrix SwiGLU)**:
  - Layer 0 (``num_dense_blocks = 1``): dense BF16 ``I = 32768``.
  - Layers 1..63: MoE with ``E = 256, K = 8, I = 4096`` MXFP4 routed experts
    (``0.53125 B/elem``, SM100 FP8xFP4 MegaMoE) + ``I = 8192`` BF16 shared expert.
- **Precision nuances**:
  - ``embed_tokens`` is stored in FP32 (``4.0 B/elem``); ``lm_head`` is BF16 (``2.0 B/elem``).
  - Sandwich norms, residual gate scales, QK norms, router bias, and per-expert output
    RMSNorm scales are stored in FP32 (``4.0 B/elem``).
"""

from __future__ import annotations

from ..attention.gqa import GQA
from ..attention.sliding_window import SlidingWindowGQA
from ..core import LayerStack, Model, NormWeightGroup, dtype_bytes
from ..ffn.dense import DenseNonGated
from ..ffn.moe import MoE
from ..quantization import parse_quantization_config

_FP32_BYTES = 4.0
_FP8_BYTES = 1.0


def build(raw_config: dict) -> Model:
    hidden = int(raw_config["hidden_size"])
    num_layers = int(raw_config["num_hidden_layers"])
    num_qo_heads = int(raw_config["num_attention_heads"])
    num_kv_heads = int(raw_config["num_key_value_heads"])
    head_dim = int(raw_config.get("head_dim") or hidden // num_qo_heads)
    vocab = int(raw_config["vocab_size"])
    master_dtype = raw_config.get("torch_dtype") or raw_config.get("dtype") or "bfloat16"
    master_bytes = dtype_bytes(master_dtype)
    quant = parse_quantization_config(raw_config)

    num_dense = int(raw_config.get("num_dense_blocks", 1))
    global_every = int(raw_config.get("global_attention_every_n_layers", 4))
    swa_window = int(raw_config.get("local_attention_window", 512))

    dense_intermediate = int(
        raw_config.get("first_dense_intermediate_size") or raw_config["intermediate_size"]
    )
    moe_intermediate = int(
        raw_config.get("moe_intermediate_size") or raw_config["intermediate_size"]
    )
    shared_intermediate = int(raw_config.get("shared_intermediate_size", 0))
    num_experts = int(raw_config["num_experts"])
    top_k = int(raw_config["num_experts_per_tok"])
    expert_out_norm = bool(raw_config.get("moe_expert_output_rms_norm", False))
    has_router_bias = (
        raw_config.get("moe_load_balance_strategy") == "deepseek"
        or raw_config.get("moe_routing_method") == "sigmoid_topk"
    )

    # Live server runs `--kv-cache-dtype fp8 --kv-cache-dtype-skip-layers sliding_window`:
    # local SWA-512 layers keep BF16 KV (2.0 B/elem), global NoPE layers use FP8 KV (1.0 B/elem).
    swa_kv_bytes = master_bytes
    global_kv_bytes = _FP8_BYTES if quant is not None else master_bytes

    def _is_global(layer_idx: int) -> bool:
        return global_every > 0 and (layer_idx + 1) % global_every == 0

    swa_dense_layers = tuple(i for i in range(num_dense) if not _is_global(i))
    global_dense_layers = tuple(i for i in range(num_dense) if _is_global(i))
    swa_moe_layers = tuple(i for i in range(num_dense, num_layers) if not _is_global(i))
    global_moe_layers = tuple(i for i in range(num_dense, num_layers) if _is_global(i))

    swa_attn = SlidingWindowGQA(
        hidden=hidden,
        num_qo_heads=num_qo_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        kv_dtype_bytes=swa_kv_bytes,
        window=swa_window,
    )
    global_attn = GQA(
        hidden=hidden,
        num_qo_heads=num_qo_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        kv_dtype_bytes=global_kv_bytes,
    )
    dense_ffn = DenseNonGated(hidden=hidden, intermediate=dense_intermediate)
    moe_ffn = MoE(
        hidden=hidden,
        moe_intermediate=moe_intermediate,
        num_experts=num_experts,
        top_k=top_k,
        shared_intermediate=shared_intermediate,
        gated=False,
    )

    stacks: list[LayerStack] = []
    norm_weights: list[NormWeightGroup] = []

    def _add_stack(
        tag: str,
        layer_indices: tuple[int, ...],
        attn: GQA | SlidingWindowGQA,
        ffn: DenseNonGated | MoE,
        *,
        is_moe: bool,
    ) -> None:
        if not layer_indices:
            return
        count = len(layer_indices)
        stacks.append(LayerStack(attn=attn, ffn=ffn, count=count, tag=tag, layers=layer_indices))
        # Sandwich norms + residual gate scales + QK norms (all FP32).
        norm_weights.extend(
            [
                NormWeightGroup(
                    f"{tag}.attn_pre_norm", hidden, count, dtype_bytes=_FP32_BYTES, stack=tag
                ),
                NormWeightGroup(
                    f"{tag}.attn_post_norm", hidden, count, dtype_bytes=_FP32_BYTES, stack=tag
                ),
                NormWeightGroup(
                    f"{tag}.attn_res_scale", hidden, count, dtype_bytes=_FP32_BYTES, stack=tag
                ),
                NormWeightGroup(
                    f"{tag}.q_norm", head_dim, count, dtype_bytes=_FP32_BYTES, stack=tag
                ),
                NormWeightGroup(
                    f"{tag}.k_norm", head_dim, count, dtype_bytes=_FP32_BYTES, stack=tag
                ),
                NormWeightGroup(
                    f"{tag}.mlp_pre_norm", hidden, count, dtype_bytes=_FP32_BYTES, stack=tag
                ),
                NormWeightGroup(
                    f"{tag}.mlp_post_norm", hidden, count, dtype_bytes=_FP32_BYTES, stack=tag
                ),
                NormWeightGroup(
                    f"{tag}.mlp_res_scale", hidden, count, dtype_bytes=_FP32_BYTES, stack=tag
                ),
            ]
        )
        if is_moe:
            if has_router_bias:
                norm_weights.append(
                    NormWeightGroup(
                        f"{tag}.router_bias",
                        num_experts,
                        count,
                        breakdown="router",
                        dtype_bytes=_FP32_BYTES,
                        stack=tag,
                    )
                )
            if expert_out_norm:
                total_experts = num_experts + (1 if shared_intermediate > 0 else 0)
                active_experts = top_k + (1 if shared_intermediate > 0 else 0)
                norm_weights.append(
                    NormWeightGroup(
                        f"{tag}.moe_expert_output_norm",
                        total_experts * hidden,
                        count,
                        breakdown="norm",
                        dtype_bytes=_FP32_BYTES,
                        activated_elements=active_experts * hidden,
                        stack=tag,
                    )
                )

    _add_stack("swa_dense", swa_dense_layers, swa_attn, dense_ffn, is_moe=False)
    _add_stack("global_dense", global_dense_layers, global_attn, dense_ffn, is_moe=False)
    _add_stack("swa_moe", swa_moe_layers, swa_attn, moe_ffn, is_moe=True)
    _add_stack("global_moe", global_moe_layers, global_attn, moe_ffn, is_moe=True)

    norm_weights.append(
        NormWeightGroup("final_norm", hidden, 1, dtype_bytes=_FP32_BYTES, stack=None)
    )

    return Model(
        name=raw_config["architectures"][0],
        hidden=hidden,
        vocab=vocab,
        weight_dtype_bytes=master_bytes,
        tie_word_embeddings=bool(raw_config.get("tie_word_embeddings", False)),
        layers=stacks,
        norm_weights=norm_weights,
        master_dtype=master_dtype,
        quant=quant,
        embedding_dtype_bytes=_FP32_BYTES,
    )
