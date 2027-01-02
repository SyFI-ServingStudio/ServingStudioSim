"""Optimality floors — segmented and scope-fused necessary work, per level.

Called by the Rust `optimality` analyzer subject as a subprocess:

    uv run python -m model.work.floors <log_dir>

For unlocked analysis, Rust aggregates each level's workload (reusing the
`workload-conservation` subject's `groups` parser) and pipes it in on **stdin** as::

    {"levels": {"<level_key>": {matmul_tokens, prefill_tokens, decode_passes,
                                prefill_pairs, prefill_cached, decode_kv,
                                prefill_requests, prefill_stateful_requests}, ...}}

where a public level_key is ``cluster`` | ``<pool_tag>`` | ``<pool_tag>/<worker_id>``
(exactly the `levels.rs` level keys). The analyzer may include private
``<pool_tag>/__saturated_worker__/<worker_id>`` rows in the same batched request;
the first path component still selects the model spec. This
script is the *model-aware* half: it never touches the cost_log / parquet. For
each level it loads that pool's model, assembles ONE aggregate ``Workload`` (the
whole run's tokens as a single mega-forward — weights counted once, the loosest
scope-fused floor), and emits the two roofline floors in **GPU·seconds** on stdout::

    {"levels": {"<level_key>": {"necessary": s, "segmented": s}, ...},
     "meta": {...}}

For batch-locked run analysis, Rust instead sends deduplicated iteration shapes,
one array per field (element ``i`` of every array is shape ``i``)::

    {"locked_compositions": {"<worker_key>": {
        "occurrences": [3, ...],
        "totals": {"matmul_tokens": [...], ..., "speculative_geometry": [{...}, ...],
                   "request_geometry": [{...}, ...]},
    }}}

Each fixed-batch roofline is evaluated before occurrence weighting. Dense affine
bases vectorize the common path; every basis is independently checked against one
direct ``model.label`` result, with a per-shape direct fallback on mismatch. Shapes
with ``request_geometry`` split: the basis covers every row but the
geometry-bound attention ones, which are labelled exactly per shape on their own. The
worker response includes ``composition`` counters so Rust can validate the
shape/iteration contract and expose whether any fallback was required.

An independent row that cannot be labeled is returned as ``{"error": ...}``;
other rows in the same batch remain available.

A request ``{"layer_stacks": ["<pool_tag>", ...]}`` asks for no floor but for which
decoder layers the rows of each stack belong to (:func:`layer_stacks`): Rust matches
the calls of a recorded program to location maps by layer number.

**Pipeline parallelism.** Either request may carry ``"pipeline_stages":
{"<pool_tag>/<worker_id>": [start, end], ...}`` — every stage worker of every
pipelined pool and the ``[start, end)`` decoder layers it runs, read by Rust from
the stage manifests. Every stage forwards the same microbatches through its own
layers, so a stage's level is labelled with the *whole* model and then keeps
only the share of each row it owns (:meth:`Model.pipeline_stage_share`): its
layers' part of each stack row, the embedding on the first stage, the output
rows on the last. A stage's scope-fused floor is its share of the whole
iteration's fused floor in the resource that binds that iteration, so per-stage
floors (both of them) add up to the whole-model floor and never to ``pp_size``
times it. A pipelined pool's own level, and ``cluster`` over it, is that sum;
Rust adds it, so neither is labelled here.

A locked request may also carry ``"composition_aliases": {"<worker_key>":
"<sent_key>"}``: a worker whose composition equals one already sent (every PP
stage of one pipeline) is labelled from it in the same pass instead of again.

- **necessary** = the stable wire name for the scope-fused roofline
  ``max(ΣFLOPs/peak, Σbytes/bw)`` (`roofline_ms`).
- **segmented** = ``Σ_seg max(compute, memory)`` (`segmented_lower_bound_ms`).

`num_gpus=1`: the labeler computes the FULL / unsharded ``F_min``, so
``total_work / peak`` is already the ×G GPU·seconds the Rust R5 rung is in.

The attention geometry is passed as pre-summed scalars, so one prefill and one
decode ``mask="full"`` interaction (``pairs() = q·k`` with ``q=1``,
``k=Σpairs``) reproduce the GQA work exactly without a 1.7-billion-element list.
``attention_step_count`` separately preserves the original state-transaction
count required by recurrent linear attention.

A model whose work is not linear in those sums (GLM-5.3's kpool DSA caps every
query at its own top-k) has its simulator log each request; its totals then also
carry ``request_geometry`` (``"prefill:<prefix>:<append>"`` / ``"decode:<kv_len>"``
-> count), which becomes exact causal interactions checked against the scalars.

**Routed experts.** A routed-expert matmul row (``Segment.routed``) is sent with
zero work. Which experts a step reads is the router's choice, and nothing inside
a routed expert call is unnecessary, so Rust takes that work from the
simulator's routed MoE leaves themselves (their R5 contribution in the same
batch mode, kinds declaring ``KernelDoc.routed_experts``) and adds it to both
floors. The row stays in the label so location maps still name it.
"""

from __future__ import annotations

import json
import multiprocessing
import os
import sys
from dataclasses import replace as replace_dataclass
from functools import cache
from pathlib import Path

import numpy as np

from .core import (
    AttnInteraction,
    Workload,
    gpu_mem_bandwidth_gbps,
    gpu_peak_tflops,
)
from .registry import load_model


def _floor_label(model, workload, **kwargs):
    """``model.label(workload)`` with routed-expert rows at zero work: the floors
    take their work from the routed MoE leaves (see the module docstring).

    A deployment whose routed MoE leaf also runs the shared expert (DeepGEMM
    MegaMoE) takes the shared rows' work from that leaf too: its R5 already
    holds the shared expert's FLOPs and weight reads, so keeping the rows here
    would count them twice. :func:`_model_for_spec` marks such models.
    """
    label = model.label(workload, **kwargs)
    fused = getattr(model, _FUSED_SHARED_ROWS, frozenset())
    label.segments = [
        replace_dataclass(segment, flops=0.0, bytes=0.0)
        if segment.routed or segment.name in fused
        else segment
        for segment in label.segments
    ]
    return label


#: Attribute naming the shared-expert rows whose work a model's routed MoE leaf
#: carries (a frozenset on a copy :func:`_with_fused_shared_expert` made).
_FUSED_SHARED_ROWS = "_floor_fused_shared_rows"

#: Arch types whose ``moe_path: mega_moe`` (their default) runs the shared
#: expert inside the routed ``mega_moe`` leaf.
_MEGA_MOE_SHARED_ARCHS = frozenset(
    {
        "minimax_m4_tp_attn_ep_moe_dspark",
        "minimax_m4_dp_attn_ep_moe_dspark",
        "minimax_m4_owner_attn_ep_moe_dspark",
        "minimax_m4_cp_prefill_ep_moe",
        "minimax_m4_pp",
        "glm54_vllm_nvfp4_dp_attn_ep_moe",
        "glm54_vllm_nvfp4_dp_attn_ep_moe_dflash2",
    }
)


def _with_fused_shared_expert(model):
    """``model`` (a copy) whose MoE stacks' shared-expert rows take their work
    from the routed leaf (see :func:`_floor_label`)."""
    from .ffn.moe import MoE

    names = frozenset(
        f"{stack.tag}.{group.name}"
        for stack in model.layers
        if isinstance(stack.ffn, MoE) and stack.ffn.shared_intermediate > 0
        for group in stack.ffn.matmul_groups()
        if group.bucket == "shared_expert"
    )
    copy = replace_dataclass(model)
    setattr(copy, _FUSED_SHARED_ROWS, names)
    return copy


@cache
def _model(config_path: str):
    """Load a model once per config path (levels within a pool share it)."""
    return load_model(config_path)


#: Arch types whose served deployment fixes the attention KV cache at FP8
#: (``--kv-cache-dtype fp8``/``fp8_e4m3``), a serving choice the checkpoint config
#: omits: the MLA latent cache of a DSA arch, the K/V cache of a GQA one.
_FP8_KV_CACHE_ARCHS = frozenset(
    {
        "glm53_flash_vllm_fp8_kda_dsa_moe",
        "glm53_flash_vllm_fp8_pp_kda_dsa_moe",
        "glm53_flash_vllm_fp8_dp_attn_ep_moe",
        "qwen35_vllm_nvfp4_gdn_dense",
        # Qwen3.8-Flash-Next: its arch's `kv_cache_dtype` (default fp8) decides.
        "qwen4_exp_vllm_nvfp4_gdn_qsa_moe_speculative",
    }
)

#: Arch types whose QSA indexer key cache is FP8 by its arch's
#: ``indexer_kv_dtype`` (default fp8), a serving choice the checkpoint omits.
#: The GLM DSA specs already default their index cache to one byte.
_FP8_INDEX_CACHE_ARCHS = frozenset({"qwen4_exp_vllm_nvfp4_gdn_qsa_moe_speculative"})

#: Arch types that run an NVFP4 checkpoint's FP4 path; their model config must
#: declare the matching quantization scheme (``quantization_config``, or
#: ModelOpt's ``hf_quant_config``; :func:`_check_precision`).
_FP4_ARCHS = frozenset(
    {
        "kimi_k31_vllm_nvfp4_tp_attn_ep_moe_dspark",
        "glm52_vllm_nvfp4_dsa_moe",
        "glm52_vllm_nvfp4_dsa_moe_speculative",
        "glm52_sglang_nvfp4_tp_dsa_moe",
        "glm53_vllm_nvfp4_dsa_moe_dflash2",
        "glm53_vllm_nvfp4_dp_attn_ep_moe_dflash2",
        "glm52_vllm_nvfp4_pp_dsa_moe",
        "glm52_vllm_nvfp4_dp_attn_dsa_moe",
        # GLM-5.3-Flash NVFP4; its config's kv_cache_scheme already sets the FP8 cache.
        "glm53_flash_vllm_nvfp4_kda_dsa_moe",
        "glm53_flash_vllm_nvfp4_pp_kda_dsa_moe",
        "glm53_flash_vllm_nvfp4_dp_attn_ep_moe",
        "glm53_flash_vllm_nvfp4_dp_attn_ep_moe_dflash2",
        "glm53_flash_nvfp4_dp_attn_kda_tp_fused_ep_moe_dflash2",
        "hy41_flash_sglang_nvfp4_dfly",
        # Inkling NVFP4 (routed experts only; layer 2's stay BF16).
        "inkling_vllm_nvfp4_rel_attn_moe",
        # Qwen3.8-27B ModelOpt MIXED_PRECISION: NVFP4 MLPs and lm_head, FP8 attention
        # projections; the scheme's headline is its lowest precision, FP4.
        "qwen35_vllm_nvfp4_gdn_dense",
        # Qwen3.8-Flash-Next ModelOpt mix: NVFP4 body experts, FP8-block MTP
        # experts and PLE table, BF16 elsewhere.
        "qwen4_exp_vllm_nvfp4_gdn_qsa_moe_speculative",
    }
)

#: Arch types that run an MXFP4 checkpoint's routed experts as FP8 activations x
#: FP4 weights (``quant_method: mxfp4``, whose compute dtype is fp8); their model
#: config must declare that scheme (:func:`_check_precision`).
_ERGO_TP_ARCHS = frozenset(
    {"ergo_vllm_mxfp4_tp_attn_ep_moe", "ergo_vllm_mxfp4_tp_attn_ep_moe_dspark"}
)
#: Archs that compute in FP8 without the arch's `fp8` flag: Ergo's, and GLM-5.4's
#: MXFP8 linears beside its NVFP4 experts.
_FP8_COMPUTE_ARCHS = _ERGO_TP_ARCHS | {
    "glm54_vllm_nvfp4_dp_attn_ep_moe",
    "glm54_vllm_nvfp4_dp_attn_ep_moe_dflash2",
}

#: Speculative arch types: their cost log carries per-stage request geometry.
_SPECULATIVE_ARCHS = frozenset(
    {
        "deepseek_v41_sglang_dspark",
        "deepseek_v41_vllm_dspark",
        "deepseek_v41_vllm_dp_attn_ep_moe_dspark",
        "glm52_vllm_nvfp4_dsa_moe_speculative",
        "glm53_vllm_nvfp4_dsa_moe_dflash2",
        "glm53_vllm_nvfp4_dp_attn_ep_moe_dflash2",
        "glm54_vllm_nvfp4_dp_attn_ep_moe_dflash2",
        "glm53_flash_vllm_nvfp4_dp_attn_ep_moe_dflash2",
        "glm53_flash_nvfp4_dp_attn_kda_tp_fused_ep_moe_dflash2",
        "hy41_flash_sglang_nvfp4_dfly",
        "kimi_k31_vllm_nvfp4_tp_attn_ep_moe_dspark",
        "ergo_vllm_mxfp4_tp_attn_ep_moe_dspark",
        "minimax_m4_tp_attn_ep_moe_dspark",
        "minimax_m4_dp_attn_ep_moe_dspark",
        "minimax_m4_owner_attn_ep_moe_dspark",
        "qwen4_exp_vllm_nvfp4_gdn_qsa_moe_speculative",
    }
)

#: Each speculative arch's ``draft_tokens`` serde default
#: (``simulator/arch_selector/config.rs``): params.json records the run config as
#: written, so an omitted depth must resolve to what the simulator ran, not another
#: arch's default. An arch that requires the depth has no entry.
_DEFAULT_DRAFT_TOKENS = {
    "deepseek_v41_vllm_dspark": 5,
    "deepseek_v41_vllm_dp_attn_ep_moe_dspark": 5,
    "glm52_vllm_nvfp4_dsa_moe_speculative": 5,
    "glm53_vllm_nvfp4_dsa_moe_dflash2": 7,
    "glm53_vllm_nvfp4_dp_attn_ep_moe_dflash2": 7,
    "glm54_vllm_nvfp4_dp_attn_ep_moe_dflash2": 7,
    "glm53_flash_vllm_nvfp4_dp_attn_ep_moe_dflash2": 7,
    "glm53_flash_nvfp4_dp_attn_kda_tp_fused_ep_moe_dflash2": 7,
    "kimi_k31_vllm_nvfp4_tp_attn_ep_moe_dspark": 7,
    "ergo_vllm_mxfp4_tp_attn_ep_moe_dspark": 8,
    "minimax_m4_tp_attn_ep_moe_dspark": 7,
    "minimax_m4_dp_attn_ep_moe_dspark": 7,
    "minimax_m4_owner_attn_ep_moe_dspark": 7,
    "qwen4_exp_vllm_nvfp4_gdn_qsa_moe_speculative": 3,
}

#: The proposer of a speculative arch that ships as its own checkpoint, by the
#: draft's ``config.json`` under the repo root. The run's params name only the
#: target's config; the draft is fixed by the arch.
_DRAFT_CONFIGS = {
    "glm53_vllm_nvfp4_dsa_moe_dflash2": "model/config/glm53_dflash2.json",
    "glm53_vllm_nvfp4_dp_attn_ep_moe_dflash2": "model/config/glm53_dflash2.json",
    "glm54_vllm_nvfp4_dp_attn_ep_moe_dflash2": "model/config/glm54_dflash2.json",
    "glm53_flash_vllm_nvfp4_dp_attn_ep_moe_dflash2": "model/config/glm53_flash_dflash2.json",
    "glm53_flash_nvfp4_dp_attn_kda_tp_fused_ep_moe_dflash2": "model/config/glm53_flash_dflash2.json",
}
#: Bytes per element of the draft's KV cache where the speculative config sets its
#: dtype (``kv_cache_dtype``); without an entry the draft uses the target's.
_DRAFT_KV_DTYPE_BYTES = {"glm54_vllm_nvfp4_dp_attn_ep_moe_dflash2": 2.0}
_REPO_ROOT = Path(__file__).resolve().parents[2]


def _replace_attention(model, rewrite):
    """``model`` with ``rewrite`` applied to every stack's attention spec.

    A wrapper that carries extra per-layer work beside its attention (Qwen4Exp's
    n-gram embedding layer) exposes the wrapped spec as ``attn``; the rewrite
    reaches it there.
    """
    from dataclasses import replace

    def apply(attn):
        inner = getattr(attn, "attn", None)
        if inner is not None:
            return replace(attn, attn=rewrite(inner))
        return rewrite(attn)

    return replace(model, layers=[replace(stack, attn=apply(stack.attn)) for stack in model.layers])


def _with_fp8_kv_cache(model):
    """Serve every attention spec's persistent KV cache at one byte per element.

    An MLA spec stores its latent in ``mla_cache_dtype_bytes``; a GQA-like spec
    stores K/V in ``kv_dtype_bytes`` and, given an FP8 cache, runs its prefill
    math on FP8 queries and keys (``prefill_compute_dtype``). Recurrent state
    (GDN/KDA) is not KV cache and keeps its own dtype.
    """
    from dataclasses import replace

    def fp8_cache(attn):
        if hasattr(attn, "mla_cache_dtype_bytes"):
            return replace(attn, mla_cache_dtype_bytes=1.0)
        if hasattr(attn, "kv_dtype_bytes"):
            fields = {"kv_dtype_bytes": 1.0}
            if hasattr(attn, "prefill_compute_dtype"):
                fields["prefill_compute_dtype"] = "fp8"
            return replace(attn, **fields)
        return attn

    return _replace_attention(model, fp8_cache)


def _with_fp8_index_cache(model):
    """Serve every sparse-attention spec's indexer key cache at one byte per
    element (``index_cache_dtype_bytes``); specs without one are unchanged."""
    from dataclasses import replace

    def fp8_index(attn):
        if hasattr(attn, "index_cache_dtype_bytes"):
            return replace(attn, index_cache_dtype_bytes=1.0)
        return attn

    return _replace_attention(model, fp8_index)


@cache
def _dflash2_model(
    config_path: str,
    draft_config_path: str,
    sliding_window: int | None,
    kv_dtype_bytes: float | None = None,
    fused_shared: bool = False,
):
    from .models import dflash2

    draft = dflash2.read_config(json.loads(Path(draft_config_path).read_text()))
    if sliding_window is not None and sliding_window != dflash2.draft_sliding_window(draft):
        raise ValueError(
            f"arch draft_sliding_window {sliding_window} disagrees with the draft "
            f"checkpoint's {dflash2.draft_sliding_window(draft)}"
        )
    target = _fused_shared_model(config_path) if fused_shared else _model(config_path)
    if kv_dtype_bytes is None:
        stacks = [stack.attn for stack in target.layers if hasattr(stack.attn, "mla_cache_dtype_bytes")]
        kv_dtype_bytes = stacks[0].mla_cache_dtype_bytes if stacks else target.weight_dtype_bytes
    return dflash2.attach(target, draft, kv_dtype_bytes=kv_dtype_bytes)


@cache
def _fused_shared_model(config_path: str):
    return _with_fused_shared_expert(_model(config_path))


def _model_for_spec(spec: dict):
    arch_type = spec.get("arch_type")
    if arch_type in _DRAFT_CONFIGS:
        return _dflash2_model(
            spec["config"],
            str(_REPO_ROOT / _DRAFT_CONFIGS[arch_type]),
            spec.get("draft_sliding_window"),
            _DRAFT_KV_DTYPE_BYTES.get(arch_type),
            arch_type in _MEGA_MOE_SHARED_ARCHS,
        )
    model = _model(spec["config"])
    if arch_type in _MEGA_MOE_SHARED_ARCHS and (spec.get("moe_path") or "mega_moe") == "mega_moe":
        return _fused_shared_model(spec["config"])
    if (arch_type in _FP8_KV_CACHE_ARCHS and spec.get("kv_cache_dtype", "fp8") == "fp8") or (
        arch_type in _ERGO_TP_ARCHS and spec.get("kv_cache_dtype") == "fp8"
    ):
        model = _with_fp8_kv_cache(model)
    if arch_type in _FP8_INDEX_CACHE_ARCHS and spec.get("indexer_kv_dtype", "fp8") == "fp8":
        model = _with_fp8_index_cache(model)
    if arch_type != "glm52_vllm_nvfp4_dsa_moe_speculative":
        return model
    mode = spec.get("mtp_mode", "index_share")
    if mode not in ("index_share", "full_index"):
        raise ValueError(f"unsupported speculative MTP mode {mode!r}")
    if mode == "full_index":
        from dataclasses import replace

        from .core import NormWeightGroup

        layers = [
            replace(stack, attn=replace(stack.attn, full_index=True))
            if stack.stage == "mtp_recurrent"
            else stack
            for stack in model.layers
        ]
        recurrent = next(stack for stack in layers if stack.stage == "mtp_recurrent")
        model = replace(
            model,
            layers=layers,
            norm_weights=[
                *model.norm_weights,
                NormWeightGroup(
                    "mtp_recurrent.indexer_k_norm",
                    recurrent.attn.index_head_dim,
                    1,
                    stage="mtp_recurrent",
                    param_count=0,
                ),
            ],
        )
    return model


def _runs_speculatively(spec: dict) -> bool:
    """Whether a pool's runs draft and verify.

    A speculative arch run at ``draft_tokens: 0`` (MiniMax-M4's target-only
    decode) executes one row per request through the target alone and logs
    ordinary per-request geometry, so it is labelled as a plain causal LM.
    """
    return spec.get("arch_type") in _SPECULATIVE_ARCHS and spec.get("draft_tokens") != 0


def _validate_speculative_totals(spec: dict, totals: dict) -> None:
    if not _runs_speculatively(spec):
        if totals.get("speculative_geometry"):
            raise ValueError("speculative geometry requires a speculative architecture")
        return
    if not totals.get("speculative_geometry"):
        raise ValueError("speculative floors require per-stage workload geometry")
    for encoded in totals["speculative_geometry"]:
        if json.loads(encoded)["draft_tokens"] != spec["draft_tokens"]:
            raise ValueError("logged draft depth disagrees with params.json")


def _pool_specs(log_dir: Path) -> dict[str, dict]:
    """Map pool_tag -> {config, gpu, dtype} from the run's params.json.

    One group per pool assumed (PD/unified dense today); multi-group EP/HP needs
    the same per-group revisit as the rest of the analyzer.

    ``dtype`` is only the fallback for segments that make no precision claim; the
    real per-segment precisions come from the model config's own quantization
    scheme (``quantization_config``, or ModelOpt's ``hf_quant_config``). The two
    must agree — see :func:`_check_precision`.
    """
    params = json.loads((log_dir / "raw" / "params.json").read_text())
    specs: dict[str, dict] = {}
    for pool_tag, pool in params.get("pools", {}).items():
        group = pool["groups"][0]
        arch = group["arch"]
        arch_type = arch.get("type", "")
        arch_quant_dtype = "fp4" if arch_type in _FP4_ARCHS else None
        if arch_type in _FP8_COMPUTE_ARCHS:
            arch_quant_dtype = "fp8"
        if arch.get("fp8"):
            arch_quant_dtype = "fp8"
        kv_cache_dtype = arch.get("kv_cache_dtype", "fp8")
        if arch_type in _ERGO_TP_ARCHS:
            # Ergo's attention variant determines the target cache precision.
            # Older logs have no selector and keep the builder's mixed cache.
            kv_cache_dtype = "fp8" if arch.get("attention") == "paged_fp8" else "mixed_kv"
        specs[pool_tag] = {
            "arch_type": arch_type,
            "mtp_mode": arch.get("mtp_mode", "index_share"),
            "draft_tokens": arch.get("draft_tokens", _DEFAULT_DRAFT_TOKENS.get(arch_type)),
            "draft_sliding_window": arch.get("draft_sliding_window"),
            "kv_cache_dtype": kv_cache_dtype,
            "indexer_kv_dtype": arch.get("indexer_kv_dtype", "fp8"),
            "moe_path": arch.get("moe_path"),
            "config": arch["model_config"],
            # `gpu` is a group-level field (the arch block carries model/tp/fp8).
            "gpu": group["gpu"],
            "arch_fp8": bool(arch.get("fp8")),
            "arch_quant_dtype": arch_quant_dtype,
            "dtype": "fp8" if arch.get("fp8") else "bf16",
        }
    return specs


def _check_precision(model, spec: dict) -> None:
    """Refuse to label a run whose arch precision contradicts its model config.

    A run served from an FP8 checkpoint but labeled against the BF16 config
    reports weight bytes at 2x the traffic that actually moved — a "minimum"
    larger than the measured value, which silently turns redundancy into a number
    below 1. It is not detectable downstream, so it is rejected here.

    A mixed-precision checkpoint (ModelOpt ``MIXED_PRECISION``) is matched by its
    headline, lowest-precision compute dtype: an FP4 arch serving NVFP4 MLPs beside
    FP8 attention projections declares ``fp4`` and needs no ``fp8`` flag, since the
    config already says which module runs at which precision. An ``fp8`` flag on
    such an arch would claim the whole model is FP8 and is refused.
    """
    config_quant_dtype = model.quant.compute_dtype if model.quant is not None else None
    config_dtypes = (
        "+".join(sorted(model.quant.compute_dtypes)) if model.quant is not None else None
    )
    arch_quant_dtype = spec.get("arch_quant_dtype", "fp8" if spec["arch_fp8"] else None)
    if arch_quant_dtype is not None and config_quant_dtype is None:
        raise ValueError(
            f"arch declares {arch_quant_dtype} but {spec['config']} has no "
            "quantization_config; point `model_config` at the matching quantized checkpoint"
        )
    if config_quant_dtype is not None and arch_quant_dtype is None:
        declaration = (
            "does not set fp8"
            if config_quant_dtype == "fp8"
            else "does not declare a matching quantized path"
        )
        raise ValueError(
            f"{spec['config']} declares a {config_dtypes} quantization_config "
            f"but the arch {declaration}; "
            "the run and the accountant disagree on precision"
        )
    if config_quant_dtype != arch_quant_dtype:
        raise ValueError(
            f"{spec['config']} declares {config_dtypes} quantized compute but the arch "
            f"declares {arch_quant_dtype}; the run and the accountant disagree on precision"
        )


def _spec_for_level(level_key: str, pool_specs: dict[str, dict]) -> dict:
    """Which (config, gpu, dtype) a level computes under.

    ``<pool_tag>`` / ``<pool_tag>/<worker_id>`` take that pool's spec; ``cluster``
    spans every pool, so it requires them to share one model (true for PD single
    -model runs) — otherwise a per-pool-summed cluster floor is needed (deferred).
    """
    if level_key == "cluster":
        distinct = {
            (
                s["config"],
                s["gpu"],
                s["dtype"],
                s.get("arch_type"),
                s.get("mtp_mode"),
                s.get("draft_tokens"),
                s.get("draft_sliding_window"),
                s.get("kv_cache_dtype"),
                s.get("indexer_kv_dtype"),
                s.get("moe_path"),
            )
            for s in pool_specs.values()
        }
        if len(distinct) != 1:
            raise ValueError(f"cluster floor needs one shared model across pools, saw {distinct}")
        spec = next(iter(pool_specs.values()))
    else:
        # Pool level is the bare tag; worker level is "<pool_tag>/<worker_id>".
        pool_tag = level_key.split("/", 1)[0]
        spec = pool_specs[pool_tag]
    return spec


def _aggregate_workload(totals: dict, model=None) -> Workload:
    """Assemble one giant-batch Workload from a level's pre-summed scalars.

    Prefill and decode attention each collapse to a single ``mask="full"``
    interaction carrying the summed pair / cached-KV counts (identity, since
    ``pairs()`` for full = ``q·k`` and we set ``q=1``). Decode reads all context
    keys from cache each step, so cached == pairs == ``decode_kv``; the self-key
    ``+1`` per step is negligible and omitted.
    """
    if totals.get("speculative_geometry"):
        from .speculative import aggregate_workload, proposer_for

        if model is None:
            return aggregate_workload(totals)
        stages = {stack.stage for stack in model.layers if stack.stage is not None}
        if not stages:
            # A work model that leaves its draft unmodeled (its draft locations map
            # to no semantics) labels only the target, which reads no stage.
            return aggregate_workload(totals, None)
        return aggregate_workload(totals, proposer_for(stages))
    matmul_tokens = int(totals["matmul_tokens"])
    sampled = int(totals["decode_passes"]) + int(totals["prefill_requests"])
    attn: list[AttnInteraction] = []
    prefill_pairs = int(totals["prefill_pairs"])
    if totals.get("request_geometry"):
        attn = _request_interactions(totals)
    elif prefill_pairs > 0:
        attn.append(
            AttnInteraction(
                1,
                prefill_pairs,
                int(totals["prefill_cached"]),
                "full",
                phase="prefill",
            )
        )
    decode_kv = int(totals["decode_kv"])
    if decode_kv > 0 and not totals.get("request_geometry"):
        attn.append(AttnInteraction(1, decode_kv, decode_kv, "full", phase="decode"))
    prefill_tokens = int(totals["prefill_tokens"])
    decode_passes = int(totals["decode_passes"])
    prefill_requests = int(totals["prefill_requests"])
    stateful_raw = totals.get("prefill_stateful_requests", 0)
    if (
        isinstance(stateful_raw, bool)
        or not isinstance(stateful_raw, (int, float))
        or not float(stateful_raw).is_integer()
        or stateful_raw < 0
    ):
        raise ValueError("prefill_stateful_requests must be a non-negative exact integer")
    prefill_stateful_requests = int(stateful_raw)
    if prefill_stateful_requests > prefill_requests:
        raise ValueError("prefill_stateful_requests cannot exceed prefill_requests")
    return Workload(
        matmul_tokens=matmul_tokens,
        head_positions=sampled,
        attn=attn,
        attention_step_count=sampled,
        attention_step_count_by_phase={
            "prefill": prefill_requests,
            "decode": decode_passes,
        },
        attention_tokens_by_phase={
            "prefill": prefill_tokens,
            "decode": decode_passes,
        },
        prefill_stateful_requests=prefill_stateful_requests,
    )


def _exact_count(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if not float(value).is_integer() or value <= 0:
        raise ValueError(f"{name} must be a positive exact integer, got {value}")
    return int(value)


_F64_EXACT_INTEGER_LIMIT = float(2**53)


def _request_interactions(totals: dict) -> list[AttnInteraction]:
    """Exact causal interactions from logged per-request geometry.

    A decode ``kv_len`` counts the new token (the simulator's context is ``>= 1``),
    so the query attends ``kv_len`` keys of which ``kv_len - 1`` are cached — the
    same ``Σ kv_len`` pairs the scalar ``decode_kv`` carries. Every scalar the
    geometry determines must agree with it; a partially logged workload is refused.
    """
    interactions: list[AttnInteraction] = []
    decode_passes = decode_kv = 0
    prefill_requests = prefill_pairs = prefill_cached = 0
    # A saturated decode run carries millions of keys, so this loop avoids
    # per-key work it does not need (the error name, a split list).
    for encoded, raw_count in sorted(totals["request_geometry"].items()):
        if type(raw_count) is float and raw_count > 0 and raw_count.is_integer():
            count = int(raw_count)
        else:
            count = _exact_count(raw_count, f"request_geometry[{encoded!r}]")
        kind, _, lengths = encoded.partition(":")
        try:
            if kind == "decode":
                kv_len = int(lengths)
                if kv_len >= 1:
                    interactions.append(
                        AttnInteraction(1, kv_len, kv_len - 1, "causal", "decode", count)
                    )
                    decode_passes += count
                    decode_kv += count * kv_len
                    continue
            elif kind == "prefill":
                prefix_text, _, append_text = lengths.partition(":")
                prefix, append = int(prefix_text), int(append_text)
                if append >= 1:
                    interactions.append(
                        AttnInteraction(append, prefix + append, prefix, "causal", "prefill", count)
                    )
                    prefill_requests += count
                    prefill_pairs += count * (append * prefix + append * (append + 1) // 2)
                    prefill_cached += count * prefix
                    continue
        except ValueError:
            pass
        raise ValueError(f"malformed request_geometry key {encoded!r}")
    derived = {
        "decode_passes": decode_passes,
        "decode_kv": decode_kv,
        "prefill_requests": prefill_requests,
        "prefill_pairs": prefill_pairs,
        "prefill_cached": prefill_cached,
    }
    for name, value in derived.items():
        carried = totals.get(name, 0)
        # The workload scalars travel as f64. Past 2**53 (a replicated saturated
        # worker reaches ~5e18 prefill pairs) they hold only the nearest double, so
        # an exact geometry is compared at that precision; a missing group is still
        # off by far more than one ulp.
        if isinstance(carried, float) and abs(carried) >= _F64_EXACT_INTEGER_LIMIT:
            agrees = float(value) == carried
        else:
            agrees = int(carried) == value
        if not agrees:
            raise ValueError(
                f"request_geometry gives {name}={value} but the workload carries "
                f"{int(totals.get(name, 0))}; per-request geometry must cover every group"
            )
    return interactions


class _PipelineStages:
    """The request's ``pipeline_stages``: which level keys are one PP stage's work."""

    _SATURATED = "__saturated_worker__"

    def __init__(self, raw: dict | None):
        self._layers: dict[str, tuple[int, int]] = {}
        for worker_key, layers in (raw or {}).items():
            start, end = (int(layer) for layer in layers)
            self._layers[worker_key] = (start, end)
        self._pools = {worker_key.split("/", 1)[0] for worker_key in self._layers}
        self._tiled: set[str] = set()

    def layers(self, level_key: str, model) -> tuple[int, int] | None:
        """The decoder layers ``level_key`` runs, or None for a non-stage level."""
        parts = level_key.split("/")
        if parts[0] not in self._pools:
            if level_key == "cluster" and self._pools:
                raise ValueError(
                    "the cluster over a pipelined pool is the sum of its stages' floors"
                )
            return None
        if len(parts) == 1:
            raise ValueError(
                f"pool {parts[0]!r} is pipelined; its floor is the sum of its stages' floors"
            )
        if len(parts) == 3 and parts[1] == self._SATURATED:
            parts = [parts[0], parts[2]]
        worker_key = "/".join(parts)
        if len(parts) != 2 or worker_key not in self._layers:
            raise ValueError(f"{level_key!r} is not a stage of pipelined pool {parts[0]!r}")
        self._check_tiles(parts[0], model)
        return self._layers[worker_key]

    def _check_tiles(self, pool_tag: str, model) -> None:
        """Every layer belongs to exactly one stage of each pipeline replica, or the
        shares would not add up: the pool is ``R`` copies of one tiling."""
        if pool_tag in self._tiled:
            return
        all_ranges = [
            layers
            for worker_key, layers in self._layers.items()
            if worker_key.split("/", 1)[0] == pool_tag
        ]
        ranges = sorted(set(all_ranges))
        if len({all_ranges.count(layers) for layers in ranges}) != 1:
            raise ValueError(
                f"pool {pool_tag!r} stage layer ranges {sorted(all_ranges)} are not whole "
                f"pipeline replicas"
            )
        ends = [0, *(end for _start, end in ranges)]
        if [start for start, _end in ranges] != ends[:-1] or ends[-1] != model.executed_layers:
            raise ValueError(
                f"pool {pool_tag!r} stage layer ranges {ranges} do not tile the model's "
                f"{model.executed_layers} decoder layers"
            )
        self._tiled.add(pool_tag)


class _StageShares:
    """Per-row ownership shares of one pipeline stage, keyed by segment name.

    A row's owner is a property of the model, not of the workload, so a name is
    resolved once from any label that produced it (:meth:`learn`).
    """

    def __init__(self, model, layers: tuple[int, int]):
        self._model = model
        self._layers = layers
        self._share_by_name: dict[str, float] = {}

    def learn(self, segments) -> None:
        for segment in segments:
            if segment.name not in self._share_by_name:
                self._share_by_name[segment.name] = self._model.pipeline_stage_share(
                    segment, self._layers
                )

    def vector(self, names) -> np.ndarray:
        return np.asarray([self._share_by_name[name] for name in names], dtype=np.float64)

    def knows(self, names) -> bool:
        return all(name in self._share_by_name for name in names)


def _stage_views(
    names: tuple[str, ...],
    segment_flops: np.ndarray,
    segment_bytes: np.ndarray,
    dtypes: dict[str, str],
    occurrences: np.ndarray,
    peak,
    bandwidth_gbps: float,
    views: list[_StageShares],
) -> list[tuple[float, float, dict[str, dict]]]:
    """Each stage's ``(fused, segmented, segments)`` of whole-model shapes.

    ``segment_flops`` / ``segment_bytes`` hold one whole-model shape per row. A
    stage keeps ``share x`` every row's work and ``share x`` its roofline. Its
    fused floor follows the resource binding the *whole* shape — the stage's
    compute seconds when the shape is compute-bound, else its memory seconds —
    so the stages' fused floors add up to the whole shape's ``max(compute,
    memory)``. Rows a stage does not own are left out of its segments.
    """
    segment_peaks = np.asarray([peak(dtypes[name]) for name in names], dtype=np.float64)
    compute_seconds = segment_flops / (segment_peaks * 1e12)
    memory_seconds = segment_bytes / (bandwidth_gbps * 1e9)
    segment_necessary = np.maximum(compute_seconds, memory_seconds)
    compute_bound = compute_seconds.sum(axis=1) >= segment_bytes.sum(axis=1) / (
        bandwidth_gbps * 1e9
    )
    aggregate_flops = occurrences @ segment_flops
    aggregate_bytes = occurrences @ segment_bytes
    aggregate_necessary = occurrences @ segment_necessary
    results = []
    for view in views:
        share = view.vector(names)
        fused_rows = np.where(compute_bound, compute_seconds @ share, memory_seconds @ share)
        segments = {
            name: {
                "name": name,
                "flops": float(aggregate_flops[index] * share[index]),
                "bytes": float(aggregate_bytes[index] * share[index]),
                "compute_dtype": dtypes[name],
                "necessary": float(aggregate_necessary[index] * share[index]),
            }
            for index, name in enumerate(names)
            if share[index] > 0.0
        }
        results.append(
            (
                float(occurrences @ fused_rows),
                float(occurrences @ (segment_necessary @ share)),
                segments,
            )
        )
    return results


def _stage_payload(spec: dict, view: _StageShares, segments) -> dict:
    """One stage's floors of one aggregate workload, from its whole-model label."""
    view.learn(segments)
    names = tuple(sorted(segment.name for segment in segments))
    work = {segment.name: segment for segment in segments}
    ((fused, segmented, stage_segments),) = _stage_views(
        names,
        np.asarray([[work[name].flops_total for name in names]], dtype=np.float64),
        np.asarray([[work[name].bytes_total for name in names]], dtype=np.float64),
        {name: work[name].compute_dtype or spec["dtype"] for name in names},
        np.ones(1, dtype=np.float64),
        _peak_resolver(spec),
        gpu_mem_bandwidth_gbps(spec["gpu"]),
        [view],
    )
    return {
        "necessary": fused,
        "segmented": segmented,
        "segments": [stage_segments[name] for name in sorted(stage_segments)],
    }


def _peak_resolver(spec: dict):
    """Memoized dtype -> peak TFLOP/s for this spec's GPU.

    ``spec["dtype"]`` is only the fallback for a segment that makes no precision
    claim; a mixed-precision checkpoint names its own dtype per segment.
    """
    peak_by_dtype: dict[str, float] = {}

    def peak(compute_dtype: str | None) -> float:
        key = compute_dtype or spec["dtype"]
        if key not in peak_by_dtype:
            peak_by_dtype[key] = gpu_peak_tflops(spec["gpu"], key)
        return peak_by_dtype[key]

    return peak


def _segment_dtypes(model, totals: dict, default_dtype: str) -> dict[str, str]:
    """Segment name -> compute dtype. Independent of workload size, but the set of
    segment names is not, so it is resolved for the same totals as the work."""
    label = _floor_label(model, _aggregate_workload(totals, model))
    return {segment.name: segment.compute_dtype or default_dtype for segment in label.segments}


def _label_payload(model, totals: dict, spec: dict, label=None) -> dict:
    """Serialize one workload label, including each semantic's own roofline."""
    peak = _peak_resolver(spec)
    bandwidth_gbps = gpu_mem_bandwidth_gbps(spec["gpu"])
    if label is None:
        label = _floor_label(model, _aggregate_workload(totals, model))
    segment_work = {
        segment.name: (segment.flops_total, segment.bytes_total) for segment in label.segments
    }
    segment_dtypes = {
        segment.name: segment.compute_dtype or spec["dtype"] for segment in label.segments
    }
    return _payload_from_segment_work(segment_work, segment_dtypes, peak, bandwidth_gbps)


def _payload_from_segment_work(
    segment_work: dict[str, tuple[float, float]],
    segment_dtypes: dict[str, str],
    peak,
    bandwidth_gbps: float,
) -> dict:
    segments = []
    total_compute_seconds = 0.0
    total_bytes = 0.0
    for name in sorted(segment_work):
        flops, bytes_ = segment_work[name]
        compute_dtype = segment_dtypes[name]
        compute_seconds = flops / (peak(compute_dtype) * 1e12)
        memory_seconds = bytes_ / (bandwidth_gbps * 1e9)
        segments.append(
            {
                "name": name,
                "flops": flops,
                "bytes": bytes_,
                "compute_dtype": compute_dtype,
                "necessary": max(compute_seconds, memory_seconds),
            }
        )
        # Fusing every segment into one kernel still cannot fuse across precisions,
        # so the fused compute term sums per-segment seconds instead of dividing one
        # global FLOP total by one peak.
        total_compute_seconds += compute_seconds
        total_bytes += bytes_
    memory_seconds = total_bytes / (bandwidth_gbps * 1e9)
    return {
        "necessary": max(total_compute_seconds, memory_seconds),
        "segmented": sum(segment["necessary"] for segment in segments),
        "segments": segments,
    }


_WORKLOAD_FIELDS = (
    "matmul_tokens",
    "prefill_tokens",
    "decode_passes",
    "prefill_pairs",
    "prefill_cached",
    "decode_kv",
    "prefill_requests",
    "prefill_stateful_requests",
)
_LARGE_GEOMETRY_FIELDS = {"prefill_pairs", "prefill_cached", "decode_kv"}
_PREFILL_FIELDS = frozenset(
    {
        "prefill_tokens",
        "prefill_pairs",
        "prefill_cached",
        "prefill_requests",
        "prefill_stateful_requests",
    }
)
_DECODE_FIELDS = frozenset({"decode_passes", "decode_kv"})
_GEOMETRY_PROBE = 1_048_576

#: (past-vocab, prefill present, decode present) — every nonlinearity the affine
#: secant is not allowed to span.
_BasisKey = tuple[bool, bool, bool]


def _mode_presence(totals: dict) -> tuple[bool, bool]:
    """Whether this shape contains prefill / decode at all.

    A workload scalar reaching zero is not the edge of the same linear piece: the
    labeler emits no `*.attn.prefill` segments whatsoever for a pure-decode batch,
    so a secant anchored on a prefill-carrying origin cannot reconstruct one — the
    whole origin's prefill work survives as residue. Presence is part of the basis
    key rather than something the secant is asked to span.
    """
    prefill = int(totals["prefill_pairs"]) > 0 or int(totals["prefill_tokens"]) > 0
    decode = int(totals["decode_passes"]) > 0 or int(totals["decode_kv"]) > 0
    return prefill, decode


def _field_is_present(field_name: str, prefill_present: bool, decode_present: bool) -> bool:
    """Does this workload axis vary within a group carrying these modes?

    An absent mode's axes are pinned at zero for every member, so their deltas are
    always zero and their coefficients are dead. Probing them anyway is not merely
    wasted work: the probe materializes that mode's segments, which then enter the
    basis's segment-name set and make every reconstruction disagree with the direct
    label on `keys()`.
    """
    if field_name in _PREFILL_FIELDS:
        return prefill_present
    if field_name in _DECODE_FIELDS:
        return decode_present
    return True


def _segment_work(model, totals: dict) -> dict[str, tuple[float, float]]:
    label = _floor_label(model, _aggregate_workload(totals, model))
    return {segment.name: (segment.flops_total, segment.bytes_total) for segment in label.segments}


def _labels_geometry_apart(model) -> bool:
    """Can this model's geometry-bound attention rows be labelled on their own?"""
    return any(getattr(stack.attn, "needs_request_geometry", False) for stack in model.layers)


def _scalar_segment_work(model, totals: dict) -> dict[str, tuple[float, float]]:
    """Every row a geometry-carrying shape's work has *except* the geometry-bound
    attention rows, from its scalars alone. Those rows are the only ones that
    refuse a collapsed aggregate, so with them left out it is an ordinary label."""
    scalars = {name: value for name, value in totals.items() if name != "request_geometry"}
    label = _floor_label(model, _aggregate_workload(scalars), geometry_attention=False)
    return {segment.name: (segment.flops_total, segment.bytes_total) for segment in label.segments}


def _geometry_segment_work(model, totals: dict) -> dict[str, tuple[float, float]]:
    """The geometry-bound attention rows of one shape, exact from its geometry."""
    return {
        segment.name: (segment.flops_total, segment.bytes_total)
        for segment in model.geometry_segments(_aggregate_workload(totals))
    }


def _subtract_segment_work(
    left: dict[str, tuple[float, float]], right: dict[str, tuple[float, float]]
) -> dict[str, tuple[float, float]]:
    return {
        name: (
            (left.get(name) or (0.0, 0.0))[0] - (right.get(name) or (0.0, 0.0))[0],
            (left.get(name) or (0.0, 0.0))[1] - (right.get(name) or (0.0, 0.0))[1],
        )
        for name in left.keys() | right.keys()
    }


def _basis_key(model, totals: dict) -> _BasisKey:
    matmul_tokens = int(totals["matmul_tokens"])
    prefill_present, decode_present = _mode_presence(totals)
    return (
        matmul_tokens >= model.vocab,
        prefill_present,
        decode_present,
    )


def _workload_basis(
    model, totals: dict, segment_work=_segment_work
) -> dict[str, dict[str, tuple[float, float]] | dict[str, int]]:
    """Affine semantic-work basis, with nonlinear dimensions pinned in the key.

    Current model specs are affine in the eight compressed workload scalars except
    the embedding-table cap and sparse attention's selected-key cap (routed-expert
    rows carry no work here, see :func:`_floor_label`). Token counts use one basis
    on each side of the vocab cap. The shapes using a basis
    are independently checked below.

    The geometry origin is deliberately NOT zero, and it carries exactly the modes
    the group carries. Two separate cliffs make a zero origin wrong:

    - Saturation. A sparse-attention spec's work is `min(selected_k, pairs)`, so a
      secant anchored at zero geometry crosses the kink and reports a slope of
      `selected_k / probe` where the true slope past the cap is 0 — on GLM-5.2 DSA
      (`index_topk` 2048, probe 1,048,576) that over-stated every attention segment
      by ~3-4x. Anchoring inside the saturated regime keeps the secant in one piece.
    - Mode presence. Probing an absent mode's axes materializes segments the group's
      shapes do not have, so the origin only probes present modes (see
      `_field_is_present`); presence itself is pinned in the basis key.

    Shapes below the saturation cap still simply fail validation and take the exact
    direct path, as before.

    ``segment_work`` labels one point; :func:`_scalar_segment_work` fits the scalar
    part of a geometry-carrying group (see :func:`_validated_basis`).
    """
    prefill_present, decode_present = _mode_presence(totals)
    base_totals = {field_name: 0 for field_name in _WORKLOAD_FIELDS}
    for field_name in _LARGE_GEOMETRY_FIELDS:
        if _field_is_present(field_name, prefill_present, decode_present):
            base_totals[field_name] = _GEOMETRY_PROBE
    matmul_tokens = int(totals["matmul_tokens"])
    if matmul_tokens >= model.vocab:
        base_totals["matmul_tokens"] = model.vocab
    base = segment_work(model, base_totals)
    coefficients = {}
    for field_name in _WORKLOAD_FIELDS:
        if not _field_is_present(field_name, prefill_present, decode_present):
            continue
        probe = _GEOMETRY_PROBE if field_name in _LARGE_GEOMETRY_FIELDS else 1
        probe_totals = dict(base_totals)
        probe_totals[field_name] += probe
        if field_name == "prefill_stateful_requests":
            # Stateful prefill requests are a strict subset of prefill requests.
            # Hold one parent request in both points to isolate this coefficient.
            probe_totals["prefill_requests"] = 1
            reference_totals = dict(base_totals, prefill_requests=1)
            reference = segment_work(model, reference_totals)
        else:
            # Every large geometry field is already present at the probe scale in
            # the origin, so all other coefficients share the base reference.
            reference = base
        delta = _subtract_segment_work(segment_work(model, probe_totals), reference)
        coefficients[field_name] = {
            name: (flops / probe, bytes_ / probe) for name, (flops, bytes_) in delta.items()
        }
    return {"origin": base_totals, "base": base, "coefficients": coefficients}


def _reconstruct_segment_work(basis: dict, totals: dict) -> dict[str, tuple[float, float]]:
    coefficients = basis["coefficients"]
    segment_names = set(basis["base"])
    for coefficient in coefficients.values():
        segment_names.update(coefficient)
    segment_work = {}
    for name in segment_names:
        flops, bytes_ = basis["base"].get(name, (0.0, 0.0))
        for field_name, coefficient in coefficients.items():
            coefficient_flops, coefficient_bytes = coefficient.get(name, (0.0, 0.0))
            field_delta = int(totals.get(field_name, 0)) - basis["origin"][field_name]
            flops += coefficient_flops * field_delta
            bytes_ += coefficient_bytes * field_delta
        segment_work[name] = (flops, bytes_)
    return segment_work


def _segment_work_matches(
    reconstructed: dict[str, tuple[float, float]], direct: dict[str, tuple[float, float]]
) -> bool:
    if reconstructed.keys() != direct.keys():
        return False
    for name, direct_values in direct.items():
        for reconstructed_value, direct_value in zip(
            reconstructed[name], direct_values, strict=True
        ):
            tolerance = max(abs(direct_value), 1.0) * 1e-9
            if abs(reconstructed_value - direct_value) > tolerance:
                return False
    return True


class _ShapeColumns:
    """One worker's deduplicated shapes, as the parallel arrays Rust sends.

    Element `i` of every column is shape `i`. The vectorized paths read `counts`,
    one int64 array per workload field; the per-shape paths call `totals(row)`,
    which rebuilds exactly the row object the wire used to carry, so `model.label`
    sees the same values either way. A 2000 s PD run sends 1.6M shapes; a Python
    dict per shape spent more time in bookkeeping than the labeler spent on math.
    """

    def __init__(self, composition: dict):
        self.occurrences = np.asarray(composition["occurrences"], dtype=np.int64)
        self._columns = composition["totals"]
        size = len(self.occurrences)
        for field_name, column in self._columns.items():
            if len(column) != size:
                raise ValueError(
                    f"column {field_name!r} has {len(column)} rows, occurrences has {size}"
                )
        # Older analyzer payloads predate optional workload axes such as
        # `prefill_stateful_requests`; their wire default is zero.
        self.counts = {
            field_name: (
                np.asarray(self._columns[field_name]).astype(np.int64)
                if field_name in self._columns
                else np.zeros(size, dtype=np.int64)
            )
            for field_name in _WORKLOAD_FIELDS
        }

    def __len__(self) -> int:
        return len(self.occurrences)

    def totals(self, row: int) -> dict:
        return {field_name: column[row] for field_name, column in self._columns.items()}

    def carries_speculative_geometry(self) -> bool:
        return any(self._columns.get("speculative_geometry", ()))

    def all_carry_request_geometry(self, rows: np.ndarray) -> bool:
        column = self._columns.get("request_geometry")
        return column is not None and all(column[int(row)] for row in rows)


def _validation_rows(shapes: _ShapeColumns, rows: np.ndarray) -> list[int]:
    """The group members a basis must reproduce exactly to be accepted.

    The first member, plus the argmin and argmax of every workload field. A basis
    is a secant fitted inside one linear piece, so a piece boundary crossed by
    this group shows up at a field extreme — checking the corners is what makes
    accepting the basis for the interior defensible. Any member may still be
    checked cheaply later; the corners are the ones that must be.
    """
    selected = {int(rows[0]): None}
    for field_name in _WORKLOAD_FIELDS:
        axis = shapes.counts[field_name][rows]
        for extreme in (np.argmin(axis), np.argmax(axis)):
            selected.setdefault(int(rows[extreme]), None)
    return list(selected)


#: Below this many members, fitting a basis costs more labels than it saves.
#: Building one is 1 base + up to 8 probes + up to 17 validation shapes (~26
#: `model.label` calls) to then evaluate the group as array math; the direct path
#: is exactly one call per shape. Routed models pin `matmul_tokens` in the basis
#: key, so prefill groups are near-singletons — on the 8h GLM-5.2 run, 7,441
#: prefill shapes spread over ~2,400 groups and paid for a basis apiece.
_MIN_BASIS_GROUP = 24


def _validated_basis(
    model,
    shapes: _ShapeColumns,
    rows: np.ndarray,
    basis_cache: dict[_BasisKey, dict | None],
    default_dtype: str,
) -> dict | None:
    """Build and independently validate one basis before any batch reduction.

    Per-request geometry exists because some attention rows are not affine in the
    scalars. When every such row comes from a spec that `needs_request_geometry`,
    the group is *split*: the basis spans the scalar part (every other row), and
    each shape's geometry-bound rows are labelled exactly on their own
    (:func:`_geometry_columns`) — a small fraction of a whole label. The split is
    validated like any basis, against whole direct labels at the group's corners.
    Speculative geometry, and geometry on a model that cannot label it apart, is
    still reduced one shape at a time.
    """
    totals = shapes.totals(int(rows[0]))
    basis_key = _basis_key(model, totals)
    split = bool(totals.get("request_geometry"))
    if (
        totals.get("speculative_geometry")
        or (
            split
            and not (_labels_geometry_apart(model) and shapes.all_carry_request_geometry(rows))
        )
        or len(rows) < _MIN_BASIS_GROUP
    ):
        # Counted with the validation failures: both mean "this group was reduced
        # one shape at a time".
        basis_cache[basis_key] = None
    if basis_key not in basis_cache:
        scalar_work = _scalar_segment_work if split else _segment_work
        candidate = _workload_basis(model, totals, scalar_work)
        candidate["split"] = split

        def reconstructed(row_totals: dict) -> dict[str, tuple[float, float]] | None:
            work = _reconstruct_segment_work(candidate, row_totals)
            if not split:
                return work
            geometry = _geometry_segment_work(model, row_totals)
            return None if work.keys() & geometry.keys() else work | geometry

        matches = all(
            (work := reconstructed(shapes.totals(row))) is not None
            and _segment_work_matches(work, _segment_work(model, shapes.totals(row)))
            for row in _validation_rows(shapes, rows)
        )
        if matches:
            # Validation just proved the basis spans exactly the direct label's
            # segment names, so one label at these totals resolves every dtype.
            candidate["dtypes"] = _segment_dtypes(model, totals, default_dtype)
            candidate["geometry_names"] = (
                frozenset(_geometry_segment_work(model, totals)) if split else frozenset()
            )
            basis_cache[basis_key] = candidate
        else:
            basis_cache[basis_key] = None
    return basis_cache[basis_key]


def _geometry_columns(
    model, shapes: _ShapeColumns, rows: np.ndarray, expected: frozenset[str]
) -> tuple[tuple[str, ...], np.ndarray, np.ndarray] | None:
    """Each row's geometry-bound rows as (names, flops[row, name], bytes[row, name]).

    None when a row's segment names differ from the validated ones (`expected`):
    their dtypes were never resolved, so the group is reduced directly instead.
    """
    names = tuple(sorted(expected))

    def geometry_work(chunk: np.ndarray) -> np.ndarray | None:
        """``[flops or bytes, row, name]`` of the chunk's rows."""
        work = np.empty((2, len(chunk), len(names)), dtype=np.float64)
        workloads = [_aggregate_workload(shapes.totals(int(row))) for row in chunk]
        for index, segments in enumerate(model.geometry_segments_batch(workloads)):
            row_work = {
                segment.name: (segment.flops_total, segment.bytes_total) for segment in segments
            }
            if row_work.keys() != expected:
                return None
            for column, name in enumerate(names):
                work[:, index, column] = row_work[name]
        return work

    chunks = [
        rows[at : at + _GEOMETRY_CHUNK_ROWS] for at in range(0, len(rows), _GEOMETRY_CHUNK_ROWS)
    ]
    parts = list(_map_forked(geometry_work, chunks))
    if any(part is None for part in parts):
        return None
    flops, bytes_ = np.concatenate(parts, axis=1)
    return names, flops, bytes_


def _reduce_affine_group(
    basis: dict,
    shapes: _ShapeColumns,
    rows: np.ndarray,
    peak,
    bandwidth_gbps: float,
    geometry: tuple[tuple[str, ...], np.ndarray, np.ndarray] | None = None,
) -> tuple[float, float, dict[str, dict]]:
    """Evaluate all shapes sharing one basis as dense array operations.

    ``geometry`` carries a split basis's exact per-row geometry-bound rows
    (:func:`_geometry_columns`); they join the reconstructed rows before any
    roofline, since the fused floor maxes over a whole iteration's work.
    """
    coefficients = basis["coefficients"]
    field_names = tuple(coefficients)
    segment_names = set(basis["base"])
    for coefficient in coefficients.values():
        segment_names.update(coefficient)
    segment_names = tuple(sorted(segment_names))

    base_flops = np.asarray(
        [basis["base"].get(name, (0.0, 0.0))[0] for name in segment_names], dtype=np.float64
    )
    base_bytes = np.asarray(
        [basis["base"].get(name, (0.0, 0.0))[1] for name in segment_names], dtype=np.float64
    )
    coefficient_flops = np.asarray(
        [
            [coefficients[field_name].get(name, (0.0, 0.0))[0] for name in segment_names]
            for field_name in field_names
        ],
        dtype=np.float64,
    )
    coefficient_bytes = np.asarray(
        [
            [coefficients[field_name].get(name, (0.0, 0.0))[1] for name in segment_names]
            for field_name in field_names
        ],
        dtype=np.float64,
    )
    workload_deltas = np.empty((len(rows), len(field_names)), dtype=np.float64)
    for column_index, field_name in enumerate(field_names):
        workload_deltas[:, column_index] = (
            shapes.counts[field_name][rows] - basis["origin"][field_name]
        )
    occurrences = shapes.occurrences[rows].astype(np.float64)

    segment_flops = workload_deltas @ coefficient_flops + base_flops
    segment_bytes = workload_deltas @ coefficient_bytes + base_bytes
    if geometry is not None:
        geometry_names, geometry_flops, geometry_bytes = geometry
        segment_names = segment_names + geometry_names
        segment_flops = np.hstack((segment_flops, geometry_flops))
        segment_bytes = np.hstack((segment_bytes, geometry_bytes))
    # One peak per segment: a mixed-precision checkpoint runs some rows on the FP8
    # tensor cores and others (router, sparse MLA) at the master dtype.
    segment_peaks = np.asarray(
        [peak(basis["dtypes"][name]) for name in segment_names], dtype=np.float64
    )
    compute_seconds = segment_flops / (segment_peaks * 1e12)
    memory_seconds = segment_bytes / (bandwidth_gbps * 1e9)
    segment_necessary = np.maximum(compute_seconds, memory_seconds)

    fused_seconds = float(
        occurrences
        @ np.maximum(
            compute_seconds.sum(axis=1),
            segment_bytes.sum(axis=1) / (bandwidth_gbps * 1e9),
        )
    )
    segmented_seconds = float(occurrences @ segment_necessary.sum(axis=1))
    aggregate_flops = occurrences @ segment_flops
    aggregate_bytes = occurrences @ segment_bytes
    aggregate_necessary = occurrences @ segment_necessary
    segments = {
        name: {
            "name": name,
            "flops": float(aggregate_flops[index]),
            "bytes": float(aggregate_bytes[index]),
            "compute_dtype": basis["dtypes"][name],
            "necessary": float(aggregate_necessary[index]),
        }
        for index, name in enumerate(segment_names)
    }
    return fused_seconds, segmented_seconds, segments


def _affine_group_stage_views(
    model,
    basis: dict,
    shapes: _ShapeColumns,
    rows: np.ndarray,
    peak,
    bandwidth_gbps: float,
    geometry: tuple[tuple[str, ...], np.ndarray, np.ndarray] | None,
    views: list[_StageShares],
) -> list[tuple[float, float, dict[str, dict]]]:
    """:func:`_reduce_affine_group` for pipeline stages: the same whole-model
    reconstruction, reduced once per stage by :func:`_stage_views`."""
    coefficients = basis["coefficients"]
    field_names = tuple(coefficients)
    segment_names = set(basis["base"])
    for coefficient in coefficients.values():
        segment_names.update(coefficient)
    segment_names = tuple(sorted(segment_names))
    base = basis["base"]
    base_flops = np.asarray([base.get(name, (0.0, 0.0))[0] for name in segment_names])
    base_bytes = np.asarray([base.get(name, (0.0, 0.0))[1] for name in segment_names])
    coefficient_flops = np.asarray(
        [
            [coefficients[field_name].get(name, (0.0, 0.0))[0] for name in segment_names]
            for field_name in field_names
        ],
        dtype=np.float64,
    ).reshape(len(field_names), len(segment_names))
    coefficient_bytes = np.asarray(
        [
            [coefficients[field_name].get(name, (0.0, 0.0))[1] for name in segment_names]
            for field_name in field_names
        ],
        dtype=np.float64,
    ).reshape(len(field_names), len(segment_names))
    workload_deltas = np.empty((len(rows), len(field_names)), dtype=np.float64)
    for column_index, field_name in enumerate(field_names):
        workload_deltas[:, column_index] = (
            shapes.counts[field_name][rows] - basis["origin"][field_name]
        )
    segment_flops = workload_deltas @ coefficient_flops + base_flops
    segment_bytes = workload_deltas @ coefficient_bytes + base_bytes
    if geometry is not None:
        geometry_names, geometry_flops, geometry_bytes = geometry
        segment_names = segment_names + geometry_names
        segment_flops = np.hstack((segment_flops, geometry_flops))
        segment_bytes = np.hstack((segment_bytes, geometry_bytes))
    _learn_stage_rows(model, shapes, rows, segment_names, views)
    return _stage_views(
        segment_names,
        segment_flops,
        segment_bytes,
        basis["dtypes"],
        shapes.occurrences[rows].astype(np.float64),
        peak,
        bandwidth_gbps,
        views,
    )


def _learn_stage_rows(model, shapes: _ShapeColumns, rows: np.ndarray, names, views) -> None:
    """Resolve the owners of a group's segment names, labelling one member if a
    name is new. A validated basis spans exactly its members' direct-label names."""
    if all(view.knows(names) for view in views):
        return
    segments = _floor_label(model, _aggregate_workload(shapes.totals(int(rows[0])), model)).segments
    for view in views:
        view.learn(segments)


def _direct_group_stage_views(
    model,
    shapes: _ShapeColumns,
    rows: np.ndarray,
    spec: dict,
    peak,
    bandwidth_gbps: float,
    views: list[_StageShares],
) -> list[tuple[float, float, dict[str, dict]]]:
    """:func:`_reduce_direct_group` for pipeline stages: each member labelled once
    with the whole model, then reduced once per stage by :func:`_stage_views`."""
    default_dtype = spec["dtype"]
    works = []
    dtypes: dict[str, str] = {}
    for row in rows:
        segments = _floor_label(model, _aggregate_workload(shapes.totals(int(row)), model)).segments
        for view in views:
            view.learn(segments)
        for segment in segments:
            dtype = segment.compute_dtype or default_dtype
            if dtypes.setdefault(segment.name, dtype) != dtype:
                raise ValueError(
                    f"segment {segment.name!r} reported both {dtypes[segment.name]!r} "
                    f"and {dtype!r} as its compute dtype"
                )
        works.append({segment.name: segment for segment in segments})
    names = tuple(sorted(dtypes))
    index = {name: column for column, name in enumerate(names)}
    segment_flops = np.zeros((len(rows), len(names)), dtype=np.float64)
    segment_bytes = np.zeros((len(rows), len(names)), dtype=np.float64)
    for row_index, work in enumerate(works):
        for name, segment in work.items():
            segment_flops[row_index, index[name]] = segment.flops_total
            segment_bytes[row_index, index[name]] = segment.bytes_total
    return _stage_views(
        names,
        segment_flops,
        segment_bytes,
        dtypes,
        shapes.occurrences[rows].astype(np.float64),
        peak,
        bandwidth_gbps,
        views,
    )


#: Processes that label one group's shapes, unless :data:`_PROCESSES_VARIABLE` says
#: otherwise. An analysis runs two labelers at once, and a sweep many analyses, so
#: this stays far below the host's cores.
_LABEL_PROCESSES = 8
_PROCESSES_VARIABLE = "MODEL_WORK_PROCESSES"
#: Shapes one process takes at a time. A group that fits in one chunk is labelled in this process.
_LABEL_CHUNK_ROWS = 256
#: Larger for rows a model evaluates as arrays (`geometry_segments_batch`).
_GEOMETRY_CHUNK_ROWS = 1024


def _label_process_count(chunk_count: int) -> int:
    requested = int(os.environ.get(_PROCESSES_VARIABLE, _LABEL_PROCESSES))
    return max(1, min(requested, os.cpu_count() or 1, chunk_count))


def _reduce_direct_group(
    model, shapes: _ShapeColumns, rows: np.ndarray, spec: dict, peak, bandwidth_gbps: float
) -> tuple[float, float, dict[str, dict]]:
    """Correct fallback for a model whose work is not affine in a basis.

    Each shape is labelled on its own, in a few forked processes when there are many.
    The labels are added here, in row order, so the result does not depend on the
    number of processes, down to the last bit.

    `peak` / `bandwidth_gbps` are passed in rather than rebuilt per shape: the
    resolver memoizes per dtype, so constructing one per shape threw the memo
    away and re-read the GPU spec for every row of a 170k-shape run.
    """
    fused_seconds = 0.0
    segmented_seconds = 0.0
    segments_by_name: dict[str, dict] = {}
    chunks = [rows[at : at + _LABEL_CHUNK_ROWS] for at in range(0, len(rows), _LABEL_CHUNK_ROWS)]

    def label(chunk: np.ndarray):
        return _label_rows(model, shapes, chunk, spec["dtype"], peak, bandwidth_gbps)

    for fused, segmented, segments in _map_forked(label, chunks):
        fused_seconds = _add_in_order(fused_seconds, fused)
        segmented_seconds = _add_in_order(segmented_seconds, segmented)
        for (name, compute_dtype), columns in segments.items():
            segment = {"name": name, "compute_dtype": compute_dtype}
            aggregate = _empty_aggregate(segments_by_name, segment)
            for quantity, column in columns.items():
                aggregate[quantity] = _add_in_order(aggregate[quantity], column)
    return fused_seconds, segmented_seconds, segments_by_name


def _add_in_order(total: float, terms: np.ndarray) -> float:
    """``total`` plus each term in turn, rounded as a loop would (``np.sum`` adds in pairs)."""
    return float(np.cumsum(np.concatenate(([total], terms)))[-1])


def _label_rows(
    model, shapes: _ShapeColumns, rows: np.ndarray, default_dtype: str, peak, bandwidth_gbps: float
) -> tuple[np.ndarray, np.ndarray, dict[tuple[str, str], dict[str, np.ndarray]]]:
    """Each row's label times its occurrences: fused seconds, segmented seconds, and
    per (segment, dtype) its quantities. A segment a row does not have is zero there.
    """
    fused = np.zeros(len(rows))
    segmented = np.zeros(len(rows))
    segments: dict[tuple[str, str], dict[str, np.ndarray]] = {}
    for position, row in enumerate(rows):
        occurrences = int(shapes.occurrences[row])
        label = _floor_label(model, _aggregate_workload(shapes.totals(int(row)), model))
        payload = _payload_from_segment_work(
            {
                segment.name: (segment.flops_total, segment.bytes_total)
                for segment in label.segments
            },
            {segment.name: segment.compute_dtype or default_dtype for segment in label.segments},
            peak,
            bandwidth_gbps,
        )
        fused[position] = payload["necessary"] * occurrences
        segmented[position] = payload["segmented"] * occurrences
        for segment in payload["segments"]:
            key = (segment["name"], segment["compute_dtype"])
            columns = segments.get(key)
            if columns is None:
                columns = segments[key] = {
                    quantity: np.zeros(len(rows)) for quantity in ("flops", "bytes", "necessary")
                }
            for quantity, column in columns.items():
                column[position] = segment[quantity] * occurrences
    return fused, segmented, segments


#: The function the forked processes of :func:`_map_forked` call. They inherit it, so
#: its model and shapes are never pickled.
_forked_function = None


def _call_forked_function(item):
    return _forked_function(item)


def _map_forked(function, items: list):
    """``map(function, items)``, in order, in forked processes when there are several items."""
    global _forked_function
    processes = _label_process_count(len(items))
    if processes == 1:
        yield from map(function, items)
        return
    _forked_function = function
    try:
        with multiprocessing.get_context("fork").Pool(processes) as pool:
            yield from pool.imap(_call_forked_function, items)
    finally:
        _forked_function = None


def _empty_aggregate(target: dict[str, dict], segment: dict) -> dict:
    """Get-or-create the accumulator for one segment name, pinning its dtype.

    A segment name that arrived at two different precisions would make the summed
    compute floor meaningless, so the disagreement is raised rather than merged.
    """
    aggregate = target.setdefault(
        segment["name"],
        {
            "name": segment["name"],
            "flops": 0.0,
            "bytes": 0.0,
            "compute_dtype": segment["compute_dtype"],
            "necessary": 0.0,
        },
    )
    if aggregate["compute_dtype"] != segment["compute_dtype"]:
        raise ValueError(
            f"segment {segment['name']!r} reported both {aggregate['compute_dtype']!r} "
            f"and {segment['compute_dtype']!r} as its compute dtype"
        )
    return aggregate


def _merge_segment_totals(target: dict[str, dict], source: dict[str, dict]) -> None:
    for segment in source.values():
        aggregate = _empty_aggregate(target, segment)
        aggregate["flops"] += segment["flops"]
        aggregate["bytes"] += segment["bytes"]
        aggregate["necessary"] += segment["necessary"]


def compute_floors(
    log_dir: Path, levels: dict[str, dict], pipeline_stages: dict | None = None
) -> dict[str, dict]:
    """Per-level {necessary, segmented} in GPU·seconds via the labeler roofline."""
    pool_specs = _pool_specs(log_dir)
    stages = _PipelineStages(pipeline_stages)
    out: dict[str, dict] = {}
    # A one-worker pool sends the same totals as `cluster`, `<pool>` and
    # `<pool>/<worker>`; with per-request geometry each label is ~0.5M requests.
    # Every stage of one pipeline sends the same totals too.
    labelled: list[tuple[dict, dict, dict]] = []
    for level_key, totals in levels.items():
        try:
            spec = _spec_for_level(level_key, pool_specs)
            entry = next(
                (
                    entry
                    for seen_spec, seen_totals, entry in labelled
                    if seen_spec == spec and seen_totals == totals
                ),
                None,
            )
            if entry is None:
                model = _model_for_spec(spec)
                _check_precision(model, spec)
                _validate_speculative_totals(spec, totals)
                label = _floor_label(model, _aggregate_workload(totals, model))
                entry = {
                    "model": model,
                    "segments": label.segments,
                    "payload": _label_payload(model, totals, spec, label),
                }
                labelled.append((spec, totals, entry))
            layers = stages.layers(level_key, entry["model"])
            out[level_key] = (
                entry["payload"]
                if layers is None
                else _stage_payload(spec, _StageShares(entry["model"], layers), entry["segments"])
            )
        except Exception as error:  # noqa: BLE001 - isolate independent batch rows
            # One heterogeneous or unsupported scope must not discard valid
            # worker/pool labels in the same subprocess batch.
            out[level_key] = {"error": f"{type(error).__name__}: {error}"}
    return out


def _rows_by_basis(model, shapes: _ShapeColumns) -> list[np.ndarray]:
    """Shape rows grouped by `_basis_key`, groups in first-appearance order.

    Rows keep their input order inside a group, so every reduction sums in the
    same order as a per-shape loop would.
    """
    counts = shapes.counts
    matmul_tokens = counts["matmul_tokens"]
    prefill_present = (counts["prefill_pairs"] > 0) | (counts["prefill_tokens"] > 0)
    decode_present = (counts["decode_passes"] > 0) | (counts["decode_kv"] > 0)
    # One integer per `_basis_key` tuple: its three flags as bits.
    key = (matmul_tokens >= model.vocab) * 4 + prefill_present * 2 + decode_present
    _unique, first_rows, group_of_row = np.unique(key, return_index=True, return_inverse=True)
    group_of_row = group_of_row.reshape(-1)
    rows_in_group_order = np.argsort(group_of_row, kind="stable")
    groups = np.split(rows_in_group_order, np.cumsum(np.bincount(group_of_row))[:-1])
    return [groups[group] for group in np.argsort(first_rows, kind="stable")]


def compute_locked_compositions(
    log_dir: Path,
    compositions: dict[str, dict],
    pipeline_stages: dict | None = None,
    composition_aliases: dict[str, str] | None = None,
) -> dict:
    """Compose fixed-batch labels without fusing work across iteration boundaries.

    Rust deduplicates equal workloads. Each row here is one distinct shape plus its
    occurrence count; roofline times are evaluated before weighting and addition.
    The response is one compact semantic label per worker, independent of the number
    of source iterations. A composition is reduced once for itself and every
    worker aliased to it; pipeline stages each keep their share of it.
    """
    pool_specs = _pool_specs(log_dir)
    stages = _PipelineStages(pipeline_stages)
    users_by_key: dict[str, list[str]] = {key: [key] for key in compositions}
    for alias, key in sorted((composition_aliases or {}).items()):
        if key not in compositions:
            raise ValueError(f"composition alias {alias!r} names unsent {key!r}")
        users_by_key[key].append(alias)
    out: dict[str, dict] = {}
    for level_key, composition in compositions.items():
        users = users_by_key[level_key]
        try:
            spec = _spec_for_level(level_key, pool_specs)
            if any(_spec_for_level(user, pool_specs) != spec for user in users):
                raise ValueError(f"aliased workers of {level_key!r} have different models")
            model = _model_for_spec(spec)
            _check_precision(model, spec)
            layers = [stages.layers(user, model) for user in users]
            if all(user_layers is None for user_layers in layers):
                views = None
            elif any(user_layers is None for user_layers in layers):
                raise ValueError(f"{level_key!r} is aliased across pipelined and plain workers")
            else:
                views = [_StageShares(model, user_layers) for user_layers in layers]
            results = _compose_locked(model, spec, _ShapeColumns(composition), views)
            if views is None:
                results = results * len(users)
            for user, result in zip(users, results, strict=True):
                out[user] = result
        except Exception as error:  # noqa: BLE001 - isolate independent workers
            for user in users:
                out[user] = {"error": f"{type(error).__name__}: {error}"}
    return out


def _compose_locked(
    model, spec: dict, shapes: _ShapeColumns, views: list[_StageShares] | None
) -> list[dict]:
    """One composition's locked label: the whole model's, or each stage view's."""
    if not len(shapes):
        _validate_speculative_totals(spec, {})
    nonpositive = np.flatnonzero(shapes.occurrences <= 0)
    first_nonpositive = int(nonpositive[0]) if len(nonpositive) else len(shapes)
    if _runs_speculatively(spec) or shapes.carries_speculative_geometry():
        # Up to and including the first bad count, so the error a caller
        # sees is the first bad row's, whichever check it fails.
        for row in range(min(first_nonpositive + 1, len(shapes))):
            _validate_speculative_totals(spec, shapes.totals(row))
    if first_nonpositive < len(shapes):
        raise ValueError(
            f"occurrences must be positive, got {shapes.occurrences[first_nonpositive]}"
        )
    view_count = 1 if views is None else len(views)
    fused_seconds = [0.0] * view_count
    segmented_seconds = [0.0] * view_count
    segments_by_name: list[dict[str, dict]] = [{} for _ in range(view_count)]
    iteration_count = int(shapes.occurrences.sum())
    basis_cache: dict[_BasisKey, dict | None] = {}
    peak = _peak_resolver(spec)
    bandwidth_gbps = gpu_mem_bandwidth_gbps(spec["gpu"])
    for rows in _rows_by_basis(model, shapes):
        basis = _validated_basis(
            model,
            shapes,
            rows,
            basis_cache,
            spec["dtype"],
        )
        geometry = None
        if basis is not None and basis["split"]:
            geometry = _geometry_columns(model, shapes, rows, basis["geometry_names"])
            if geometry is None:
                # Reduced one shape at a time after all; count it so.
                key = _basis_key(model, shapes.totals(int(rows[0])))
                basis_cache[key] = basis = None
        if views is not None:
            group_results = (
                _direct_group_stage_views(model, shapes, rows, spec, peak, bandwidth_gbps, views)
                if basis is None
                else _affine_group_stage_views(
                    model, basis, shapes, rows, peak, bandwidth_gbps, geometry, views
                )
            )
        elif basis is None:
            group_results = [_reduce_direct_group(model, shapes, rows, spec, peak, bandwidth_gbps)]
        else:
            group_results = [
                _reduce_affine_group(basis, shapes, rows, peak, bandwidth_gbps, geometry)
            ]
        for view_index, (group_fused, group_segmented, group_segments) in enumerate(group_results):
            fused_seconds[view_index] += group_fused
            segmented_seconds[view_index] += group_segmented
            _merge_segment_totals(segments_by_name[view_index], group_segments)
    composition = {
        "unique_shapes": len(shapes),
        "iterations": iteration_count,
        "affine_bases": sum(basis is not None for basis in basis_cache.values()),
        "direct_fallback_bases": sum(basis is None for basis in basis_cache.values()),
    }
    return [
        {
            "necessary": fused_seconds[view_index],
            "segmented": segmented_seconds[view_index],
            "segments": [
                segments_by_name[view_index][name] for name in sorted(segments_by_name[view_index])
            ],
            "composition": dict(composition),
        }
        for view_index in range(view_count)
    ]


def layer_stacks(log_dir: Path, pools: list[str]) -> dict[str, dict]:
    """Which layers each semantic row prefix covers, per pool.

    A row is named ``<stack tag>.<row>``; ``layers`` are that stack's checkpoint
    layers. An MTP proposer's pass ``p`` counts as layer ``executed_layers + p``, the number
    a recording gives it. ``layers`` is null for a stack that names none: another
    proposer's, or a model's that does not declare them. It is empty for a stage the
    deployment never runs (recurrent passes at one draft token).
    """
    from .speculative import DRAFT_FIRST_STAGE, DRAFT_RECURRENT_STAGE

    pool_specs = _pool_specs(log_dir)
    out: dict[str, dict] = {}
    for pool_tag in pools:
        try:
            spec = pool_specs[pool_tag]
            model = _model_for_spec(spec)
            passes = range(
                model.executed_layers, model.executed_layers + (spec.get("draft_tokens") or 0)
            )
            stage_layers = {DRAFT_FIRST_STAGE: passes[:1], DRAFT_RECURRENT_STAGE: passes[1:]}
            stacks = []
            for stack in model.layers:
                layers = list(stage_layers.get(stack.stage, stack.layers))
                if not stack.tag:
                    continue
                idle = stack.stage in stage_layers and not layers
                if idle or (stack.stage is not None and not _runs_speculatively(spec)):
                    stacks.append({"tag": stack.tag, "layers": []})
                    continue
                stacks.append({"tag": stack.tag, "layers": layers or None})
            out[pool_tag] = {"stacks": stacks}
        except Exception as error:  # noqa: BLE001 - isolate independent pools
            out[pool_tag] = {"error": f"{type(error).__name__}: {error}"}
    return out


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        raise SystemExit("usage: python -m model.work.floors <log_dir>  (scalars on stdin)")
    log_dir = Path(argv[0])
    request = json.load(sys.stdin)
    if "layer_stacks" in request:
        json.dump({"pools": layer_stacks(log_dir, request["layer_stacks"])}, sys.stdout)
        sys.stdout.write("\n")
        return
    pipeline_stages = request.get("pipeline_stages")
    if "locked_compositions" in request:
        floors = compute_locked_compositions(
            log_dir,
            request["locked_compositions"],
            pipeline_stages,
            request.get("composition_aliases"),
        )
    else:
        floors = compute_floors(log_dir, request["levels"], pipeline_stages)
    json.dump({"levels": floors, "meta": {"unit": "gpu_seconds"}}, sys.stdout)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
