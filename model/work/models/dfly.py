"""Hy4.1-flash's DFly block proposer (``model.dfly_layers.*``).

From SGLang's ``HYV4FlashDFly``. The draft runs at the start of the verify forward, for
the requests that verify: a prefill does not draft. One pass over a block of ``k`` rows
per request (the last sampled token, then mask tokens), then one correction per row:

- **fusion**, one row per request: the anchor's embedding and the target's last hidden
  state, normalized and concatenated, pass ``eh_proj`` (``2 hidden -> hidden``) and are
  added to the first three rows under learned gates;
- **layers**: ``dfly_num_hidden_layers`` of plain residual, gated MLA over the target's
  own KV (:class:`~model.work.attention.hy41_mla.Hy41DraftAttention`) and dense SwiGLU, then
  the final norm and the target's ``lm_head`` over every row;
- **correction**, ``k`` serial steps of one row per request: the row's hidden state
  and the previous draft's embedding pass a SwiGLU (``2 hidden -> 2 * 3072``), rank
  128, and a projection to a full-vocabulary bias added to the logits.

One stage carries all three. The embedding and ``lm_head`` weights are the target's, whose rows
own those reads: the drafts are the tokens it embeds next. The correction's weights are
read once per forward (the accountant's read-once convention). Left out: the
``confidence_head`` (the served path never runs it) and the saved top-k and hidden state
of each request (47 KB).
"""

from __future__ import annotations

from ..attention.hy41_mla import Hy41DraftAttention
from ..core import AttnInteraction, LayerStack, LearnedWeightGroup, MatmulGroup, Workload
from ..ffn.dense import DenseSwiGLU
from .dflash2 import _NoAttention, _NoFFN

DRAFT_STAGE = "dfly_draft"
STAGES = (DRAFT_STAGE,)
FUSION_TAG = "dfly_fusion"
CORRECTION_TAG = "dfly_correction"

#: The checkpoint's ``model.`` child that holds the draft.
MODULE_PREFIX = "dfly_layers"


def stacks(
    raw_config: dict, attention: Hy41DraftAttention
) -> tuple[list[LayerStack], list[LearnedWeightGroup]]:
    """The draft's stacks and learned vectors. ``raw_config`` holds the ``dfly_*`` keys."""
    if (
        not raw_config["dfly_sample_from_anchor"]
        or not raw_config["dfly_enable_logit_correction"]
        or raw_config["dfly_mtp_fusion"] != "fuse012"
        or raw_config["dfly_mlp_type"] != "dense"
        or raw_config["dfly_enable_hidden_correction"]
        or raw_config["dfly_enable_ihc"]
        or raw_config["dfly_has_own_lm_head"]
    ):
        raise ValueError("model.work models DFly as Hy4.1-flash configures it")
    hidden = attention.hidden
    vocab = raw_config["text_config"]["vocab_size"]
    layers = raw_config["dfly_num_hidden_layers"]
    rank = raw_config["dfly_logit_correction_rank"]
    inner = raw_config["dfly_logit_correction_intermediate_size"]

    def matmul(name: str, n: int, k: int, module: str, **kwargs) -> MatmulGroup:
        return MatmulGroup(name, n=n, k=k, module=f"{MODULE_PREFIX}.{module}", **kwargs)

    fusion = matmul(
        "eh_proj",
        hidden,
        2 * hidden,
        "mtp_fusion.eh_proj",
        rows=lambda wl: wl.num_attention_steps,
    )
    correction = [
        matmul("gate_up", 2 * inner, 2 * hidden, "logit_correction.gate_up_proj"),
        matmul("down", rank, inner, "logit_correction.down_proj"),
        matmul("out", vocab, rank, "logit_correction.out_proj"),
    ]
    layer_stacks = [
        LayerStack(
            _NoAttention(), _NoFFN(), 1, FUSION_TAG, stage=DRAFT_STAGE, extra_matmuls=[fusion]
        ),
        LayerStack(
            attention,
            DenseSwiGLU(hidden, raw_config["dfly_intermediate_size"], MODULE_PREFIX),
            layers,
            DRAFT_STAGE,
            stage=DRAFT_STAGE,
        ),
        LayerStack(
            _NoAttention(), _NoFFN(), 1, CORRECTION_TAG, stage=DRAFT_STAGE, extra_matmuls=correction
        ),
    ]
    weights = [
        LearnedWeightGroup(f"{tag}.{name}", elements, count, stage=DRAFT_STAGE, stack=tag)
        for tag, name, elements, count in (
            (FUSION_TAG, "embed_norm", hidden, 1),
            (FUSION_TAG, "hidden_norm", hidden, 1),
            (FUSION_TAG, "gates", 3 * hidden, 1),
            (DRAFT_STAGE, "input_norm", hidden, layers),
            (DRAFT_STAGE, "attn_out_norm", hidden, layers),
            (DRAFT_STAGE, "post_norm", hidden, layers),
            (CORRECTION_TAG, "hidden_norm", hidden, 1),
            (CORRECTION_TAG, "embed_norm", hidden, 1),
            (CORRECTION_TAG, "slot_scale", raw_config["dfly_logit_correction_num_slots"], 1),
        )
    ]
    weights.append(LearnedWeightGroup(f"{DRAFT_STAGE}.final_norm", hidden, 1, stage=DRAFT_STAGE))
    return layer_stacks, weights


def stage_workloads(target: Workload, depth: int) -> dict[str, Workload]:
    """The draft of one step: a block of ``depth`` rows for each verifying request, after
    the tokens its verify rows follow. Without one, the stage is idle."""
    blocks = [
        AttnInteraction(
            depth,
            request.num_cached_key + depth,
            request.num_cached_key,
            "causal",
            multiplicity=request.multiplicity,
        )
        for request in target.attn
        if request.phase == "decode"
    ]
    requests = sum(block.multiplicity for block in blocks)
    return {
        DRAFT_STAGE: Workload(
            matmul_tokens=requests * depth,
            head_positions=requests * depth,
            attn=blocks,
            attention_step_count=requests,
        )
    }
