"""Model-independent physics for the optimal necessary-work labeler.

This module holds the *ground-truth* accountant for ServingStudioSim's redundancy analysis:
given a model and a workload, what is the THEORETICAL MINIMUM compute (FLOPs) and
memory traffic (bytes) that the forward MUST do? A real run's *achieved* work
(the sim's logged ``slot_flops`` / ``slot_bytes``, summed with the physical GPU
multiplicity) is then measured against this minimum; ``achieved / minimum`` is the
redundancy factor.

The minimum is computed **only** from the model config + the workload — never from
the simulator's kernel tree. That independence is the whole point: an accountant
derived from the sim's own decomposition could never detect the sim doing redundant
work.

Everything model-specific lives in the ``attention/`` and ``ffn/`` specs; this file
holds only the shared arithmetic. The single common currency between a spec and this
module is :class:`MatmulGroup`. See ``README.md`` for the four pinned conventions
that define what does (and does not) count toward the minimum.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

from .quantization import QuantScheme

if TYPE_CHECKING:
    from .attention.base import AttentionSpec
    from .ffn.base import FFNSpec

# ---------------------------------------------------------------------------
# dtype -> bytes/element
# ---------------------------------------------------------------------------

_DTYPE_BYTES = {
    "float32": 4,
    "fp32": 4,
    "f32": 4,
    "float16": 2,
    "fp16": 2,
    "f16": 2,
    "half": 2,
    "bfloat16": 2,
    "bf16": 2,
    "float8": 1,
    "fp8": 1,
    "float8_e4m3fn": 1,
    "float8_e5m2": 1,
    "f8": 1,
    "int8": 1,
}


def dtype_bytes(dtype: str) -> float:
    """Bytes per element for a torch/HF dtype string (e.g. ``"bfloat16"`` -> 2)."""
    key = dtype.lower().removeprefix("torch.")
    if key not in _DTYPE_BYTES:
        raise KeyError(f"unknown dtype {dtype!r}; extend _DTYPE_BYTES in core.py")
    return _DTYPE_BYTES[key]


# HF/torch spellings -> the short names gpu/spec.json and the analyzer wire use.
_CANONICAL_DTYPE = {
    "bfloat16": "bf16",
    "float16": "fp16",
    "half": "fp16",
    "float32": "fp32",
    "f32": "fp32",
    "float8": "fp8",
    "float8_e4m3fn": "fp8",
    "float8_e5m2": "fp8",
    "f8": "fp8",
}


def canonical_dtype(dtype: str) -> str:
    """One spelling per precision, so a segment's dtype is comparable everywhere."""
    key = dtype.lower().removeprefix("torch.")
    return _CANONICAL_DTYPE.get(key, key)


# ---------------------------------------------------------------------------
# Workload — modality-agnostic description of one forward pass
# ---------------------------------------------------------------------------


@dataclass
class AttnInteraction:
    """One attention interaction: a set of new queries attending to a set of keys.

    Modality-agnostic. ``mask`` selects the query/key pair count (causal triangle vs
    full rectangle); ``num_cached_key`` is how many of the attended keys already live
    in a cache/state and are therefore read from HBM (a cache-less full-attention
    interaction, e.g. a ViT layer, has ``num_cached_key == 0`` and moves no KV bytes).
    """

    num_query: int
    num_key: int
    num_cached_key: int
    mask: str  # "causal" | "full" | "cross"
    # Optional semantic phase used only for independent per-location accounting.
    # It never affects attention math.
    phase: str | None = None
    # Equal independent interactions can be counted without expanding a run's
    # histogram into one Python object per request and iteration.
    multiplicity: float = 1

    def pairs(self) -> float:
        """(query, key) pairs actually computed. Causal uses the exact triangle."""
        q, k = self.num_query, self.num_key
        if self.mask == "causal":
            # queries sit at the end of the sequence: query i attends to
            # (num_cached_key + i + 1) keys, summed over i in [0, q) -> q*(k - (q-1)/2).
            return self.multiplicity * q * (k - (q - 1) / 2.0)
        if self.mask in ("full", "cross"):
            return self.multiplicity * float(q * k)
        raise ValueError(f"unknown attention mask {self.mask!r}")


@dataclass
class Workload:
    """What a single forward pass processes. NOT a fixed causal-LM struct.

    The weight/FFN/param side depends only on ``matmul_tokens`` and
    ``head_positions`` (universal to every modality); all attention-specific geometry
    is confined to ``attn`` and is consumed only by an :class:`AttentionSpec`. New
    modalities are new constructors (see :meth:`causal_lm`), never a schema change.
    """

    matmul_tokens: int  # T: positions through every weight matmul + FFN
    head_positions: int  # T_out: positions through the output (lm_head) projection
    attn: list[AttnInteraction] = field(default_factory=list)
    # Original attention state transactions represented by `attn`. Analyzer
    # aggregates can collapse geometry while retaining recurrent-state traffic.
    attention_step_count: int | None = None
    attention_step_count_by_phase: dict[str, int] | None = None
    attention_tokens_by_phase: dict[str, int] | None = None
    # Number of prefill requests that already have persistent model state.  Older
    # analyzer payloads cannot carry this axis, so zero is the conservative legacy
    # default: never invent a compulsory state read that was not observed.
    prefill_stateful_requests: int = 0
    # Extra passes this forward runs over layers the main body does not, keyed by
    # the :attr:`LayerStack.stage` that consumes them — a speculative proposer's
    # draft passes today. Each value is an ordinary ``Workload`` describing that
    # stage's own rows and attention geometry, because a draft pass forwards a
    # different number of rows than the body it drafts for. A stage with no entry
    # here did not run: its stacks contribute no segments, no parameters, and no
    # bytes, which is what keeps a non-speculative label byte-identical. A stage with
    # zero ``matmul_tokens`` did not run in this forward either (DFly drafts only for
    # requests that verify): it keeps its rows, at zero work, so that a deployment's row
    # set does not depend on the batch.
    stages: dict[str, Workload] = field(default_factory=dict)

    def __post_init__(self) -> None:
        value = self.prefill_stateful_requests
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError("prefill_stateful_requests must be a non-negative integer")

    def reads_weights(self, stage: str | None) -> bool:
        """Does this forward run ``stage``'s layers? The main body always does."""
        return stage is None or self.stages[stage].matmul_tokens > 0

    @property
    def num_attention_steps(self) -> int:
        return (
            sum(i.multiplicity for i in self.attn)
            if self.attention_step_count is None
            else self.attention_step_count
        )

    @classmethod
    def causal_lm(
        cls,
        prefill: list[tuple[int, int]] | None = None,
        decode: list[int] | None = None,
        sampled: int | None = None,
    ) -> Workload:
        """Autoregressive-decoder workload.

        ``prefill`` = list of ``(append_len, prefix_len)`` chunks (new tokens, already
        cached tokens). ``decode`` = list of per-token ``kv_len``. ``sampled`` =
        positions through lm_head (default: one per sequence — the minimal, since only
        the last prefill token and each decode step are actually sampled).
        """
        prefill = prefill or []
        decode = decode or []
        attn: list[AttnInteraction] = []
        matmul_tokens = 0
        for append_len, prefix_len in prefill:
            attn.append(
                AttnInteraction(
                    num_query=append_len,
                    num_key=prefix_len + append_len,
                    num_cached_key=prefix_len,
                    mask="causal",
                    phase="prefill",
                )
            )
            matmul_tokens += append_len
        for kv_len in decode:
            attn.append(
                AttnInteraction(
                    num_query=1,
                    num_key=kv_len,
                    num_cached_key=kv_len - 1,
                    mask="causal",
                    phase="decode",
                )
            )
            matmul_tokens += 1
        if sampled is None:
            sampled = len(prefill) + len(decode)
        return cls(
            matmul_tokens=matmul_tokens,
            head_positions=sampled,
            attn=attn,
            attention_step_count=len(attn),
            attention_step_count_by_phase={"prefill": len(prefill), "decode": len(decode)},
            attention_tokens_by_phase={
                "prefill": sum(append_len for append_len, _prefix_len in prefill),
                "decode": len(decode),
            },
            prefill_stateful_requests=sum(prefix_len > 0 for _append_len, prefix_len in prefill),
        )

    def attention_phases(self) -> list[tuple[str | None, Workload]]:
        """Stable phase partitions for semantic attention location rows.

        Untagged workloads preserve the historical single ``attn`` segment.
        Analyzer-collapsed workloads provide explicit token/step counts because
        their synthetic interactions no longer retain those counts geometrically.
        """
        phase_order: list[str | None] = []
        interactions_by_phase: dict[str | None, list[AttnInteraction]] = {}
        if self.attention_tokens_by_phase is not None:
            for phase in self.attention_tokens_by_phase:
                phase_order.append(phase)
                interactions_by_phase[phase] = []
        for interaction in self.attn:
            if interaction.phase not in interactions_by_phase:
                phase_order.append(interaction.phase)
                interactions_by_phase[interaction.phase] = []
            interactions_by_phase[interaction.phase].append(interaction)
        if not phase_order:
            return [(None, self)]
        partitions: list[tuple[str | None, Workload]] = []
        for phase in phase_order:
            interactions = interactions_by_phase[phase]
            if phase is None:
                phase_tokens = self.matmul_tokens
                phase_steps = self.num_attention_steps
            else:
                phase_tokens = (
                    self.attention_tokens_by_phase.get(phase, 0)
                    if self.attention_tokens_by_phase is not None
                    else sum(
                        interaction.num_query * interaction.multiplicity
                        for interaction in interactions
                    )
                )
                phase_steps = (
                    self.attention_step_count_by_phase.get(phase, 0)
                    if self.attention_step_count_by_phase is not None
                    else sum(interaction.multiplicity for interaction in interactions)
                )
            partitions.append(
                (
                    phase,
                    Workload(
                        matmul_tokens=phase_tokens,
                        head_positions=0,
                        attn=interactions,
                        attention_step_count=phase_steps,
                        prefill_stateful_requests=(
                            self.prefill_stateful_requests if phase == "prefill" else 0
                        ),
                    ),
                )
            )
        return partitions


# ---------------------------------------------------------------------------
# MatmulGroup — the common currency between a spec and this module
# ---------------------------------------------------------------------------

# Which FLOP bucket / param-breakdown key a group's ``bucket`` maps to.
_FLOPS_BUCKET = {
    "attn_proj": "attn_proj",
    "dense_ffn": "ffn",
    "expert": "ffn",
    "shared_expert": "ffn",
    "router": "router",
    "residual_mix": "residual_mix",
    # Optional buckets: they appear in `WorkLabel.flops` only for a model that
    # has such rows, so the historical five-key dict of every other model is
    # unchanged. DeepSeek-V4.1's hyper-connection mixing projections and its
    # engram n-gram value projection are neither attention nor FFN.
    "mhc": "mhc",
    "engram": "engram",
    # GLM-5.4's per-cycle gate on the residual stream.
    "loop_gate": "loop_gate",
}
_PARAM_BUCKET = {
    "attn_proj": "attn",
    "dense_ffn": "ffn",
    "expert": "experts",
    "shared_expert": "shared",
    "router": "router",
    "residual_mix": "residual_mix",
    "mhc": "mhc",
    "engram": "engram",
    "loop_gate": "loop_gate",
}


@dataclass
class MatmulGroup:
    """One weight matmul (per layer): output dim ``n``, input dim ``k``.

    ``activated_mult`` = instances a single token flows through (``top_k`` for routed
    experts, 1 otherwise) — drives FLOPs and activated params. ``total_count`` = all
    instances that exist (``num_experts`` for experts, 1 otherwise) — drives total
    params. ``bucket`` names the FLOP/param category (see ``_FLOPS_BUCKET``).

    ``module`` is this matrix's layer-relative checkpoint path (``mlp.gate``,
    ``self_attn.o_proj``). It is what a quantized config's
    ``modules_to_not_convert`` is matched against, so a model whose config
    declares a ``quantization_config`` must fill it on every group — see
    :meth:`Model.weight_bytes_per_instance`.

    ``storage_dtype`` pins a matrix the checkpoint stores outside both the master
    dtype and the quantization scheme (DeepSeek-V4.1 keeps its hyper-connection
    mixing matrices in FP32); ``compute_dtype`` then names the peak its matmul is
    floored against. Both default to the checkpoint-wide rules.

    ``rows`` is how many positions pass through this matrix, when that is not
    every matmul token: DeepSeek-V4.1's indexer key projection runs once per
    compressed KV entry, not once per token. It receives the stack's workload.
    """

    name: str
    n: int
    k: int
    activated_mult: int = 1
    total_count: int = 1
    bucket: str = "dense_ffn"
    # Routed experts: which ones a step reads is the router's choice, a run
    # fact, not a model fact (see :attr:`Segment.routed`).
    routed: bool = False
    module: str | None = None
    storage_dtype: str | None = None
    compute_dtype: str | None = None
    rows: Callable[[Workload], float] | None = None

    def matmul_rows(self, workload: Workload) -> float:
        """Positions multiplied by this matrix in ``workload``."""
        return workload.matmul_tokens if self.rows is None else self.rows(workload)

    @property
    def activated_params(self) -> int:
        return self.activated_mult * self.n * self.k

    @property
    def total_params(self) -> int:
        return self.total_count * self.n * self.k


# ---------------------------------------------------------------------------
# WorkLabel — the result: minimum FLOPs, bytes, and parameter counts
# ---------------------------------------------------------------------------

_FLOPS_KEYS = ("attn_proj", "attn_internal", "ffn", "router", "lm_head")
#: Buckets only a model with a :attr:`LayerStack.mixer` produces. They are added
#: on first use so every other model's FLOP and parameter dicts stay unchanged.
_OPTIONAL_KEYS = ("residual_mix",)
_BYTES_KEYS = ("weights", "kv")
#: The token-embedding gather row: the one once-per-forward row that runs before
#: the first decoder layer rather than after the last.
EMBEDDING_SEGMENT = "embedding"
_PARAM_BREAKDOWN_KEYS = (
    "embedding",
    "norm",
    "attn",
    "ffn",
    "experts",
    "shared",
    "router",
    "lm_head",
)


@dataclass
class Segment:
    """One kernel-like unit of the forward with its own arithmetic intensity.

    ``flops`` / ``bytes`` are for ONE instance (one layer); ``count`` is how many
    identical instances run (``num_layers`` for a per-layer op, 1 for embedding /
    lm_head). ``bytes`` is the minimal HBM traffic the unit must move — weights read
    once, or the KV/state read for attention; intra-unit activations are fused away.
    A per-segment roofline (max of its own compute and memory time) summed over all
    segments is a tighter, more realistic lower bound than the fully-fused global one,
    because separate kernels run sequentially and cannot overlap each other's work.

    ``compute_dtype`` is the precision this segment's math actually runs at, which
    selects its peak-TFLOP/s. A real model is mixed — an FP8 checkpoint still keeps
    its router, norms, and (for GLM-5.2 DSA) its BF16 sparse-MLA kernel at the master
    dtype — so a single global dtype cannot describe it. ``None`` means the segment
    makes no claim and inherits whatever default the caller passes.

    ``stack`` is the :attr:`LayerStack.tag` of the stack whose ``count`` layers this
    row folds over, or ``None`` for a once-per-forward row (embedding, final norm,
    epilogue, head). It is what places the row on a pipeline stage
    (:meth:`Model.pipeline_stage_share`).

    ``routed`` marks a routed-expert matmul. Its FLOPs are the model's (``top_k``
    experts per token), but it carries no weight bytes: which experts a step
    reads is the router's choice, a run fact the model cannot supply. The
    necessary-work floors take these rows' work from the simulator's routed MoE
    leaves themselves (``model.work.floors``).
    """

    name: str
    bucket: str  # a _FLOPS_KEYS entry, or "embedding" (zero-FLOP gather)
    byte_kind: str  # "weights" | "kv"
    flops: float
    bytes: float
    count: int
    compute_dtype: str | None = None
    stack: str | None = None
    routed: bool = False

    @property
    def flops_total(self) -> float:
        return self.flops * self.count

    @property
    def bytes_total(self) -> float:
        return self.bytes * self.count

    def _instance_seconds(self, peak_tflops: float, bandwidth_gbps: float) -> tuple[float, float]:
        return self.flops / (peak_tflops * 1e12), self.bytes / (bandwidth_gbps * 1e9)

    def instance_bound(self, peak_tflops: float, bandwidth_gbps: float) -> str:
        compute_s, memory_s = self._instance_seconds(peak_tflops, bandwidth_gbps)
        return "compute" if compute_s >= memory_s else "memory"

    def time_ms(self, peak_tflops: float, bandwidth_gbps: float) -> float:
        """Minimal time for all ``count`` instances = count · max(compute, memory)."""
        compute_s, memory_s = self._instance_seconds(peak_tflops, bandwidth_gbps)
        return max(compute_s, memory_s) * self.count * 1e3


@dataclass
class WorkLabel:
    """Minimum necessary work for one forward pass over a :class:`Workload`."""

    flops: dict[str, float]  # keys in _FLOPS_KEYS
    bytes: dict[str, float]  # keys in _BYTES_KEYS
    # {"total": int, "activated": {"layers", "with_embed_head"}, "breakdown": {...}}
    params: dict[str, object]
    segments: list[Segment] = field(default_factory=list)

    @property
    def flops_total(self) -> float:
        return sum(self.flops.values())

    @property
    def bytes_total(self) -> float:
        return sum(self.bytes.values())

    def tflops(self, seconds: float) -> float:
        """Achieved TFLOP/s if this minimum work ran in ``seconds``."""
        return self.flops_total / seconds / 1e12

    def gbps(self, seconds: float) -> float:
        """Achieved GB/s if this minimum work ran in ``seconds``."""
        return self.bytes_total / seconds / 1e9

    def segment_peaks(
        self, gpu: str, dtype: str, num_gpus: int, spec_path: str | Path | None = None
    ) -> list[float]:
        """Per-segment peak TFLOP/s (already multiplied by ``num_gpus``).

        ``dtype`` is only the **default** for segments that make no precision claim
        of their own; a mixed-precision model overrides it segment by segment.
        """
        peak_by_dtype: dict[str, float] = {}
        peaks = []
        for segment in self.segments:
            key = segment.compute_dtype or dtype
            if key not in peak_by_dtype:
                peak_by_dtype[key] = gpu_peak_tflops(gpu, key, spec_path) * num_gpus
            peaks.append(peak_by_dtype[key])
        return peaks

    def roofline_ms(
        self, gpu: str, dtype: str = "bf16", num_gpus: int = 1, spec_path: str | Path | None = None
    ) -> tuple[float, float, str]:
        """Compute-bound and memory-bound time floors (ms) and which one binds.

        Fusing every segment into one kernel still cannot fuse across precisions, so
        the compute floor is ``Σ_seg flops_seg / peak(dtype_seg)`` rather than one
        division of the global FLOP total.
        """
        bandwidth_gbps = gpu_mem_bandwidth_gbps(gpu, spec_path)
        if self.segments:
            peaks = self.segment_peaks(gpu, dtype, num_gpus, spec_path)
            compute_ms = (
                sum(
                    segment.flops_total / (peak * 1e12)
                    for segment, peak in zip(self.segments, peaks, strict=True)
                )
                * 1e3
            )
        else:
            peak_tflops = gpu_peak_tflops(gpu, dtype, spec_path) * num_gpus
            compute_ms = self.flops_total / (peak_tflops * 1e12) * 1e3
        memory_ms = self.bytes_total / (bandwidth_gbps * 1e9 * num_gpus) * 1e3
        bound = "compute" if compute_ms >= memory_ms else "memory"
        return compute_ms, memory_ms, bound

    def segmented_lower_bound_ms(
        self, gpu: str, dtype: str = "bf16", num_gpus: int = 1, spec_path: str | Path | None = None
    ) -> float:
        """Realistic lower bound: Σ per-segment max(compute, memory).

        Segments run sequentially and cannot overlap each other, so this is tighter
        (larger) than the fully-fused :meth:`roofline_ms` global floor — but still a
        valid lower bound on real time (it counts only necessary work per segment).
        """
        peaks = self.segment_peaks(gpu, dtype, num_gpus, spec_path)
        bandwidth = gpu_mem_bandwidth_gbps(gpu, spec_path) * num_gpus
        return sum(
            seg.time_ms(peak, bandwidth) for seg, peak in zip(self.segments, peaks, strict=True)
        )

    def segment_rows(
        self, gpu: str, dtype: str = "bf16", num_gpus: int = 1, spec_path: str | Path | None = None
    ) -> list[dict]:
        """Per-segment {name, count, flops, bytes, dtype, bound, ms} for inspection."""
        peaks = self.segment_peaks(gpu, dtype, num_gpus, spec_path)
        bandwidth = gpu_mem_bandwidth_gbps(gpu, spec_path) * num_gpus
        return [
            {
                "name": seg.name,
                "count": seg.count,
                "flops": seg.flops_total,
                "bytes": seg.bytes_total,
                "compute_dtype": seg.compute_dtype or dtype,
                "bound": seg.instance_bound(peak, bandwidth),
                "ms": seg.time_ms(peak, bandwidth),
            }
            for seg, peak in zip(self.segments, peaks, strict=True)
        ]

    def work_efficiency(self, achieved_flops: float) -> float:
        """F_min / achieved ∈ (0, 1]. Below 1 means the run did redundant compute."""
        return self.flops_total / achieved_flops


def empty_flops() -> dict[str, float]:
    return {key: 0.0 for key in _FLOPS_KEYS}


def empty_bytes() -> dict[str, float]:
    return {key: 0.0 for key in _BYTES_KEYS}


def _needs_request_geometry(attn: object) -> bool:
    """Does this attention spec label only exact per-request geometry?"""
    return bool(getattr(attn, "needs_request_geometry", False))


def empty_breakdown() -> dict[str, int]:
    return {key: 0 for key in _PARAM_BREAKDOWN_KEYS}


# ---------------------------------------------------------------------------
# Model — generic composition of one AttentionSpec + one FFNSpec
# ---------------------------------------------------------------------------


@dataclass
class LayerStack:
    """A run of identical decoder layers: one (attention, ffn) archetype repeated
    ``count`` times.

    A uniform model is a single stack; a hybrid model (e.g. Qwen3.5/3.6's interleaved
    linear + full attention) has one stack per archetype. ``tag`` prefixes this stack's
    segment names so the archetypes stay distinct in the per-op table — it is empty for
    uniform models, keeping their segment names bare (``qkv``, ``attn``, …).

    ``stage`` names the :attr:`Workload.stages` entry this stack runs against.
    ``None`` — the default — is the main body, which every forward runs. A named
    stage runs only when the workload carries it, so a checkpoint's optional
    layers (a speculative proposer's) can live in the same model without charging
    a workload that never touched them.

    ``extra_matmuls`` carries per-layer projections that belong to neither the
    attention nor the FFN — the MTP layer's ``eh_proj`` is the only one today.

    ``mixer`` is an optional residual-stream mixer around the sublayers
    (hyper-connections, e.g. GLM-5.3's mHC). Like an attention spec it may expose
    ``matmul_groups()``, ``learned_weight_groups()``, and
    ``semantic_segments(wl)``; its rows fold ``count`` times like the rest.

    ``count`` is how many times these weights are *traversed*, which is what byte
    traffic and FLOPs scale with. ``param_count`` is how many distinct copies of
    them the checkpoint holds, and defaults to ``count`` because a stack normally
    means that many separate layers. Set it to zero for a stack that is another
    pass over weights an earlier stack already counted: the recurrent draft steps
    re-enter the one MTP layer, so they re-read it (they are serially dependent,
    so no implementation can fuse the reads) without adding parameters. GLM-5.4's
    later loop cycle is the same: another pass over the loop span's weights.

    ``layers`` names the decoder layers (0-based) the ``count`` instances are: the
    checkpoint's, or for a model that runs some of them more than once, the positions
    in execution order. A model that declares it on every main-body stack can be split across
    pipeline stages (:meth:`Model.pipeline_stage_share`); one that does not, cannot.
    """

    attn: AttentionSpec
    ffn: FFNSpec
    count: int
    tag: str = ""
    stage: str | None = None
    extra_matmuls: list[MatmulGroup] = field(default_factory=list)
    param_count: int | None = None
    mixer: object | None = None
    layers: tuple[int, ...] = ()

    @property
    def distinct_instances(self) -> int:
        return self.count if self.param_count is None else self.param_count


@dataclass
class LearnedWeightGroup:
    """Compulsory learned weights with no pinned activation FLOPs or traffic.

    The global lower bound permits surrounding activations to remain on-chip, but a
    learned vector still must be read.  ``breakdown`` assigns its parameter identity;
    the group intentionally contributes no irreducible activation FLOPs.

    ``count`` / ``param_count`` split traversals from distinct copies exactly as
    :class:`LayerStack` does.

    ``dtype_bytes`` overrides the master dtype for a vector stored otherwise
    (FP32 attention sinks, or an FP8 table whose per-row scales are folded into a
    fractional bytes-per-element). ``read_elements`` is how many elements one
    forward must read when that is not the whole group — a gathered table such as
    DeepSeek-V4.1's engram, which touches only the hashed rows. It receives the
    main workload. ``activated_elements`` is the per-token parameter count when
    that is not the whole group.
    """

    name: str
    elements: int
    count: int
    breakdown: str = "norm"
    param_count: int | None = None
    #: Same meaning as :attr:`LayerStack.stage`: a group naming a stage the
    #: workload does not run is not read, so it is not billed.
    stage: str | None = None
    #: A table read by row gather (a codebook, like the embedding): its
    #: parameters count, but its compulsory traffic is only the rows a batch
    #: touches, which the owning spec reports in its own semantic rows. Only
    #: honored for a stack component's groups.
    gathered: bool = False
    dtype_bytes: float | None = None
    read_elements: Callable[[Workload], float] | None = None
    activated_elements: int | None = None
    #: The :attr:`LayerStack.tag` whose layers hold one copy each of this group
    #: (a per-layer norm), or ``None`` for a once-per-forward vector.
    stack: str | None = None

    def read_bytes(self, workload: Workload, master_dtype_bytes: float) -> float:
        elements = self.elements if self.read_elements is None else self.read_elements(workload)
        return elements * (master_dtype_bytes if self.dtype_bytes is None else self.dtype_bytes)

    def activated_fraction(self) -> float:
        if self.activated_elements is None or self.elements == 0:
            return 1.0
        return self.activated_elements / self.elements


# Existing builders use the more specific historical name.
NormWeightGroup = LearnedWeightGroup


@dataclass
class Model:
    """A whole model: a list of layer archetypes + shared embedding/head.

    Per-model files under ``models/`` build one of these from a raw ``config.json``;
    the fold in :meth:`label` is model-independent. Use :meth:`uniform` for the common
    single-archetype case (every layer the same); pass ``layers`` directly for a hybrid
    stack.
    """

    name: str  # the config's architectures[0]
    hidden: int
    vocab: int
    weight_dtype_bytes: float
    tie_word_embeddings: bool
    layers: list[LayerStack]
    norm_weights: list[NormWeightGroup] = field(default_factory=list)
    #: The checkpoint's master dtype — what an unquantized (or not-converted)
    #: matrix is stored and computed in.
    master_dtype: str = "bf16"
    #: What the checkpoint's ``quantization_config`` declared, if anything. None
    #: means every weight is stored and computed at ``master_dtype``.
    quant: QuantScheme | None = None
    #: Once-per-forward semantic work after the last layer that is neither a norm nor
    #: the head (GLM-5.3's final mHC post). Each item exposes ``semantic_segments(wl)``.
    epilogue: list[object] = field(default_factory=list)
    #: Rows the checkpoint's embedding and head tables hold when they are padded past
    #: ``vocab`` (Inkling stores 201,024 rows for 200,058 tokens). The padding rows
    #: are parameters, but no token gathers them and no logit is kept from them, so
    #: they add to the parameter counts only. ``None`` means the tables hold ``vocab``.
    param_vocab: int | None = None
    #: Override bytes/element for the token-embedding table when it is stored in a
    #: higher precision than ``master_dtype`` (e.g. Ergo keeps ``embed_tokens`` in FP32
    #: while its master dtype is BF16). ``None`` uses ``weight_dtype_bytes``.
    embedding_dtype_bytes: float | None = None
    #: Matmuls over every token that run between decoder layers, in none of them
    #: (GLM-5.4's loop gates). Each is one row for the whole forward: ``activated_mult``
    #: and ``total_count`` count its instances.
    between_layer_matmuls: list[MatmulGroup] = field(default_factory=list)

    def __post_init__(self) -> None:
        # Builders pass the config's own spelling ("bfloat16"); segments and the
        # analyzer wire compare dtypes as strings, so normalize once here.
        self.master_dtype = canonical_dtype(self.master_dtype)
        body = [stack for stack in self.layers if stack.stage is None]
        if any(stack.layers for stack in body):
            declared = [layer for stack in body for layer in stack.layers]
            if any(len(stack.layers) != stack.count for stack in body) or sorted(declared) != list(
                range(self.executed_layers)
            ):
                raise ValueError(
                    f"{self.name}: main-body stack layers must partition "
                    f"0..{self.executed_layers}, one per instance"
                )

    def pipeline_stage_share(self, segment: Segment, layers: tuple[int, int]) -> float:
        """The fraction of ``segment``'s work a pipeline stage running decoder
        ``layers`` (``[start, end)``) performs.

        A stack row splits by how many of its stack's layers fall in the range —
        every instance of a stack is the same work. The token embedding runs on the
        stage holding layer 0; every other once-per-forward row (final norm,
        epilogue, output head) runs after the last layer. A row that repeats per
        layer without naming its stack cannot be placed and is refused.
        """
        start, end = layers
        if not 0 <= start < end <= self.executed_layers:
            raise ValueError(f"{self.name}: no pipeline stage runs layers {start}..{end}")
        if segment.stack is None:
            if any(segment.name == group.name for group in self.between_layer_matmuls):
                raise ValueError(
                    f"{self.name}: row {segment.name!r} runs between layers it does not name; "
                    "it cannot be placed on a pipeline stage"
                )
            if segment.count != 1:
                raise ValueError(
                    f"{self.name}: row {segment.name!r} repeats {segment.count} times "
                    "without naming its layer stack; it cannot be placed on a pipeline stage"
                )
            if segment.name == EMBEDDING_SEGMENT:
                return 1.0 if start == 0 else 0.0
            return 1.0 if end == self.executed_layers else 0.0
        stacks = [
            stack for stack in self.layers if stack.tag == segment.stack and stack.stage is None
        ]
        if len(stacks) != 1 or not stacks[0].layers:
            raise ValueError(
                f"{self.name}: row {segment.name!r} names stack {segment.stack!r}, which is "
                "not one main-body stack with declared layers"
            )
        stack_layers = stacks[0].layers
        return sum(start <= layer < end for layer in stack_layers) / len(stack_layers)

    @property
    def num_layers(self) -> int:
        """Distinct decoder layers the main body runs — the config's
        ``num_hidden_layers``. Staged stacks are excluded: they are optional
        layers past the body (an MTP proposer's), and a stack that re-enters one
        of them contributes no layer of its own."""
        return sum(stack.distinct_instances for stack in self.layers if stack.stage is None)

    @property
    def executed_layers(self) -> int:
        """Decoder layers one forward runs. More than :attr:`num_layers` when it
        runs some of them again (GLM-5.4's loop)."""
        return sum(stack.count for stack in self.layers if stack.stage is None)

    def weight_bytes_per_instance(self, group: MatmulGroup) -> float:
        """HBM bytes for ONE instance of ``group``'s matrix, at its stored precision.

        A converted FP8 matrix also carries an FP32 scale per quantization block,
        which is read alongside it — omitting the scale would understate the
        compulsory traffic of exactly the path that dominates a quantized MoE.
        """
        elements = float(group.n) * float(group.k)
        if group.storage_dtype is not None:
            return elements * dtype_bytes(group.storage_dtype)
        if self.quant is None or not self._is_converted(group):
            return elements * self.weight_dtype_bytes
        scheme = self.quant.scheme_for(group.module)
        return elements * scheme.bytes_per_weight + scheme.scale_bytes(group.n, group.k)

    def matmul_compute_dtype(self, group: MatmulGroup) -> str:
        """Precision ``group``'s matmul executes at (selects its peak TFLOP/s)."""
        if group.compute_dtype is not None:
            return canonical_dtype(group.compute_dtype)
        if group.storage_dtype is not None:
            return canonical_dtype(group.storage_dtype)
        if self.quant is None or not self._is_converted(group):
            return self.master_dtype
        return self.quant.scheme_for(group.module).compute_dtype

    def _is_converted(self, group: MatmulGroup) -> bool:
        if group.module is None:
            raise ValueError(
                f"{self.name}: matmul group {group.name!r} has no `module`, so it cannot be "
                "matched against the config's modules_to_not_convert; fill MatmulGroup.module "
                "in the per-model builder before using a quantized config"
            )
        assert self.quant is not None
        return self.quant.is_converted(group.module)

    def geometry_segments(self, wl: Workload) -> list[Segment]:
        """The rows ``label(wl)`` gets from attention specs that need per-request
        geometry, and nothing else: the complement of
        ``label(wl, geometry_attention=False)``. Cheap next to a whole label,
        since it skips every weight, norm, and scalar-only attention row."""
        return self.geometry_segments_batch([wl])[0]

    def geometry_segments_batch(self, wls: list[Workload]) -> list[list[Segment]]:
        """:meth:`geometry_segments` of each workload. A spec with
        ``semantic_segments_batch`` evaluates them all in one call."""
        segments: list[list[Segment]] = [[] for _ in wls]
        for stack in self.layers:
            if not _needs_request_geometry(stack.attn):
                continue
            present = [
                (index, wl if stack.stage is None else wl.stages.get(stack.stage))
                for index, wl in enumerate(wls)
            ]
            present = [(index, stack_wl) for index, stack_wl in present if stack_wl is not None]
            stack_wls = [stack_wl for _index, stack_wl in present]
            batch = getattr(stack.attn, "semantic_segments_batch", None)
            semantics = (
                batch(stack_wls)
                if batch is not None
                else [stack.attn.semantic_segments(stack_wl) for stack_wl in stack_wls]
            )
            for (index, _stack_wl), rows in zip(present, semantics, strict=True):
                segments[index].extend(self._segments_from_semantics(stack, rows))
        return segments

    def _attention_semantic_segments(self, stack: LayerStack, stack_wl: Workload) -> list[Segment]:
        return self._segments_from_semantics(stack, stack.attn.semantic_segments(stack_wl))

    def _segments_from_semantics(self, stack: LayerStack, semantics: list) -> list[Segment]:
        prefix = f"{stack.tag}." if stack.tag else ""
        return [
            Segment(
                name=f"{prefix}{semantic.name}",
                bucket=semantic.bucket,
                byte_kind=semantic.byte_kind,
                flops=semantic.flops,
                bytes=semantic.bytes,
                count=stack.count,
                stack=stack.tag,
                # A row that names no precision runs at the master
                # dtype: quantizing the weights does not move the
                # attention kernels onto the FP8 tensor cores.
                compute_dtype=semantic.compute_dtype or self.master_dtype,
            )
            for semantic in semantics
        ]

    @classmethod
    def uniform(
        cls,
        name: str,
        num_layers: int,
        hidden: int,
        vocab: int,
        attn: AttentionSpec,
        ffn: FFNSpec,
        weight_dtype_bytes: float,
        tie_word_embeddings: bool,
        norm_weights: list[NormWeightGroup] | None = None,
        master_dtype: str = "bf16",
        quant: QuantScheme | None = None,
    ) -> Model:
        """A model whose every layer is the same (attn, ffn) archetype."""
        return cls(
            name=name,
            hidden=hidden,
            vocab=vocab,
            weight_dtype_bytes=weight_dtype_bytes,
            tie_word_embeddings=tie_word_embeddings,
            layers=[LayerStack(attn=attn, ffn=ffn, count=num_layers)],
            norm_weights=norm_weights or [],
            master_dtype=master_dtype,
            quant=quant,
        )

    def label(self, wl: Workload, *, geometry_attention: bool = True) -> WorkLabel:
        """The necessary-work label of one forward over ``wl``.

        ``geometry_attention=False`` leaves out the rows of every attention spec
        that ``needs_request_geometry`` — exactly the rows
        :meth:`geometry_segments` returns — so the rest can be labelled from a
        collapsed aggregate those specs would refuse.
        """
        # A workload naming a stage no stack runs would silently contribute an
        # output-projection row with nothing behind it, so it is a caller bug
        # rather than an empty result.
        declared = {stack.stage for stack in self.layers if stack.stage is not None}
        undeclared = sorted(set(wl.stages) - declared)
        if undeclared:
            raise ValueError(
                f"{self.name}: workload carries stage(s) {undeclared} that no layer stack runs"
            )

        segments: list[Segment] = []
        breakdown = empty_breakdown()
        activated_params = 0
        total_params = 0

        # --- per-archetype per-layer weight matmuls + fused attention ---
        # Each layer stack contributes its own segments, repeated ``stack.count`` times.
        # A weight matmul computes 2·T·N·K FLOPs and reads its matrix from HBM once; a
        # routed-expert group's reads are a run fact (`Segment.routed`) and are left
        # out. The stack ``tag`` prefixes segment
        # names so a hybrid model's archetypes stay distinct in the per-op table.
        #
        # A staged stack is labelled against its own sub-workload and skipped
        # entirely when this forward did not run that stage — parameters and
        # bytes accumulate inside this loop, so skipping the stack is also what
        # keeps its weights out of the totals.
        for stack in self.layers:
            stack_wl = wl if stack.stage is None else wl.stages.get(stack.stage)
            if stack_wl is None:
                continue
            reads = wl.reads_weights(stack.stage)
            prefix = f"{stack.tag}." if stack.tag else ""
            mixer_groups = stack.mixer.matmul_groups() if stack.mixer is not None else []
            for group in (
                *stack.attn.matmul_groups(),
                *stack.ffn.matmul_groups(),
                *stack.extra_matmuls,
                *mixer_groups,
            ):
                routed = group.routed and group.total_count > 1
                rows = group.matmul_rows(stack_wl)
                segments.append(
                    Segment(
                        name=f"{prefix}{group.name}",
                        bucket=_FLOPS_BUCKET[group.bucket],
                        byte_kind="weights",
                        flops=2.0 * rows * group.activated_mult * group.n * group.k,
                        bytes=(
                            0.0
                            if routed or not reads
                            else group.total_count * self.weight_bytes_per_instance(group)
                        ),
                        count=stack.count,
                        stack=stack.tag,
                        compute_dtype=self.matmul_compute_dtype(group),
                        routed=routed,
                    )
                )
                instances = stack.distinct_instances
                activated_params += group.activated_params * instances
                total_params += group.total_params * instances
                param_key = _PARAM_BUCKET[group.bucket]
                breakdown[param_key] = breakdown.get(param_key, 0) + group.total_params * instances

            for component in (stack.attn, stack.ffn, stack.mixer):
                if component is None:
                    continue
                for weight in getattr(component, "learned_weight_groups", lambda: [])():
                    if not weight.gathered:
                        segments.append(
                            Segment(
                                name=f"{prefix}{weight.name}",
                                bucket="embedding",
                                byte_kind="weights",
                                flops=0.0,
                                bytes=(
                                    weight.read_bytes(stack_wl, self.weight_dtype_bytes)
                                    if reads
                                    else 0.0
                                ),
                                count=stack.count,
                                stack=stack.tag,
                                compute_dtype=self.master_dtype,
                            )
                        )
                    params = weight.elements * stack.distinct_instances
                    activated_params += round(params * weight.activated_fraction())
                    total_params += params
                    breakdown[weight.breakdown] = breakdown.get(weight.breakdown, 0) + params

            # Attention semantic phases remain independent of simulator shapes.
            # MLA/DSA exposes several rows (indexer, sparse attention, and two
            # cache writes); older specs retain the historical fused rows.
            if getattr(stack.attn, "semantic_segments", None) is not None:
                if geometry_attention or not _needs_request_geometry(stack.attn):
                    segments.extend(self._attention_semantic_segments(stack, stack_wl))
            else:
                phase_compute_dtype = getattr(stack.attn, "phase_compute_dtype", None)
                attention_phases = (
                    stack_wl.attention_phases()
                    if stack.attn.split_attention_phases
                    else [(None, stack_wl)]
                )
                for phase, phase_workload in attention_phases:
                    phase_suffix = f".{phase}" if phase is not None else ""
                    mechanism_dtype = (
                        phase_compute_dtype(phase) if phase_compute_dtype is not None else None
                    )
                    segments.append(
                        Segment(
                            name=f"{prefix}attn{phase_suffix}",
                            bucket="attn_internal",
                            byte_kind="kv",
                            flops=stack.attn.internal_flops(phase_workload),
                            bytes=stack.attn.kv_bytes(phase_workload),
                            count=stack.count,
                            stack=stack.tag,
                            # A row that names no precision runs at the master dtype.
                            compute_dtype=mechanism_dtype or self.master_dtype,
                        )
                    )
                cache_write_bytes = stack.attn.cache_write_bytes(stack_wl)
                if cache_write_bytes > 0.0:
                    segments.append(
                        Segment(
                            name=f"{prefix}kv_cache_append",
                            bucket="embedding",
                            byte_kind="kv",
                            flops=0.0,
                            bytes=cache_write_bytes,
                            count=stack.count,
                            stack=stack.tag,
                            compute_dtype=self.master_dtype,
                        )
                    )

            mixer_semantics = (
                getattr(stack.mixer, "semantic_segments", None) if stack.mixer is not None else None
            )
            if mixer_semantics is not None:
                for semantic in mixer_semantics(stack_wl):
                    segments.append(
                        Segment(
                            name=f"{prefix}{semantic.name}",
                            bucket=semantic.bucket,
                            byte_kind=semantic.byte_kind,
                            flops=semantic.flops,
                            bytes=semantic.bytes,
                            count=stack.count,
                            stack=stack.tag,
                            compute_dtype=semantic.compute_dtype or self.master_dtype,
                        )
                    )

        for group in self.between_layer_matmuls:
            segments.append(
                Segment(
                    name=group.name,
                    bucket=_FLOPS_BUCKET[group.bucket],
                    byte_kind="weights",
                    flops=2.0 * group.matmul_rows(wl) * group.activated_params,
                    bytes=group.total_count * self.weight_bytes_per_instance(group),
                    count=1,
                    compute_dtype=self.matmul_compute_dtype(group),
                )
            )
            activated_params += group.activated_params
            total_params += group.total_params
            param_key = _PARAM_BUCKET[group.bucket]
            breakdown[param_key] = breakdown.get(param_key, 0) + group.total_params

        # Normalization activations can stay on-chip across a globally fused path,
        # but learned scale vectors are compulsory model weights. They intentionally
        # carry zero FLOPs here: only matmul/attention math is pinned as irreducible.
        # Norms stay at the master dtype under every scheme we support: block-wise
        # FP8 quantizes 2-D matrices, and both GLM-5.2-FP8 and Qwen3-235B-FP8 list
        # every layernorm in `modules_to_not_convert`.
        for norm_weight in self.norm_weights:
            if norm_weight.stage is not None and norm_weight.stage not in wl.stages:
                continue
            segments.append(
                Segment(
                    name=norm_weight.name,
                    bucket="embedding",
                    byte_kind="weights",
                    flops=0.0,
                    bytes=(
                        norm_weight.read_bytes(wl, self.weight_dtype_bytes)
                        if wl.reads_weights(norm_weight.stage)
                        else 0.0
                    ),
                    count=norm_weight.count,
                    compute_dtype=self.master_dtype,
                    stack=norm_weight.stack,
                )
            )
            norm_params = norm_weight.elements * (
                norm_weight.count if norm_weight.param_count is None else norm_weight.param_count
            )
            activated_params += round(norm_params * norm_weight.activated_fraction())
            total_params += norm_params
            breakdown[norm_weight.breakdown] = breakdown.get(norm_weight.breakdown, 0) + norm_params

        for component in self.epilogue:
            for semantic in component.semantic_segments(wl):
                segments.append(
                    Segment(
                        name=semantic.name,
                        bucket=semantic.bucket,
                        byte_kind=semantic.byte_kind,
                        flops=semantic.flops,
                        bytes=semantic.bytes,
                        count=1,
                        compute_dtype=semantic.compute_dtype or self.master_dtype,
                    )
                )

        # --- embedding gather (whole iteration): reads the needed rows of the table. ---
        # The embedding matrix is a weight, so its read is capped at ONE pass of the
        # table (F_min's read-once convention): a batch with more tokens than vocab
        # entries cannot force more than one full table pass, and a smaller batch
        # touches at most ``tokens`` distinct rows. Without the cap a giant aggregate
        # batch (T ≫ vocab) would over-count the embedding read ~T/vocab times.
        table_rows = self.vocab if self.param_vocab is None else self.param_vocab
        embedding_params = table_rows * self.hidden
        breakdown["embedding"] += embedding_params
        total_params += embedding_params
        # The embedding table always stays at the master dtype: FP8 quantizers walk
        # the Linear modules, and an `nn.Embedding` is not one. `modules_to_not_convert`
        # is therefore silent about it in some checkpoints (Qwen3-235B-FP8 omits it,
        # GLM-5.2-FP8 lists it) — but neither one's index carries a
        # `model.embed_tokens.weight_scale_inv`, so the list is not the authority here.
        embed_bytes_per_elem = (
            self.weight_dtype_bytes
            if self.embedding_dtype_bytes is None
            else self.embedding_dtype_bytes
        )
        segments.append(
            Segment(
                name=EMBEDDING_SEGMENT,
                bucket="embedding",
                byte_kind="weights",
                flops=0.0,
                bytes=min(wl.matmul_tokens, self.vocab) * self.hidden * embed_bytes_per_elem,
                count=1,
                compute_dtype=self.master_dtype,
            )
        )

        # --- lm_head projection (whole iteration): reads its weight matrix once. ---
        lm_head_params = 0 if self.tie_word_embeddings else table_rows * self.hidden
        breakdown["lm_head"] += lm_head_params
        total_params += lm_head_params
        lm_head_group = MatmulGroup(
            "lm_head", n=self.vocab, k=self.hidden, bucket="dense_ffn", module="lm_head"
        )
        segments.append(
            Segment(
                name="lm_head",
                bucket="lm_head",
                byte_kind="weights",
                flops=2.0 * wl.head_positions * self.hidden * self.vocab,
                bytes=self.weight_bytes_per_instance(lm_head_group),
                count=1,
                compute_dtype=self.matmul_compute_dtype(lm_head_group),
            )
        )

        # A stage that samples runs the output projection over its own rows, on a
        # launch of its own. The FLOPs are compulsory; the bytes are not, because
        # the stage shares the model's head weights (GLM-5.2's MTP layer holds a
        # `shared_head`, tied to `lm_head`) and F_min's read-once convention
        # already charged that matrix above. A stage with its own untied head
        # would need its own weight row — none exists today.
        # An idle stage (no rows) keeps this row too, at zero work.
        for stage_name, stage_wl in sorted(wl.stages.items()):
            if stage_wl.head_positions <= 0 and stage_wl.matmul_tokens > 0:
                continue
            segments.append(
                Segment(
                    name=f"{stage_name}.lm_head",
                    bucket="lm_head",
                    byte_kind="weights",
                    flops=2.0 * stage_wl.head_positions * self.hidden * self.vocab,
                    bytes=0.0,
                    count=1,
                    compute_dtype=self.matmul_compute_dtype(lm_head_group),
                )
            )

        # --- roll segments up into the aggregate FLOP / byte buckets ---
        flops = empty_flops()
        byte_sum = empty_bytes()
        for segment in segments:
            if segment.bucket in _OPTIONAL_KEYS:
                flops.setdefault(segment.bucket, 0.0)
            if segment.bucket in flops:
                flops[segment.bucket] += segment.flops_total
            elif segment.bucket in _FLOPS_BUCKET.values():
                # An optional bucket (see _FLOPS_BUCKET) exists only where used.
                flops[segment.bucket] = flops.get(segment.bucket, 0.0) + segment.flops_total
            byte_sum[segment.byte_kind] += segment.bytes_total

        # "activated" has more than one defensible convention; expose all of them
        # rather than picking one. "layers" is the per-token transformer parameter
        # path (attn + ffn/experts + router + declared norms); "with_embed_head" counts
        # embedding + lm_head matrices — the "A-XXB" figure most model cards quote.
        activated = {
            "layers": activated_params,
            "with_embed_head": activated_params + embedding_params + lm_head_params,
        }
        params: dict[str, object] = {
            "total": total_params,
            "activated": activated,
            "breakdown": breakdown,
        }
        return WorkLabel(flops=flops, bytes=byte_sum, params=params, segments=segments)


# ---------------------------------------------------------------------------
# GPU roofline peaks — read from gpu/spec.json (name ∪ aliases match)
# ---------------------------------------------------------------------------


# Resolved once at import: `Path.resolve()` is a realpath syscall walk, and the
# default path is asked for on every peak/bandwidth lookup — which the locked
# optimality labeler makes hundreds of thousands of times per run.
# core.py is model/work/core.py; repo root is parents[2].
_DEFAULT_SPEC_PATH = Path(__file__).resolve().parents[2] / "gpu" / "spec.json"


def _spec_path(spec_path: str | Path | None) -> Path:
    if spec_path is not None:
        return Path(spec_path)
    return _DEFAULT_SPEC_PATH


@lru_cache(maxsize=8)
def _load_gpus(spec_path_str: str) -> tuple[dict, ...]:
    with open(spec_path_str) as handle:
        return tuple(json.load(handle)["gpus"])


# Read-only lookup over a table that never changes within a process. Callers
# only read the returned entry, so sharing one dict across calls is safe.
@lru_cache(maxsize=64)
def _find_gpu(name: str, spec_path: str | Path | None) -> dict:
    gpus = _load_gpus(str(_spec_path(spec_path)))
    wanted = name.lower()
    for entry in gpus:
        names = [entry["name"], *entry.get("aliases", [])]
        if any(wanted == candidate.lower() for candidate in names):
            return entry
    raise KeyError(f"GPU {name!r} not found in gpu/spec.json (matched against name ∪ aliases)")


_TFLOPS_FIELD = {
    "bf16": "bf16_tflops",
    "fp16": "fp16_tflops",
    "fp8": "fp8_tflops",
    "fp4": "fp4_tflops",
    "fp32": "fp32_tflops",
}


def gpu_peak_tflops(name: str, dtype: str, spec_path: str | Path | None = None) -> float:
    """Dense peak TFLOP/s for ``dtype`` on ``name`` from gpu/spec.json (DENSE, not sparse)."""
    field_name = _TFLOPS_FIELD.get(canonical_dtype(dtype))
    if field_name is None:
        raise KeyError(f"no peak-TFLOPS field for dtype {dtype!r}")
    entry = _find_gpu(name, spec_path)
    value = entry.get(field_name)
    if value is None:
        raise KeyError(f"{entry['name']} has no {field_name} in gpu/spec.json")
    return float(value)


def gpu_mem_bandwidth_gbps(name: str, spec_path: str | Path | None = None) -> float:
    """HBM bandwidth (GB/s) for ``name`` from gpu/spec.json."""
    return float(_find_gpu(name, spec_path)["mem_bandwidth_gbps"])
