"""Hy4.1-flash attention: gated MLA over pooled-index sparse or sliding-window keys.

All layers, the DFly draft's included, run one MLA (SGLang ``HYV4FlashAttention``):
a query latent ``q_a -> q_b``, the absorbed per-head ``W_UK`` and ``W_UV`` (the two views
of ``kv_b_proj``), attention over the cached 576-wide latent (512 + 64 rope), and an
elementwise output gate ``sigmoid(linear_gate(x))`` before ``o_proj``. One learned
softmax sink per head adds no key. A (query, key) pair costs ``2 * heads * (kv_lora +
rope + kv_lora)`` FLOPs. The layers differ in head count and in the keys a query sees:

- :class:`Hy41IndexPoolAttention` (``deepseek_sparse_attention``). Every 4 tokens' index
  keys merge into one. A query at position ``p`` scores the ``p // 4`` groups before its
  own, and attends the top 511 of them plus its own group up to itself:
  ``min(k, 2045 + (k - 1) mod 4)`` keys at context ``k = p + 1``.
- :class:`Hy41WindowAttention` (``sliding_attention``): the last 512 keys.
- :class:`Hy41DraftAttention`: the keys the target's index layer selected for the
  request's last committed token, plus the draft block up to the query.

Index keys: ``token_key_projection`` of each token, then a value and a gate projection
(128 x 128, FP32) whose per-channel softmax over the group pools it. Each token passes
them once, counted when it arrives; the 0-3 raw keys of the open group wait in a
per-request buffer, left out of the traffic (a lower bound). Scoring costs
``2 * index_heads * index_head_dim`` FLOPs per (query, group), on FP8 keys of 128 B + one
FP32 scale. The pooling sum, norms, rope, Hadamard, FP8 conversion, ReLU, head weighting
and top-k are elementwise or selection work (convention 4).

The cache is BF16: SGLang serves models with learned sinks that way.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..core import LearnedWeightGroup, MatmulGroup, Workload
from .base import AttentionSemantic
from .pooled_topk import (
    PhaseWork,
    PooledTopkGeometry,
    own_group_prefix_sum,
    pooled_prefix_sum,
    selected_keys,
)
from .sliding_window import SlidingWindowGeometry


@dataclass
class Hy41Mla:
    """The projections, learned vectors and per-pair work every layer shares."""

    hidden: int
    num_heads: int
    q_lora_rank: int
    kv_lora_rank: int
    qk_nope_head_dim: int
    qk_rope_head_dim: int
    v_head_dim: int
    sink_dtype_bytes: float = 4.0
    kv_dtype_bytes: float = 2.0
    #: Checkpoint path prefix of a layer outside the body (the draft's).
    module_prefix: str = ""

    def _group(self, name: str, n: int, k: int, module: str, heads: int = 1) -> MatmulGroup:
        prefix = f"{self.module_prefix}." if self.module_prefix else ""
        return MatmulGroup(
            name,
            n=n,
            k=k,
            activated_mult=heads,
            total_count=heads,
            bucket="attn_proj",
            module=f"{prefix}self_attn.{module}",
        )

    @property
    def flops_per_pair(self) -> float:
        return 2.0 * self.num_heads * (2 * self.kv_lora_rank + self.qk_rope_head_dim)

    @property
    def kv_entry_bytes(self) -> float:
        return (self.kv_lora_rank + self.qk_rope_head_dim) * self.kv_dtype_bytes

    def phase_compute_dtype(self, phase: str | None) -> str | None:
        return "bf16"

    def matmul_groups(self) -> list[MatmulGroup]:
        heads = self.num_heads
        qk_head = self.qk_nope_head_dim + self.qk_rope_head_dim
        latent = self.kv_lora_rank + self.qk_rope_head_dim
        return [
            self._group("q_a_proj", self.q_lora_rank, self.hidden, "q_a_proj"),
            self._group("kv_a_proj", latent, self.hidden, "kv_a_proj_with_mqa"),
            self._group("q_b_proj", heads * qk_head, self.q_lora_rank, "q_b_proj"),
            self._group("q_absorb", self.kv_lora_rank, self.qk_nope_head_dim, "kv_b_proj", heads),
            self._group("v_up", self.v_head_dim, self.kv_lora_rank, "kv_b_proj", heads),
            self._group("output_gate", heads * self.v_head_dim, self.hidden, "linear_gate"),
            self._group("o_proj", self.hidden, heads * self.v_head_dim, "o_proj"),
        ]

    def learned_weight_groups(self) -> list[LearnedWeightGroup]:
        return [
            LearnedWeightGroup("q_a_norm", self.q_lora_rank, 1),
            LearnedWeightGroup("kv_a_norm", self.kv_lora_rank, 1),
            LearnedWeightGroup(
                "attention_sinks", self.num_heads, 1, "attn", dtype_bytes=self.sink_dtype_bytes
            ),
        ]


@dataclass
class Hy41WindowAttention(SlidingWindowGeometry, Hy41Mla):
    window: int = field(kw_only=True)


@dataclass
class Hy41IndexPoolAttention(PooledTopkGeometry, Hy41Mla):
    index_n_heads: int = field(kw_only=True)
    index_head_dim: int = field(kw_only=True)
    #: Tokens per group.
    pool: int = field(kw_only=True)
    #: Groups a query attends, its own included.
    groups: int = field(kw_only=True)

    mechanism = "Hy4.1-flash IndexPool"

    def matmul_groups(self) -> list[MatmulGroup]:
        dim = self.index_head_dim

        def pooling(name: str, module: str) -> MatmulGroup:
            return MatmulGroup(
                f"indexer.{name}",
                n=dim,
                k=dim,
                bucket="attn_proj",
                module=f"self_attn.compressed_indexer.{module}",
                storage_dtype="fp32",
                # gpu/spec.json has no TF32 peak; BF16's is a lower time bound on it.
                compute_dtype="bf16",
            )

        def project(name: str, n: int, k: int) -> MatmulGroup:
            return self._group(f"indexer.{name}", n, k, f"compressed_indexer.{name}_projection")

        return [
            *super().matmul_groups(),
            project("query", self.index_n_heads * dim, self.q_lora_rank),
            project("token_key", dim, self.hidden),
            project("head_weight", self.index_n_heads, self.hidden),
            pooling("pool_value", "key_value_projection"),
            pooling("pool_gate", "key_gate_projection"),
        ]

    def learned_weight_groups(self) -> list[LearnedWeightGroup]:
        dim = self.index_head_dim
        return [
            *super().learned_weight_groups(),
            LearnedWeightGroup("indexer.token_key_norm", dim, 1),
            LearnedWeightGroup("indexer.pooled_key_norm", dim, 1, dtype_bytes=4),
            LearnedWeightGroup("indexer.group_ape", self.pool * dim, 1, "attn", dtype_bytes=4),
        ]

    def _interaction_work(self, cached, last):
        pool, groups = self.pool, self.groups
        return (
            # Position p = k - 1 scores p // pool groups.
            pooled_prefix_sum(last - 1, pool) - pooled_prefix_sum(cached - 1, pool),
            own_group_prefix_sum(last, groups, pool) - own_group_prefix_sum(cached, groups, pool),
            cached // pool,
            selected_keys(cached, (groups - 1) * pool, pool),
            last // pool - cached // pool,
        )

    def _rows(
        self, wl: Workload, phase_work: list[tuple[str | None, PhaseWork]]
    ) -> list[AttentionSemantic]:
        entry_bytes = self.index_head_dim + 4
        rows = []
        for phase, (scored, pairs, index_reads, kv_reads, _completed) in phase_work:
            suffix = f".{phase}" if phase else ""
            rows += [
                AttentionSemantic(
                    f"indexer{suffix}",
                    flops=2.0 * self.index_n_heads * self.index_head_dim * scored,
                    bytes=index_reads * entry_bytes,
                    compute_dtype="fp8",
                ),
                AttentionSemantic(
                    f"attn{suffix}",
                    flops=self.flops_per_pair * pairs,
                    bytes=kv_reads * self.kv_entry_bytes,
                    compute_dtype="bf16",
                ),
            ]
        completed = sum(work[-1] for _phase, work in phase_work)
        rows += [
            AttentionSemantic(
                "kv_cache_append", bucket="embedding", bytes=wl.matmul_tokens * self.kv_entry_bytes
            ),
            AttentionSemantic(
                "index_cache_append", bucket="embedding", bytes=completed * entry_bytes
            ),
        ]
        return rows


@dataclass
class Hy41DraftAttention(Hy41Mla):
    """One DFly layer over its draft block.

    Each interaction is one request's block: ``num_query`` rows after ``num_cached_key``
    committed tokens. The last committed token selected ``min(c, 2045 + (c - 1) mod 4)``
    of them, and every row attends those plus the block up to itself. The keys are the
    target layer's cache entries; the block's own are overwritten by the verify rows in
    the same forward, so they are not a persistent write.
    """

    pool: int = field(kw_only=True)
    groups: int = field(kw_only=True)

    split_attention_phases = False

    def semantic_segments(self, wl: Workload) -> list[AttentionSemantic]:
        pairs = reads = 0.0
        for block in wl.attn:
            if block.mask != "causal" or block.num_key != block.num_cached_key + block.num_query:
                raise ValueError(f"a DFly block is causal over its context and itself: {block!r}")
            context, rows = block.num_cached_key, block.num_query
            selected = own_group_prefix_sum(context, self.groups, self.pool)
            selected -= own_group_prefix_sum(context - 1, self.groups, self.pool)
            pairs += block.multiplicity * (rows * selected + rows * (rows + 1) / 2)
            reads += block.multiplicity * selected
        return [
            AttentionSemantic(
                "attn",
                flops=self.flops_per_pair * pairs,
                bytes=reads * self.kv_entry_bytes,
                compute_dtype="bf16",
            )
        ]
