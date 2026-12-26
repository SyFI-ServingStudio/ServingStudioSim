"""MiniMax Sparse Attention 2, equations 1–5 of the M4 report."""

from dataclasses import dataclass

from ..core import LearnedWeightGroup, MatmulGroup, Workload
from .base import AttentionSemantic
from .pooled_topk import (
    PhaseWork,
    PooledTopkGeometry,
    pooled_prefix_sum,
    selected_keys,
    selected_prefix_sum,
)


@dataclass
class MSA2(PooledTopkGeometry):
    hidden: int
    heads: int
    qk_dim: int
    value_dim: int
    index_heads: int
    index_dim: int
    pool: int
    page: int
    pages: int

    mechanism = "MSA2"

    def matmul_groups(self):
        return [
            MatmulGroup(name, n=n, k=k, bucket="attn_proj", module=f"self_attn.{name}")
            for name, n, k in (
                ("q_proj", self.heads * self.qk_dim, self.hidden),
                ("kv_proj", self.qk_dim, self.hidden),
                ("index_qk_proj", (self.index_heads + 1) * self.index_dim, self.hidden),
                ("o_proj", self.hidden, self.heads * self.value_dim),
            )
        ]

    def learned_weight_groups(self):
        return [
            LearnedWeightGroup("q_norm", self.qk_dim, 1),
            LearnedWeightGroup("k_norm", self.qk_dim, 1),
            LearnedWeightGroup("index_q_norm", self.index_dim, 1),
            LearnedWeightGroup("index_k_norm", self.index_dim, 1),
            LearnedWeightGroup("pool_query", self.index_dim, 1, "attn"),
        ]

    def _interaction_work(self, cached, last):
        # The current page consumes one top-k slot, including when only its
        # first token is causal. Shift to zero-based positions so the open
        # page has 1 + (position % page) visible tokens, also on boundaries.
        older = (self.pages - 1) * self.page

        def selected_sum(n):
            return n + selected_prefix_sum(n - 1, older, self.page)

        return (
            pooled_prefix_sum(last, self.pool) - pooled_prefix_sum(cached, self.pool),
            selected_sum(last) - selected_sum(cached),
            cached // self.pool,
            selected_keys(cached, older, self.page),
            last // self.pool - cached // self.pool,
        )

    def _rows(self, wl: Workload, phase_work: list[tuple[str | None, PhaseWork]]):
        rows = []
        appends = 0
        # NVFP4 index vector: E2M1 codes plus one E4M3 scale byte per 16 elements.
        index_bytes = self.index_dim // 2 + (self.index_dim + 15) // 16
        tokens = {phase: phase_wl.matmul_tokens for phase, phase_wl in wl.attention_phases()}
        for phase, (scores, pairs, index_reads, kv_reads, completed) in phase_work:
            suffix = f".{phase}" if phase else ""
            rows.extend(
                [
                    AttentionSemantic(
                        "indexer" + suffix,
                        flops=2 * self.index_heads * self.index_dim * scores,
                        bytes=index_reads * index_bytes,
                        compute_dtype="fp4",
                    ),
                    AttentionSemantic(
                        "attn" + suffix,
                        flops=2 * self.heads * (self.qk_dim + self.value_dim) * pairs,
                        bytes=kv_reads * self.qk_dim,
                        compute_dtype="fp8",
                    ),
                    # The learned-query dot and weighted-vector sum in eq. 4 each
                    # cost 2d per input key, scored and accumulated online as each
                    # of the phase's keys arrives.
                    AttentionSemantic(
                        "index_pool" + suffix, flops=4 * self.index_dim * tokens[phase]
                    ),
                ]
            )
            appends += completed
        rows.extend(
            [
                AttentionSemantic(
                    "kv_cache_append", bucket="embedding", bytes=self.qk_dim * wl.matmul_tokens
                ),
                AttentionSemantic(
                    "index_cache_append", bucket="embedding", bytes=index_bytes * appends
                ),
            ]
        )
        return rows
