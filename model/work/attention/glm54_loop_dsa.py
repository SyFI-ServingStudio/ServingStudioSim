"""GLM-5.4 attention: GLM-5.2's MLA projections over one key bank or two.

The learned matrices are GLM-5.2's (``Glm52DsaAttention.matmul_groups``). A visit of
a layer (see ``models/glm54.py``) is one of two kinds.

:class:`Glm54DsaAttention`, every visit outside the loop's later cycles. A query at
context ``k`` (itself included) attends ``min(k, index_topk)`` keys. With
``full_index`` it first scores all ``k`` keys, in FP8 by construction.

:class:`Glm54LaterCycleAttention`. No indexer. Under one softmax a query attends

- the keys that the paired cycle-0 visit stored, at that visit's top-k: ``min(k, index_topk)``;
- this visit's own keys over a causal window: ``min(k, window)``.

A token in both banks counts in both, as the architecture was trained.

Reads and writes, per request that appends ``q`` tokens to ``p`` cached ones:

- read, first bank: ``min(p, index_topk - 1)`` latent rows, what the first query must
  read when it selects itself. Later queries may select other rows, so this is a
  lower bound on distinct rows; the chunk's own rows are not charged as reads.
- read, window: ``min(p, window - 1)`` latent rows, exact for the whole chunk;
- written: ``q`` latent rows (and ``q`` index rows with ``full_index``), but only
  ``min(q, window - 1)`` in a later cycle: no later step reads the older ones.

An attended (query, key) pair costs ``2 * heads * (latent + rope)`` FLOPs for QK^T and
``2 * heads * latent`` for the weighted sum of latents. It runs in FP8: the engine
quantizes the query to E4M3 and reads the stored rows as E4M3 or narrower.

Both kinds cap work per request, so they label exact per-request geometry only.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..core import MatmulGroup, Workload
from .base import AttentionSemantic
from .glm52_dsa import Glm52DsaAttention
from .pooled_topk import PhaseWork, PooledTopkGeometry, selected_keys, selected_prefix_sum


def _capped_keys(cached, last, cap: int):
    """Keys attended by the queries at contexts ``cached + 1 .. last``, each at most ``cap``."""
    return selected_prefix_sum(last, cap, 1) - selected_prefix_sum(cached, cap, 1)


@dataclass
class Glm54DsaAttention(PooledTopkGeometry):
    #: Dimensions and learned matrices; its ``full_index`` says whether the visit scores keys.
    mla: Glm52DsaAttention
    #: One token's stored latent, RoPE part and scales.
    latent_row_bytes: float

    mechanism = "GLM-5.4 DSA"
    #: Every key is its own index entry.
    pool = 1

    @property
    def topk(self) -> int:
        return self.mla.index_topk

    @property
    def index_row_bytes(self) -> float:
        blocks = -(-self.mla.index_head_dim // self.mla.quant_block_size)
        return (
            self.mla.index_head_dim * self.mla.index_cache_dtype_bytes
            + blocks * self.mla.index_scale_dtype_bytes
        )

    @property
    def flops_per_pair(self) -> float:
        latent, rope = self.mla.kv_lora_rank, self.mla.qk_rope_head_dim
        return 2.0 * self.mla.num_heads * ((latent + rope) + latent)

    def matmul_groups(self) -> list[MatmulGroup]:
        return self.mla.matmul_groups()

    def _attention_row(self, suffix: str, pairs: float, rows_read: float) -> AttentionSemantic:
        return AttentionSemantic(
            name=f"attn{suffix}",
            flops=self.flops_per_pair * pairs,
            bytes=self.latent_row_bytes * rows_read,
            compute_dtype="fp8",
        )

    def _rows(
        self, wl: Workload, phase_work: list[tuple[str | None, PhaseWork]]
    ) -> list[AttentionSemantic]:
        rows: list[AttentionSemantic] = []
        for phase, (scored, attended, index_reads, latent_reads, _new) in phase_work:
            suffix = f".{phase}" if phase is not None else ""
            if self.mla.full_index:
                rows.append(
                    AttentionSemantic(
                        name=f"indexer{suffix}",
                        flops=2.0 * self.mla.index_n_heads * self.mla.index_head_dim * scored,
                        bytes=self.index_row_bytes * index_reads,
                        compute_dtype="fp8",
                    )
                )
            rows.append(self._attention_row(suffix, attended, latent_reads))
        new_tokens = sum(work[4] for _phase, work in phase_work)
        rows.append(
            AttentionSemantic(
                name="mla_cache_append",
                bucket="embedding",
                bytes=self.latent_row_bytes * new_tokens,
            )
        )
        if self.mla.full_index:
            rows.append(
                AttentionSemantic(
                    name="index_cache_append",
                    bucket="embedding",
                    bytes=self.index_row_bytes * new_tokens,
                )
            )
        return rows


@dataclass
class Glm54LaterCycleAttention(Glm54DsaAttention):
    #: Own keys a query sees, itself included.
    window: int

    mechanism = "GLM-5.4 later-cycle DSA"

    def __post_init__(self) -> None:
        if self.mla.full_index:
            raise ValueError("a later loop cycle reuses the first cycle's top-k; it has no indexer")
        if self.window < 1:
            raise ValueError(f"the later cycles' window must be positive, got {self.window}")

    def _interaction_work(self, cached, last) -> tuple:
        """(pairs in the cycle-0 bank, pairs in the window, rows read from each, rows kept)."""
        return (
            _capped_keys(cached, last, self.topk),
            _capped_keys(cached, last, self.window),
            selected_keys(cached, self.topk - 1, 1),
            selected_keys(cached, self.window - 1, 1),
            selected_keys(last - cached, self.window - 1, 1),
        )

    def _rows(
        self, wl: Workload, phase_work: list[tuple[str | None, PhaseWork]]
    ) -> list[AttentionSemantic]:
        rows = [
            self._attention_row(
                f".{phase}" if phase is not None else "",
                bank_pairs + window_pairs,
                bank_reads + window_reads,
            )
            for phase, (bank_pairs, window_pairs, bank_reads, window_reads, _kept) in phase_work
        ]
        kept = sum(work[4] for _phase, work in phase_work)
        rows.append(
            AttentionSemantic(
                name="mla_cache_append", bucket="embedding", bytes=self.latent_row_bytes * kept
            )
        )
        return rows
