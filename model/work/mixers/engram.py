"""Hy4.1-flash's Engram: hashed n-gram rows added to the residual streams.

Before a few layers (``engram_layer_ids``, counted from 1), SGLang's ``FlashEngram``:

- hashes each token's 2- and 3-gram into ``heads`` rows of the layer's own table (BF16,
  one prime-sized vocabulary per head), RMS-normalized and concatenated;
- projects them, with bias, to one key per stream and one value
  (``heads * head_dim -> (S + 1) * hidden``);
- per stream, adds ``(sigmoid(signed_sqrt(key_s . X_s)) + scale_s) * value``.

Necessary work per token, as for Qwen4Exp's n-gram embedding (:mod:`.ngram_embedding`):
the projection and the key/query dots, ``2 * S * hidden``. Hashing, norms and the gated
add are elementwise. The table is read by row: ``heads`` rows per token, at most once
each, whichever memory holds it. There is no state besides the last two token ids.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..attention.base import AttentionSemantic
from ..core import LearnedWeightGroup, MatmulGroup, Workload
from .ihc import GatedStreams


@dataclass(frozen=True)
class EngramGatedStreams(GatedStreams):
    """A layer's hyper-connections with the Engram injection before them."""

    heads: int = 0
    head_dim: int = 0
    table_rows: int = 0
    table_dtype_bytes: float = 2.0

    def matmul_groups(self) -> list[MatmulGroup]:
        return [
            MatmulGroup(
                "engram.kv_proj",
                n=(self.streams + 1) * self.hidden,
                k=self.heads * self.head_dim,
                bucket="engram",
                module="engram_layer.kv_proj",
            ),
            *super().matmul_groups(),
        ]

    def learned_weight_groups(self) -> list[LearnedWeightGroup]:
        width = self.streams * self.hidden
        return [
            LearnedWeightGroup("engram.lookup_norm", self.heads * self.head_dim, 1),
            LearnedWeightGroup("engram.kv_bias", width + self.hidden, 1, "engram"),
            # Key and query norms and the added scale per stream; the value's norm.
            LearnedWeightGroup("engram.combine_weights", 3 * width + self.hidden, 1, "engram"),
            LearnedWeightGroup(
                "engram.table",
                self.table_rows * self.head_dim,
                1,
                "engram",
                gathered=True,
                activated_elements=self.heads * self.head_dim,
            ),
            *super().learned_weight_groups(),
        ]

    def semantic_segments(self, wl: Workload) -> list[AttentionSemantic]:
        tokens = wl.matmul_tokens
        rows = min(tokens * self.heads, self.table_rows)
        return [
            AttentionSemantic(
                "engram.lookup",
                bucket="embedding",
                byte_kind="weights",
                bytes=rows * self.head_dim * self.table_dtype_bytes,
            ),
            AttentionSemantic(
                "engram.gate", bucket="engram", flops=2.0 * self.streams * self.hidden * tokens
            ),
            *super().semantic_segments(wl),
        ]
