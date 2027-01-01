"""Hy4.1-flash's hyper-connections (iHC): four gated residual streams.

Around each sublayer (attention, then FFN) SGLang's ``HYV4HCPreLayer`` / ``HYV4HCLayer``
run, over ``S`` streams of ``hidden``:

- **pre**: ``gates = hc_fn @ vec(X) * rms(X)`` (``S*hidden -> 2S``, FP32); the first ``S``
  weight the streams, and the sublayer reads ``RMSNorm(sum_s pre_s * X_s)``;
- **post**: ``X_s += post_s * out`` with the other ``S``, where ``out`` is the
  sublayer's output after its own RMSNorm.

After the last layer, a head (``S*hidden -> S``, FP32) collapses the streams to the
vector the final norm and ``lm_head`` read. Unlike GLM's mHC (:mod:`.mhc`) no matrix
mixes the streams; unlike Qwen4Exp's (:mod:`.gated_hc`) the gates are one linear layer.

FLOPs per token, as in those two: each gate matmul, ``2 * S * hidden`` per pre
contraction and ``2 * S * hidden`` per post. A post is counted in the sublayer that
merges it, so layer 0's attention has none and the last FFN's is ``ihc.final_post``. The
head feeds only ``lm_head`` and runs at ``head_positions``. Sigmoids, scales and norms
are elementwise (convention 4).
"""

from __future__ import annotations

from dataclasses import dataclass

from ..attention.base import AttentionSemantic
from ..core import LearnedWeightGroup, MatmulGroup, Workload

_BUCKET = "residual_mix"
_FP32_BYTES = 4


@dataclass(frozen=True)
class GatedStreams:
    """One decoder layer's two iHC modules and its four RMSNorms."""

    hidden: int
    streams: int
    #: The body's first layer: its attention merges no earlier output.
    first_layer: bool = False

    def matmul_groups(self) -> list[MatmulGroup]:
        return [
            MatmulGroup(
                f"ihc.{side}_gates",
                n=2 * self.streams,
                k=self.streams * self.hidden,
                bucket=_BUCKET,
                module=f"hc_{side}_layer.hc_pre.hc_fn",
                storage_dtype="fp32",
                # gpu/spec.json has no TF32 peak; BF16's is a lower time bound on it.
                compute_dtype="bf16",
            )
            for side in ("attn", "mlp")
        ]

    def learned_weight_groups(self) -> list[LearnedWeightGroup]:
        return [
            # hc_base (one per gate) and hc_scale (pre, post).
            *(
                LearnedWeightGroup(
                    f"ihc.{side}_base_scale",
                    2 * self.streams + 2,
                    1,
                    _BUCKET,
                    dtype_bytes=_FP32_BYTES,
                )
                for side in ("attn", "mlp")
            ),
            *(
                LearnedWeightGroup(name, self.hidden, 1)
                for name in ("input_norm", "attn_out_norm", "post_norm", "mlp_out_norm")
            ),
        ]

    def semantic_segments(self, wl: Workload) -> list[AttentionSemantic]:
        flops = 2.0 * self.streams * self.hidden * wl.matmul_tokens
        names = ["attn_pre", "mlp_post", "mlp_pre"]
        if not self.first_layer:
            names.insert(0, "attn_post")
        return [AttentionSemantic(f"ihc.{name}", bucket=_BUCKET, flops=flops) for name in names]


@dataclass(frozen=True)
class GatedStreamsHead:
    """The last FFN's post and the stream-collapsing head (a ``Model.epilogue`` item).

    An epilogue has semantic rows only, so the head's row reads its matrix, and
    :meth:`weight_groups` gives the builder its parameters.
    """

    hidden: int
    streams: int

    @property
    def _head_elements(self) -> int:
        return self.streams * self.streams * self.hidden

    def weight_groups(self) -> list[LearnedWeightGroup]:
        return [
            LearnedWeightGroup(
                "ihc.head_gates.weight",
                self._head_elements,
                1,
                _BUCKET,
                read_elements=lambda _wl: 0,
            ),
            LearnedWeightGroup(
                "ihc.head_base_scale", self.streams + 1, 1, _BUCKET, dtype_bytes=_FP32_BYTES
            ),
        ]

    def semantic_segments(self, wl: Workload) -> list[AttentionSemantic]:
        contraction = 2.0 * self.streams * self.hidden
        return [
            AttentionSemantic(
                "ihc.final_post", bucket=_BUCKET, flops=contraction * wl.matmul_tokens
            ),
            AttentionSemantic(
                "ihc.head_gates",
                bucket=_BUCKET,
                byte_kind="weights",
                flops=2.0 * self._head_elements * wl.head_positions,
                bytes=self._head_elements * _FP32_BYTES,
                compute_dtype="bf16",
            ),
            AttentionSemantic(
                "ihc.head_mix", bucket=_BUCKET, flops=contraction * wl.head_positions
            ),
        ]
