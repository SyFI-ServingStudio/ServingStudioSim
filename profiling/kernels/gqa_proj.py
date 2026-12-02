"""GQA projections (Neuron).

Input norm, fused wqkv of the local heads, q/k norm, RoPE and the o_proj partial on one rank.

Wire string ``'gqa_proj'`` (Rust ``KernelSpec::KIND``); args follow ``doc/pr/trn2-ergo/L1_CONTRACT.md``.
Every backend is ``neuron_<impl>``; rows come from ``tools/neuron-bench-import/ergo_rows.py``
(estimates, backend ``neuron_est``) or the ergo-trn2 kernel benches, never profiled live here.
"""

from __future__ import annotations

from dataclasses import dataclass

from profiling.db.args import DType, KernelArgs
from profiling.db.doc import KernelDoc, arg
from profiling.db.registry import register
from profiling.kernels.neuron_common import ERGO_IMPLS, neuron_spec

KIND = "gqa_proj"


@dataclass(frozen=True)
class GqaProjArgs(KernelArgs):
    num_tokens: int = arg(unit="tokens", doc="Rows of the group (gathered over TP).")
    hidden_size: int = arg(unit="elements", doc="Model hidden width.")
    num_q_heads: int = arg(unit="elements", doc="Query heads on this rank.")
    num_kv_heads: int = arg(unit="elements", doc="KV heads on this rank.")
    head_dim: int = arg(unit="elements", doc="Head dimension.")
    dtype: DType = arg(doc="Activation dtype.")
    weight_dtype: DType = arg(doc="Weight storage dtype.")


DOC = KernelDoc(
    title="GQA projections (Neuron)",
    summary="Input norm, fused wqkv of the local heads, q/k norm, RoPE and the o_proj partial on one rank.",
    description=(
        "One compiled region piece of the ergo-trn2 Neuron engine on one Trainium2 LNC2 logical "
        "core, at per-rank shapes. Estimated rows (roofline calibrated on GLM-5.3-Flash measured "
        "rows) until the Ergo kernel benches import measured ones."
    ),
    category="Attention",
    subcategory="GQA",
    formula=("y = o_proj(attn(rope(norm(wqkv(norm(x))))))",),
    default_metric="time_ms",
    method=("Imported: tools/neuron-bench-import/ergo_rows.py (backend_version est:* or imported:*).",),
    caveats=("Imported, not profiled live: a missing row fails the build under --no-gpu.",),
    reference=None,
)


for _impl in ERGO_IMPLS[KIND]:
    register(neuron_spec(KIND, _impl, GqaProjArgs, "GQA projections (Neuron), impl " + _impl + "."))

__all__ = ["KIND", "GqaProjArgs"]
