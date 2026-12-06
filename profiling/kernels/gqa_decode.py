"""GQA decode attention (Neuron).

Decode attention core of one rank over the cached K/V of each request (window or CP stripe).

Wire string ``'gqa_decode'`` (Rust ``KernelSpec::KIND``); args follow ``doc/pr/trn2-ergo/L1_CONTRACT.md``.
Every backend is ``neuron_<impl>``; rows come from ``tools/neuron-bench-import/ergo_rows.py``
(estimates, backend ``neuron_est``) or the ergo-trn2 kernel benches, never profiled live here.
"""

from __future__ import annotations

from dataclasses import dataclass

from profiling.db.args import DType, KernelArgs
from profiling.db.doc import KernelDoc, arg
from profiling.db.registry import register
from profiling.kernels.neuron_common import ERGO_IMPLS, neuron_spec

KIND = "gqa_decode"


@dataclass(frozen=True)
class GqaDecodeArgs(KernelArgs):
    batch_size: int = arg(unit="tokens", doc="Decode query rows.")
    context_len: int = arg(unit="tokens", doc="Context tokens per request on this rank (CP stripe).")
    num_q_heads: int = arg(unit="elements", doc="Query heads on this rank.")
    num_kv_heads: int = arg(unit="elements", doc="KV heads on this rank.")
    head_dim: int = arg(unit="elements", doc="Head dimension.")
    window: int = arg(unit="tokens", doc="Sliding window (0 = global).")
    dtype: DType = arg(doc="Activation / KV dtype.")


DOC = KernelDoc(
    title="GQA decode attention (Neuron)",
    summary="Decode attention core of one rank over the cached K/V of each request (window or CP stripe).",
    description=(
        "One compiled region piece of the ergo-trn2 Neuron engine on one Trainium2 LNC2 logical "
        "core, at per-rank shapes. Estimated rows (roofline calibrated on GLM-5.3-Flash measured "
        "rows) until the Ergo kernel benches import measured ones."
    ),
    category="Attention",
    subcategory="GQA",
    formula=("o = softmax(q K^T / sqrt(d)) V",),
    default_metric="time_ms",
    method=("Imported: tools/neuron-bench-import/ergo_rows.py (backend_version est:* or imported:*).",),
    caveats=("Imported, not profiled live: a missing row fails the build under --no-gpu.",),
    reference=None,
)


for _impl in ERGO_IMPLS[KIND]:
    register(neuron_spec(KIND, _impl, GqaDecodeArgs, "GQA decode attention (Neuron), impl " + _impl + "."))

__all__ = ["KIND", "GqaDecodeArgs"]
