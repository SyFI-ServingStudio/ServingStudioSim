"""Reader-facing documentation for kernel kinds and their backends.

The Kernel Library (the ServingStudio site's kernel pages) shows what each
kernel computes, what its arguments mean and which backends measure it. Only the
prose lives here; everything mechanical (argument order and types, supported
dtypes and GPUs, metric family, which arguments a run sweeps) is read from the
registry and the Rust kernel specs, so it cannot drift from the code.

A kind module documents itself in three places, all reviewed with the code:

- each ``<Kind>Args`` field through :func:`arg` (unit and meaning);
- a module-level ``DOC = KernelDoc(...)``;
- each ``KernelProfilerSpec`` through ``doc=BackendDoc(...)``.

``tests/test_kernel_docs.py`` checks that a documented kind is complete.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import Any

#: Kernel categories, in the order the library lists them.
CATEGORIES: tuple[str, ...] = (
    "GEMM",
    "Attention",
    "MoE",
    "Communication",
    "Normalization",
    "Quantization",
    "Other",
)


@dataclass(frozen=True)
class Subcategory:
    """One subdivision of a category, with a one-line summary for the reader."""

    name: str
    summary: str


#: Subcategories per category, in the order the library lists them. Attention
#: is divided by the attention a model layer runs, MoE by the step of the layer
#: and Normalization by what is normalized. In a category listed here every
#: kind names one of its subcategories: the library shows a subdivided category
#: only through them.
SUBCATEGORIES: dict[str, tuple[Subcategory, ...]] = {
    "Attention": (
        Subcategory(
            "MHA / GQA",
            "Dense attention over a per-head KV cache, with query heads sharing KV "
            "heads under GQA.",
        ),
        Subcategory(
            "MLA",
            "Multi-head latent attention: every head reads one compressed KV latent per token.",
        ),
        Subcategory(
            "DSA",
            "Sparse MLA: an indexer scores the cache and each query attends only to "
            "its top-k tokens.",
        ),
        Subcategory(
            "Compressed sparse MLA",
            "Sparse MLA over a compressed KV cache: every few tokens are pooled into "
            "one key, and each query attends to a sliding window of recent tokens "
            "plus compressed keys.",
        ),
        Subcategory(
            "Sparse GQA",
            "Sparse grouped-query attention: an indexer scores compressed keys and "
            "each query attends only to the tokens of its top-k groups.",
        ),
        Subcategory(
            "Gated DeltaNet",
            "Linear attention: a gated delta-rule state stands in for the KV cache.",
        ),
    ),
    "MoE": (
        Subcategory(
            "Expert compute",
            "The routed experts' matrix multiplies and the activation between them, "
            "as fused MoE calls or grouped GEMMs.",
        ),
        Subcategory(
            "Routing and combine",
            "Choose each token's experts, group tokens by expert for the GEMMs, and "
            "sum the expert outputs back into one row per token.",
        ),
    ),
    "Normalization": (
        Subcategory(
            "RMSNorm",
            "Root-mean-square normalization of hidden rows, alone or fused with a "
            "residual add, a gate or a second input.",
        ),
        Subcategory(
            "Hyper-connections",
            "mHC: each token keeps several residual streams, mixed before and after "
            "every block; these calls fuse the mixing with RMSNorm.",
        ),
        Subcategory(
            "LayerNorm",
            "Mean-and-variance normalization with a weight and bias, fused into "
            "the call that produces or splits its input.",
        ),
    ),
}


@dataclass(frozen=True)
class MetricDoc:
    """How the library labels one measured metric."""

    label: str
    unit: str


#: Every field of ``ComputeMetrics`` and ``CommMetrics``
#: (``profiling/runners/metrics.py``), by name.
METRICS: dict[str, MetricDoc] = {
    "time_ms": MetricDoc("Time", "ms"),
    "exposed_time_ms": MetricDoc("Incremental device busy time", "ms"),
    "tflops": MetricDoc("Throughput", "TFLOPS"),
    "memory_bandwidth_gbps": MetricDoc("Memory bandwidth", "GB/s"),
    "algbw_gbps": MetricDoc("Algorithm bandwidth", "GB/s"),
    "busbw_gbps": MetricDoc("Bus bandwidth", "GB/s"),
    "energy_j": MetricDoc("Energy", "J"),
}


def arg(*, doc: str, unit: str | None = None) -> Any:
    """Declare a documented ``KernelArgs`` field.

    A plain ``dataclasses.field`` with no default, so the field stays required
    and the declaration order, which is the DB column order, is unchanged.
    ``unit`` names what one step of a numeric argument counts (tokens, elements,
    heads, bytes, GPUs); a dtype or enum argument has none.
    """

    return field(metadata={"doc": doc, "unit": unit})


def optional_arg(
    *,
    doc: str,
    same_as: str | None = None,
    absent: Any = None,
    unit: str | None = None,
) -> Any:
    """Declare a ``KernelArgs`` field that a spec may leave out.

    Absent (``None``) means the field equals the field ``same_as``, or, for a
    field with no such partner, the fixed value ``absent``; a value equal to it
    is stored as absent too, so one call has one key. An absent value is stored
    as NULL and left out of ``args_hash``: rows written before the field existed
    keep their keys, and a table gains the column (appended, nullable) only when
    a row first sets it. Declare it after every required field.
    """

    if (same_as is None) == (absent is None):
        raise ValueError("optional_arg takes exactly one of same_as and absent")
    return field(
        default=None,
        metadata={"doc": doc, "unit": unit, "same_as": same_as, "absent": absent},
    )


def arg_docs(args_schema: type) -> dict[str, dict[str, str | None]]:
    """``{field: {"doc", "unit"}}`` for every field of an Args schema, in order.

    A field declared without :func:`arg` maps to ``{"doc": None, "unit": None}``.
    """

    return {
        f.name: {"doc": f.metadata.get("doc"), "unit": f.metadata.get("unit")}
        for f in fields(args_schema)
    }


@dataclass(frozen=True)
class BackendDoc:
    """What one backend measures, for a reader choosing between backends."""

    summary: str
    url: str | None = None


#: How ``Timer.cupti`` measures with its defaults (``profiling/profilers/timer.py``).
CUPTI_METHOD = (
    "GPU kernel time from CUPTI activity records, averaged over repeated launches "
    "in one capture. The L2 cache is cleared before each launch by reading at least "
    "twice its size, so the kernel finds none of its data there and nothing it has to "
    "write back. If the launch before it had left the whole L2 modified, a kernel of 5 "
    "to 10 us would take longer: 19 to 30% on an H200 and 13 to 23% on a B200, over "
    "three shapes of two kernels. Where kernels in a real server lie between the two "
    "has not been checked."
)

#: Follows :data:`CUPTI_METHOD` where several launches are timed with ``capture_graph``
#: (``profiling/runners/cuda_graph.py``), as the fused MoE calls are.
MOE_GRAPH_METHOD = (
    "Overlapping launches count once, by the time the GPU is busy. The call is "
    "captured in a CUDA graph and its replays are timed, because vLLM and SGLang "
    "replay graphs in decode, and in prefill up to 8,192 tokens by default; the "
    "routing kernel then overlaps the first GEMM, which it does not when the host "
    "launches each kernel. Larger prefill steps are launched from the host, but are "
    "timed the same way here. On a B200 a replay took 2 to 12% less time at 1 token, "
    "up to 6% less at 64, and within 1.6% of the time from 384 to 1,048,576 tokens. "
    "Rows of more than 512 tokens measured before 2026-12-29 were launched from the "
    "host, and are kept within that 1.6%."
)


@dataclass(frozen=True)
class ViewField:
    """One Rust config field a :class:`ConfigView` is drawn by.

    ``field`` is the name ``simulator kernel-list`` gives it among the kind's
    config fields; ``label`` is what the page calls it; ``doc`` says what its
    values mean.
    """

    field: str
    label: str
    doc: str


@dataclass(frozen=True)
class ConfigView:
    """A chart drawn from several kernel configs of a kind at once.

    The configs a deployment builds for one leaf that differ only in
    ``series`` are one chart: one line per config, over the config's sweep
    axis. ``series`` values are positions in an order, 0 first; line ``n``
    reads ``label n+1`` and position 0, which leads the order, is drawn
    strongest. ``workload`` is picked with a selector. The page knows only
    these roles, never the kind.
    """

    title: str
    summary: str
    series: ViewField
    workload: ViewField


#: Expert compute split over expert-parallel ranks. The simulator folds each
#: step's routed demand onto the EP ranks and orders the ranks by active
#: experts, then routed rows (``fold_layerwise_expert_counts`` in
#: ``simulator/kernel/routing.rs``); it builds one config per position in
#: that order (``folded_rank_position``), all from one ``expert_demand``.
EP_RANKS_BY_LOAD = ConfigView(
    title="EP ranks by load",
    summary=(
        "One line per expert-parallel rank of one routing. The simulator draws "
        "each step's routed tokens from the routing, folds them onto the ranks and "
        "orders the ranks by load, so a line is a position in that order, not a "
        "physical GPU."
    ),
    series=ViewField(
        field="folded_rank_position",
        label="Load rank",
        doc=(
            "Load rank 1 holds the most active experts, ties going to the most "
            "routed rows; the fold orders each layer's ranks this way and "
            "averages the layers position by position."
        ),
    ),
    workload=ViewField(
        field="expert_demand",
        label="Routing",
        doc=(
            "Where the routed demand comes from: a recorded token corpus, an "
            "expert-popularity file, or synthetic uniform or random routing."
        ),
    ),
)


@dataclass(frozen=True)
class KernelDoc:
    """What one kernel kind computes and how to read its numbers.

    ``method`` says how the kind's runners time it. A CUPTI-timed kind opens
    with :data:`CUPTI_METHOD` and adds only what is particular to it.
    ``reference`` is the module path of a PyTorch reference implementation, or
    None when a measured backend is itself the reference. ``view`` declares a
    chart over several of the kind's configs (:class:`ConfigView`), for a kind
    whose Rust config carries both of its fields. ``fuses_communication`` marks a
    kind that moves data between GPUs inside a launch that also computes (a GEMM
    fused with an all-gather, a MoE layer that dispatches and combines its own
    tokens): optimality keeps it a local kernel whose limit is never below its
    network bytes at the link. Such a kind module also defines ``work(args)``
    (:mod:`profiling.db.work`), the half of its work its row's metric family
    lacks.
    ``routed_experts`` marks a kind that runs routed MoE experts: its work is
    whatever the router put on this rank's experts, so optimality counts all of
    it as necessary (R6 is its own R5, local work only) instead of a model-level
    estimate of which experts a step reads.
    """

    title: str
    summary: str
    description: str
    category: str
    formula: tuple[str, ...]
    default_metric: str
    method: str
    subcategory: str | None = None
    caveats: tuple[str, ...] = ()
    reference: str | None = None
    view: ConfigView | None = None
    fuses_communication: bool = False
    routed_experts: bool = False

    def __post_init__(self) -> None:
        # A one-item tuple without its trailing comma is a bare string, which
        # the public API would serve as a string where readers expect a list.
        for name in ("formula", "caveats"):
            if not isinstance(getattr(self, name), tuple):
                raise TypeError(f"KernelDoc.{name} must be a tuple of strings")


def kernel_doc(kernel_kind: str) -> KernelDoc | None:
    """The ``DOC`` of ``profiling/kernels/<kernel_kind>.py``, or None if it has none."""

    import importlib

    try:
        module = importlib.import_module(f"profiling.kernels.{kernel_kind}")
    except ModuleNotFoundError:
        return None
    return getattr(module, "DOC", None)


def kind_vocabulary() -> dict:
    """Each registered kind's title, category, ``fuses_communication`` and
    ``routed_experts`` flags, and the categories in order.

    What a view needs to name a kernel and group it by family. ``analyze
    serve`` serves it as ``GET /api/analyzer/v1/kernel-kinds``, so the UI groups
    and labels kinds from these DOCs, not from a table of its own.
    """

    from profiling.db.registry import iter_kernel_profiler_specs

    kinds = sorted({spec.kernel_kind for spec in iter_kernel_profiler_specs()})
    docs = {kind: kernel_doc(kind) for kind in kinds}
    return {
        "schema_version": 1,
        "categories": list(CATEGORIES),
        "kinds": {
            kind: {
                "title": doc.title,
                "category": doc.category,
                "fuses_communication": doc.fuses_communication,
                "routed_experts": doc.routed_experts,
            }
            for kind, doc in docs.items()
            if doc is not None
        },
    }
