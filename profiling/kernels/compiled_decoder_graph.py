"""One compiled forward of a dense decoder, from input ids to sampled tokens.

Wire string: ``"compiled_decoder_graph"`` -- matches Rust ``KernelSpec::KIND`` in
``simulator/kernel/kernels/compiled_decoder_graph.rs``.

An engine that compiles its whole forward into one device program per input shape runs no
kernels a profiler could time apart, so the program is the unit, as ``mega_moe`` is one.
vLLM Neuron calls ``torch.compile(NeuronForwardAdapter, fullgraph=True)``: one graph holds
the token gather, every layer with its collectives, the lm_head, the sampler and the update
of the per-slot state. A simulator program that prices a row of this kind prices none of
those beside it. Outside the graph are the scheduler, the copy of the step's inputs to the
device and the read of the sampled tokens; they are host time.

A row is one execution on the whole tensor-parallel group, from the first core's start to
the last core's end. The graph is static: it runs its padded shape whatever the rows in it
hold, so the number of real tokens is not an argument. Every argument changes the program;
its doc names what in the program it sets.
"""

from __future__ import annotations

from dataclasses import dataclass

from profiling.db.args import DType, KernelArgs
from profiling.db.doc import BackendDoc, KernelDoc, arg
from profiling.db.outlier import BatchOutlierPolicy
from profiling.db.registry import (
    BackendSupport,
    KernelProfilerSpec,
    MetricFamily,
    RunnerRef,
    register,
)

KIND = "compiled_decoder_graph"


@dataclass(frozen=True)
class CompiledDecoderGraphArgs(KernelArgs):
    phase: str = arg(
        doc="prefill: one whole prompt, sampled at its last token. decode: one token per request."
    )
    bucket: int = arg(
        unit="tokens or requests",
        doc="The padded input: tokens of the prompt in a prefill, requests in a decode.",
    )
    max_model_len: int = arg(
        unit="tokens",
        doc="Longest context: the width of the token store and of each request's block table.",
    )
    max_num_seqs: int = arg(
        unit="requests",
        doc="Request slots: the rows of the token store and of every per-request state vector.",
    )
    kv_blocks: int = arg(unit="blocks", doc="Blocks of each layer's KV pool, an input tensor.")
    block_size: int = arg(unit="tokens", doc="Tokens of one KV block.")
    num_layers: int = arg(unit="layers", doc="Decoder layers in the program.")
    hidden_size: int = arg(unit="elements", doc="Width of a hidden row.")
    num_heads: int = arg(unit="heads", doc="Query heads over all ranks.")
    num_kv_heads: int = arg(unit="heads", doc="KV heads over all ranks.")
    head_dim: int = arg(unit="elements", doc="Width of one head.")
    intermediate_size: int = arg(unit="elements", doc="Width of the gated MLP over all ranks.")
    vocab_size: int = arg(unit="tokens", doc="Rows of the embedding and of the lm_head.")
    tp_size: int = arg(
        unit="ranks", doc="Tensor-parallel ranks: shard widths and every collective."
    )
    dtype: DType = arg(doc="Element type of weights, activations and KV cache.")


DOC = KernelDoc(
    title="Compiled decoder graph",
    summary=(
        "A dense decoder's whole forward as one compiled device program: embedding, layers, "
        "tensor-parallel collectives, lm_head and sampling."
    ),
    description=(
        "The decoder is pre-norm with RMSNorm, grouped-query attention with rotary positions "
        "over a paged KV cache, and a gated MLP, without biases or query-key norms. The engine "
        "compiles one program per padded input shape and runs it on every rank of the group. "
        "One row is one execution of one program, collectives and sampling included."
    ),
    category="Other",
    formula=(
        "rows = 1 in a prefill, bucket in a decode",
        "pairs = bucket · (bucket + 1) / 2 in a prefill, bucket · max_model_len in a decode",
        "FLOPs = 2 · bucket · num_layers · hidden_size · ((2 · num_heads + 2 · num_kv_heads) · "
        "head_dim + 3 · intermediate_size) + 4 · num_layers · num_heads · head_dim · pairs + "
        "2 · rows · hidden_size · vocab_size",
        "tflops and memory_bandwidth_gbps are one rank's share of the group's",
    ),
    default_metric="time_ms",
    method=(
        "The unmodified engine runs prompts; the runtime's system trace gives every core's "
        "execution interval. One execution is the union of its cores' intervals, and the row is "
        "the median execution of the program."
    ),
    caveats=(
        "Never add a communication, lm_head or sampling kernel to a row: the program has them.",
        "Energy is not measured and is stored as 0.",
        "Only a measured shape has a time; there is no interpolation between shapes.",
    ),
)


register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="vllm_neuron",
        table_name=KIND,
        args_schema=CompiledDecoderGraphArgs,
        runner_ref=RunnerRef(
            module_name="profiling.runners.compiled_decoder_graph_vllm_neuron",
            function_name="profile_batch",
        ),
        row_provenance_ref=RunnerRef(
            module_name="profiling.runners.compiled_decoder_graph_vllm_neuron",
            function_name="row_provenance",
        ),
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        supports=BackendSupport(compute=frozenset({DType.BF16}), vendor="AWS"),
        subprocess_env="vllm_neuron_env",
        gpu_count_fn=lambda spec: spec["tp_size"],
        list_native=True,
        doc=BackendDoc(
            summary=(
                "vLLM Neuron as released, unpatched, with its default on-device sampler "
                "(top-k of at most 256, not greedy-only) and whole-prompt prefill."
            ),
            url="https://github.com/vllm-project/vllm-neuron",
        ),
    )
)
