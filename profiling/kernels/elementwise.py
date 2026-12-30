"""Element-wise kernel kind.

All Python-side per-kernel knowledge for ``elementwise`` lives here: the wire
string ``KIND``, the ``ElementwiseArgs`` schema, and the ``register(...)`` call
that wires this kernel into ``profiling.db.registry``.

Wire string: ``"elementwise"`` — matches Rust ``KernelSpec::KIND`` in
``simulator/kernel/kernels/elementwise.rs`` and the Python facade stem used
by ``profiling.facade`` to generate ``get_elementwise_times`` /
``count_missing_elementwise``.

Model (mirrors ``ref/profile/elementwise/elementwise_triton.py``): a generic
byte-level fan-in elementwise/reduce keyed by *total* ``input_size_bytes`` ->
``output_size_bytes`` (dtype-agnostic, ``uint8``). It covers MoE activation
(2N->N), local MoE reduce (xN->N), copy (N->N), and zero-fill (0->N). The
profiler keys directly by total bytes because the simulator already resolves
token batch shapes.

Shape split: the args here are the TOTAL byte sizes (the DB key and runner
kwargs). On the Rust side those totals are produced by folding a per-token byte
rate (static config) with ``num_tokens`` (the runtime sweep axis,
``Cache1DLinear``) — see the Rust ``enumerate``. So ``num_tokens`` and the
per-token rates never appear in this wire schema.

Importing this module has a side effect: it appends a ``KernelProfilerSpec``
row to the registry. The runner module
``profiling.runners.elementwise.triton`` is referenced lazily via ``RunnerRef``
so the main process never eager-imports torch/triton/cuda.
"""

from __future__ import annotations

from dataclasses import dataclass

from profiling.db.args import KernelArgs
from profiling.db.doc import CUPTI_METHOD, BackendDoc, KernelDoc, arg
from profiling.db.outlier import BatchOutlierPolicy
from profiling.db.registry import (
    BackendSupport,
    KernelProfilerSpec,
    MetricFamily,
    RunnerRef,
    register,
)

KIND: str = "elementwise"


@dataclass(frozen=True)
class ElementwiseArgs(KernelArgs):
    input_size_bytes: int = arg(unit="bytes", doc="Total input bytes for the operation.")
    output_size_bytes: int = arg(unit="bytes", doc="Total output bytes for the operation.")


DOC = KernelDoc(
    title="Elementwise byte pass",
    summary="Read the input bytes, if any, and write the output bytes.",
    description=(
        "The simulator prices small memory-bound steps by their bytes alone: a "
        "MoE activation reads 2N bytes and writes N, a reduction over k inputs "
        "reads kN, a copy reads N, and a zero fill reads nothing. The byte counts "
        "cover the whole batch. The triton and torch backends work on uint8 "
        "buffers and read exactly the input bytes: Triton takes any ratio, torch a "
        "whole number of inputs or an output 2, 4 or 8 times the input; the "
        "torch_strided_copy, torch_cat, torch_cat_transposed and torch_masked_fill "
        "backends price passes that write as many bf16 bytes as they read."
    ),
    category="Other",
    formula=(
        "fan-in = max(1, ⌊input_size_bytes / output_size_bytes⌋), or 0 for zero-fill",
        "GB/s = (input_size_bytes + output_size_bytes) / time",
    ),
    default_metric="memory_bandwidth_gbps",
    method=(
        f"{CUPTI_METHOD} Every backend runs five warm-ups before timing. Triton "
        "counts only the elementwise_fan_kernel or elementwise_zero_kernel launch; "
        "the eager backends count every launch of their PyTorch operation."
    ),
    caveats=(
        "The backends match byte counts, not values: Triton sums each fan-in, "
        "while torch uses bitwise_not for one input, amax for multiple inputs or an "
        "integer cast for a wider output.",
        "Input bytes past the last whole output-sized input are read by the Triton "
        "kernel in equal shares, in the same pass and as 4-byte words, and enter no "
        "output byte. The time follows the ratio without a step: on B200, with 80 MiB "
        "of output, 1.001 times as much input takes 5% longer than an equal input. "
        "A whole ratio needs no such read and is about 10% faster than one just under "
        "it (1.999 against 2); at 8 inputs, where the block size changes, 22%. "
        "An input shorter than the output is read by the leading blocks only.",
        "The Triton kernel's block size follows the fan-in alone: 4 KiB up to 3 "
        "inputs, 1 KiB up to 8, 512 bytes beyond. No engine launches this kernel, so "
        "the choice follows no production setting; on B200 it is at most 18% slower "
        "than the best block size at the shapes tried.",
    ),
    # No backend uses a separate PyTorch reference implementation.
    reference=None,
)


# Two main realizations of the one byte contract, and the choice is load-bearing at
# small sizes where both kernels are launch-bound: `triton` for a slot the
# framework hands to a Triton kernel (including torch-compile output), `torch`
# for a slot whose framework source is eager tensor arithmetic and so lands on
# TensorIterator. Picking `triton` for a torch-realized slot under-predicted a
# measured vLLM shared-expert gate application by 71.5%. A fused CUDA op such as
# vLLM's `act_and_mul_kernel` is neither, and belongs in its own kernel kind.
#
# Two more eager realizations exist only for a one-input copy (input bytes ==
# output bytes) and copy bf16 elements: `torch_strided_copy` for a copy whose
# source is a non-contiguous view, which TensorIterator cannot vectorize and so
# runs the legacy `elementwise_kernel` at about half the unary map's rate, and
# `torch_cat` for `torch.cat`, which runs `CatArrayBatchedCopy`. Pricing a
# vLLM strided core-output copy with the unary map under-predicted
# it by 55% at 7.8k tokens, and its cat over-predicted by 54%.
_SUMMARIES = {
    "triton": "Triton kernels: elementwise_fan_kernel sums the fan-in uint8 "
    "inputs and reads the rest beside them, elementwise_zero_kernel fills zeros.",
    "torch": "Eager PyTorch: bitwise_not for fan-in 1, amax over the inputs for "
    "more, copy_ into a wider integer dtype for an output 2, 4 or 8 times the "
    "input, zero_ for a fill.",
    "torch_strided_copy": "Eager PyTorch copy_ from a non-contiguous bf16 view "
    "(two planes of 256-byte rows transposed): the legacy direct_copy "
    "elementwise_kernel. Copies only.",
    "torch_cat": "Eager torch.cat of two bf16 halves: CatArrayBatchedCopy. Copies only.",
    "torch_cat_transposed": "Eager torch.cat of a transposed head-major bf16 tensor and a zero-width "
    "one: the strided CatArrayBatchedCopy. Copies of whole 16 KiB rows only.",
    "torch_masked_fill": "Eager masked_fill_ of bf16 rows with one mask value per row: the legacy "
    "elementwise_kernel, reading and writing every element. Whole 16 KiB rows only.",
    "torch_memcpy": "Eager contiguous bf16 copy_: one cudaMemcpyAsync device-to-device "
    "(a copy-engine memcpy record, captured with CUPTI's memcpy activity). Copies only.",
}

# Each eager realization is also registered with a `_vllm` suffix: the same
# runner in vLLM's pinned environment (its Torch build), for a model whose
# glue rows must come from the serving build.
_EAGER = (
    ("torch", "profiling.runners.elementwise.torch", "profile_elementwise"),
    (
        "torch_strided_copy",
        "profiling.runners.elementwise.torch",
        "profile_elementwise_strided_copy",
    ),
    ("torch_cat", "profiling.runners.elementwise.torch", "profile_elementwise_cat"),
)
# The two layout copies around vLLM's MLA attention: the concat of the head-major query, and the zeroing
# of the rows that selected no token.
_VLLM = (
    (
        "torch_cat_transposed",
        "profiling.runners.elementwise.torch",
        "profile_elementwise_cat_transposed",
    ),
    (
        "torch_masked_fill",
        "profiling.runners.elementwise.torch",
        "profile_elementwise_masked_fill",
    ),
)
# The contiguous copy DeepInfer issues (``kv_swa_cur.copy_(kv_swa)`` in
# v4_modules/attn.py) runs in DeepInfer's own environment.
_DEEPINFER = (
    ("torch_memcpy", "profiling.runners.elementwise.torch", "profile_elementwise_memcpy"),
)
for _backend, _runner_module, _function, _env in (
    ("triton", "profiling.runners.elementwise.triton", "profile_elementwise", None),
    ("triton_vllm", "profiling.runners.elementwise.triton", "profile_elementwise", "vllm_env"),
    *((b, m, f, None) for b, m, f in _EAGER),
    *((f"{b}_vllm", m, f, "vllm_env") for b, m, f in _EAGER + _VLLM),
    *((f"{b}_sglang", m, f, "sglang_env") for b, m, f in _EAGER[:1]),
    *((f"{b}_deepinfer", m, f, "deepinfer_env") for b, m, f in _DEEPINFER),
):
    _operation = _backend
    for _suffix in ("_vllm", "_sglang", "_deepinfer"):
        _operation = _operation.removesuffix(_suffix)
    _summary = _SUMMARIES[_operation]
    if _env == "vllm_env":
        _summary += " Run in vLLM's pinned environment."
    elif _env == "sglang_env":
        _summary += " Run in SGLang's environment."
    elif _env is not None:
        _summary += " Run in DeepInfer's environment."
    register(
        KernelProfilerSpec(
            kernel_kind=KIND,
            backend=_backend,
            # Byte-keyed / uint8 — dtype-agnostic.
            supports=BackendSupport(compute=None),
            runner_ref=RunnerRef(
                module_name=_runner_module,
                function_name=_function,
            ),
            table_name=KIND,
            args_schema=ElementwiseArgs,
            metric_family=MetricFamily.COMPUTE,
            batch_outlier_policy=BatchOutlierPolicy(),
            doc=BackendDoc(
                summary=_summary,
            ),
            subprocess_env=_env,
        )
    )
