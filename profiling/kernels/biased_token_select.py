"""Logits on their way to a greedy token: add a bias, store them, pick the largest."""

from __future__ import annotations

from dataclasses import dataclass

from profiling.db.args import DType, KernelArgs
from profiling.db.doc import CUPTI_METHOD, BackendDoc, KernelDoc, arg
from profiling.db.outlier import BatchOutlierPolicy
from profiling.db.registry import (
    BackendSupport,
    KernelProfilerSpec,
    MetricFamily,
    RunnerRef,
    register,
)

KIND = "biased_token_select"


@dataclass(frozen=True)
class BiasedTokenSelectArgs(KernelArgs):
    num_rows: int = arg(unit="rows", doc="Rows of logits.")
    width: int = arg(unit="tokens", doc="Vocabulary columns of a row: all, or one rank's shard.")
    has_bias: bool = arg(doc="Whether the call adds a second logits tensor of the same shape.")
    returns_argmax: bool = arg(
        doc="Whether the call returns the column of each row's largest value."
    )
    input_dtype: DType = arg(doc="Element type of the logits and the bias.")
    store_dtype: DType = arg(doc="Element type the logits are stored in.")


DOC = KernelDoc(
    title="Biased logits store and token choice",
    summary="Add a bias to logits, store them, and pick each row's largest, each only if asked.",
    description=(
        "A speculative drafter with a Markov head samples a token, turns it into a bias, adds that "
        "to the next position's logits and samples again. With the vocabulary split over ranks, "
        "each rank adds and stores its shard, an all-gather joins the shards, and the full width "
        "is stored and searched. The two sides of the all-gather are separate launches, so a row "
        "is one of them. A plain copy of logits to another element type is the same call "
        "with neither a bias nor a choice."
    ),
    category="Other",
    formula=(
        "stored = logits + bias; token = argmax(stored)",
        "GB/s = num_rows · width · (input bytes · (2 with a bias) + store bytes) / time",
    ),
    default_metric="memory_bandwidth_gbps",
    method=(
        f"{CUPTI_METHOD} Every launch of the call counts: one without a choice, two with it (the "
        "largest of each block, then of the row). The stored logits and the tokens are checked "
        "bit for bit against PyTorch."
    ),
    caveats=(
        "Requests are greedy. The kernel also has a branch that samples at a temperature, "
        "which no measured row takes.",
        "The all-gather between the two sides is not in any row of this kind.",
    ),
    reference=None,
)

for _backend, _function, _summary, _path in (
    (
        "sglang_triton",
        "profile_biased_token_select_sglang_triton",
        "The launches of SGLang's MarkovSampleStep on one side of its all-gather (Triton).",
        "speculative/dspark/markov_sample.py",
    ),
    (
        "sglang_cast",
        "profile_biased_token_select_sglang_cast",
        "SGLang's cast_to_float32_logits (Triton): bf16 logits to fp32, no bias and no choice.",
        "activation/softcap.py",
    ),
):
    register(
        KernelProfilerSpec(
            kernel_kind=KIND,
            backend=_backend,
            supports=BackendSupport(compute=frozenset({DType.BF16, DType.FP32})),
            runner_ref=RunnerRef(
                module_name="profiling.runners.sampling.biased_token_select_sglang",
                function_name=_function,
            ),
            table_name=KIND,
            args_schema=BiasedTokenSelectArgs,
            metric_family=MetricFamily.COMPUTE,
            batch_outlier_policy=BatchOutlierPolicy(),
            subprocess_env="sglang_env",
            doc=BackendDoc(
                summary=_summary,
                url=f"https://github.com/sgl-project/sglang/blob/main/python/sglang/kernels/ops/{_path}",
            ),
        )
    )

__all__ = ["KIND", "BiasedTokenSelectArgs"]
