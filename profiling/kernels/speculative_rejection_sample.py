"""Verify every request's draft tokens against the target's logits and sample its next token."""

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

KIND = "speculative_rejection_sample"


@dataclass(frozen=True)
class SpeculativeRejectionSampleArgs(KernelArgs):
    num_requests: int = arg(unit="requests", doc="Requests that verify their drafts.")
    logits_per_request: int = arg(
        unit="rows", doc="Logits rows of a request: its draft tokens plus the bonus token."
    )
    vocab_size: int = arg(unit="tokens", doc="Vocabulary size, the width of a logits row.")
    logits_dtype: DType = arg(doc="Element type of the logits.")


DOC = KernelDoc(
    title="Speculative rejection sampling",
    summary="Accept a prefix of each request's draft tokens, then sample the token after it.",
    description=(
        "vllm_triton takes four launches. The first reduces every draft position's logits row in "
        "vocabulary "
        "blocks, the second accepts drafts up to the first mismatch, the third reads one whole "
        "logits row per request to draw the token after the accepted drafts, and the fourth "
        "inserts that token. Requests are greedy, so the first launch keeps only the maximum "
        "of a block. Every draft is accepted, so every request reads its bonus row. "
        "The kernels read each request's temperature and seed from host memory, where vLLM "
        "keeps them; for small batches that sets most of the time. sglang_greedy only compares: it "
        "takes the largest entry of every logits row, accepts the drafts that agree, and writes "
        "the lengths and tokens the host reads."
    ),
    category="Other",
    formula=(
        "bytes = num_requests · logits_per_request · vocab_size · dtype size",
        "GB/s = bytes / time",
    ),
    default_metric="memory_bandwidth_gbps",
    method=(
        f"{CUPTI_METHOD} Three warm-up calls precede capture. The sampled tokens are "
        "compared with the argmax of every row, and all launches of the call are counted."
    ),
    caveats=(
        "A greedy request that rejects a draft skips the third launch's read, so a batch with "
        "rejections takes less time than the row (vllm_triton).",
        "Sampling at a temperature also sums the exponentials of each block; it is not measured.",
    ),
    reference=None,
)


register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="vllm_triton",
        supports=BackendSupport(
            compute=frozenset({DType.BF16}),
            min_compute_capability=(8, 0),
        ),
        runner_ref=RunnerRef(
            module_name="profiling.runners.sampling.speculative_rejection_sample_vllm_triton",
            function_name="profile_speculative_rejection_sample_vllm_triton",
        ),
        table_name=KIND,
        args_schema=SpeculativeRejectionSampleArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="vllm_env",
        doc=BackendDoc(
            summary="vLLM's rejection_sample, one-hot drafts (no draft logits).",
            url="https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py",
        ),
    )
)

register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="sglang_greedy",
        supports=BackendSupport(compute=frozenset({DType.FP32})),
        runner_ref=RunnerRef(
            module_name="profiling.runners.sampling.speculative_rejection_sample_sglang",
            function_name="profile_speculative_rejection_sample_sglang_greedy",
        ),
        table_name=KIND,
        args_schema=SpeculativeRejectionSampleArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="sglang_env",
        doc=BackendDoc(
            summary="The greedy accept at the end of SGLang's captured verify step.",
            url="https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/speculative/dspark_components/dspark_verify.py",
        ),
    )
)

__all__ = ["KIND", "SpeculativeRejectionSampleArgs"]
