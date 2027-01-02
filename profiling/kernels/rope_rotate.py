"""RoPE on the end of every head of one tensor, or its inverse."""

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

KIND = "rope_rotate"


@dataclass(frozen=True)
class RopeRotateArgs(KernelArgs):
    num_tokens: int = arg(unit="tokens", doc="Rows of the tensor, each at its own position.")
    num_heads: int = arg(unit="heads", doc="Heads per row that are rotated.")
    output_heads: int = arg(
        unit="heads",
        doc=(
            "Heads per row of the output tensor. Above num_heads, a query is copied into it, and "
            "an attention output is turned back in it."
        ),
    )
    head_dim: int = arg(unit="elements", doc="Elements per head.")
    rope_dim: int = arg(unit="elements", doc="Elements at the end of each head that are rotated.")
    inverse: bool = arg(doc="Whether the rotation is undone (attention output) or applied (query).")
    dtype: DType = arg(doc="Element type of the tensor.")


DOC = KernelDoc(
    title="RoPE on the end of every head",
    summary=(
        "Turn the last rope_dim elements of each head by the row's position, or turn them back."
    ),
    description=(
        "Sparse MLA over a compressed cache keeps keys and values in one latent, whose end is "
        "rotated. The query is rotated the same way before the attention, and the attention's "
        "output, a mix of rotated values, is turned back after it. Both work in place. When the "
        "attention kernel wants more heads than the rank has, the rotated query is then copied "
        "into the first num_heads heads of a wider tensor. vllm_mla_rope is another operation: "
        "it splits a query projection, rotates its RoPE part and rewrites the whole query in the "
        "layout of vLLM's attention."
    ),
    category="Attention",
    subcategory="Compressed sparse MLA",
    formula=(
        "y[t, h, −rope_dim:] = x[t, h, −rope_dim:] · e^(±i·position[t]·θ), other elements "
        "unchanged",
        "GB/s = 4 · num_tokens · num_heads · (rope_dim, plus head_dim with a copy) / time",
    ),
    default_metric="time_ms",
    method=(
        f"{CUPTI_METHOD} One launch, or two with the copy. The heads are checked "
        "against a PyTorch rotation, and the heads past num_heads must stay as they were."
    ),
    caveats=(
        "A zero fill of the wider tensor would be a launch of its own and is not in the row.",
    ),
    reference=None,
)


register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="sglang_jit",
        supports=BackendSupport(compute=frozenset({DType.BF16})),
        runner_ref=RunnerRef(
            module_name="profiling.runners.attention.rope_rotate_sglang",
            function_name="profile_rope_rotate_sglang_jit",
        ),
        table_name=KIND,
        args_schema=RopeRotateArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="sglang_env",
        doc=BackendDoc(
            summary=("SGLang's fused_rope_inplace, and the copy of the query into a padded one."),
            url="https://github.com/sgl-project/sglang/blob/main/python/sglang/kernels/ops/attention/dsv4/norm_rope.py",
        ),
    )
)

register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="sglang_fused_rope",
        supports=BackendSupport(compute=frozenset({DType.BF16})),
        runner_ref=RunnerRef(
            module_name="profiling.runners.attention.rope_rotate_sglang",
            function_name="profile_rope_rotate_sglang_fused_rope",
        ),
        table_name=KIND,
        args_schema=RopeRotateArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="sglang_hy41_env",
        doc=BackendDoc(
            summary=(
                "SGLang's apply_rope_with_cos_sin_cache_inplace, the rotation of its general MLA "
                "path. The same launch turns the row's one key head, as MLA calls it. Forward only."
            ),
            url="https://github.com/sgl-project/sglang/blob/main/python/sglang/kernels/jit/csrc/elementwise/rope.cuh",
        ),
    )
)

__all__ = ["KIND", "RopeRotateArgs"]
