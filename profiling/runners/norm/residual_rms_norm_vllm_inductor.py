"""residual_rms_norm as vLLM's Inductor-compiled block: the multi_add_rms_norm runner
with two addends, the sum stored as the new residual and the normalized rows in dtype
(no FP8 plane). Same compiled Triton reduction, same timing."""

from __future__ import annotations

from profiling.db.args import DType
from profiling.runners.metrics import ComputeMetrics
from profiling.runners.norm.multi_add_rms_norm_vllm_inductor import (
    profile_multi_add_rms_norm_vllm_inductor,
)


def profile_residual_rms_norm_vllm_inductor(m: int, hidden: int, dtype: DType | str) -> ComputeMetrics:
    return profile_multi_add_rms_norm_vllm_inductor(
        num_tokens=int(m),
        hidden_dim=int(hidden),
        num_addends=2,
        store_sum=True,
        store_normed=True,
        store_fp8=False,
        dtype=dtype,
    )
