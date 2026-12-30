"""SGLang's BF16 grouped output projection, the down half of a low-rank ``o_proj``.

Backends of ``batched_gemm``. ``einsum("tgd,grd->tgr", attention_output, weight)`` over the
local head groups goes through ``_apply_wo_a_bf16_matmul`` (``srt/models/deepseek_v4.py``),
which picks the launch by forward mode and row count. The runner calls that function with
the flags of one mode, so each row holds whatever the engine launches for its shape. On
Blackwell, SM120 included:

- verify, 2-8 rows of 2 groups x 4096 -> 1024: two Triton launches (split-K partial sums,
  then the reduction);
- verify, any other shape: one ``torch.bmm`` that writes the token-major output;
- prefill below 4,096 rows: ``torch.einsum``, one ``bmm`` whose result is group-major.

``_project_wo_b`` then flattens the two trailing dimensions. That is a copy for the
group-major result and a view otherwise, so the flatten is in the timed call.

SGLang holds this weight in FP8 instead where DeepGEMM serves its block layout, and on SM100
it fuses the inverse RoPE into the call; neither is priced here.
"""

from __future__ import annotations

from typing import Any

from profiling.db.args import DType
from profiling.profilers.copies import COUNT_COPIES
from profiling.profilers.energy import Energy
from profiling.profilers.timer import Timer
from profiling.runners.exceptions import KernelLaunchFailed, OOMError, ProfilerNotImplemented
from profiling.runners.metrics import ComputeMetrics

# One BF16 rounding of the output and the order of the FP32 sums.
_REL_FROBENIUS_TOL = 5e-3


def validate(num_batches: int, m: int, n: int, k: int, dtype: DType | str) -> None:
    if DType.from_value(dtype) is not DType.BF16:
        raise ValueError(f"the grouped output projection is bf16, got {dtype!r}")
    if min(num_batches, m, n, k) < 1:
        raise ValueError(
            f"every size must be positive, got num_batches={num_batches} m={m} n={n} k={k}"
        )


def _profile(
    num_batches: int, m: int, n: int, k: int, dtype: DType | str, mode: str
) -> ComputeMetrics:
    validate(num_batches, m, n, k, dtype)
    try:
        import torch
        from sglang.srt.models.deepseek_v4 import _apply_wo_a_bf16_matmul
    except ImportError as exc:
        raise ProfilerNotImplemented("the runner needs SGLang (sglang_env)") from exc

    def run() -> ComputeMetrics:
        generator = torch.Generator(device="cuda").manual_seed(0)
        x, weight = (
            torch.randn(shape, dtype=torch.bfloat16, device="cuda", generator=generator)
            for shape in ((m, num_batches, k), (num_batches, n, k))
        )

        def call() -> Any:
            return _apply_wo_a_bf16_matmul(
                x,
                weight,
                is_decode=False,
                is_target_verify=mode == "verify",
                is_prefill=mode == "prefill",
                fast_path=True,
            ).flatten(1)

        output = call().float()
        expected = torch.einsum("tgd,grd->tgr", x.float(), weight.float()).flatten(1)
        error = float((output - expected).norm() / expected.norm())
        if output.shape != expected.shape or not error <= _REL_FROBENIUS_TOL:
            raise KernelLaunchFailed(
                f"grouped output projection: relative Frobenius error {error:.2e} exceeds "
                f"{_REL_FROBENIUS_TOL:.0e}"
            )
        del output, expected
        time_ms = Timer.cupti(call, warmup=3, copies=COUNT_COPIES)
        energy_j = Energy.perf(call, per_iter_time_ms=time_ms)
        seconds = time_ms / 1000.0
        return ComputeMetrics(
            time_ms=float(time_ms),
            tflops=2 * num_batches * m * n * k / seconds / 1e12,
            memory_bandwidth_gbps=2 * num_batches * (m * k + k * n + m * n) / seconds / 1e9,
            energy_j=float(energy_j),
        )

    try:
        with torch.inference_mode():
            return run()
    except KernelLaunchFailed:
        raise
    except Exception as exc:
        if exc.__class__.__name__ == "OutOfMemoryError":
            raise OOMError("the grouped output projection ran out of memory") from exc
        raise KernelLaunchFailed(f"the grouped output projection failed: {exc}") from exc


def profile_batched_gemm_sglang_grouped_o_proj_verify(
    num_batches: int, m: int, n: int, k: int, dtype: DType | str
) -> ComputeMetrics:
    return _profile(num_batches, m, n, k, dtype, "verify")


def profile_batched_gemm_sglang_grouped_o_proj_prefill(
    num_batches: int, m: int, n: int, k: int, dtype: DType | str
) -> ComputeMetrics:
    return _profile(num_batches, m, n, k, dtype, "prefill")
