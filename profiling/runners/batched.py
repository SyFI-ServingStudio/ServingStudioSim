"""Single-spec → list runner adapter.

The L1 runner contract is ``run(kwargs_list: list[dict]) -> list[RunnerResult]``
(1:1, in order). Most runners are single-GPU compute kernels whose only expensive
setup — the worker subprocess + CUDA context — is already amortized once per chunk
by the execution backend, so their per-spec call is a cheap in-process launch.
``batched`` wraps such a single-spec ``profile_X(**kwargs) -> Metrics`` function
into the list contract without touching its body: it loops the specs, capturing
per-item errors so one bad shape doesn't sink the rest (the same resilience the
worker loop used to provide). The allocator starts empty for every spec: a kernel's time
can follow where its buffers lie (a grouped GEMM on H200 by 5-10%), and leftovers of the
specs before it would decide that. Multi-GPU comm runners, whose rank-group launcher is
expensive per call, instead implement the list contract natively to spawn once.

Loaded only inside the worker subprocess (via ``KernelProfilerSpec.load_list_runner``),
so torch is imported lazily to preserve the no-eager-torch-in-main-process invariant.
"""

from __future__ import annotations

import gc
from collections.abc import Callable

from profiling.instrument import span
from profiling.runners.metrics import Metrics, RunnerResult, take_doubts

SingleSpecFn = Callable[..., Metrics]
ListRunner = Callable[[list[dict]], list[RunnerResult]]


def batched(single_fn: SingleSpecFn) -> ListRunner:
    """Adapt a single-spec runner to the ``list[dict] -> list[RunnerResult]`` contract.

    Each item is run independently; a failure is captured as a ``RunnerResult``
    error (with the CUDA cache emptied) rather than aborting the batch. Output is
    exactly one result per input, in order.
    """

    def run(kwargs_list: list[dict]) -> list[RunnerResult]:
        results: list[RunnerResult] = []
        for kwargs in kwargs_list:
            # One span per spec. Subtracting the spec's CUPTI capture (already
            # in the cupti trace) leaves the per-spec cost that is not the
            # measurement: input allocation, JIT, the energy window when on.
            with span("spec", fn=single_fn.__name__) as extra:
                _empty_allocator()
                take_doubts()  # Of a spec that failed after it.
                try:
                    metrics = single_fn(**kwargs)
                    results.append(RunnerResult(metrics=metrics, **take_doubts()))
                except Exception as exc:  # noqa: BLE001 — capture per-item, keep the batch alive
                    results.append(RunnerResult(error=str(exc)))
                    extra["failed"] = True
        return results

    return run


def _empty_allocator() -> None:
    """Free the buffers of the spec before (torch is imported lazily)."""
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        gc.collect()
        torch.cuda.empty_cache()
