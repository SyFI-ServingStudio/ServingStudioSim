"""CUPTI active time with an explicitly sized read displacement before every call."""

from profiling.profilers.cupti_kernel_profiler import profile_kernel_for_duration


def cold_us(launch, flush_mib=256, *, max_iter=48):
    summary = profile_kernel_for_duration(
        launch,
        clear_l2_before_run=True,
        clear_l2_between_launches=True,
        clear_l2_bytes=flush_mib << 20,
        num_warmup=2,
        estimate_iter=6,
        min_duration_ms=5,
        min_iter=12,
        max_iter=max_iter,
    )
    assert summary.clear_l2_bytes == flush_mib << 20 and summary.clear_l2_between_launches
    return summary.mean_ms * 1000
