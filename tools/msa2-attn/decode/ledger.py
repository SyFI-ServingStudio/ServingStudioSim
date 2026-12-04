"""Price each physical stage of the complete unmodified logical launch with CUPTI."""

from profiling.profilers.timer import Timer
from profiling.runners.attention.sparse_shared_kv_decode import make_launch
from profiling.runners.attention.sparse_shared_kv_inputs import make_inputs

for r, c, h, g, names in [
    (1, 2048, 16, 1, ("_warp", "_merge")),
    (9, 32768, 16, 9, ("_decode", "_merge")),
    (9, 32768, 128, 9, ("_decode", "_merge")),
    (72, 32768, 128, 9, ("_ws",)),
    (512, 262144, 16, 1, ("_decode",)),
    (512, 262144, 128, 1, ("_ws",)),
]:
    fn = make_launch(make_inputs(r, c, h, 256, 192, 16, 128, g), 16)
    fn()
    for name in (None, *names):
        us = 1000 * Timer.cupti(
            fn, kernel_name=name, warmup=3, min_duration_ms=5, min_rep=12, max_rep=80
        )
        print(f"STAGE,{r}:{c}:{h}:{g},{name or 'total'},{us:.3f}", flush=True)
