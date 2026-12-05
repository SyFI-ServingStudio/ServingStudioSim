"""Process-local study curves. Never persist estimates in the profiling DB."""
import os
if 'M4_SCALE_CURVES' in os.environ:
    from pathlib import Path
    import csv
    import sys
    from bisect import bisect_left
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from profiling import perf_api
    from profiling.runners.metrics import ComputeMetrics

    with open(os.environ['M4_SCALE_CURVES']) as f:
        by_width = {}
        for row in csv.DictReader(f):
            ep = int(row['ep'])
            by_width.setdefault(ep, {})[int(row['tokens'])] = float(row.get('modeled_ms',row['local_ms']))

    def local_ms(ep, tokens):
        data = by_width[ep]
        if tokens in data:
            return data[tokens]
        axis = sorted(data)
        i = bisect_left(axis, tokens)
        if i == len(axis):
            # At the largest shape all experts are active and FLOPs grow with t.
            return data[axis[-1]] * tokens / axis[-1]
        if tokens == 0:
            return 0.
        if i == 0:
            raise ValueError(f'invalid token count {tokens}')
        a,b = axis[i-1:i+1]
        return data[a] + (data[b]-data[a]) * (tokens-a) / (b-a)

    original_times = perf_api.get_mega_moe_times
    original_missing = perf_api.count_missing_mega_moe
    def is_scale(specs, kw):
        return specs and all(s['ep_size'] in (16,32,64) and s['hidden_size']==7168 and s['num_experts']==384 and s['intermediate_size']==5120 and s['top_k']==4 and s['num_shared_experts']==1 for s in specs) and kw['gpu_name']=='NVIDIA B200' and kw['backend']=='deepgemm_sm100'

    def estimated_times(specs, **kw):
        if not is_scale(specs,kw):
            return original_times(specs, **kw)
        return [ComputeMetrics(local_ms(s['ep_size'],s['num_tokens']),0.,0.) for s in specs]

    def missing(specs, **kw):
        if not is_scale(specs,kw):
            return original_missing(specs, **kw)
        estimated_times(specs, **kw)
        return 0

    perf_api.get_mega_moe_times = estimated_times
    perf_api.count_missing_mega_moe = missing
