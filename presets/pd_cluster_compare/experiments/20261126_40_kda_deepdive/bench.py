"""KDA deep dive: every KDA prefill backend, per-launch GPU time (torch.profiler / CUPTI).

Runs inside a profiler image with the wt-pd-cluster repo on PYTHONPATH, so operands and calls are the
profiler runners' own (profiling/runners/attention/kda_chunk_prefill_*.py). q/k/v are made dense before
timing for every backend (the served engines' planar layout), so no copy launch is in any time.

usage: python bench.py <out.json> <image: vllm|flashinfer>
Per case: list of launches (name, median us per call over REP calls, launches per call) and total.
"""
import dataclasses, importlib, json, statistics, sys, traceback

import torch
from torch.profiler import ProfilerActivity, profile

WARM, REP = 3, 5
HEADS = (8, 16, 32, 64)
# (num_tokens, max_sequence_length): single sequences, then multi-sequence batches.
SHAPES = [(1024, 1024), (4096, 4096), (16384, 16384), (65536, 65536), (131072, 131072),
          (32768, 1024), (32768, 4096)]


def per_launch(fn):
    for _ in range(WARM):
        fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(REP):
            fn()
        torch.cuda.synchronize()
    ev = [e for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA]
    ev.sort(key=lambda e: e.time_range.start)
    per = len(ev) // REP
    out = []
    for j in range(per):
        ts = [ev[i * per + j].device_time for i in range(REP)]
        out.append({"name": ev[j].name[:160], "us": statistics.median(ts)})
    return out, len(ev) % REP


def dense(op):
    """Dense q/k/v (the planar short-conv output): same values, the call's .contiguous() is a no-op."""
    return dataclasses.replace(op, q=op.q.contiguous(), k=op.k.contiguous(), v=op.v.contiguous())


def cases_vllm(dev):
    from profiling.runners.attention import kda_chunk_prefill_vllm_triton as tri
    from profiling.runners.attention import kda_chunk_prefill_flashkda as fk
    from profiling.runners.attention._gdn_common import load_required_callable
    chunk = load_required_callable(importlib.import_module, backend="x", module_name=tri._MODULE,
                                   callable_name=tri._CALLABLE)
    fwd, wss = fk.load_fwd(torch)

    def triton(T, L, H):
        s = tri.validate_args(T, L, 0, H, 128, "bf16")
        op = dense(tri.build_operands(torch, s, device=dev))
        return lambda: tri.invoke(chunk, op)

    def flashkda(T, L, H):
        s = fk.validate_args(T, L, 0, H, 128, "bf16")
        op = dense(fk.build_operands(torch, s, wss, device=dev))
        return lambda: fk.invoke(fwd, op, 128)

    return {"vllm_triton": triton, "flashkda": flashkda}


def cases_flashinfer(dev):
    from profiling.runners.attention import kda_chunk_prefill_flashinfer as fi
    from flashinfer.kda import recurrent_kda

    def make(backend_name, single_no_cu=False):
        def build(T, L, H):
            be = fi.CUTE_PERSISTENT if backend_name == "cute-dsl-persistent" else (
                fi.TIRX if backend_name == "tirx" else fi.CUTE_PERSISTENT)
            s = fi.validate_args(be, T, L, 0, H, 128, "bf16")
            op = fi.build_operands(torch, s, device=dev)  # already dense planes
            cu = None if (single_no_cu and T == L) else op.cu_seqlens

            # cake takes the state pool through ssm_state_indices, as vLLM's FlashInfer path passes it
            # (and as the session-split-profile-db-by-kind affine probe did).
            extra = {}
            if backend_name == "cake":
                extra["ssm_state_indices"] = torch.arange(op.initial_state.shape[0], dtype=torch.int32,
                                                          device=dev)

            def call():
                return recurrent_kda(q=op.q, k=op.k, v=op.v, g=op.g, beta=op.beta_logit, A_log=op.a_log,
                                     dt_bias=op.dt_bias, scale=128 ** -0.5, initial_state=op.initial_state,
                                     output_final_state=False, use_qk_l2norm_in_kernel=True,
                                     use_gate_in_kernel=True, lower_bound=fi.LOWER_BOUND, cu_seqlens=cu,
                                     output=op.output, beta_is_logit=True, backend=backend_name, **extra)
            call.roles = []
            if backend_name == "cake":
                from flashinfer import kda_prefill as KP
                with KP._observe_generated_affine_launches(lambda role, *a: call.roles.append(role)):
                    call()
                torch.cuda.synchronize()
            return call
        return build

    return {
        "fi_cute_persistent": make("cute-dsl-persistent"),
        "fi_tirx": make("tirx"),
        "fi_cute_dsl": make("cute-dsl"),
        "fi_cake": make("cake"),                         # with cu_seqlens: no in-GPU sequence split
        "fi_cake_affine": make("cake", single_no_cu=True),  # single sequence without cu_seqlens: affine split eligible
    }


def main():
    out, image = sys.argv[1], sys.argv[2]
    dev = torch.device("cuda", 0)
    print(torch.cuda.get_device_name(), flush=True)
    backends = cases_vllm(dev) if image == "vllm" else cases_flashinfer(dev)
    only = sys.argv[3].split(",") if len(sys.argv) > 3 else None
    res = []
    for name, build in backends.items():
        if only and name not in only:
            continue
        for T, L in SHAPES:
            for H in HEADS:
                rec = {"backend": name, "tokens": T, "seq_len": L, "heads": H}
                try:
                    fn = build(T, L, H)
                    launches, rem = per_launch(fn)
                    rec.update(launches=launches, total_us=sum(x["us"] for x in launches), uneven=rem,
                               roles=getattr(fn, "roles", None))
                except Exception as e:  # record and continue: not every backend takes every shape
                    rec["error"] = f"{type(e).__name__}: {e}"[:300]
                torch.cuda.empty_cache()
                res.append(rec)
                print(json.dumps({k: (round(v, 1) if isinstance(v, float) else v) for k, v in rec.items()
                                  if k != "launches"}), flush=True)
                json.dump(res, open(out, "w"), indent=1)


main()
