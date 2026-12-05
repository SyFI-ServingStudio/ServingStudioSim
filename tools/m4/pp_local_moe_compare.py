"""Measure EP1 TRT-LLM routed experts on the PP predictor's exact histograms.

Run in the vLLM profiler image. Loading the original weights lets the oracle
check a first, middle, and final token of each shape against FP32 before CUPTI.
"""

import argparse
import json
from contextlib import nullcontext
from pathlib import Path

import torch
from flashinfer.autotuner import autotune

from profiling.profilers.timer import Timer
from profiling.runners import tactic_labels
from profiling.runners.autotune_cache import autotune_cached
from profiling.runners.moe import mxfp4_fused_moe as fused
from profiling.runners.moe.mxfp4_fused_moe_reference import mxfp4_fused_moe_reference


def check(call, weights):
    ids, routing = call["topk_ids"]
    rows = [0, len(ids) // 2, len(ids) - 1]
    output = fused._call(call)[rows].float()
    # The unswizzled scale tensor uses the token dimension as its first axis.
    scale = call["hidden_states_scale"].view(torch.uint8).reshape(len(ids), -1)
    expected = mxfp4_fused_moe_reference(
        torch,
        hidden=call["hidden_states"].view(torch.uint8)[rows].view(torch.float8_e4m3fn),
        hidden_scale=scale[rows],
        w13=weights["w13"],
        w13_scale=weights["w13_scale"],
        w2=weights["w2"],
        w2_scale=weights["w2_scale"],
        topk_ids=ids[rows],
        topk_weights=routing[rows],
        local_offset=0,
        num_local=weights["w13"].shape[0],
        clamp_limit=fused.SWIGLU_LIMIT,
        requantize_intermediate=True,
    )
    error = float((expected - output).norm() / expected.norm().clamp_min(1e-30))
    if not error <= 0.06:
        raise ValueError(f"TRT-LLM routed MoE failed FP32 comparison: relative L2 {error}")
    return error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    sizes = (512, 1024, 2048, 4096, 8192)
    parser.add_argument("--tokens", type=int, nargs="+", choices=sizes, default=sizes)
    args = parser.parse_args()
    histograms = json.loads(args.work.read_text())["units"][0]["specs"]
    cases = []
    for hist in histograms:
        n = hist["num_tokens"]
        if n not in args.tokens:
            continue
        spec = dict(
            num_tokens=n,
            hidden_size=hist["hidden_size"],
            intermediate_size=hist["intermediate_size"],
            num_experts=hist["num_experts"],
            num_local_experts=hist["num_experts"],
            top_k=hist["top_k"],
            input_dtype="bf16",
            weight_format="mxfp4_e2m1",
            group_size=32,
            routing_method="precomputed_dsv4",
            n_group=1,
            topk_group=1,
            routed_scaling_numerator=1,
            routed_scaling_denominator=1,
            per_expert_batches=hist["per_slot_rows"],
        )
        _, call, weights = fused._build_case(fused._validate_args(**spec), keep_checkpoint=True)
        cases.append((n, call, weights))
    for mode in ("default", "tuned"):
        # Tune only the shape being compared. Keep the same bucket active when
        # loading and timing its winner. Report each result before the next tune.
        for n, call, weights in reversed(cases):
            scope = nullcontext()
            if mode == "tuned":
                settings = dict(tuning_buckets=(n,), cuda_graph_profile_replays=1)
                with autotune_cached(autotune, tactic_labels.mxfp4_fused_moe(), **settings):
                    fused._call(call)
                scope = autotune(tune_mode=False, **settings)
            with scope:
                error = check(call, weights)
                ms = Timer.cupti(
                    lambda: fused._call(call),
                    warmup=3,
                    rep=20,
                    clear_l2_bytes=256 << 20,
                    interval_union=True,
                )
            print(
                json.dumps(dict(mode=mode, rows=n, routed_ms=ms, sampled_rel_l2=error)), flush=True
            )


if __name__ == "__main__":
    main()
