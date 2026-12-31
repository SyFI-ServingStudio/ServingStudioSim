"""Time vLLM Neuron's compiled forward by running the released engine (``compiled_decoder_graph``).

One engine run times one prefill and one decode bucket. The engine gets those two buckets and
the largest of each kind, which it requires, and runs a count in the smallest bucket that holds
it. It prefills every waiting prompt before it decodes (``NeuronScheduler.schedule``), so all the
requests it has at once end up in one decode: ``workload`` keeps them within the bucket asked
for, and the prompts within theirs. A warm-up pass comes first.

The engine reads its weights and geometry from a checkpoint, so ``CHECKPOINT_ENV`` names one of
the spec's geometry. The raw trace, its export and the engine's arguments stay under
``ARTIFACTS_ENV``: they are what a row can be checked against.

Checked without a Trainium host: the grouping, the engine's arguments and the reading of a
trace. Not yet run on one: the engine, the trace export, and whether the ranks of an execution
share an ``exec_id`` in this release (if they do not, every row is refused).
"""

from __future__ import annotations

import importlib.metadata
import json
import multiprocessing
import os
import uuid
from concurrent.futures import ProcessPoolExecutor
from itertools import zip_longest
from pathlib import Path
from statistics import median
from typing import Any

from profiling.db.args import DType
from profiling.profilers.neuron import executions, export_trace, split_phases
from profiling.runners.exceptions import ProfilerNotImplemented
from profiling.runners.metrics import ComputeMetrics, RunnerResult

CHECKPOINT_ENV = "VIBESIM_COMPILED_GRAPH_CHECKPOINT"
ARTIFACTS_ENV = "VIBESIM_COMPILED_GRAPH_ARTIFACTS"
_PROMPT_TOKENS = 16
_OUTPUT_TOKENS = 32
_MIN_PREFILLS = 8
# Of the trace buffer; a run needs far fewer.
_TRACE_EVENTS_PER_CORE = 4_000_000

_provenance: dict[str, str] = {}


def profile_batch(kwargs_list: list[dict[str, Any]]) -> list[RunnerResult]:
    """Time every spec; the specs of one deployment share engine runs, two by two."""
    results: list[RunnerResult | None] = [None] * len(kwargs_list)
    for pair in engine_runs(kwargs_list):
        try:
            times = _run(kwargs_list[next(iter(pair.values()))], pair, kwargs_list)
        except Exception as error:
            for index in pair.values():
                results[index] = RunnerResult(error=f"{type(error).__name__}: {error}")
            continue
        for phase, index in pair.items():
            spec = kwargs_list[index]
            results[index] = RunnerResult.of(metrics(spec, median(times[phase])))
            _provenance[_key(spec)] += f"; median of {len(times[phase])}"
    return [result or RunnerResult(error="not run") for result in results]


def row_provenance(**spec: Any) -> str | None:
    return _provenance.get(_key(spec))


def engine_runs(specs: list[dict[str, Any]]) -> list[dict[str, int]]:
    """The engine runs that cover ``specs``: phase to spec index, at most one of each phase."""
    deployments: dict[str, dict[str, list[int]]] = {}
    for index, spec in enumerate(specs):
        deployment = {
            name: value for name, value in spec.items() if name not in ("phase", "bucket")
        }
        phases = deployments.setdefault(_key(deployment), {"prefill": [], "decode": []})
        phases[spec["phase"]].append(index)
    return [
        {
            phase: index
            for phase, index in (("prefill", prefill), ("decode", decode))
            if index is not None
        }
        for phases in deployments.values()
        for prefill, decode in zip_longest(phases["prefill"], phases["decode"])
    ]


def engine_arguments(spec: dict[str, Any], prefill: int, decode: int, profiles: Path) -> dict:
    """The arguments of ``vllm.LLM`` whose programs are those of ``spec``'s deployment."""
    context, slots = spec["max_model_len"], spec["max_num_seqs"]
    return {
        "dtype": "bfloat16",
        "tensor_parallel_size": spec["tp_size"],
        "max_model_len": context,
        # No less, or the engine cuts a prompt into segments, which is another program.
        "max_num_batched_tokens": context,
        "max_num_seqs": slots,
        "block_size": spec["block_size"],
        "num_gpu_blocks_override": spec["kv_blocks"],
        "enable_prefix_caching": False,
        "skip_tokenizer_init": True,
        "profiler_config": {"profiler": "cuda"},  # the engine's name for its own profiler
        "additional_config": {
            "neuron_config": {
                "num_batched_tokens_buckets": sorted({prefill, context}),
                "num_seqs_buckets": sorted({decode, slots}),
            },
            "neuron_profiler": {
                "output_dir": str(profiles),
                "activities": ["system_profile"],
                "neuron_cores": list(range(spec["tp_size"])),
                "sys_trace_max_events_per_nc": _TRACE_EVENTS_PER_CORE,
            },
        },
    }


def workload(prefill: int, decode: int) -> tuple[int, int, int]:
    """The (rounds, requests of a round, tokens of a prompt) that run only these two buckets.

    More requests at once would decode in the largest bucket, and a longer prompt would prefill
    in it: one program of each phase all the same, so the trace could not tell.
    """
    return -(-_MIN_PREFILLS // decode), decode, min(_PROMPT_TOKENS, prefill)


def check_checkpoint(config: dict[str, Any], spec: dict[str, Any]) -> None:
    """Refuse a checkpoint whose compiled programs would not be ``spec``'s."""
    heads = config["num_attention_heads"]
    found = {
        "num_layers": config["num_hidden_layers"],
        "hidden_size": config["hidden_size"],
        "num_heads": heads,
        "num_kv_heads": config["num_key_value_heads"],
        "head_dim": config.get("head_dim") or config["hidden_size"] // heads,
        "intermediate_size": config["intermediate_size"],
        "vocab_size": config["vocab_size"],
    }
    wrong = {name: value for name, value in found.items() if value != spec[name]}
    if wrong or config["architectures"] != ["LlamaForCausalLM"]:
        raise ValueError(f"the checkpoint is {config['architectures']} with {wrong or found}")
    if config.get("attention_bias") or config.get("mlp_bias") or config.get("quantization_config"):
        raise ValueError("the checkpoint has biases or is quantized")


def metrics(spec: dict[str, Any], time_ms: float) -> ComputeMetrics:
    """One rank's share of the logical work (the kind's ``DOC.formula``) over the time."""
    decode = spec["phase"] == "decode"
    tokens, hidden, layers = spec["bucket"], spec["hidden_size"], spec["num_layers"]
    queries, keys = (spec[name] * spec["head_dim"] for name in ("num_heads", "num_kv_heads"))
    rows = tokens if decode else 1
    pairs = tokens * spec["max_model_len"] if decode else tokens * (tokens + 1) // 2
    layer = hidden * (2 * queries + 2 * keys + 3 * spec["intermediate_size"])
    flops = 2 * tokens * layers * layer + 4 * layers * queries * pairs
    flops += 2 * rows * hidden * spec["vocab_size"]
    # Weights once; the KV the program reads (all of the context in a decode) and writes.
    kv_tokens = tokens * (spec["max_model_len"] + 1) if decode else tokens
    size = 2 * (layers * layer + hidden * spec["vocab_size"] + 2 * layers * keys * kv_tokens)
    ranks = spec["tp_size"]
    return ComputeMetrics(
        time_ms=time_ms,
        tflops=flops / ranks / (time_ms * 1e9),
        memory_bandwidth_gbps=size / ranks / (time_ms * 1e6),
    )


def _run(
    deployment: dict[str, Any], pair: dict[str, int], specs: list[dict[str, Any]]
) -> dict[str, list[float]]:
    if DType.from_value(deployment["dtype"]) != DType.BF16:
        raise ProfilerNotImplemented("the engine's weights are bf16 here")
    try:
        checkpoint, artifacts = Path(os.environ[CHECKPOINT_ENV]), Path(os.environ[ARTIFACTS_ENV])
    except KeyError as missing:
        raise ProfilerNotImplemented(f"set {missing}") from None
    check_checkpoint(json.loads((checkpoint / "config.json").read_text()), deployment)
    prefill = specs[pair["prefill"]]["bucket"] if "prefill" in pair else deployment["max_model_len"]
    decode = specs[pair["decode"]]["bucket"] if "decode" in pair else deployment["max_num_seqs"]
    root = artifacts / uuid.uuid4().hex
    root.mkdir(parents=True)
    arguments = engine_arguments(deployment, prefill, decode, root / "profiles")
    (root / "engine.json").write_text(json.dumps(arguments, indent=2))
    work = workload(prefill, decode)
    # An engine leaves its process in no state to start another.
    with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn")) as process:
        process.submit(_generate, str(checkpoint), arguments, work).result()
    runs = executions(export_trace(root / "profiles", root / "trace.json"), deployment["tp_size"])
    prefills, decodes = split_phases(runs, prompts=work[0] * work[1])
    version = importlib.metadata.version("vllm-neuron")
    for index in pair.values():
        _provenance[_key(specs[index])] = f"vllm-neuron {version}; run {root.name}"
    return {"prefill": prefills, "decode": decodes}


def _generate(checkpoint: str, arguments: dict[str, Any], work: tuple[int, int, int]) -> None:
    """The engine's whole life: start, warm up with one round, and trace all of them."""
    from vllm import LLM, SamplingParams

    rounds, requests, tokens = work
    llm = LLM(checkpoint, **arguments)
    inputs = [
        {"prompt_token_ids": [1000 + prompt + token for token in range(tokens)]}
        for prompt in range(requests)
    ]
    sampling = SamplingParams(
        temperature=0, max_tokens=_OUTPUT_TOKENS, ignore_eos=True, detokenize=False
    )
    llm.generate(inputs, sampling)
    llm.start_profile()
    try:
        for _ in range(rounds):
            llm.generate(inputs, sampling)
    finally:
        llm.stop_profile()


def _key(spec: dict[str, Any]) -> str:
    return json.dumps(spec, sort_keys=True, default=str)


__all__ = ["profile_batch", "row_provenance"]
