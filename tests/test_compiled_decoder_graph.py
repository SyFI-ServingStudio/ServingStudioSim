"""A compiled forward is one kernel, measured on whole Trainium2 chips and on nothing else.

``neuron-ls``, the worker process, the engine and the trace export are the seams: none of
them has run on a Trainium host yet.
"""

from __future__ import annotations

import json
import subprocess
import sys
import types
from pathlib import Path

import pytest

from profiling import perf_api
from profiling.container import images
from profiling.db.registry import find_kernel_profiler_spec, iter_kernel_profiler_specs
from profiling.db.table import MissingEntry
from profiling.exec import get_default_pool, local, neuron_ls
from profiling.exec.env import ProfileEnv
from profiling.gpu_policy import NO_GPU_ENV
from profiling.profilers.neuron import Execution, executions, split_phases
from profiling.runners import compiled_decoder_graph_vllm_neuron as runner
from profiling.runners.device import unsupported_device

KIND, BACKEND, CORE = "compiled_decoder_graph", "vllm_neuron", "AWS Trainium2 LNC2"
DEPLOYMENT = {
    "max_model_len": 512,
    "max_num_seqs": 128,
    "kv_blocks": 6782,
    "block_size": 32,
    "num_layers": 32,
    "hidden_size": 4096,
    "num_heads": 32,
    "num_kv_heads": 8,
    "head_dim": 128,
    "intermediate_size": 14336,
    "vocab_size": 128256,
    "tp_size": 4,
    "dtype": "bf16",
}


def _spec(phase: str, bucket: int, **changed) -> dict:
    return {"phase": phase, "bucket": bucket, **DEPLOYMENT, **changed}


def _chips(count: int = 2, busy: tuple[int, ...] = (), instance="trn2.48xlarge", lnc=2):
    return lambda: [
        {
            "neuron_device": chip,
            "neuroncore_ids": [4 * chip + core for core in range(4)],
            "logical_neuroncore_config": lnc,
            "memory_size": 96 << 30,
            "neuron_processes": [{"pid": 1}] if chip in busy else [],
            "instance_type": instance,
        }
        for chip in range(count)
    ]


@pytest.fixture(autouse=True)
def neuron_host(monkeypatch):
    for name in (NO_GPU_ENV, "NEURON_VISIBLE_DEVICES", "VIBESIM_PROFILE_GPUS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(neuron_ls, "_neuron_ls", _chips())
    for query in ("_nvidia_smi_xml", "_nvidia_smi_query"):
        monkeypatch.setattr(local, query, lambda *_: pytest.fail("asked nvidia-smi"))


# --- the cores ------------------------------------------------------------------------


def test_idle_cores_make_whole_chips(monkeypatch):
    monkeypatch.setattr(neuron_ls, "_neuron_ls", _chips(4, busy=(1,)))
    assert local.find_idle_gpus("AWS") == [0, 1, 2, 3, *range(8, 16)]
    chunks = list(local.LocalGpuPool(vendor="AWS").acquire_chunks(4, max_concurrent=9))
    assert [chunk.gpus for chunk in chunks] == [[0, 1, 2, 3], [8, 9, 10, 11], [12, 13, 14, 15]]
    monkeypatch.setenv("NEURON_VISIBLE_DEVICES", "8-11")
    assert local.find_idle_gpus("AWS") == [8, 9, 10, 11]


@pytest.mark.parametrize("cores", ["2,3,4,5", "0,1", "1,0,2,3", "0,1,2,9"])
def test_cores_named_by_hand_must_be_whole_chips(monkeypatch, cores):
    monkeypatch.setenv("VIBESIM_PROFILE_GPUS", cores)
    count = len(cores.split(","))
    (chunk,) = get_default_pool("AWS").acquire_chunks(count)
    with pytest.raises(RuntimeError, match="not whole Trainium2 chips"):
        chunk.gpu_names()


@pytest.mark.parametrize("other", [{"instance": "inf2.xlarge"}, {"lnc": 1}])
def test_another_chip_or_core_size_is_refused(monkeypatch, other):
    monkeypatch.setattr(neuron_ls, "_neuron_ls", _chips(**other))
    with pytest.raises(RuntimeError, match="Trainium2 core of LNC 2"):
        local.find_idle_gpus("AWS")


def test_a_host_without_neuron_ls_has_no_core(monkeypatch):
    def absent():
        raise FileNotFoundError("neuron-ls")

    monkeypatch.setattr(neuron_ls, "_neuron_ls", absent)
    assert local.find_idle_gpus("AWS") == []
    supports = find_kernel_profiler_spec(KIND, BACKEND).supports
    assert (
        unsupported_device(supports, "k b") == "k b needs an AWS GPU, and neuron-ls lists no core"
    )


# --- the row --------------------------------------------------------------------------


@pytest.fixture
def worker(monkeypatch):
    seen: dict = {"env": [], "gpu_uuids": None}
    real_run = subprocess.run

    def run(cmd, **options):
        if "--worker-input" not in cmd:
            return real_run(cmd, **options)
        env = options["env"]
        seen["env"].append(env)
        specs = json.loads(Path(cmd[cmd.index("--worker-input") + 1]).read_text())["specs"]
        metrics = {"kind": "compute", "time_ms": 1.0, "tflops": 1.0, "memory_bandwidth_gbps": 1.0}
        result = {"ok": True, "metrics": metrics | {"energy_j": 0.0}, "gpu_name": CORE}
        monkeypatch.setenv("NEURON_VISIBLE_DEVICES", env["NEURON_VISIBLE_DEVICES"])
        uuids = [core.uuid for core in neuron_ls.visible_neuron_cores()]
        monkeypatch.delenv("NEURON_VISIBLE_DEVICES")
        output = {"results": [result] * len(specs), "gpu_uuids": seen["gpu_uuids"] or uuids}
        Path(cmd[cmd.index("--worker-output") + 1]).write_text(json.dumps(output))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(local, "resolve_profile_env", lambda n: ProfileEnv(n, Path(sys.executable)))
    monkeypatch.setattr(local.subprocess, "run", run)
    return seen


def test_a_graph_is_measured_once_on_one_chip(tmp_path, monkeypatch, worker):
    monkeypatch.setattr(perf_api, "DB_PATH", tmp_path / "db")
    monkeypatch.setattr(perf_api, "_jit_enabled", True)
    monkeypatch.setenv("NEURON_RT_VISIBLE_CORES", "3")
    for _ in range(2):
        (row,) = perf_api.get_compiled_decoder_graph_times(
            [_spec("decode", 8)], backend=BACKEND, gpu_name=CORE
        )
        assert (row.time_ms, row.energy_j) == (1.0, 0.0)
    (env,) = worker["env"]
    assert env["NEURON_VISIBLE_DEVICES"] == "0,1,2,3"
    assert env["NEURON_LOGICAL_NC_CONFIG"] == "2"
    assert env["CUDA_VISIBLE_DEVICES"] == ""
    assert "NEURON_RT_VISIBLE_CORES" not in env


def test_a_worker_on_another_chip_stores_no_row(tmp_path, monkeypatch, worker):
    worker["gpu_uuids"] = [f"neuron1:nc{core}" for core in range(4, 8)]
    monkeypatch.setattr(perf_api, "DB_PATH", tmp_path / "db")
    monkeypatch.setattr(perf_api, "_jit_enabled", True)
    monkeypatch.setenv("VIBESIM_PROFILE_GPUS", "0,1,2,3")
    (row,) = perf_api.get_compiled_decoder_graph_times(
        [_spec("decode", 8)], backend=BACKEND, gpu_name=CORE
    )
    assert isinstance(row, MissingEntry)
    monkeypatch.setattr(perf_api, "_jit_enabled", False)
    assert (
        perf_api.count_missing_compiled_decoder_graph(
            [_spec("decode", 8)], backend=BACKEND, gpu_name=CORE
        )
        == 1
    )


def test_a_graph_has_no_time_on_an_nvidia_gpu_nor_a_cuda_kernel_on_a_core():
    with pytest.raises(ValueError, match="needs an AWS GPU, not NVIDIA B200"):
        perf_api.get_compiled_decoder_graph_times(
            [_spec("decode", 8)], backend=BACKEND, gpu_name="NVIDIA B200"
        )
    gemm = {"m": 8, "n": 8, "k": 8, "dtype": "bf16"}
    with pytest.raises(ValueError, match=f"not {CORE}"):
        perf_api.get_single_gemm_times([gemm], backend="torch", gpu_name=CORE)


def test_only_the_neuron_image_serves_the_backend():
    aws = [spec for spec in iter_kernel_profiler_specs() if spec.supports.vendor == "AWS"]
    assert [(spec.kernel_kind, spec.backend) for spec in aws] == [(KIND, BACKEND)]
    assert images.IMAGES["vllm-neuron"].envs == (aws[0].subprocess_env,)


# --- the runner -----------------------------------------------------------------------


def test_the_specs_of_a_deployment_share_engine_runs():
    specs = [_spec("decode", 1), _spec("decode", 2), _spec("prefill", 512)]
    specs.append(_spec("decode", 1, kv_blocks=100))
    assert runner.engine_runs(specs) == [
        {"prefill": 2, "decode": 0},
        {"decode": 1},
        {"decode": 3},
    ]


def test_the_engine_can_reach_only_the_two_graphs_asked_for(tmp_path):
    neuron = runner.engine_arguments(_spec("decode", 8), 256, 8, tmp_path)
    assert neuron["max_num_batched_tokens"] == neuron["max_model_len"] == 512
    buckets = neuron["additional_config"]["neuron_config"]
    assert buckets == {"num_batched_tokens_buckets": [256, 512], "num_seqs_buckets": [8, 128]}
    largest = runner.engine_arguments(_spec("decode", 128), 512, 128, tmp_path)
    buckets = largest["additional_config"]["neuron_config"]
    assert buckets == {"num_batched_tokens_buckets": [512], "num_seqs_buckets": [128]}


class _Engine:
    """vLLM Neuron 0.29's choice of a program: a waiting prompt goes first and alone, else every
    running request decodes (``NeuronScheduler.schedule``), each in the smallest bucket that
    holds it (``get_bucket_for_count``)."""

    first_decodes_alone: bool
    ran: list[tuple[str, int]]

    def __init__(self, _checkpoint, **arguments):
        self.buckets = arguments["additional_config"]["neuron_config"]
        self.context = arguments["max_model_len"]

    def start_profile(self):
        type(self).ran = []

    def stop_profile(self):
        pass

    def _run(self, phase, buckets, count):
        self.ran.append((phase, min(size for size in self.buckets[buckets] if size >= count)))

    def generate(self, inputs, sampling):
        waiting = [len(prompt["prompt_token_ids"]) for prompt in inputs]
        assert max(waiting) + sampling["max_tokens"] <= self.context
        running: list[int] = []
        while waiting or running:
            # The other requests may reach the engine one step after the first.
            if waiting and not (self.first_decodes_alone and running == [1]):
                self._run("prefill", "num_batched_tokens_buckets", waiting.pop(0))
                running.append(1)
                continue
            self._run("decode", "num_seqs_buckets", len(running))
            running = [done + 1 for done in running if done + 1 < sampling["max_tokens"]]


@pytest.mark.parametrize("first_decodes_alone", [False, True])
@pytest.mark.parametrize("prefill", [8, 16, 128, 512])
@pytest.mark.parametrize("decode", [1, 2, 4, 8, 16, 128])
def test_a_run_executes_only_the_graphs_its_rows_name(
    tmp_path, monkeypatch, decode, prefill, first_decodes_alone
):
    # Defect caught: eight requests for a decode of 1, 2 or 4 ran in the graph of 128 and were
    # stored as the small one: there is one program of each phase in the trace either way.
    engine = types.ModuleType("vllm")
    engine.LLM, engine.SamplingParams = _Engine, dict
    monkeypatch.setitem(sys.modules, "vllm", engine)
    monkeypatch.setattr(_Engine, "first_decodes_alone", first_decodes_alone, raising=False)
    monkeypatch.setattr(_Engine, "ran", [], raising=False)
    work = runner.workload(prefill, decode)
    arguments = runner.engine_arguments(_spec("decode", decode), prefill, decode, tmp_path)
    runner._generate("checkpoint", arguments, work)
    assert set(_Engine.ran) == {("prefill", prefill), ("decode", decode)}
    runs = [Execution(i, f"{phase}{size}", 1.0) for i, (phase, size) in enumerate(_Engine.ran)]
    prefills, decodes = split_phases(runs, prompts=work[0] * work[1])
    assert len(prefills) == max(8, decode) and len(decodes) >= 31


CHECKPOINT = {
    "architectures": ["LlamaForCausalLM"],
    "num_hidden_layers": 32,
    "hidden_size": 4096,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "intermediate_size": 14336,
    "vocab_size": 128256,
}


@pytest.mark.parametrize(
    "changed",
    [
        {"num_hidden_layers": 8},
        {"architectures": ["Qwen3ForCausalLM"]},
        {"attention_bias": True},
        {"quantization_config": {"bits": 8}},
    ],
)
def test_a_checkpoint_of_another_graph_is_refused(changed):
    runner.check_checkpoint(CHECKPOINT, _spec("decode", 1))
    with pytest.raises(ValueError, match="checkpoint"):
        runner.check_checkpoint(CHECKPOINT | changed, _spec("decode", 1))


def test_a_run_without_a_checkpoint_measures_nothing(monkeypatch):
    monkeypatch.delenv(runner.CHECKPOINT_ENV, raising=False)
    (result,) = runner.profile_batch([_spec("decode", 1)])
    assert result.metrics is None and runner.CHECKPOINT_ENV in result.error


def test_the_work_is_one_ranks_share():
    # Per rank: 2 x layers x tokens x hidden x (qkv + o + mlp widths), and the lm_head shard.
    dense = 2 * 32 * 8 * (4096 * 1536 + 1024 * 4096 + 3 * 4096 * 3584) + 2 * 8 * 4096 * 32064
    attention = 32 * 4 * 8 * 8 * 512 * 128
    metrics = runner.metrics(_spec("decode", 8), 2.0)
    assert metrics.tflops == pytest.approx((dense + attention) / 2e9)


# --- the trace ------------------------------------------------------------------------


def _execution(number: int, program: str, start: int, length: int = 1000, skew: int = 10):
    """The eight intervals of one execution: four ranks on two physical cores each."""
    return [
        {
            "name": "nc_exec_running",
            "exec_id": number,
            "model_id": 7,
            "process_id": 100 + rank,
            "device_core_idx": 2 * rank + core,
            "timestamp": start + skew * rank,
            "duration": length,
            "model_name": f"/cache/neuron/compile_cache/{program}/graph.neff",
        }
        for rank in range(4)
        for core in range(2)
    ]


def test_an_execution_lasts_from_the_first_core_to_the_last():
    events = _execution(2, "d", 9000) + _execution(1, "p", 1000)
    events.append(events[0] | {"name": "nrt_model_submit"})
    runs = executions(events, ranks=4)
    assert [(run.program, run.time_ms) for run in runs] == [("p", 0.00103), ("d", 0.00103)]


@pytest.mark.parametrize(
    "broken",
    [
        lambda events: events[:-1],  # a dropped event
        lambda events: [*events, events[0]],  # a core twice
        lambda events: [event | {"process_id": 1} for event in events],
        lambda events: [event | {"exec_id": i // 2} for i, event in enumerate(events)],
        lambda events: [
            event | {"model_name": f"/compile_cache/{i}/"} for i, event in enumerate(events)
        ],
        lambda events: [event | {"model_name": "x"} for event in events],
        lambda events: [event | {"duration": 0} for event in events],
        lambda events: [],
    ],
)
def test_an_incomplete_execution_is_refused(broken):
    with pytest.raises(RuntimeError):
        executions(broken(_execution(1, "p", 1000)), ranks=4)


def _trace(*programs: str):
    events = [_execution(i, name, 2000 * i, 1000 + i) for i, name in enumerate(programs)]
    return executions([event for run in events for event in run], ranks=4)


def test_the_first_program_is_the_prefill():
    # The scheduler decodes the first prompt once before it admits the second.
    prefill, decode = split_phases(_trace("p", "d", "p", "d", "d"), prompts=2)
    assert (len(prefill), len(decode)) == (2, 3)


@pytest.mark.parametrize("programs", ["pdd", "pdpd2", "pp"])
def test_a_run_through_other_graphs_is_refused(programs):
    with pytest.raises(RuntimeError):
        split_phases(_trace(*programs), prompts=2)
