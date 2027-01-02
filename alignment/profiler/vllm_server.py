"""Launch one instrumented-fork vLLM server for one TP replica.

A lean, single-GPU descendant of the reference harness's `launchers/vllm.py` +
`base.py`. Builds the server argv and a **clean subprocess env** (the vLLM/torch
runtime lives in a separate fork venv — this package's interpreter never imports
vLLM), records launch metadata, and offers ready/idle polling over the
OpenAI-compatible endpoints. The actual spawn is wrapped by `nsys_capture.py` and
orchestrated in `__main__.py`.

The patched engine (`reference_engines/vllm`: upstream plus `patches/`) adds the
`vllm_iteration(N): <phase>` NVTX scopes (gated by `VLLM_NVTX_SCOPES_FOR_PROFILING`)
and a versioned `VibeSimAlignmentIteration {json}` record containing the exact
model input shape consumed by the typed predictor adapter. Per-request
`VibeSimAlignmentRequestTiming {json}` records expose EngineCore TTFT and TPOT
separately from req-frontend's client-observed latency accounting. Reading those
records back is engine-independent and lives in `record_extraction.py`; what
stays here is only what is specific to launching vLLM.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

from alignment.image_runtime import in_image
from reference_engines import source_dir

from .config import IdleWaitConfig, ProfileConfig, ServerConfig
from .engine_env import engine_environment

# The materialized source tree (`just ref materialize vllm`) a host venv installs.
VLLM_SOURCE_ROOT = source_dir("vllm")
_IMAGE_MANIFEST = Path("/etc/vibesim-profiler-image.json")

HEALTH_ENDPOINTS = ("/health", "/v1/models")

# HTTP API processes when a preset does not choose. One process serialized a
# 256-request burst at ~0.75 ms per request on GLM-5.3-Flash TP4, starting
# EngineCore's TTFT clock up to ~240 ms after the client sent the request.
DEFAULT_API_SERVER_COUNT = 4

# `APIServerProcessManager` announces the processes it actually spawned. The
# deprecated `vllm.entrypoints.openai.api_server` module accepts
# `--api-server-count` but always runs one server, so only this line proves
# the setting took effect.
_API_SERVERS_STARTED_RE = re.compile(r"Started (\d+) API server processes")

# Nothing extra: vLLM's per-iteration NVTX range already brackets one forward,
# and the eager/CUDA-graph tradeoff a capture may want is a `ServerConfig` knob
# rather than something the driver decides.
NSYS_CAPTURE_SERVER_ARGS: tuple[str, ...] = ()

# What to switch off for a pass that must not carry timing instrumentation.
# In vLLM this one flag gates both the NVTX scopes and the EngineCore request
# timing records, so a pass launched with it produces neither.
TIMING_INSTRUMENTATION_OFF_ENV = {"VLLM_NVTX_SCOPES_FOR_PROFILING": "0"}


def validate_nsys_capture_environment(
    _fork_python: str,
    *,
    env: dict[str, str],
    cwd: Path,
) -> None:
    """vLLM's instrumented fork has no optional NSYS marker dependency."""


# vLLM's parallel-state banner, emitted once per worker process at startup. It
# is the only place the worker pid ↔ global rank identity is stated; nsys knows
# pid ↔ CUDA device, so the two together give rank ↔ device.
_WORKER_RANK_RE = re.compile(
    r"^\(Worker[^)]*\s+pid=(\d+)\).*\bworld_size=(\d+)\s+rank=(\d+)\s+local_rank=(\d+)"
)


def api_server_count(cfg: ServerConfig) -> int:
    """The HTTP API process count this server launches with."""
    count = DEFAULT_API_SERVER_COUNT if cfg.api_server_count is None else cfg.api_server_count
    if type(count) is not int or count < 1:
        raise ValueError(f"server.api_server_count must be a positive integer, got {count!r}")
    return count


def cuda_profiler_server_args(_cfg: ProfileConfig) -> list[str]:
    """Enables the /start_profile and /stop_profile routes.

    Those routes fan CUDA profiler control into the actual GPU worker, which is
    the reliable targeted-capture boundary for the spawned EngineCore.
    """
    return ["--profiler-config.profiler=cuda"]


def build_server_argv(fork_python: str, cfg: ServerConfig) -> list[str]:
    """The `python -m vllm.entrypoints.cli.main serve <model> ...` argv.

    The CLI `serve` entry is the only one that honors `--api-server-count`.
    """
    if any(
        argument == "--api-server-count" or argument.startswith("--api-server-count=")
        for argument in cfg.extra_args
    ):
        raise ValueError(
            "set the vLLM API process count with server.api_server_count, not "
            "--api-server-count in server.extra_args"
        )
    argv = [
        fork_python,
        "-m",
        "vllm.entrypoints.cli.main",
        "serve",
        cfg.model_path,
        "--api-server-count",
        str(api_server_count(cfg)),
        "--host",
        cfg.host,
        "--port",
        str(cfg.port),
        "--tensor-parallel-size",
        str(cfg.tp_size),
        "--data-parallel-size",
        str(cfg.dp_size),
        "--max-num-batched-tokens",
        str(cfg.chunk_size),
        "--enable-chunked-prefill",
        # req-frontend's mandatory prefix-cache preflight reads
        # usage.prompt_tokens_details.cached_tokens. Keep the paired server
        # observable by default instead of requiring every experiment preset
        # to repeat this transport-level flag.
        "--enable-prompt-tokens-details",
        "--gpu-memory-utilization",
        str(cfg.gpu_memory_utilization),
    ]
    if cfg.enforce_eager:
        argv.append("--enforce-eager")  # no CUDA graphs → clean per-kernel nsys records
    if cfg.enable_server_load_tracking:
        argv.append("--enable-server-load-tracking")  # /load endpoint for idle checks
    if cfg.enable_iteration_metrics:
        argv.append("--enable-logging-iteration-details")
    if cfg.max_cudagraph_capture_size is not None:
        argv += ["--max-cudagraph-capture-size", str(cfg.max_cudagraph_capture_size)]
    if cfg.served_model_name:
        argv += ["--served-model-name", cfg.served_model_name]
    # Historical presets may still carry the now-default flag. Preserve their
    # semantics without emitting a duplicate CLI option in launch metadata.
    argv += [
        argument for argument in cfg.extra_args if argument != "--enable-prompt-tokens-details"
    ]
    return argv


def build_server_env(
    fork_python: str,
    cuda_visible_devices: str,
    *,
    driver_compat_lib_dir: str = "",
) -> dict[str, str]:
    """A subprocess env pinned to the patched engine source and its venv.

    Mirrors `ref/profile/attention/vllm_flashattention_profiler.py`: drop main's
    inherited Python/uv markers, prepend the venv bin to PATH, and point
    LD_LIBRARY_PATH at the venv's torch libs. PYTHONPATH is then rebuilt to the
    materialized `reference_engines/vllm/src` so an already-provisioned venv
    cannot silently import a different editable checkout; binary extensions and
    third-party dependencies still come from the selected venv. In an engine
    image the engine runs as the official image installed it (patched in
    place), so only the inherited markers are dropped.
    """
    # Also drops a shell-level VLLM_API_KEY, which would make every replay
    # preflight fail with HTTP 401: the server is unauthenticated on loopback.
    env = engine_environment()
    for key in ("PYTHONPATH", "PYTHONHOME"):
        env.pop(key, None)

    env["CUDA_VISIBLE_DEVICES"] = cuda_visible_devices
    env["VLLM_NVTX_SCOPES_FOR_PROFILING"] = "1"
    if in_image():
        return env
    venv_bin = str(Path(fork_python).parent)
    env["PATH"] = os.pathsep.join([venv_bin, env.get("PATH", "")])
    env["PYTHONPATH"] = str(VLLM_SOURCE_ROOT)

    torch_lib = Path(fork_python).parents[1] / "lib"
    # site-packages/torch/lib holds libc10/libtorch; find it under the venv.
    for cand in Path(fork_python).parents[1].glob("lib/python*/site-packages/torch/lib"):
        env["LD_LIBRARY_PATH"] = f"{cand}:{env.get('LD_LIBRARY_PATH', '')}"
        break
    else:
        if torch_lib.exists():
            env["LD_LIBRARY_PATH"] = f"{torch_lib}:{env.get('LD_LIBRARY_PATH', '')}"
    if driver_compat_lib_dir:
        # Ahead of the torch libs, so this `libcuda.so.1` is the one resolved.
        # Unused by the stock setup, where the host driver already satisfies the
        # venv's CUDA; kept symmetric with the SGLang driver so a config field
        # does not silently do nothing on one engine.
        env["LD_LIBRARY_PATH"] = f"{driver_compat_lib_dir}:{env.get('LD_LIBRARY_PATH', '')}"
    return env


def _git_info(repo: Path) -> dict | None:
    if not (repo / ".git").exists():
        return None

    def run(args: list[str]) -> str | None:
        try:
            out = subprocess.run(
                ["git", "-C", str(repo), *args], capture_output=True, text=True, check=True
            )
        except (OSError, subprocess.CalledProcessError):
            return None
        return out.stdout.strip()

    return {
        "path": str(repo),
        "head": run(["rev-parse", "HEAD"]),
        "branch": run(["branch", "--show-current"]),
        "status_short": run(["status", "--short"]),
    }


def write_launch_metadata(
    path: Path,
    launch_argv: list[str],
    server_argv: list[str],
    env: dict,
    cfg: ProfileConfig,
    fork_python: str,
    profiler_provenance: dict[str, str] | None,
    runtime_provenance: dict | None,
) -> None:
    """Persist argv + selected env + fork git state next to the server log.

    So an alignment result is self-describing without recovering flags from log
    text (reference `_write_launch_metadata` contract).
    """
    keep = (
        "CUDA_VISIBLE_DEVICES",
        "VLLM_NVTX_SCOPES_FOR_PROFILING",
        "VLLM_SERVER_DEV_MODE",
        "PYTHONPATH",
        "PATH",
        "LD_LIBRARY_PATH",
    )
    runtime_env = cfg.python_runtime.environment if cfg.python_runtime is not None else {}
    metadata = {
        "schema_version": 1,
        "name": cfg.name,
        "argv": launch_argv,
        "server_argv": server_argv,
        "env": {key: env[key] for key in (*keep, *runtime_env) if key in env},
        "server_config": cfg.server.__dict__,
        "nsys_config": cfg.nsys.__dict__,
        "nsys_profiler": profiler_provenance,
        "python_runtime": runtime_provenance,
        "fork_python": fork_python,
        "fork_git": None if in_image() else _git_info(VLLM_SOURCE_ROOT),
        # An image carries no .git; its manifest names the inputs it was built from.
        "image": (
            json.loads(_IMAGE_MANIFEST.read_text()) if _IMAGE_MANIFEST.is_file() else None
        ),
    }
    Path(path).write_text(json.dumps(metadata, indent=2))


def send_prewarm(base_url: str, model: str, prewarm, dp_size: int) -> list[dict]:
    """Send `prewarm.prompt_lengths`, one wave per length, to every DP rank.

    The rank is chosen with vLLM's `X-data-parallel-rank` header, so each
    engine core compiles its own kernels. Prompts are random token ids from a
    seeded generator: reproducible, and never a prefix of anything else.
    """
    import random
    import threading

    rng = random.Random(prewarm.seed)
    results: list[dict] = []
    for length in prewarm.prompt_lengths:
        wave: list[dict] = []
        threads = []
        for rank in range(dp_size):
            prompt = [rng.randrange(1000, 100000) for _ in range(length)]

            def post(rank=rank, prompt=prompt) -> None:
                body = json.dumps(
                    {"model": model, "prompt": prompt, "max_tokens": prewarm.max_tokens,
                     "temperature": 0.0}
                ).encode()
                request = urllib.request.Request(
                    f"{base_url}/v1/completions", data=body, method="POST",
                    headers={"Content-Type": "application/json",
                             "X-data-parallel-rank": str(rank)},
                )
                start = time.monotonic()
                try:
                    with urllib.request.urlopen(request, timeout=prewarm.timeout) as response:
                        response.read()
                        status = response.status
                except (urllib.error.URLError, OSError) as error:
                    status = f"{type(error).__name__}: {error}"
                wave.append({"rank": rank, "prompt_tokens": length, "status": status,
                             "seconds": round(time.monotonic() - start, 3)})

            thread = threading.Thread(target=post)
            thread.start()
            threads.append(thread)
        for thread in threads:
            thread.join()
        failed = [item for item in wave if item["status"] != 200]
        if failed:
            raise RuntimeError(f"prewarm request(s) failed: {failed}")
        results += sorted(wave, key=lambda item: item["rank"])
    return results


# `/metrics` counts accepted drafts per position (`fetch_spec_decode_metrics`).
SPEC_DECODE_COUNTERS = True


def speculative_decode_enabled(cfg: ServerConfig) -> bool:
    return any(arg.split("=", 1)[0] == "--speculative-config" for arg in cfg.extra_args)


def _parse_spec_decode_metrics(text: str) -> dict:
    from prometheus_client.parser import text_string_to_metric_families

    names = {
        f"vllm:spec_decode_{name}_total": name
        for name in ("num_drafts", "num_draft_tokens", "num_accepted_tokens")
    }
    position_name = "vllm:spec_decode_num_accepted_tokens_per_pos_total"
    totals: dict[str, int] = {}
    positions: dict[str, int] = {}
    seen: set[tuple] = set()
    for family in text_string_to_metric_families(text):
        for sample in family.samples:
            if sample.name not in names and sample.name != position_name:
                continue
            identity = (sample.name, tuple(sorted(sample.labels.items())))
            if identity in seen:
                raise ValueError(f"duplicate spec-decode counter: {identity}")
            seen.add(identity)
            value = sample.value
            if not value.is_integer() or value < 0:
                raise ValueError(f"invalid spec-decode counter: {sample.name}={value}")
            if sample.name == position_name:
                position = sample.labels.get("position", "")
                if not position.isdecimal() or str(int(position)) != position:
                    raise ValueError(f"invalid spec-decode position: {position!r}")
                positions[position] = positions.get(position, 0) + int(value)
            else:
                name = names[sample.name]
                totals[name] = totals.get(name, 0) + int(value)
    # The Rust frontend exports a position only once it has counted it: none before the first draft.
    if set(totals) != set(names.values()) or (not positions and totals["num_drafts"]):
        raise ValueError("missing required spec-decode Prometheus counters")
    return {**totals, "accepted_per_position": positions}


def fetch_spec_decode_metrics(base_url: str) -> dict:
    status, body = _get(f"{base_url}/metrics")
    if status != 200 or body is None:
        raise RuntimeError("cannot fetch vLLM spec-decode Prometheus counters")
    return _parse_spec_decode_metrics(body.decode())


def _get(url: str, timeout: float = 5.0):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return resp.status, resp.read()
    except (urllib.error.URLError, OSError):
        return None, None


def set_cuda_profile(base_url: str, *, active: bool, timeout: float | None = None) -> None:
    """Start or stop vLLM's worker-owned CUDA profiler through its HTTP API.

    Stopping can block while Nsight finalizes a large report inside the worker;
    the HTTP response is therefore allowed to outlive the ordinary health-check
    timeout. The launcher still owns process shutdown if this bound is exceeded.
    """
    action = "start_profile" if active else "stop_profile"
    # Starting only arms CUPTI and should return promptly. Stopping also makes
    # NSYS finalize the report in the worker, which can take several minutes
    # for CUDA-graph-node traces with tens of millions of events.
    if timeout is None:
        timeout = 120.0 if active else 600.0
    request = urllib.request.Request(f"{base_url}/{action}", data=b"", method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            if response.status != 200:
                raise RuntimeError(f"vLLM /{action} returned HTTP {response.status}")
    except (urllib.error.URLError, OSError) as exc:
        raise RuntimeError(f"vLLM /{action} failed: {exc}") from exc


# `BlockPool.reset_prefix_cache`: each engine core says whether it did. It refuses
# while any block is still held, and the HTTP route answers 200 either way.
_PREFIX_RESET_RE = re.compile(
    r"^(\([^)]*\))?.*?(Successfully reset|Failed to reset) prefix cache.*$", re.MULTILINE
)


def reset_prefix_cache(base_url: str) -> None:
    """Empty the prefix cache of a drained server (needs `VLLM_SERVER_DEV_MODE=1`)."""
    request = urllib.request.Request(f"{base_url}/reset_prefix_cache", data=b"", method="POST")
    try:
        with urllib.request.urlopen(request, timeout=120.0) as response:
            if response.status != 200:
                raise RuntimeError(f"vLLM /reset_prefix_cache returned HTTP {response.status}")
    except (urllib.error.URLError, OSError) as exc:
        raise RuntimeError(f"vLLM /reset_prefix_cache failed: {exc}") from exc


def prefix_reset_failure(log_text: str) -> str | None:
    """The refusal of an engine core whose last reset in `log_text` was refused."""
    last: dict[str | None, re.Match] = {}
    for match in _PREFIX_RESET_RE.finditer(log_text):
        last[match.group(1)] = match
    refused = [match for match in last.values() if match.group(2).startswith("Failed")]
    return refused[0].group(0).strip() if refused else None


def wait_for_ready(base_url: str, process: subprocess.Popen, timeout: float) -> None:
    """Block until a health endpoint returns 200, or the server process exits."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        code = process.poll()
        if code is not None:
            raise RuntimeError(f"vLLM server exited with code {code} before becoming ready")
        for ep in HEALTH_ENDPOINTS:
            status, _ = _get(f"{base_url}{ep}")
            if status == 200:
                return
        time.sleep(2)
    raise TimeoutError(f"vLLM server not ready within {timeout}s")


def extract_worker_device_ranks(server_log: Path) -> dict[int, int]:
    """worker pid → global rank, from vLLM's per-worker parallel-state banner.

    The caller pairs this with nsys's pid → CUDA device mapping to learn which
    device executed which rank. Returned empty when the log carries no banner
    (single-process captures), which the parser treats as "one rank on device 0".
    """
    ranks: dict[int, int] = {}
    world_sizes: set[int] = set()
    for line in Path(server_log).read_text(errors="replace").splitlines():
        match = _WORKER_RANK_RE.match(line)
        if not match:
            continue
        pid, world_size, rank = int(match.group(1)), int(match.group(2)), int(match.group(3))
        previous = ranks.setdefault(pid, rank)
        if previous != rank:
            raise ValueError(f"worker pid {pid} reports two ranks: {previous} and {rank}")
        world_sizes.add(world_size)
    if len(world_sizes) > 1:
        raise ValueError(f"workers disagree on world_size: {sorted(world_sizes)}")
    if ranks and len(set(ranks.values())) != len(ranks):
        raise ValueError(f"worker ranks are not unique: {sorted(ranks.items())}")
    if world_sizes and len(ranks) != next(iter(world_sizes)):
        raise ValueError(
            f"found {len(ranks)} worker rank banners but world_size={next(iter(world_sizes))}"
        )
    return ranks


def verify_server_started(server_log: Path, cfg: ServerConfig) -> None:
    """Fail unless the log shows the requested number of API processes.

    One process logs no announcement, so only a multi-process request is checked.
    """
    expected = api_server_count(cfg)
    if expected == 1:
        return
    started = [
        int(match.group(1))
        for match in _API_SERVERS_STARTED_RE.finditer(Path(server_log).read_text(errors="replace"))
    ]
    if started != [expected]:
        raise RuntimeError(
            f"requested {expected} vLLM API server processes, but the server log "
            f"announces {started or 'none'}"
        )


# Each API process counts only its own in-flight requests, and a fresh
# connection reaches an arbitrary one. Require this many consecutive zero reads
# per process before calling the server idle.
_IDLE_ZERO_READS_PER_API_SERVER = 4


def wait_for_idle(
    base_url: str, idle: IdleWaitConfig, cfg: ServerConfig | None = None
) -> bool | None:
    """Poll /load until in-flight requests drain to zero (server_load == 0).

    False when they did not within the timeout, or the server stopped answering.
    None when this server cannot tell: the wait is off, or vLLM runs without
    `--enable-server-load-tracking` and has no /load. That is enough after a
    replay whose every request completed, and never after one cut short.
    With several API processes /load is per process, so idle requires a run of
    consecutive zero reads; the check is probabilistic, and it backs up the
    caller's own completion wait rather than replacing it.
    """
    if not idle.enabled:
        return None
    servers = 1 if cfg is None else api_server_count(cfg)
    zero_reads_needed = 1 if servers == 1 else servers * _IDLE_ZERO_READS_PER_API_SERVER
    deadline = time.time() + idle.timeout
    zero_reads = 0
    while time.time() < deadline:
        status, body = _get(f"{base_url}/load")
        if status == 404:
            return None
        if status == 200 and body is not None:
            try:
                load = json.loads(body).get("server_load", -1)
            except json.JSONDecodeError:
                load = -1
            zero_reads = zero_reads + 1 if load == 0 else 0
            if zero_reads >= zero_reads_needed:
                return True
            if zero_reads:
                continue  # poll the next process now; the wait is for load, not time
        time.sleep(idle.poll_interval)
    return False
