"""Coordinate one measured alignment run across req-frontend, a serving engine, and Nsight.

The explicit `launcher alignment profile <profiling-config>` command calls this
module. It prepares req-frontend, launches one instrumented-fork server under nsys,
drives the workload, and exports the trace into the profiling config's
`log_dir`. It does not generate timing-predict inputs or run comparison analysis.

`cfg.engine` picks the launch driver -- `vllm_server` or `sglang_server`. Both
expose the same module-level surface (argv, env, launch metadata, ready/profile/
idle polling, worker ranks), and both forks emit the identical alignment records,
so everything after the capture is shared: this module names no engine below the
point where the driver and its `EngineRecords` descriptor are chosen.

The server is spawned in its own session; on shutdown the server's process
groups get a SIGINT, then nsys's, so nsys finalizes the `.nsys-rep` cleanly
(`_shutdown`).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from profiling.gpu_policy import require_gpu
from reference_engines.autotune_guard import MARKER, AutotuneForbiddenError, forbidden_line

from . import artifact_paths, image_runtime
from .load_generator import runner as load_generator
from .nsys.parse import parse_host_timeline, parse_trace, parsed_window_ns, write_kernel_sequences
from .nsys.parsed_io import kernel_rows_path, write_parsed
from .profiler import (
    capture_facts,
    multinode,
    nsys_capture,
    record_extraction,
    runtime_artifacts,
    server_session,
    sglang_server,
    spec_decode,
    token_corpus,
    vllm_server,
)
from .profiler.config import PROFILE_KINDS, ROUTING_PROFILE_KINDS, ProfileConfig
from .profiler.engine_records import SGLANG_RECORDS, VLLM_RECORDS

REPO_ROOT = Path(__file__).resolve().parents[1]

#: Where a `token_corpus` replay persists one `.npy` of routed experts per
#: request, and where the packed corpus lands. Both are under the pass's own
#: `log_dir`, and the replay clears the first one so a re-run cannot pack a
#: previous capture's requests alongside its own.
ROUTED_EXPERTS_DIR = "routed_experts"
TOKEN_CORPUS_DIR = "token_corpus"

# One entry per supported engine: the launch driver, the log dialect its records
# arrive in, and the venv python a config that names no `fork_python` defaults to.
_ENGINES = {
    "vllm": (vllm_server, VLLM_RECORDS, "reference_engines/vllm/src/.venv/bin/python"),
    "sglang": (
        sglang_server,
        SGLANG_RECORDS,
        "reference_engines/sglang/src/python/.venv-sglang/bin/python",
    ),
}


def _successful_replay_request_ids(replay_jsonl: Path) -> set[str]:
    """Return the exact req-frontend request ids submitted successfully to vLLM."""
    request_ids: set[str] = set()
    for line_number, line in enumerate(replay_jsonl.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        outcome = row.get("outcome")
        if not isinstance(outcome, dict) or outcome.get("status") != "SUCCESS":
            continue
        request_id = outcome.get("request_id")
        if not isinstance(request_id, str) or not request_id:
            raise ValueError(
                f"successful replay row {line_number} has no non-empty outcome.request_id"
            )
        if request_id in request_ids:
            raise ValueError(f"duplicate successful replay request id {request_id!r}")
        request_ids.add(request_id)
    return request_ids


def _engine(cfg: ProfileConfig):
    """The launch driver, record dialect, and default venv for `cfg.engine`."""
    try:
        return _ENGINES[cfg.engine]
    except KeyError:
        raise ValueError(
            f"unsupported engine: {cfg.engine!r}; expected one of {sorted(_ENGINES)}"
        ) from None


def _resolve_fork_python(cfg: ProfileConfig) -> str:
    _, _, default_relative = _engine(cfg)
    fork = Path(cfg.fork_python) if cfg.fork_python else REPO_ROOT / default_relative
    if not fork.is_absolute():
        fork = REPO_ROOT / fork
    # normpath (not resolve) so the venv's python symlink is kept — resolving it
    # would point at the bare uv interpreter and lose the venv's site-packages.
    fork = Path(os.path.normpath(fork))
    if not fork.exists():
        raise FileNotFoundError(
            f"{cfg.engine} python not found: {fork}\n"
            f"Point `fork_python` at a {cfg.engine} venv, or build one — "
            "see alignment/profiler/README.md."
        )
    return str(fork)


def _extract_expert_load(
    cfg: ProfileConfig,
    measurement_log: Path,
    engine_dir: Path,
    log_dir: Path,
    records,
    *,
    speculative: bool,
    window: dict,
) -> dict:
    """EPLB's per-step expert-load stream, and the marginal aggregated from it.

    Required whenever the pass asked the engine for the stream, and whenever
    the marginal is the pass's own product. Returns `{}` only for the case that
    can produce neither: a corpus capture on a deployment with no expert
    parallelism, which still records the routes themselves in logical expert
    ids and needs no topology to describe them.
    """
    required = cfg.captures_expert_load or cfg.profile_kind == "expert_popularity"
    expert_parallel_size = cfg.server.expert_parallel_size
    reduction_group_size = cfg.server.expert_count_reduction_group_size
    if expert_parallel_size is None or reduction_group_size is None:
        if required:
            raise ValueError(
                f"{cfg.profile_kind} requires explicit server.expert_parallel_size and "
                "server.expert_count_reduction_group_size"
            )
        return {}

    shared = {
        "expert_parallel_size": expert_parallel_size,
        "reduction_group_size": reduction_group_size,
        "max_tokens_per_step": max(
            cfg.server.chunk_size,
            cfg.server.max_cudagraph_capture_size or 0,
        ),
        "dp_size": cfg.server.dp_size,
        "records": records,
        **window,
    }
    expert_load_jsonl = engine_dir / f"{cfg.name}_expert_load.jsonl"
    expert_popularity_json = log_dir / "expert_popularity.json"
    record_count = record_extraction.extract_expert_popularity(
        measurement_log,
        expert_load_jsonl,
        expert_popularity_json,
        model_role="target" if speculative else None,
        required=required,
        **shared,
    )
    if record_count is None:
        # The extractor opens its output before it can know the server logged
        # anything; an empty stream is litter, not an artifact.
        expert_load_jsonl.unlink(missing_ok=True)
        return {}

    artifacts = {
        "expert_load_jsonl": str(expert_load_jsonl),
        "expert_popularity_json": str(expert_popularity_json),
        "expert_record_count": record_count,
    }
    if speculative:
        # A drafter with experts routes over its own and is logged under its
        # own role, so it is a second population of the same stream, not a
        # slice. An n-gram or other expert-free drafter logs nothing, and no
        # consumer requires the draft marginal, so its absence is not an error.
        draft_load_jsonl = engine_dir / f"{cfg.name}_draft_expert_load.jsonl"
        draft_popularity_json = log_dir / "draft_expert_popularity.json"
        draft_count = record_extraction.extract_expert_popularity(
            measurement_log,
            draft_load_jsonl,
            draft_popularity_json,
            model_role="draft",
            required=False,
            **shared,
        )
        if draft_count is None:
            draft_load_jsonl.unlink(missing_ok=True)
        else:
            artifacts.update(
                draft_expert_load_jsonl=str(draft_load_jsonl),
                draft_expert_popularity_json=str(draft_popularity_json),
                draft_expert_record_count=draft_count,
            )
    return artifacts


def _server_option(extra_args: list[str], flag: str) -> str | None:
    """The value of `flag` in a server argv, in either argparse spelling."""
    value = None
    for index, arg in enumerate(extra_args):
        if arg == flag and index + 1 < len(extra_args):
            value = extra_args[index + 1]
        elif arg.startswith(f"{flag}="):
            value = arg.split("=", 1)[1]
    return value


def _checkpoint_config(server) -> Path:
    """The `config.json` of the checkpoint the server loaded.

    vLLM reads it from `--hf-config-path` when given and otherwise from
    `--model`, either a local directory or a hub repo id at `--revision`, which
    the server has already fetched into the cache.
    """
    source = _server_option(server.extra_args, "--hf-config-path") or server.model_path
    local = Path(source) / "config.json"
    if local.is_file():
        return local
    from huggingface_hub import hf_hub_download

    revision = _server_option(server.extra_args, "--revision")
    return Path(hf_hub_download(repo_id=source, filename="config.json", revision=revision))


def _checkpoint_text_config(cfg: ProfileConfig) -> tuple[Path, dict]:
    config_path = _checkpoint_config(cfg.server)
    document = json.loads(config_path.read_text())
    return config_path, document.get("text_config", document)


def _num_target_layers(cfg: ProfileConfig) -> int:
    """The checkpoint's own decoder depth, past which a capture holds MTP slots."""
    config_path, text_config = _checkpoint_text_config(cfg)
    value = text_config.get("num_hidden_layers")
    if not isinstance(value, int) or value <= 0:
        raise ValueError(f"{config_path} names no num_hidden_layers")
    return value


def _num_routed_experts(cfg: ProfileConfig) -> int:
    """How many experts the checkpoint routes over, read from the checkpoint.

    The corpus needs this to range-check the ids it packs. Taking it from the
    model rather than from the expert-popularity marginal this pass also writes
    keeps the two artifacts independent: a corpus is a recording of the model,
    not of the other artifact, and one produced without the marginal must still
    be describable.
    """
    config_path, text_config = _checkpoint_text_config(cfg)
    for key in ("num_experts", "n_routed_experts", "num_local_experts"):
        value = text_config.get(key)
        if isinstance(value, int) and value > 0:
            return value
    raise ValueError(
        f"{config_path} names no routed expert count "
        "(num_experts / n_routed_experts / num_local_experts)"
    )


def _corpus_checkpoint(cfg: ProfileConfig) -> dict[str, int]:
    """What packing a token corpus takes from the checkpoint."""
    return {
        "num_experts": _num_routed_experts(cfg),
        "num_target_layers": _num_target_layers(cfg),
    }


def _prepared_routes_dir(cfg: ProfileConfig, log_dir: Path) -> Path | None:
    """An empty directory for this replay's routes, or None for a pass with none.

    Emptied rather than merely created. The packer concatenates every `.npy` it
    finds, so a re-run into the same log directory -- or a run whose request set
    shrank -- would otherwise pack a previous capture's requests into a corpus
    that then checksums and provenances as if it were one recording.
    """
    if cfg.profile_kind != "token_corpus":
        return None
    routes = log_dir / ROUTED_EXPERTS_DIR
    shutil.rmtree(routes, ignore_errors=True)
    routes.mkdir(parents=True)
    return routes


# What a pass needs the engine to do, beyond what the profile config asks for.
# A capture pass should be one command: the operator names the kind, and the
# flags that kind cannot work without are this module's business, not theirs.
_PROFILE_KIND_SERVER_ARGS = {"token_corpus": (("--enable-return-routed-experts", None),)}

# EPLB's balancedness log is the only per-step view of what the engine actually
# ran: one rank-synchronized expert-load record per forward. A corpus says what
# a *token* routes to; that stream says what a *step* routed to, which is what
# a sampled fold has to be scored against. Both routing passes ask for it, so
# one capture yields the corpus, the referee, and the marginal. It is vLLM's
# only expert-load source and it requires expert parallelism, so it is asked
# for only when the deployment already has it. `rebalance: false` keeps it a
# recorder: a rearranging EPLB allocates a layer of expert weights per model as
# a transfer buffer and rehearses a transfer in `profile_run`, which on GLM-5.2
# MTP-5 TP4 cost ~16 GiB per GPU and left the timed passes' memory budget no KV
# cache at all. It would also move experts mid-capture.
_EXPERT_LOAD_SERVER_ARGS = (
    ("--enable-eplb", None),
    ("--eplb-config", '{"log_balancedness": true, "rebalance": false}'),
)


def pass_server_options(cfg: ProfileConfig) -> list[tuple[str, str | None]]:
    """The (flag, value) options this pass's kind adds to the server, beyond the config.

    They change what the engine compiles and tunes (vLLM hashes its whole config into
    its FlashInfer autotune cache file), so the warm-caches key holds them too
    (`alignment/warm_caches.py:deployment_key`).
    """
    if cfg.profile_kind not in ROUTING_PROFILE_KINDS:
        return []
    options = list(_PROFILE_KIND_SERVER_ARGS.get(cfg.profile_kind, ()))
    if cfg.captures_expert_load:
        options += _EXPERT_LOAD_SERVER_ARGS
    return options


def _append_backend_server_args(server_argv: list[str], cfg: ProfileConfig) -> None:
    """Add backend- and pass-required server flags exactly once to the launch argv."""
    for argument in cfg.workload.backend.required_server_args:
        if argument not in server_argv:
            server_argv.append(argument)
    for flag, value in pass_server_options(cfg):
        # argparse accepts both `--flag value` and `--flag=value`.
        present = [
            i for i, arg in enumerate(server_argv) if arg == flag or arg.startswith(f"{flag}=")
        ]
        if not present:
            server_argv.append(flag)
            if value is not None:
                server_argv.append(value)
            continue
        if value is None:
            continue
        # A valued option here carries a JSON object, which is a set of settings
        # rather than a switch. A preset that tuned one of them must not
        # silently drop the setting the pass cannot work without, so the two are
        # merged and the pass's own setting wins.
        index = present[-1]
        if server_argv[index] == flag:
            if index + 1 >= len(server_argv):
                raise ValueError(f"{flag} in server args carries no value")
            authored = server_argv.pop(index + 1)
        else:
            authored = server_argv[index].split("=", 1)[1]
        merged = {**json.loads(authored), **json.loads(value)}
        server_argv[index] = f"{flag}={json.dumps(merged, separators=(',', ':'))}"


class CaptureError(RuntimeError):
    """Some passes of a server session were not captured; the message names each."""


@dataclass
class _Pass:
    """One profile pass of a session and where its evidence goes."""

    cfg: ProfileConfig
    log_dir: Path
    prepared_replay: load_generator.PreparedReplay
    # What the finish needs of the checkpoint, which its machine may not have.
    checkpoint: dict[str, int]

    @property
    def engine_dir(self) -> Path:
        return self.log_dir / self.cfg.engine

    @property
    def nsys_dir(self) -> Path:
        return self.log_dir / "nsys"

    @property
    def server_log(self) -> Path:
        return self.engine_dir / f"{self.cfg.name}_server.log"

    @property
    def drive_summary_path(self) -> Path:
        return self.engine_dir / f"{self.cfg.name}_drive_summary.json"

    @property
    def is_nsys(self) -> bool:
        return self.cfg.profile_kind == "nsys"


def _resolved_log_dir(cfg: ProfileConfig) -> Path:
    log_dir = Path(cfg.log_dir)
    return log_dir if log_dir.is_absolute() else REPO_ROOT / log_dir


def session_dir(cfgs: Sequence[ProfileConfig]) -> Path:
    """Scratch of a running session, in its first pass's directory.

    Holds the server's whole log and nsys's unsorted reports. Every pass takes
    its own part out of it, and a session that captured everything removes it;
    after a failure the log is still there.
    """
    return _resolved_log_dir(server_session.session_order(cfgs)[0]) / "session"


def _check_capture(cfg: ProfileConfig) -> None:
    """What a new capture refuses before anything starts."""
    if cfg.profile_kind not in PROFILE_KINDS:
        raise ValueError(f"unsupported profile_kind: {cfg.profile_kind!r}")
    if cfg.workload is not None and cfg.workload.warmup:
        if cfg.engine != "vllm" or (
            cfg.profile_kind == "nsys" and cfg.nsys.capture_mode != "cuda_profiler_api"
        ):
            raise ValueError("warmup requires vLLM and cuda_profiler_api for NSYS captures")
        if not cfg.server.enable_server_load_tracking:
            raise ValueError("warmup requires server.enable_server_load_tracking")
    if cfg.prewarm is not None and cfg.engine != "vllm":
        raise ValueError("prewarm addresses DP ranks through vLLM's X-data-parallel-rank header")
    if cfg.engine == "sglang" and cfg.python_runtime is None:
        raise ValueError("a new SGLang profile requires an explicit python_runtime")


def _server_launch(cfgs: Sequence[ProfileConfig]) -> tuple[Any, str, list[str], dict, dict | None]:
    """Driver, interpreter, server argv, environment and runtime record for `cfgs`' server."""
    lead = cfgs[0]
    driver, _, _ = _engine(lead)
    nsys_passes = [cfg for cfg in cfgs if cfg.profile_kind == "nsys"]
    fork_python = _resolve_fork_python(lead)
    server_argv = driver.build_server_argv(fork_python, lead.server)
    _append_backend_server_args(server_argv, lead)
    if nsys_passes:
        server_argv += list(driver.NSYS_CAPTURE_SERVER_ARGS)
        if nsys_passes[0].nsys.capture_mode == "cuda_profiler_api":
            server_argv += driver.cuda_profiler_server_args(lead)
    runtime_provenance = runtime_artifacts.prepare_python_runtime(fork_python, lead.python_runtime)
    env = driver.build_server_env(
        fork_python,
        lead.cuda_visible_devices,
        driver_compat_lib_dir=lead.driver_compat_lib_dir,
    )
    if lead.python_runtime is not None:
        env.update(lead.python_runtime.environment)
    if len(cfgs) > 1 or any(cfg.workload.warmup for cfg in cfgs):
        # vLLM exposes reset_prefix_cache through its development router.
        env["VLLM_SERVER_DEV_MODE"] = "1"
    if lead.profile_kind in ROUTING_PROFILE_KINDS:
        # These passes measure routing, not phase timing.  NVTX construction and
        # NSYS are disabled so their deliberate EPLB all-reduce/D2H logging
        # overhead cannot be confused with the timing pass.
        env.update(driver.TIMING_INSTRUMENTATION_OFF_ENV)
    if nsys_passes:
        driver.validate_nsys_capture_environment(fork_python, env=env, cwd=REPO_ROOT)
    return driver, fork_python, server_argv, env, runtime_provenance


def warm_engine(cfg: ProfileConfig) -> dict:
    """The warm-caches pass (`alignment/warm_caches.py`): the server argv and
    environment of a capture, without nsys and without a workload. The engine
    compiles and tunes to ready and is stopped there."""
    require_gpu(f"an alignment warm-up (starts {cfg.engine})")
    _check_capture(cfg)
    log_dir = _resolved_log_dir(cfg)
    engine_dir = log_dir / cfg.engine
    engine_dir.mkdir(parents=True, exist_ok=True)
    driver, fork_python, server_argv, env, runtime_provenance = _server_launch([cfg])
    capture_facts.record(cfg, env, log_dir)
    driver.write_launch_metadata(
        engine_dir / f"{cfg.name}_launch.json",
        server_argv, server_argv, env, cfg, fork_python, None, runtime_provenance,
    )
    server_log = engine_dir / f"{cfg.name}_server.log"
    base_url = f"http://{cfg.server.host}:{cfg.server.port}"
    print(f"[profile] warming: {' '.join(server_argv[:6])} ... (log: {server_log})", flush=True)
    with server_log.open("w") as log_fh:
        proc = _spawn_server(server_argv, env, log_fh)
        try:
            driver.wait_for_ready(base_url, proc, cfg.server.startup_timeout)
            driver.verify_server_started(server_log, cfg.server)
            print("[profile] server ready; warm-caches stops it here", flush=True)
        finally:
            _shutdown(proc, wrapped=False)
    return {"warm_only": True, "server_log": str(server_log)}


def _spawn_server(argv: list[str], env: dict[str, str], log_fh) -> subprocess.Popen:
    return subprocess.Popen(
        argv,
        env=env,
        stdout=log_fh,
        stderr=subprocess.STDOUT,
        cwd=str(REPO_ROOT),
        start_new_session=True,
    )


def capture_profiles(cfgs: Sequence[ProfileConfig]) -> None:
    """Capture every pass on one server, leaving each its raw evidence.

    Only what needs the GPUs happens here: start the server once, then per pass
    reset the prefix cache, replay the workload and, for an nsys pass, record its
    window. `finalize_profile` turns the evidence into results later, on CPU.

    A pass is captured once its `capture.json` says complete. One that fails does not
    cost the others while the server is still sound; all failures are raised
    together at the end (`CaptureError`).
    """
    require_gpu(
        f"an alignment {'/'.join(sorted({cfg.profile_kind for cfg in cfgs}))} capture "
        f"(starts {cfgs[0].engine})"
    )
    for cfg in cfgs:
        _check_capture(cfg)
    if len(cfgs) > 1 and len(server_session.group_by_server(cfgs)) > 1:
        raise ValueError(
            "these passes need different servers: "
            + "; ".join(
                ", ".join(item.name for item in group)
                for group in server_session.group_by_server(cfgs)
            )
        )
    passes = []
    for cfg in server_session.session_order(cfgs):
        log_dir = _resolved_log_dir(cfg)
        log_dir.mkdir(parents=True, exist_ok=True)
        item = _Pass(
            cfg,
            log_dir,
            load_generator.prepare_replay(cfg.workload, log_dir),
            _corpus_checkpoint(cfg) if cfg.profile_kind == "token_corpus" else {},
        )
        item.engine_dir.mkdir(parents=True, exist_ok=True)
        passes.append(item)
    if len({item.log_dir for item in passes}) != len(passes):
        raise ValueError("two passes of one session share a log_dir")
    # Build and normalize before nsys starts. This avoids capturing Rust
    # compile work and ensures a bad trace fails before allocating vLLM GPU
    # memory.
    load_generator.build_session_runner()
    _Session(passes).run()


class _Session:
    """One running server and the passes it captures in turn."""

    def __init__(self, passes: list[_Pass]) -> None:
        self.passes = passes
        self.lead = passes[0].cfg
        self.server = self.lead.server
        self.dir = session_dir([item.cfg for item in passes])
        self.log = self.dir / "server.log"
        self.report_stem = self.dir / "report"
        self.base_url = f"http://{self.server.host}:{self.server.port}"
        self.peers: multinode.Peers | None = None
        self.startup_end = 0
        self.prewarm_results: list[dict] | None = None
        self.nsys: nsys_capture.ResolvedNsysExecutable | None = None
        # Where nsys keeps its raw reports, when the passes take them from there.
        # Otherwise nsys writes the lone pass's report itself, as the server exits.
        self.raw_reports: Path | None = None
        self.whole_at_exit = server_session.needs_own_server(self.lead)
        # A window was opened and its raw report is not in a pass's hands yet.
        self.report_due = False

    def run(self) -> None:
        # What follows overwrites the records an earlier capture is read with.
        for item in self.passes:
            server_session.begin_capture(item.log_dir)
        shutil.rmtree(self.dir, ignore_errors=True)
        # Whole reports are written here, and stay if the capture fails.
        self.dir.mkdir(parents=True, mode=0o700)
        cfgs = [item.cfg for item in self.passes]
        self.driver, fork_python, server_argv, env, runtime_provenance = _server_launch(cfgs)
        facts = capture_facts.record(self.lead, env, self.passes[0].log_dir)
        for item in self.passes[1:]:
            (item.log_dir / capture_facts.FACTS_NAME).write_text(json.dumps(facts, indent=2))
        nsys_cfgs = [cfg.nsys for cfg in cfgs if cfg.profile_kind == "nsys"]
        prefix: list[str] = []
        if nsys_cfgs:
            self.nsys = nsys_capture.resolve_nsys_executable(nsys_cfgs[0].executable)
            if not self.whole_at_exit:
                # nsys puts them in its TMPDIR; the server keeps the one it had.
                self.raw_reports = Path(tempfile.mkdtemp(prefix="nsys-"))
                server_tmp = env.get("TMPDIR") or "/tmp"
                env["TMPDIR"] = str(self.raw_reports)
            prefix = nsys_capture.start_capture(
                [
                    item.nsys_dir / f"{item.cfg.name}.nsys-rep"
                    for item in self.passes
                    if item.is_nsys
                ],
                converted_in=self.dir if self.whole_at_exit else None,
            )
            prefix += nsys_capture.build_nsys_prefix(
                self.nsys,
                nsys_cfgs[0],
                self.report_stem,
                windows=None if self.whole_at_exit else len(nsys_cfgs),
            )
            if self.raw_reports is not None:
                prefix.append(f"--env-var=TMPDIR={server_tmp}")
        peer_launch: dict[int, dict] = {}
        if self.server.nnodes > 1:
            server_argv, peer_launch = self._peer_launch(server_argv, env)
        full_argv = prefix + server_argv
        for item in self.passes:
            self.driver.write_launch_metadata(
                item.engine_dir / f"{item.cfg.name}_launch.json",
                full_argv,
                server_argv,
                env,
                item.cfg,
                fork_python,
                self.nsys.provenance() if self.nsys is not None else None,
                runtime_provenance,
            )
        kinds = ", ".join(dict.fromkeys(cfg.profile_kind for cfg in cfgs))
        print(
            f"[profile] launching one server for {len(cfgs)} pass(es) ({kinds}): "
            f"{' '.join(full_argv[:6])} ... (log: {self.log})",
            flush=True,
        )
        failures: list[str] = []
        with self.log.open("w") as log_fh:
            proc = _spawn_server(full_argv, env, log_fh)
            try:
                if self.peers is not None:
                    self.peers.launch(peer_launch)
                failures = self._capture_all(proc)
            except BaseException as error:
                self._raise_if_autotuned(error)
                raise
            finally:
                if self.peers is not None:
                    self.peers.request_stop()
                _shutdown(proc, wrapped=self.nsys is not None)
                if self.peers is not None:
                    exits = self.peers.wait_stopped()
                    print(f"[profile] peer node exits: {exits}", flush=True)
                if self.raw_reports is not None:
                    shutil.rmtree(self.raw_reports, ignore_errors=True)
        if failures:
            raise CaptureError(
                f"{len(failures)} of {len(self.passes)} pass(es) not captured "
                f"(server log: {self.log}):\n" + "\n".join(failures)
            )
        if self.whole_at_exit:
            self._finish_lone_pass()
        shutil.rmtree(self.dir)

    def _raise_if_autotuned(self, error: BaseException) -> None:
        # An engine stopped by the autotune guard is a set-up error with one
        # fix, not a capture failure to investigate: say which.
        line = forbidden_line(self.log.read_text(errors="replace"))
        if line is not None:
            raise AutotuneForbiddenError(
                f"the engine tried to tune kernels and the autotune guard stopped it "
                f"({self.log}): {line}"
            ) from error

    def _peer_launch(
        self, server_argv: list[str], env: dict[str, str]
    ) -> tuple[list[str], dict[int, dict]]:
        """The head's argv and each peer node's launch, for a server over several nodes."""
        cfg, item, topo = self.lead, self.passes[0], multinode.topology()
        if topo is None or topo.nodes != cfg.server.nnodes or not topo.is_head:
            raise RuntimeError(
                f"server.nnodes={cfg.server.nnodes} needs a {cfg.server.nnodes}-node job "
                f"with this runner on node 0 ({multinode.NODE_COUNT_ENV}="
                f"{os.environ.get(multinode.NODE_COUNT_ENV)!r})"
            )
        # DP ranks per node; 0 when one replica's TP group spans the nodes.
        if cfg.server.dp_size % cfg.server.nnodes == 0:
            local_dp = cfg.server.dp_size // cfg.server.nnodes
        elif cfg.server.dp_size == 1:
            local_dp = 0
        else:
            raise ValueError(
                f"dp_size={cfg.server.dp_size} over nnodes={cfg.server.nnodes}: either every "
                "node holds whole DP ranks or one replica spans all nodes"
            )
        server_argv = multinode.head_argv(server_argv, topo, local_dp)
        overlay, unset = multinode.env_overlay(env)
        item.nsys_dir.mkdir(parents=True, exist_ok=True)
        launch = {}
        for k in range(1, topo.nodes):
            argv = multinode.peer_argv(server_argv, k, local_dp)
            if self.nsys is not None:
                argv = (
                    nsys_capture.build_nsys_prefix(
                        self.nsys, cfg.nsys, item.nsys_dir / f"{cfg.name}_node{k}"
                    )
                    + argv
                )
            launch[k] = {
                "argv": argv,
                "env": overlay,
                "unset": unset,
                "engine_server": True,
                "cwd": str(REPO_ROOT),
                "log": str(item.engine_dir / f"{cfg.name}_server.node{k}.log"),
                "wrapped": self.nsys is not None,
                "nsys_report": str(item.nsys_dir / f"{cfg.name}_node{k}.nsys-rep")
                if self.nsys is not None
                else None,
            }
        self.peers = multinode.Peers(topo, f"{item.log_dir.name}-{cfg.name}-{os.getpid()}")
        return server_argv, launch

    def _capture_all(self, proc: subprocess.Popen) -> list[str]:
        """Run every pass on the started server; what failed, one line each."""
        if self.peers is not None:
            self.peers.wait_started(600.0)
        self.driver.wait_for_ready(self.base_url, proc, self.server.startup_timeout)
        self.driver.verify_server_started(self.log, self.server)
        if self.lead.prewarm is not None:
            started = time.monotonic()
            self.prewarm_results = self.driver.send_prewarm(
                self.base_url,
                self.server.served_model_name or self.server.model_path,
                self.lead.prewarm,
                self.server.dp_size,
            )
            print(
                f"[profile] prewarm: {len(self.prewarm_results)} request(s) in "
                f"{time.monotonic() - started:.1f} s",
                flush=True,
            )
        self.startup_end = self.log.stat().st_size
        failures: list[str] = []
        for position, item in enumerate(self.passes):
            print(
                f"[profile] pass {position + 1}/{len(self.passes)}: {item.cfg.name}", flush=True
            )
            failure = _server_failure(proc, self.log, self.peers)
            try:
                self._capture_pass(item, position, failure)
            except Exception as error:  # noqa: BLE001 - reported with the others below
                self._raise_if_autotuned(error)
                failures.append(f"  {item.cfg.name}: {type(error).__name__}: {error}")
                print(f"[profile] pass failed: {failures[-1].strip()}", file=sys.stderr, flush=True)
            rest = self.passes[position + 1 :]
            if rest and (reason := self._unfit_for_next(item, failure)) is not None:
                failures += [f"  {other.cfg.name}: not run ({reason})" for other in rest]
                break
        return failures

    def _unfit_for_next(self, item: _Pass, server_failure) -> str | None:
        """Why no further pass may run on this server after `item`, or None."""
        if (reason := server_failure()) is not None:
            return reason
        if self.report_due:
            # nsys names its reports itself, so a late one would be taken for the
            # next window's.
            return f"the nsys report of {item.cfg.name} is unaccounted for"
        idle = self._idle(item)
        if idle is None:
            return "the server cannot tell whether it drained"
        return None if idle else "the server did not drain"

    def _idle(self, item: _Pass) -> bool | None:
        return self.driver.wait_for_idle(self.base_url, item.cfg.idle, self.server)

    def _capture_pass(self, item: _Pass, position: int, server_failure) -> None:
        cfg = item.cfg
        item.nsys_dir.mkdir(parents=True, exist_ok=True)
        start = self.log.stat().st_size if position else self.startup_end
        if position:
            self.driver.reset_prefix_cache(self.base_url)
        known_reports = self._raw_reports()
        counters = self.driver.SPEC_DECODE_COUNTERS and self.driver.speculative_decode_enabled(
            cfg.server
        )
        window = _NsysWindow(self.driver, self.base_url, cfg) if item.is_nsys else None
        boundary: dict[str, Any] = {}
        peer_marks: dict[int, int] = {}

        def measurement_ready() -> None:
            # The warm-up's requests have completed, so a server that cannot tell is idle.
            if self._idle(item) is False:
                raise RuntimeError("server did not drain before measurement")
            refused = self.driver.prefix_reset_failure(_read_span(self.log, start))
            if refused is not None:
                raise RuntimeError(f"the engine kept its prefix cache: {refused}")
            boundary["log_offset"] = self.log.stat().st_size
            if self.peers is not None:
                peer_marks.update(self.peers.mark())
            if window is not None:
                self.report_due = self.raw_reports is not None
                window.open()
            if counters:
                boundary["counters"] = self.driver.fetch_spec_decode_metrics(self.base_url)
            boundary["start_ns"] = time.monotonic_ns()
            print("[profile] frontend ready; measurement begins", flush=True)

        try:
            drive_summary = load_generator.run_replay(
                cfg.workload,
                item.prepared_replay,
                base_url=self.base_url,
                model=cfg.server.served_model_name or cfg.server.model_path,
                measurement_ready=measurement_ready,
                server_failure=server_failure,
                stop=window.closed if window is not None else None,
                # Only the corpus pass needs per-token routes, and it pays for
                # them with the replay's streaming timeline. An expert_popularity
                # pass reads the server's own counters and keeps its timeline.
                routed_experts_dir=_prepared_routes_dir(cfg, item.log_dir),
            )
            # EngineCore metrics use the same host CLOCK_MONOTONIC domain. The
            # explicit window lets workload alignment exclude server-startup
            # and prefix-cache preflight iterations without consulting NSYS.
            drive_summary["replay_start_monotonic_ns"] = boundary["start_ns"]
            drive_summary["replay_end_monotonic_ns"] = time.monotonic_ns()
            if self.prewarm_results is not None:
                drive_summary["prewarm"] = self.prewarm_results
            if peer_marks:
                drive_summary["peer_measurement_log_offsets"] = {
                    str(k): v for k, v in peer_marks.items()
                }
            if window is not None:
                window.finish()
            idle = self._idle(item)
            if idle is False:
                raise RuntimeError("the server did not drain after the replay")
            complete = drive_summary["replay_outcome"] == "complete"
            # Null only for a replay cut short on a server that cannot tell.
            drive_summary["reached_idle"] = True if idle or complete else None
            if counters and complete:
                drive_summary["spec_decode_metrics_before"] = boundary["counters"]
                drive_summary["spec_decode_metrics_after"] = (
                    self.driver.fetch_spec_decode_metrics(self.base_url)
                )
        finally:
            if window is not None:
                window.abandon()
        time.sleep(2)  # let the last iterations' records reach the log
        if self.raw_reports is not None and window is not None:
            self._take_raw_report(
                known_reports, item.nsys_dir / (cfg.name + nsys_capture.RAW_REPORT_SUFFIX)
            )
            self.report_due = False
        if (reason := server_failure()) is not None:
            raise RuntimeError(f"server failed after the replay: {reason}")
        drive_summary["measurement_log_offset"] = server_session.write_pass_log(
            self.log,
            item.server_log,
            startup_end=self.startup_end,
            start=start,
            mark=boundary["log_offset"],
            end=self.log.stat().st_size,
        )
        item.drive_summary_path.write_text(json.dumps(drive_summary, indent=2))
        print(f"[profile] workload done: {drive_summary}", flush=True)
        if not self.whole_at_exit:
            self._record(item, position)

    def _record(self, item: _Pass, position: int) -> None:
        server_session.write_capture_record(
            item.log_dir,
            {
                "name": item.cfg.name,
                "profile_kind": item.cfg.profile_kind,
                "checkpoint": item.checkpoint,
                # What ran on this server before this pass, in order.
                "session": {
                    "position": position,
                    "passes": [other.cfg.name for other in self.passes],
                },
            },
        )

    def _raw_reports(self) -> set[Path]:
        if self.raw_reports is None:
            return set()
        return set(self.raw_reports.glob("*" + nsys_capture.RAW_REPORT_SUFFIX))

    def _take_raw_report(self, known: set[Path], target: Path) -> None:
        """Move the raw report of the window that just closed to `target`.

        nsys names the files itself, so this one is told by being new. nsys still
        writes to it for some seconds after `/stop_profile`; it is whole once
        nsys has closed it.
        """
        deadline = time.monotonic() + RAW_REPORT_TIMEOUT_SECONDS
        while True:
            new = self._raw_reports() - known
            if len(new) > 1:
                raise RuntimeError(f"one window left several nsys reports: {sorted(new)}")
            if new and not _is_open(raw := new.pop()):
                break
            if time.monotonic() > deadline:
                raise RuntimeError(
                    f"nsys left no whole report within {RAW_REPORT_TIMEOUT_SECONDS:.0f} s"
                )
            time.sleep(1)
        shutil.move(raw, target)

    def _finish_lone_pass(self) -> None:
        """A server with needs of its own ran one pass; its report and log are whole
        only now that the server has exited. A multi-node one is folded into the
        single-node shape as well."""
        item = self.passes[0]
        if self.nsys is not None:
            (report,) = self.dir.glob("*.nsys-rep")
            shutil.move(report, item.nsys_dir / f"{item.cfg.name}.nsys-rep")
        if self.peers is not None:
            # Shutdown lines included. A lone pass's log starts where the session's
            # does, so the marks still hold.
            shutil.copyfile(self.log, item.server_log)
            _fold_peers(
                item.cfg,
                self.peers,
                engine_dir=item.engine_dir,
                server_log=item.server_log,
                out_rep=item.nsys_dir / item.cfg.name,
                nsys_dir=item.nsys_dir,
                drive_summary=json.loads(item.drive_summary_path.read_text()),
                drive_summary_path=item.drive_summary_path,
                nsys_executable=self.nsys,
            )
        self._record(item, 0)


#: How long nsys may take to write out one closed window's raw report.
RAW_REPORT_TIMEOUT_SECONDS = 600.0


def _is_open(path: Path) -> bool:
    """Whether any process of this user still has `path` open."""
    for link in Path("/proc").glob("[0-9]*/fd/*"):
        try:
            if os.readlink(link) == str(path):
                return True
        except OSError:  # the process or descriptor is gone, or not ours
            continue
    return False


def _read_span(path: Path, start: int) -> str:
    with path.open("rb") as log:
        log.seek(start)
        return log.read().decode(errors="replace")


class _NsysWindow:
    """The kernel window of one nsys pass.

    With `capture_duration_seconds` a timer closes it and sets `closed`, which
    ends the replay: kernel evidence is all an nsys pass is for. Without a
    duration the window lasts as long as the replay. A capture mode that does
    not go through the engine's profiler endpoints has nothing to open.
    """

    def __init__(self, driver, base_url: str, cfg: ProfileConfig) -> None:
        self._driver = driver
        self._base_url = base_url
        self._nsys = cfg.nsys
        self._controlled = cfg.nsys.capture_mode == "cuda_profiler_api"
        self._cancelled = threading.Event()
        self._timer: threading.Thread | None = None
        self._errors: list[BaseException] = []
        self._active = False
        self.closed = threading.Event()

    def open(self) -> None:
        if not self._controlled:
            return
        self._driver.set_cuda_profile(self._base_url, active=True)
        self._active = True
        if self._nsys.capture_duration_seconds is not None:
            self._timer = threading.Thread(target=self._close_on_time, name="nsys-window")
            self._timer.start()

    def _close_on_time(self) -> None:
        if self._cancelled.wait(self._nsys.capture_duration_seconds):
            return
        try:
            self._driver.set_cuda_profile(self._base_url, active=False)
            self._active = False
        except BaseException as error:  # noqa: BLE001 - raised by `finish`
            self._errors.append(error)
        self.closed.set()

    def finish(self) -> None:
        """After the replay: close the window if it is still open."""
        self._join()
        if self._errors:
            raise RuntimeError("bounded NSYS capture stop failed") from self._errors[0]
        if self._active:
            self._driver.set_cuda_profile(self._base_url, active=False)
            self._active = False

    def abandon(self) -> None:
        """Never leave the profiler running; the replay's own error matters more."""
        self._join()
        if self._active:
            try:
                self._driver.set_cuda_profile(self._base_url, active=False)
            except RuntimeError:
                pass
            self._active = False

    def _join(self) -> None:
        self._cancelled.set()
        if self._timer is not None:
            self._timer.join()


# SGLang's parent process logs this when a scheduler/detokenizer subprocess
# dies, then keeps its HTTP server up with the requests left open.
_SGLANG_SUBPROCESS_CRASH = re.compile(r"Subprocess \S+ \(pid=\d+\) crashed with exit code")


def _fold_peers(
    cfg: ProfileConfig,
    peers: multinode.Peers,
    *,
    engine_dir: Path,
    server_log: Path,
    out_rep: Path,
    nsys_dir: Path,
    drive_summary: dict,
    drive_summary_path: Path,
    nsys_executable,
) -> dict:
    """Fold a multi-node capture into the single-node shape `finalize_profile` reads.

    The head's log becomes ``*_server.node0.log`` and ``*_server.log`` the
    merged one (peers' monotonic stamps on the head's clock); each node's
    Nsight report is exported and merged into the ``.sqlite`` beside the head's
    report, its devices renumbered ``node * L + local``.
    """

    k_range = list(peers.ranks())
    offsets = peers.offsets()
    head_log = engine_dir / f"{cfg.name}_server.node0.log"
    os.replace(server_log, head_log)
    peer_logs = {k: engine_dir / f"{cfg.name}_server.node{k}.log" for k in k_range}
    recorded = drive_summary.get("peer_measurement_log_offsets") or {}
    marks = {int(k): v for k, v in recorded.items()}
    merged_offset = multinode.merge_server_logs(
        head_log,
        peer_logs,
        offsets,
        server_log,
        head_mark=drive_summary.get("measurement_log_offset"),
        peer_marks=marks,
    )
    folded = {
        "nodes": cfg.server.nnodes,
        "monotonic_offsets_ns": {str(k): v for k, v in offsets.items()},
        "node_logs": {"0": str(head_log), **{str(k): str(p) for k, p in peer_logs.items()}},
        "head_measurement_log_offset": drive_summary.get("measurement_log_offset"),
    }
    drive_summary = {**drive_summary, "measurement_log_offset": merged_offset, "multinode": folded}
    if nsys_executable is not None:
        local = cfg.local_gpu_count
        head_rep = out_rep.with_suffix(".nsys-rep")
        head_sqlite = nsys_capture.export_sqlite(nsys_executable, head_rep)
        node0_sqlite = nsys_dir / f"{cfg.name}_node0.sqlite"
        os.replace(head_sqlite, node0_sqlite)
        peer_sqlite = {
            k: nsys_capture.export_sqlite(
                nsys_executable, nsys_dir / f"{cfg.name}_node{k}.nsys-rep"
            )
            for k in k_range
        }
        folded["nsys_merge"] = multinode.merge_nsys_sqlite(
            node0_sqlite, peer_sqlite, local, head_rep.with_suffix(".sqlite")
        )
    drive_summary_path.write_text(json.dumps(drive_summary, indent=2))
    return drive_summary


def _server_failure(
    proc: subprocess.Popen, server_log: Path, peers: multinode.Peers | None = None
):
    """A poll for `run_replay`: why the server can no longer answer, or None.

    Reads only the log written since the previous poll, and keeps answering with
    the first failure it saw.
    """

    offset = server_log.stat().st_size
    failed: str | None = None

    def poll() -> str | None:
        nonlocal failed
        if failed is None:
            failed = look()
        return failed

    def look() -> str | None:
        nonlocal offset
        code = proc.poll()
        if code is not None:
            return f"server process exited with code {code}"
        if peers is not None:
            failure = peers.failure()
            if failure:
                return failure
        with server_log.open("rb") as log:
            log.seek(offset)
            chunk = log.read()
        complete = chunk.rfind(b"\n") + 1  # leave a partial last line for later
        offset += complete
        for line in chunk[:complete].decode(errors="replace").splitlines():
            if MARKER in line or _SGLANG_SUBPROCESS_CRASH.search(line):
                return line.strip()
        return None

    return poll


def _check_routes_cover_replay(summary_path: Path, routes: Path) -> None:
    """Refuse a corpus that silently lost some of the replay's requests.

    The load generator records a request whose response carried no routes as a
    failed step and still exits cleanly, and the packer reads whatever files
    exist. One file per successful step is the only evidence the two agree.
    """
    common = json.loads(Path(summary_path).read_text())["replay"]["common"]
    captured = len(list(routes.glob("*.npy")))
    if common["failed_steps"] or captured != common["success_steps"]:
        raise ValueError(
            f"token_corpus replay: {common['success_steps']} steps succeeded and "
            f"{common['failed_steps']} failed, but {captured} carried routes; a corpus "
            "missing requests would be packed as if it were the whole workload"
        )


def _analysis_window(
    cfg: ProfileConfig,
    metrics_jsonl: Path,
    dp_rank_by_device: dict[int, int],
    *,
    measured_from_mark: bool,
) -> tuple[int | None, int | None, int | None]:
    """The configured excerpt in the engine's own iteration numbers, and the DP
    rank it was counted from (None when it needed no shift).

    The config counts from the first measured iteration. The engine counts from
    its start, over warm-up and every earlier pass on the server, so the excerpt
    is shifted by the first iteration the reference rank (the lowest device's)
    measured. A capture that marked no measurement start counts from the engine's.
    """
    bounds = (cfg.nsys.analyze_iteration_start, cfg.nsys.analyze_iteration_end)
    if bounds == (None, None) or not measured_from_mark:
        return *bounds, None
    rank = dp_rank_by_device[min(dp_rank_by_device)] if dp_rank_by_device else 0
    with metrics_jsonl.open() as rows:
        measured = [
            row["iteration_index"]
            for row in map(json.loads, rows)
            if row["dp_rank"] == rank and row["iteration_index"] is not None
        ]
    if not measured:
        raise ValueError(f"no measured iteration of DP rank {rank} to count the excerpt from")
    first = min(measured)
    start, end = (None if bound is None else bound + first for bound in bounds)
    return start, end, rank


def finalize_profile(cfg: ProfileConfig) -> dict:
    """Turn a capture's raw evidence into normalized artifacts and the result manifest.

    Reads only files the capture wrote, so it needs no GPU, engine, trace or
    checkpoint, may run on another machine than the capture, and may run again. The
    capture is the expensive, non-reproducible part; a failure here never costs
    another one.

    A capture older than `capture.json` is taken as complete, and its token corpus
    still reads the checkpoint.
    """
    log_dir = _resolved_log_dir(cfg)
    record = server_session.read_capture_record(log_dir)
    if record is not None and not record["complete"]:
        why = record.get("rejected", "it did not complete")
        raise RuntimeError(f"the last capture in {log_dir} is unusable ({why}); capture it again")
    engine_dir = log_dir / cfg.engine
    server_log = engine_dir / f"{cfg.name}_server.log"
    if not server_log.is_file():
        raise FileNotFoundError(f"nothing captured: no server log at {server_log}")
    replay_log = load_generator.replay_log_path(log_dir)
    replay_summary = load_generator.replay_summary_path(log_dir)
    drive_summary_path = engine_dir / f"{cfg.name}_drive_summary.json"
    if drive_summary_path.is_file():
        drive_summary = json.loads(drive_summary_path.read_text())
    else:
        # A capture from before the summary was persisted: rebuilt from the config
        # and the replay. `reached_idle` observed the live server and is left out.
        drive_summary = {
            "source_trace": str((REPO_ROOT / cfg.workload.frontend.path).resolve()),
            "frontend_type": cfg.workload.frontend.type,
            "backend_type": cfg.workload.backend.type,
            "log_path": str(replay_log),
            "summary_path": str(replay_summary),
        }
    drive_summary = image_runtime.on_host(drive_summary, log_dir)
    capture = image_runtime.capture_runtime(log_dir)
    replay_complete = drive_summary.get("replay_outcome", "complete") == "complete"
    out_rep = log_dir / "nsys" / cfg.name
    is_routing = cfg.profile_kind in ROUTING_PROFILE_KINDS
    is_workload_metrics = cfg.profile_kind == "workload_metrics"
    driver, records, _ = _engine(cfg)

    speculative = driver.speculative_decode_enabled(cfg.server)
    spec_artifacts = {}
    if speculative and replay_complete and driver.SPEC_DECODE_COUNTERS:
        before = drive_summary.get("spec_decode_metrics_before")
        after = drive_summary.get("spec_decode_metrics_after")
        if before is None or after is None:
            raise ValueError("spec-decode capture requires persisted replay counter snapshots")
        spec_metrics_path = log_dir / "spec_decode_metrics.json"
        spec_metrics_path.write_text(json.dumps(spec_decode.replay_delta(before, after), indent=2))
        spec_artifacts["spec_decode_metrics_json"] = str(spec_metrics_path)

    measurement_log = server_log
    offset = drive_summary.get("measurement_log_offset")
    if cfg.workload.warmup and offset is None:
        raise ValueError("warmup capture is missing its persisted measurement log boundary")
    if offset is not None:
        if not isinstance(offset, int) or not 0 <= offset <= server_log.stat().st_size:
            raise ValueError("invalid measurement log offset")
        measurement_log = engine_dir / f"{cfg.name}_measurement.log"
        with server_log.open("rb") as source, measurement_log.open("wb") as target:
            source.seek(offset)
            shutil.copyfileobj(source, target)
    metrics_jsonl = engine_dir / f"{cfg.name}_metrics.jsonl"
    n_metrics = record_extraction.extract_metrics_jsonl(
        measurement_log, metrics_jsonl, dp_size=cfg.server.dp_size, records=records
    )
    if speculative and replay_complete and not driver.SPEC_DECODE_COUNTERS:
        acceptance = spec_decode.from_progress(metrics_jsonl)
        if acceptance is not None:
            spec_metrics_path = log_dir / "spec_decode_metrics.json"
            spec_metrics_path.write_text(json.dumps(acceptance, indent=2))
            spec_artifacts["spec_decode_metrics_json"] = str(spec_metrics_path)

    if is_routing:
        # These passes deliberately disable the engine's timing instrumentation.
        # Request timing belongs to the clean NSYS pass; requiring it here
        # would reject an otherwise valid popularity capture.
        expert_load_artifacts = _extract_expert_load(
            cfg,
            measurement_log,
            engine_dir,
            log_dir,
            records,
            speculative=speculative,
            window={
                "replay_start_monotonic_ns": drive_summary.get("replay_start_monotonic_ns"),
                "replay_end_monotonic_ns": drive_summary.get("replay_end_monotonic_ns"),
            }
            if speculative
            else {},
        )
        corpus_artifacts = {}
        if cfg.profile_kind == "token_corpus":
            # Packed from the routes the replay persisted, and range-checked
            # against the checkpoint's own expert count.
            _check_routes_cover_replay(replay_summary, log_dir / ROUTED_EXPERTS_DIR)
            manifest = token_corpus.pack_token_corpus(
                log_dir / ROUTED_EXPERTS_DIR,
                log_dir / TOKEN_CORPUS_DIR,
                **(record["checkpoint"] if record is not None else _corpus_checkpoint(cfg)),
            )
            corpus_artifacts = {
                "token_corpus_manifest": str(log_dir / TOKEN_CORPUS_DIR / "manifest.json"),
                "token_corpus_tokens": manifest["num_tokens"],
                "token_corpus_layers": manifest["num_layers"],
            }
        result = {
            **spec_artifacts,
            **corpus_artifacts,
            **expert_load_artifacts,
            "profile_kind": cfg.profile_kind,
            "engine": cfg.engine,
            "log_dir": str(log_dir),
            "metrics_jsonl": str(metrics_jsonl),
            "server_log": str(server_log),
            "gpu": cfg.gpu,
            "server_tp_size": cfg.server.tp_size,
            "server_dp_size": cfg.server.dp_size,
            "cuda_visible_devices": cfg.cuda_visible_devices,
            "replay_result": str(replay_log.resolve()),
            "drive_summary": drive_summary,
            **capture,
        }
        (log_dir / "profile_result.json").write_text(
            json.dumps(artifact_paths.record(result, log_dir), indent=2)
        )
        produced = []
        if corpus_artifacts:
            produced.append(f"corpus_tokens={corpus_artifacts['token_corpus_tokens']}")
        produced.append(
            f"expert_load_records={expert_load_artifacts['expert_record_count']}"
            if expert_load_artifacts
            else "expert_load=absent"
        )
        print(f"[profile] {cfg.profile_kind}: {' '.join(produced)}")
        return result

    if is_workload_metrics:
        request_timings_jsonl = engine_dir / f"{cfg.name}_request_timings.jsonl"
        n_request_timings = record_extraction.extract_request_timings_jsonl(
            measurement_log,
            request_timings_jsonl,
            expected_request_ids=_successful_replay_request_ids(replay_log),
            records=records,
        )
        result = {
            **spec_artifacts,
            "profile_kind": cfg.profile_kind,
            "engine": cfg.engine,
            "log_dir": str(log_dir),
            "metrics_jsonl": str(metrics_jsonl),
            "request_timings_jsonl": str(request_timings_jsonl),
            "request_timing_count": n_request_timings,
            "replay_result": str(replay_log.resolve()),
            "server_log": str(server_log),
            "gpu": cfg.gpu,
            "server_tp_size": cfg.server.tp_size,
            "server_dp_size": cfg.server.dp_size,
            "cuda_visible_devices": cfg.cuda_visible_devices,
            "drive_summary": drive_summary,
            **capture,
        }
        (log_dir / "profile_result.json").write_text(
            json.dumps(artifact_paths.record(result, log_dir), indent=2)
        )
        print(
            f"[profile] workload metrics: iterations={n_metrics} "
            f"request_timings={n_request_timings}"
        )
        return result

    rep_alt = out_rep.with_suffix(".nsys-rep")
    raw = out_rep.with_name(out_rep.name + nsys_capture.RAW_REPORT_SUFFIX)
    if raw.is_file():
        nsys_capture.import_report(
            nsys_capture.resolve_nsys_executable(cfg.nsys.executable), raw
        )
    rep = rep_alt if rep_alt.exists() else out_rep
    nsys_capture.seal_reports(rep.parent)
    sqlite_path = rep.with_suffix(".sqlite")
    # A pure function of the immutable `.nsys-rep`, so an existing export is kept.
    if not sqlite_path.is_file():
        nsys_capture.export_sqlite(
            nsys_capture.resolve_nsys_executable(cfg.nsys.executable), rep
        )
    validation = nsys_capture.validate_export(sqlite_path)
    print(
        f"[profile] export ok: sqlite={sqlite_path.name} "
        f"metrics_iters={n_metrics} "
        f"validation={validation}"
    )
    if not validation["ok"]:
        print("[warn] export validation failed — capture window may have missed target iterations")

    parsed_path = log_dir / "parsed.json"
    # Which device ran which DP rank. Engines say this two ways: some state it
    # outright per worker, the rest state pid ↔ rank and leave nsys's pid ↔
    # device knowledge to complete the join. Prefer the direct statement.
    dp_rank_by_device = record_extraction.extract_dp_rank_by_device(server_log, records=records)
    worker_ranks = driver.extract_worker_device_ranks(server_log)
    window_start, window_end, counted_from = _analysis_window(
        cfg, metrics_jsonl, dp_rank_by_device, measured_from_mark=offset is not None
    )
    parsed = parse_trace(
        sqlite_path,
        metrics_jsonl,
        window_start,
        window_end,
        range_mode="phases",
        worker_ranks=worker_ranks,
        tp_size=cfg.server.tp_size,
        replica_ranks=cfg.replica_ranks,
        dp_rank_by_device=dp_rank_by_device,
    )
    parsed_ranks = parsed["dp_rank_by_device"]
    if counted_from is not None and parsed_ranks[min(parsed_ranks)] != counted_from:
        raise RuntimeError(
            f"the excerpt was counted from DP rank {counted_from}, but the lowest device runs "
            f"rank {parsed_ranks[min(parsed_ranks)]}"
        )
    if len(parsed["device_ids"]) != cfg.gpu_count:
        raise RuntimeError(
            "normalized NSYS device population does not match server parallelism: "
            f"devices={parsed['device_ids']} tp_size={cfg.server.tp_size} "
            f"dp_size={cfg.server.dp_size} replica_ranks={cfg.replica_ranks}"
        )
    observed_dp_ranks = sorted(set(parsed["dp_rank_by_device"].values()))
    if observed_dp_ranks != list(range(cfg.server.dp_size)):
        raise RuntimeError(
            "normalized NSYS DP-rank population does not match server parallelism: "
            f"dp_ranks={observed_dp_ranks} dp_size={cfg.server.dp_size}"
        )
    write_parsed(parsed_path, parsed)
    kernel_sequences_path = log_dir / "kernel_sequences.json"
    write_kernel_sequences(kernel_sequences_path, parsed, parsed_path)
    print(
        f"[profile] parsed {len(parsed['iterations'])} iteration(s), "
        f"{parsed['scanned_kernel_rows']} kernel row(s) → {parsed_path.name}"
    )

    # The host side of the same window. Written as a sidecar rather than into
    # parsed.json because no kernel-attribution consumer reads a single row of
    # it, and it is comparable in size to parsed.json itself.
    host_timeline_path = log_dir / "host_timeline.json"
    window_start_ns, window_end_ns = parsed_window_ns(parsed)
    host_timeline = parse_host_timeline(sqlite_path, window_start_ns, window_end_ns)
    host_timeline_path.write_text(json.dumps(host_timeline, separators=(",", ":")))
    print(
        f"[profile] host {len(host_timeline['threads'])} thread(s), "
        f"{len(host_timeline['nvtx_ranges'])} nvtx range(s), "
        f"{len(host_timeline['api_calls'])} api call(s) → {host_timeline_path.name}"
    )

    result = {
        **spec_artifacts,
        "profile_kind": cfg.profile_kind,
        "engine": cfg.engine,
        # Resolved artifact root is the launcher→analyzer handoff. Keep it in the
        # result instead of making the launcher duplicate relative-path semantics.
        "log_dir": str(log_dir),
        "sqlite": str(sqlite_path),
        "metrics_jsonl": str(metrics_jsonl),
        "parsed_nsys": str(parsed_path),
        # The schema-6 sibling `parsed.json` cannot be read without; recorded so a
        # completion check can require it (`launcher.alignment_campaign.execute`).
        "parsed_kernel_rows": str(kernel_rows_path(parsed_path)),
        "kernel_sequences": str(kernel_sequences_path),
        "host_timeline": str(host_timeline_path),
        "server_log": str(server_log),
        "gpu": cfg.gpu,
        "server_tp_size": cfg.server.tp_size,
        "server_dp_size": cfg.server.dp_size,
        "cuda_visible_devices": cfg.cuda_visible_devices,
        "parsed_device_ids": parsed["device_ids"],
        "parsed_dp_rank_by_device": parsed["dp_rank_by_device"],
        "drive_summary": drive_summary,
        **capture,
        "validation": validation,
        # The profiler that produced the capture, read from the capture's own
        # launch metadata, never the one this process can see: null when that
        # capture predates the field.
        "nsys_profiler": _captured_nsys_provenance(engine_dir / f"{cfg.name}_launch.json"),
    }
    (log_dir / "profile_result.json").write_text(
            json.dumps(artifact_paths.record(result, log_dir), indent=2)
        )
    return result


def _captured_nsys_provenance(launch_metadata: Path) -> dict | None:
    """The NSYS provenance recorded when the capture ran, if it recorded any."""
    if not launch_metadata.is_file():
        return None
    metadata = json.loads(launch_metadata.read_text())
    provenance = metadata.get("nsys_profiler")
    return provenance if isinstance(provenance, dict) else None


def _processes() -> dict[int, tuple[int, int, int, int]]:
    """pid -> (ppid, pgid, session id, start time in clock ticks) of every
    process visible now. (pid, start time) names one process for good: a pid
    the kernel hands out again comes with a later start time."""

    found: dict[int, tuple[int, int, int, int]] = {}
    for stat in Path("/proc").glob("[0-9]*/stat"):
        try:
            fields = stat.read_text().rsplit(")", 1)[1].split()
            found[int(stat.parent.name)] = (
                int(fields[1]),
                int(fields[2]),
                int(fields[3]),
                int(fields[19]),
            )
        except (OSError, IndexError, ValueError):
            continue  # exited while we looked
    return found


def _descendant_group_sessions(pid: int) -> tuple[list[int], dict[int, int | None]]:
    """`pid`'s descendants' process groups other than its own (nsys runs the
    application it profiles in a process group of its own), and their
    sessions, each with the start time of the process then holding the
    session's pid (None: none did)."""

    processes = _processes()
    children: dict[int, list[int]] = {}
    for child, (parent, *_rest) in processes.items():
        children.setdefault(parent, []).append(child)
    own = processes.get(pid, (0, None, 0, 0))[1]
    groups: dict[int, None] = {}
    sessions: dict[int, int | None] = {}
    pending = list(children.get(pid, ()))
    while pending:
        child = pending.pop()
        _parent, group, session, _start = processes[child]
        if group != own:
            groups.setdefault(group)
            if session != pid:  # `pid`'s own session is swept as the leader's
                holder = processes.get(session)
                sessions.setdefault(session, None if holder is None else holder[3])
        pending.extend(children.get(child, ()))
    return list(groups), sessions


def _descendant_groups(pid: int) -> list[int]:
    return _descendant_group_sessions(pid)[0]


def _kill_leftovers(leader: int, sessions: dict[int, int | None], *, reaped: bool = True) -> None:
    """SIGKILL what is left of a stopped server: every process in its session
    or in a session its helpers were recorded in (`sessions`, see
    `_descendant_group_sessions`), whatever group it moved to since.

    The server started its own session (`start_new_session`); a helper may
    have started one too. The kernel does not hand out a pid while a live
    process names it as its session, so a session matches an unrelated
    process only if its pid went to one -- refused when that process still
    holds the pid: `leader` must be unreaped or gone, a helper session's pid
    gone or held by the process recorded then (same start time). Not caught:
    a stranger that got the pid and left it again (a daemon's double fork),
    which takes a full pid wraparound during the shutdown.
    """

    processes = _processes()
    # Once `leader` is reaped, a live process holding its pid is a stranger
    # the pid went to (no leftover kept it), and so is that session. Unreaped,
    # the pid is still `leader`'s own.
    sweep_session = not reaped or leader not in processes

    def ours(session: int) -> bool:
        if session <= 0:  # kernel threads, or a session outside our pid namespace
            return False
        if session == leader:
            return sweep_session
        if session not in sessions:
            return False
        holder = processes.get(session)
        return holder is None or holder[3] == sessions[session]

    groups = {group for _parent, group, session, _start in processes.values() if ours(session)}
    _signal_groups(sorted(groups), signal.SIGKILL)


def _reap(proc: subprocess.Popen) -> None:
    """Wait (bounded) for a SIGKILLed `proc`, so its leftovers are swept after it."""

    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        pass


def _signal_groups(groups: list[int], signum: int) -> None:
    for group in groups:
        try:
            os.killpg(group, signum)
        except (ProcessLookupError, PermissionError):
            pass  # gone, or (not ours) no longer the group we meant


def _groups_alive(groups: list[int]) -> bool:
    alive = False
    for group in groups:
        try:
            os.killpg(group, 0)
            alive = True
        except (ProcessLookupError, PermissionError):
            pass  # gone, or no longer ours
    return alive


def _shutdown(proc: subprocess.Popen, timeout: float = 120.0, *, wrapped: bool = True) -> None:
    """Stop the server, then let nsys finalize; escalate if either lingers.

    nsys finalizes only after the application it launched has exited
    (`nsys profile --wait`, default `all`), and that application runs in a
    process group of its own, so a SIGINT to the nsys group reaches the server
    only if nsys passes it on. Sent that way, a TP4 vLLM server logged no
    shutdown at all and nsys sat out the whole timeout over a report it had
    already written. So the server's groups get the SIGINT directly; once they
    are gone nsys exits by itself, and the SIGINT to its own group covers an
    nsys that does not.

    `wrapped=False`: `proc` is the server itself (no nsys). Its own group then
    gets the SIGINT in the same round, so a helper of the server that sits in
    a group of its own and ignores SIGINT cannot hold the server's stop back.

    Either way, once `proc` has exited, whatever of it is still alive is
    killed (`_kill_leftovers`): a worker or helper would otherwise keep GPU
    memory or a port into the next run.
    """

    if proc.poll() is not None:
        _kill_leftovers(proc.pid, {})
        return
    try:
        own = os.getpgid(proc.pid)
    except ProcessLookupError:
        _kill_leftovers(proc.pid, {})
        return
    targets, target_sessions = _descendant_group_sessions(proc.pid)
    killed = False
    try:
        if not wrapped:
            _signal_groups([own, *targets], signal.SIGINT)
            try:
                proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                _signal_groups([own, *targets], signal.SIGKILL)
                killed = True
                _reap(proc)
            return
        _signal_groups(targets, signal.SIGINT)
        deadline = time.monotonic() + timeout
        while _groups_alive(targets) and proc.poll() is None and time.monotonic() < deadline:
            time.sleep(0.2)
        _signal_groups([own], signal.SIGINT)
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            _signal_groups([own, *targets], signal.SIGKILL)
            killed = True
            _reap(proc)
    finally:
        reaped = proc.poll() is not None
        if not reaped and killed:
            print(
                f"[profile] pid {proc.pid} survived SIGKILL unreaped (stuck in the kernel?); "
                "killing its leftovers anyway",
                file=sys.stderr,
            )
        # Interrupted before any SIGKILL (a second Ctrl-C): leave it be.
        if reaped or killed:
            _kill_leftovers(proc.pid, target_sessions, reaped=reaped)
