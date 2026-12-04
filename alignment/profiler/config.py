"""Configuration for one real serving-engine profiling run.

`ProfileConfig` pins the engine launch (fork venv / model / GPU / chunk budget),
the workload that drives it, the Nsight capture window, and this phase's single
artifact root. YAML/JSON parsing belongs to ``launcher.alignment_config``; this
module only defines the typed runtime values consumed by profiling code.

`ServerConfig` / `IdleWaitConfig` are the launch-level knobs consumed by the
engine driver (`vllm_server.py` or `sglang_server.py`) selected by `engine`. The
fields are stated in vLLM's vocabulary because that came first; each driver
translates them into its own flag spellings. One profile represents one replica
and may expose several devices when tensor parallelism is enabled.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..load_generator.config import LoadGeneratorConfig


@dataclass(frozen=True)
class PythonPackageArtifact:
    """One wheel-backed runtime artifact required before model loading.

    ``version`` is the upstream release version passed to the installer.
    CUDA-specific wheels may append a local version such as ``+cu130``;
    ``local_version`` makes that suffix part of the validation contract without
    changing the upstream installation spelling.
    """

    name: str
    version: str
    index_url: str
    local_version: str | None = None
    required_files: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class PythonRuntimeConfig:
    """Idempotent package preparation and immutable server-runtime policy."""

    packages: list[PythonPackageArtifact]
    environment: dict[str, str] = field(default_factory=dict)
    lock_timeout_seconds: float = 900.0
    install_timeout_seconds: float = 1800.0


@dataclass
class ServerConfig:
    """How to launch one server for one TP x DP replica group."""

    model_path: str
    host: str = "127.0.0.1"
    port: int = 8000
    # vLLM's `--max-num-batched-tokens`; also the chunked-prefill chunk budget.
    chunk_size: int = 2048
    enable_iteration_metrics: bool = True  # → --enable-logging-iteration-details
    gpu_memory_utilization: float = 0.85
    tp_size: int = 1
    # Data-parallel ranks may also form the expert-parallel group.  Keep this
    # explicit instead of hiding it in ``extra_args`` because it determines the
    # visible-device and normalized-profile population contracts.
    dp_size: int = 1
    # Number of ranks across which the expert axis is sharded. Every
    # expert-popularity profile must state this in YAML, and so must a
    # token_corpus profile that takes the expert-load stream
    # (`captures_expert_load`); other profile kinds do not consume it.
    expert_parallel_size: int | None = None
    # Number of ranks already represented by each synchronized expert-count
    # record. This is independent of expert sharding and follows the same rule.
    expert_count_reduction_group_size: int | None = None
    served_model_name: str | None = None
    startup_timeout: float = 900.0
    # `--enforce-eager`: disable CUDA graphs so every kernel is a normal launch.
    # Under CUDA graphs an *external* `nsys profile` wrapper records replayed
    # kernels only at graph-capture time (no per-op busy time during serving);
    # eager sidesteps that but changes the kernel set (torch.compile fusion off).
    enforce_eager: bool = False
    # vLLM CUDA-graph capture ceiling; for a trace-derived chunk budget it must
    # cover chunk_size, else prefill iters fall back to a different path.
    max_cudagraph_capture_size: int | None = None
    # `--enable-server-load-tracking` (the /load idle endpoint). Present on the
    # fork; absent on stock vLLM 0.19.1 — leave False there and rely on request
    # completion + a drain wait for idle.
    enable_server_load_tracking: bool = False
    # vLLM HTTP API processes (`--api-server-count`). One process parses every
    # request and drains every stream on one event loop; under a burst of
    # concurrent requests it admits them into EngineCore serially, so
    # EngineCore's own TTFT clock starts late and client TTFT inflates. None
    # takes the vLLM driver's default (`DEFAULT_API_SERVER_COUNT`); SGLang has
    # no such knob and rejects a value.
    api_server_count: int | None = None
    # Nodes the server spans (`alignment/profiler/multinode.py`): node 0 runs
    # the API servers and DP ranks 0..L-1, node k runs headless ranks
    # k*L..(k+1)*L-1, L = dp_size / nnodes. `cuda_visible_devices` then names
    # one node's devices, the same on every node.
    nnodes: int = 1
    extra_args: list[str] = field(default_factory=list)


@dataclass
class PrewarmConfig:
    """Requests that compile per-shape kernels before the measurement starts.

    Some engines JIT a kernel the first time a shape bucket appears in a
    process (the DSpark drafter's eager MXFP8 GEMMs compile one CuTe DSL kernel
    per M bucket, 0.4-1.3 s each, every server start). A capture that meets one
    inside its window measures the compile. These prompts -- random token ids,
    so they share no prefix with each other or the trace -- run on every DP rank
    once the server is up and before the load generator starts; the lengths are
    the workload's choice, stated in the config, never derived here.
    """

    prompt_lengths: list[int] = field(default_factory=list)
    max_tokens: int = 4
    seed: int = 0
    timeout: float = 600.0

    def validate(self) -> None:
        if not self.prompt_lengths or any(
            type(n) is not int or n <= 0 for n in self.prompt_lengths
        ):
            raise ValueError("prewarm.prompt_lengths must be a non-empty list of positive ints")
        if type(self.max_tokens) is not int or self.max_tokens <= 0:
            raise ValueError("prewarm.max_tokens must be a positive int")


@dataclass
class IdleWaitConfig:
    """Poll vLLM's /load endpoint until in-flight requests drain to zero."""

    enabled: bool = True
    timeout: float = 120.0
    poll_interval: float = 0.2


@dataclass
class NsysConfig:
    """Nsight Systems targeted-capture knobs (see `nsys_capture.py`).

    ``cuda_profiler_api`` is the OpenAI-server default recommended by vLLM: the
    launcher calls `/start_profile` and `/stop_profile`, which arm CUPTI from the
    CUDA-owning worker rather than from the parent API process. CUDA graphs stay
    enabled and node tracing exposes their replayed kernels.
    """

    # Exact executable path. When omitted, the runner requires NSYS_BIN. It never
    # guesses from PATH or machine-specific installation directories because
    # profiler version is part of an alignment run's provenance.
    executable: str | None = None
    # "cuda_profiler_api" (worker-owned), "nvtx" (range trigger), or "full".
    capture_mode: str = "cuda_profiler_api"
    # Exact NVTX range whose push starts the capture. Stock vLLM commonly uses
    # "gpu_model_runner: forward"; indexed fork ranges can be supplied directly.
    nvtx_trigger: str = "gpu_model_runner: forward"
    # Analysis window [start, end] over the (sequential, per-worker) forward
    # index. Open bounds analyze the entire capture; set them only when an
    # intentional numbered excerpt is wanted.
    analyze_iteration_start: int | None = None
    analyze_iteration_end: int | None = None
    # Stop CUPTI after a bounded serving window while the replay continues.
    # Long graph-node captures can perturb or deadlock multi-rank collectives;
    # request TTFT/TPOT logging remains active after capture stops.
    capture_duration_seconds: float | None = None
    # Several bounded windows of one replay instead of one window from its
    # start: ``[{start_seconds: S, duration_seconds: D}, ...]``, seconds after
    # measurement begins, sorted and non-overlapping. Nsight writes one report
    # per window (``--capture-range-end=repeat:N``); the runner exports and merges
    # them into one SQLite before parsing. Excludes ``capture_duration_seconds``.
    capture_windows: list[dict] | None = None
    sample: str = "none"
    cpuctxsw: str = "none"
    cuda_graph_trace: str = "node"
    # Periodically persist buffered CUDA records during long captures.
    cuda_flush_interval_ms: int | None = None
    # Nsight 2025.1 device-side event tracing caused Xid 32 with FlashInfer's
    # multi-GPU NVLink all-to-all. Keep the safe default explicit and configurable.
    cuda_event_trace: bool = False

    def validate(self) -> None:
        allowed = {"cuda_profiler_api", "nvtx", "full"}
        if self.capture_mode not in allowed:
            raise ValueError(
                f"nsys.capture_mode must be one of {sorted(allowed)}, got {self.capture_mode!r}"
            )
        if self.capture_duration_seconds is not None:
            if self.capture_mode != "cuda_profiler_api":
                raise ValueError(
                    "nsys.capture_duration_seconds requires capture_mode=cuda_profiler_api"
                )
            if self.capture_duration_seconds <= 0:
                raise ValueError("nsys.capture_duration_seconds must be positive")
        if self.capture_windows is not None:
            if self.capture_mode != "cuda_profiler_api":
                raise ValueError("nsys.capture_windows requires capture_mode=cuda_profiler_api")
            if self.capture_duration_seconds is not None:
                raise ValueError(
                    "nsys.capture_windows and nsys.capture_duration_seconds are exclusive; "
                    "a single window is capture_windows: [{start_seconds: 0, duration_seconds: D}]"
                )
            self.capture_window_spans()
        if self.cuda_flush_interval_ms is not None and self.cuda_flush_interval_ms <= 0:
            raise ValueError("nsys.cuda_flush_interval_ms must be positive")
        if (
            self.analyze_iteration_start is not None
            and self.analyze_iteration_end is not None
            and self.analyze_iteration_start > self.analyze_iteration_end
        ):
            raise ValueError(
                "nsys.analyze_iteration_start must not exceed analyze_iteration_end; "
                "omit both to analyze the whole capture"
            )

    def capture_window_spans(self) -> list[tuple[float, float]] | None:
        """``capture_windows`` as checked ``(start_seconds, duration_seconds)`` pairs."""
        if self.capture_windows is None:
            return None
        if not isinstance(self.capture_windows, list | tuple) or not self.capture_windows:
            raise ValueError("nsys.capture_windows must be a non-empty list")
        spans: list[tuple[float, float]] = []
        for index, window in enumerate(self.capture_windows):
            where = f"nsys.capture_windows[{index}]"
            if not isinstance(window, dict) or set(window) != {"start_seconds", "duration_seconds"}:
                raise ValueError(
                    f"{where} must be a mapping of exactly start_seconds and duration_seconds"
                )
            values = []
            for key in ("start_seconds", "duration_seconds"):
                value = window[key]
                if isinstance(value, bool) or not isinstance(value, int | float):
                    raise ValueError(f"{where}.{key} must be a number, got {value!r}")
                values.append(float(value))
            start, duration = values
            if start < 0:
                raise ValueError(f"{where}.start_seconds must not be negative")
            if duration <= 0:
                raise ValueError(f"{where}.duration_seconds must be positive")
            if spans and start < spans[-1][0] + spans[-1][1]:
                raise ValueError(
                    f"{where} starts at {start} s, before the previous window ends at "
                    f"{spans[-1][0] + spans[-1][1]} s; windows must be sorted and non-overlapping"
                )
            spans.append((start, duration))
        return spans


#: Every `profile_kind` a profile config may name.
PROFILE_KINDS = frozenset({"nsys", "workload_metrics", "expert_popularity", "token_corpus"})

#: The passes that observe MoE routing. They launch the server bare with the
#: engine's timing instrumentation off. Whichever of them aggregates a
#: rank-reduced marginal needs the expert topology declared; a corpus records
#: logical expert ids and does not.
ROUTING_PROFILE_KINDS = frozenset({"expert_popularity", "token_corpus"})


# Each engine's spellings, in ``extra_args``, of the parallel degrees that
# multiply a replica's GPUs beyond TP. vLLM: ParallelConfig.world_size is
# pp * tp * pcp (decode context parallelism reuses the TP GPUs). SGLang:
# ``server_args.compute_world_size`` is dp * tp * pp (attention DP and
# attention CP split the TP group).
_REPLICA_FLAGS: dict[str, dict[str, tuple[str, ...]]] = {
    "vllm": {
        "pipeline-parallel": ("--pipeline-parallel-size", "-pp"),
        "prefill-context-parallel": ("--prefill-context-parallel-size", "-pcp"),
    },
    "sglang": {"pipeline-parallel": ("--pp-size", "--pipeline-parallel-size")},
}


def _flag_name(engine: str, arg: str) -> str:
    # vLLM's parser reads `--a_b` as `--a-b` (utils/argparse_utils.py).
    if engine == "vllm" and arg.startswith("--"):
        return "--" + arg[2:].replace("_", "-")
    return arg


def _flag_value(engine: str, args: list[str], names: tuple[str, ...]) -> str | None:
    """The value of the last of ``names`` in ``args`` (``--x N`` or ``--x=N``)."""

    value = None
    for index, arg in enumerate(args):
        name, eq, inline = str(arg).partition("=")
        if _flag_name(engine, name) in names:
            if eq:
                value = inline
            elif index + 1 < len(args):
                value = str(args[index + 1])
    return value


def _degree(engine: str, extra_args: list[str], what: str) -> int:
    value = _flag_value(engine, extra_args, _REPLICA_FLAGS.get(engine, {}).get(what, ()))
    if value is None:
        return 1
    try:
        size = int(value)
    except ValueError:
        raise ValueError(f"{what} size {value!r} is not an integer") from None
    if size < 1:
        raise ValueError(f"{what} size must be positive, got {size}")
    return size


def replica_ranks(engine: str, tp_size: int, extra_args: list[str]) -> int:
    """Ranks (GPUs) in one data-parallel replica: ``tp_size`` times every degree
    in ``_REPLICA_FLAGS`` that ``extra_args`` sets. vLLM numbers its global
    ranks replica by replica, so a rank's DP rank is ``rank // replica_ranks``."""

    size = tp_size
    for what in _REPLICA_FLAGS.get(engine, {}):
        size *= _degree(engine, extra_args, what)
    return size


def server_gpu_count(engine: str, tp_size: int, dp_size: int, extra_args: list[str]) -> int:
    """GPUs a server runs on: ``dp_size`` replicas of ``replica_ranks`` each.

    ``dp_size`` counts replicas in both engines; SGLang's attention DP
    (``--attn-dp-size``) splits the TP group and adds no GPUs.
    """

    return dp_size * replica_ranks(engine, tp_size, extra_args)


def expert_parallel_world(engine: str, tp_size: int, dp_size: int, extra_args: list[str]) -> int:
    """The most ranks one expert-parallel group can span. vLLM: one PP stage,
    dp * pcp * tp (``parallel_state``'s EP group). SGLang: one TP group
    (``parallel_state`` builds _MOE_EP inside it; ``ep_size * moe_dp_size <=
    tp_size``)."""

    if engine == "sglang":
        return tp_size
    pipeline = _degree(engine, extra_args, "pipeline-parallel")
    return server_gpu_count(engine, tp_size, dp_size, extra_args) // pipeline


@dataclass
class ProfileConfig:
    """One real-server ground-truth profiling run."""

    # --- identity / output ---
    name: str
    log_dir: str
    gpu: str  # DB/display GPU name, e.g. "NVIDIA H200"
    cuda_visible_devices: str = "0"  # comma-separated physical GPUs; count equals gpu_count

    # ``nsys`` is the timing/segment capture consumed by kernel alignment.
    # ``workload_metrics`` is a clean full-run scheduler/request timing pass.
    # ``token_corpus`` records the routed experts of every accepted token and
    # packs them into the corpus the simulator's ``routing: corpus`` samples. It
    # keeps the per-step expert-load stream on as well, so one pass yields the
    # corpus, the per-expert marginal, and the ground truth to score both.
    # ``expert_popularity`` is the same pass without the per-token routes and is
    # DEPRECATED: a marginal can only be resampled independently, and a serving
    # batch is not independent. Prefer ``token_corpus`` for anything that drafts.
    # Both are deliberately unprofiled -- their synchronization and D2H logging
    # overhead must not contaminate timing.
    profile_kind: str = "nsys"

    # --- engine side ---
    # Which serving engine to launch and whose records to expect. Both forks
    # emit the identical alignment records, so this selects the launch driver
    # and the log dialect, not the analysis that follows.
    engine: str = "vllm"
    # The reference_engines/ variant whose image runs the capture, when it is
    # not the engine's own (e.g. ``sglang-ergo``: SGLang on the Ergo image).
    # Empty means ``engine``. It selects the image only; ``engine`` still picks
    # the launch driver and log dialect.
    reference_engine: str = ""
    fork_python: str = ""  # abs path to the instrumented-fork venv python
    # Directory holding a forward-compatible `libcuda.so.1` (an unpacked
    # `cuda-compat-<major>-<minor>` package), prepended to the child's library
    # path. Needed when the engine venv's torch was built against a newer CUDA
    # than the host driver's user-mode library provides; empty means the host
    # driver is already new enough. Recorded in launch metadata because it
    # changes which user-mode driver produced the measurement.
    driver_compat_lib_dir: str = ""
    # Declarative, automatically enforced binary dependencies for the fork
    # interpreter. Preparation installs only missing exact-version packages
    # under a per-venv lock; serving receives ``environment`` only after every
    # package and required file has been verified.
    python_runtime: PythonRuntimeConfig | None = None
    server: ServerConfig = None  # type: ignore[assignment]
    idle: IdleWaitConfig = field(default_factory=IdleWaitConfig)
    nsys: NsysConfig = field(default_factory=NsysConfig)
    prewarm: PrewarmConfig | None = None

    # --- workload: req-frontend consumes the same source trace as the simulator ---
    workload: LoadGeneratorConfig = None  # type: ignore[assignment]

    @property
    def image_engine(self) -> str:
        """The reference engine whose image runs this capture."""

        return self.reference_engine or self.engine

    @property
    def replica_ranks(self) -> int:
        """Ranks in one DP replica (``replica_ranks``)."""

        return replica_ranks(self.engine, self.server.tp_size, self.server.extra_args)

    @property
    def expert_parallel_world(self) -> int:
        """Ranks one expert-parallel group can span (``expert_parallel_world``)."""

        return expert_parallel_world(
            self.engine, self.server.tp_size, self.server.dp_size, self.server.extra_args
        )

    @property
    def gpu_count(self) -> int:
        """GPUs the server runs on (``server_gpu_count``)."""

        return server_gpu_count(
            self.engine, self.server.tp_size, self.server.dp_size, self.server.extra_args
        )

    @property
    def local_gpu_count(self) -> int:
        """GPUs the server runs on in one node (all of them on one node)."""

        return self.gpu_count // max(1, self.server.nnodes)

    @property
    def captures_expert_load(self) -> bool:
        """Whether this pass will ask the engine for EPLB's expert-load stream.

        That stream is the only per-step view of what the engine actually ran --
        one rank-synchronized record per forward -- so a routing pass takes it
        alongside its own product. vLLM's balancedness log is its only source,
        and vLLM refuses EPLB both without expert parallelism and without more
        than one rank to balance across, so a deployment missing either cannot
        produce it. Asking for it there would not yield a marginal; it would
        stop the server from starting.

        Asking and requiring are the same question: a pass that asked for the
        stream and got nothing is a defect, not a deployment that happens to
        have no marginal.

        EPLB also needs the model to implement it, which only loading the model
        can tell. A model that does not is declared the engine's own way, with
        ``--no-enable-eplb``, and its pass records routes alone.
        """
        extra_args = self.server.extra_args
        return (
            self.profile_kind in ROUTING_PROFILE_KINDS
            and self.engine == "vllm"
            and "--enable-expert-parallel" in extra_args
            and "--no-enable-eplb" not in extra_args
            and self.expert_parallel_world > 1
        )
