//! `simulator` binary entry — clap top-level CLI and subcommand dispatch.
//!
//! Per the L7 design, each run-like subcommand takes a path
//! to ONE structured config file (YAML/JSON), which the launcher writes:
//!   - `run <config>`              — run one sim
//!   - `build-cache-only <config>` — prebuild profile.db, no sim
//!   - `dry-run <config>`          — report missing profile.db rows, no sim
//!   - `kv-cache <config>`         — each KV pool's capacity breakdown, no sim
//!   - `emit-backends <config>`    — enumerate distinct kernels (JSON), no sim
//!   - `list-params`               — emit the param-schema registry JSON
//!   - `kernel-list`               — every kernel kind's config / sweep fields
//!   - `cost-trees <blocks>`       — given arch blocks' cost trees, no sim
//!   - `workload-plan <workload>`  — a workload's requests as a run loads them (JSON);
//!     `workload-plan --config <config>` also checks them against the run's pools
//!   - `trace-formats`             — the trace formats and tags a run reads (JSON)
//!   - `unison-trace`              — one Unison training step as a Chrome trace + summary JSON
//!
//! All three run-like subcommands share one parse (`load_config`) → `RunConfig`
//! (a serde enum tagged by `deployment`) → `deployment::build_flow` dispatch.

use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use anyhow::{Context, Result};
use clap::{Args, Parser, Subcommand};

use common::{RequestStore, SharedRequests, TooLong};
use simulator::deployment::{build_flow, check_trace, pool_bounds, RunConfig, WorkloadSpec};
use simulator::log::LoggerSession;
use simulator::commands::list_params::list_params;
use simulator::sim::{
    run_sim, trace_formats, ArrivalSchedule, CapacityLimit, IdleCaps, InputFileFormat,
    InputFileSchema, LoadedTrace, ServerFrontEnd, TickCfg, TraceFrontend, TraceRepeat, TraceTag,
};
use kernel::bridge::{
    dry_run_document, fill_missing_profiles, print_dry_run, write_dry_run_report,
};
use kernel::PerfApiBridge;
use simulator::commands::timing_predict::{PredictMode, PREDICTION_PROVENANCE_FILE};

// Heap profiling (opt-in, `--features dhat-heap`): dhat's allocator only
// intercepts Rust's `GlobalAlloc`, so Python/torch C-side allocations bypass it
// — the dump is dominated by the sim's own Rust allocations, which is exactly
// what we want to attribute. Writes `dhat-heap.json` when `_dhat` drops at exit.
#[cfg(feature = "dhat-heap")]
#[global_allocator]
static ALLOC: dhat::Alloc = dhat::Alloc;

#[derive(Parser)]
#[command(
    name = "simulator",
    version,
    about = "ServingStudio Sim — ML serving + training simulator"
)]
struct Cli {
    /// On failure, also write the error (its whole cause chain, as one line)
    /// to this JSON file as `{"schema_version": 1, "error": ...}`.
    #[arg(long, value_name = "FILE", global = true)]
    error_json: Option<PathBuf>,
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Run one simulation.
    Run(RunArgs),
    /// Prebuild the profile.db kernel cache, then exit without simulating.
    BuildCacheOnly(RunArgs),
    /// Parse the config's trace and write its trace cache (skipped when a
    /// matching one exists, unless `--rebuild`), then exit. The launcher runs
    /// it once per trace before a sweep, so its runs map the cache instead of
    /// parsing (`sim/frontend/cache.rs`).
    BuildTraceCache(TraceCacheArgs),
    /// Delete every trace cache of the config's trace (all layouts and
    /// versions), then exit.
    ClearTraceCache(RunArgs),
    /// Report how many kernel specs are missing from profile.db (the JIT work a
    /// cache build would do), per kernel, then exit without building or running.
    DryRun(DryRunArgs),
    /// Print each KV pool's capacity breakdown — the declared layout, the
    /// resolved options, what each part is charged, and the concurrency at
    /// `max_model_len` under both `kv_overhead` modes — then exit without
    /// simulating. Builds the flow structure only (no Python, profile.db or
    /// GPU), with its logs redirected so the config's `log_dir` is untouched.
    KvCache(KvCacheArgs),
    /// Print each pool group's weights — per layer and per component the
    /// parameters and bytes at the served precision, active parameters per
    /// token, each layer's attention and how it differs from the majority
    /// layer, per-GPU bytes, and the inputs of per-step weight reads against
    /// the decode batch — then exit. Built from the arch alone (no Python,
    /// profile.db or GPU).
    Weights(WeightsArgs),
    /// Print the deployment schema JSON consumed by the launcher (§1.2.7).
    ListParams,
    /// Enumerate the distinct kernels this config touches — one JSON record per
    /// `Kernel::build` (`{pool, name, kind, config, backends}`), with NO GPU /
    /// profiling (builds the cost-tree structure only). The launcher renders the
    /// `backends` skeleton + validates a backend map from this. Writes JSON on
    /// stdout (logs go to stderr).
    EmitBackends(RunArgs),
    /// Probe a built kernel's cost cache (cost-model introspection for the
    /// cache-fidelity harness). Reads a JSON request on stdin describing one
    /// kernel by `{kind, config, query_points}`; writes the interpolated
    /// best-of-N metrics per point + the fitted grid axes on stdout.
    KernelQuery,
    /// Print every registered kernel kind as JSON: the config fields that fix
    /// one instance, the input fields its profile.db rows sweep, the cache
    /// coordinates, and which config field is the compute / KV dtype. Reads the
    /// kernel registry only (no config, GPU or profile.db).
    KernelList,
    /// Build each given arch block on its GPU, iter-wise or layer-wise, and
    /// print each one's cost tree (the `cost_manifest` form) and, when it holds
    /// attention, its KV cache layout (`kv_cache`) as JSON. Structure only: no
    /// run config, Python perf_api, profile.db or GPU.
    CostTrees(CostTreeArgs),
    /// Predict per-building-block timing offline for a batch of explicit batch
    /// shapes — NO sim/scheduler/trace. Reads a minimal config (one arch selector
    /// `{iter|attn|ffn}` + gpu + a cases_file) and writes the standard
    /// `raw/cost_log` + `cost_manifest` artifacts (one row per case/section, tagged
    /// with `section`/`layer`), which `analyze trace` / `analyze run` consume.
    ///
    /// `--dry-run` builds the model and validates every case without costing any:
    /// it reports the `profile.db` specs a real run would JIT, writes nothing, and
    /// needs no GPU.
    TimingPredict(PredictArgs),
    /// Load a workload block's trace files exactly as `run` does (format, tags,
    /// replay settings, row checks) and print its requests as JSON: the
    /// normalized plan, one row per request in the trace's own ids (a row of a
    /// trace without sessions has no session, round or predecessor).
    /// Reads no profile.db and builds no model. Given a whole run config
    /// (`--config`), it also refuses requests a pool cannot serve, as `run`
    /// does before its first tick.
    WorkloadPlan(WorkloadArgs),
    /// Print the input file formats a run reads and the tags each can add, with
    /// their columns, as JSON.
    TraceFormats,
    /// Write the timeline of a Unison training step as Chrome trace JSON (for
    /// Perfetto) to `--output`, scheduled by stream, and print a JSON summary. A
    /// slot has its measured time if profile.db has it, else "no data" and no time. Needs
    /// Python perf_api (PYO3_PYTHON, libpython's LD_LIBRARY_PATH, PYTHONPATH).
    UnisonTrace(simulator::commands::trace_case::TraceCase),
    /// Export a Unison program's execution IR for one iteration (tensors, calls,
    /// each slot's kernel arguments and profile.db prediction) to `--output`;
    /// `profiling/program_exec` launches its kernels on a GPU. Same environment as
    /// `unison-trace`.
    UnisonExport(simulator::commands::export_case::ExportCase),
    /// List what an arch's Unison program launches for each case of a
    /// timing-predict config, call by call, as JSON. Reads no profile.db;
    /// `python -m launcher export` drives it from a preset.
    UnisonKernels {
        #[arg(value_name = "CONFIG")]
        config: PathBuf,
    },
}

#[derive(Args)]
struct WorkloadArgs {
    /// A run config's `workload` block on its own (`.yaml` / `.yml` / `.json`).
    #[arg(required_unless_present = "config", conflicts_with = "config")]
    workload: Option<PathBuf>,
    /// A whole run config instead: its workload, checked against its pools
    /// (`deployment::check_trace`).
    #[arg(long, value_name = "FILE")]
    config: Option<PathBuf>,
}

#[derive(Args)]
struct PredictArgs {
    /// Path to the predict config (`.yaml` / `.yml` / `.json`).
    config: PathBuf,
    /// Validate and report missing `profile.db` specs; cost and write nothing.
    #[arg(long)]
    dry_run: bool,
    /// See [`DryRunArgs::report_json`], without `pools`.
    #[arg(long, value_name = "FILE", requires = "dry_run")]
    report_json: Option<PathBuf>,
}

#[derive(Args)]
struct CostTreeArgs {
    /// The arch blocks to build: a JSON list of `{gpu, arch}` (`arch` holds
    /// `type` and the params, file paths as this process opens them), `-` for
    /// stdin. A param a block leaves out takes its schema default.
    #[arg(value_name = "FILE")]
    archs: PathBuf,
    /// Also give each build's kernel configs (with the grid of args each one
    /// reads) under `kernel_configs`: `{"schema_version": 1, "configs": [...]}`.
    #[arg(long)]
    kernel_configs: bool,
}

#[derive(Args)]
struct DryRunArgs {
    #[command(flatten)]
    run: RunArgs,
    /// Also write the report to this JSON file: `{"schema_version": 1,
    /// "kernels": [{name, kind, missing, total}], "missing", "total",
    /// "pools": [{role, max_model_len, draft_tokens}]}`, one `pools` entry per
    /// request-serving pool group (`deployment::pool_bounds`; `draft_tokens`
    /// is null for a non-speculative worker), and "kv_cache", the run's
    /// `raw/kv_cache.json` document.
    #[arg(long, value_name = "FILE")]
    report_json: Option<PathBuf>,
}

#[derive(Args)]
struct KvCacheArgs {
    #[command(flatten)]
    run: RunArgs,
    /// Print the `raw/kv_cache.json` document instead of text.
    #[arg(long)]
    json: bool,
}

#[derive(Args)]
struct WeightsArgs {
    #[command(flatten)]
    run: RunArgs,
    /// Print the JSON document instead of text.
    #[arg(long)]
    json: bool,
}

/// Shared payload for `run` / `build-cache-only` / `dry-run` / `emit-backends`: a path to one
/// structured config file. The `deployment` tag inside it picks the topology.
#[derive(Args)]
struct RunArgs {
    /// Path to the structured run config (`.yaml` / `.yml` / `.json`).
    config: PathBuf,
}

#[derive(Args)]
struct TraceCacheArgs {
    /// Path to the structured run config (`.yaml` / `.yml` / `.json`).
    config: PathBuf,
    /// Parse and write the cache even when a matching one exists.
    #[arg(long)]
    rebuild: bool,
}

/// Parse a structured config file. YAML is a JSON superset, so `.json` uses the
/// JSON parser (clearer errors) and everything else uses the YAML parser.
fn load_config(path: &Path) -> Result<RunConfig> {
    parse_file(path, "run config")
}

fn parse_file<T: serde::de::DeserializeOwned>(path: &Path, what: &str) -> Result<T> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("reading {what} {}", path.display()))?;
    let value = if path.extension().and_then(|e| e.to_str()) == Some("json") {
        serde_json::from_str(&text)
            .with_context(|| format!("parsing JSON {what} {}", path.display()))?
    } else {
        serde_yaml::from_str(&text)
            .with_context(|| format!("parsing YAML {what} {}", path.display()))?
    };
    Ok(value)
}

/// Load and type-check a workload's trace into the text frontend a run replays:
/// the declared format and tags, the replay settings, then every row. Shared by
/// `run` and `workload-plan`, so a plan is the requests a run would release.
fn load_frontend(workload: &WorkloadSpec) -> Result<TraceFrontend> {
    let (_, input_file_schema) = workload_schema(workload)?;
    let arrival =
        ArrivalSchedule::parse(&workload.arrival_mode, workload.request_rate)?.with_idle_caps(
            IdleCaps::from_seconds(workload.tree_idle_cap_s, workload.system_idle_cap_s)?,
        );
    let capacity = CapacityLimit::parse(workload.max_concurrency.map(|n| n as usize))?;
    let front_end = ServerFrontEnd::parse(
        workload.frontend_workers,
        workload.frontend_fixed_ms,
        workload.frontend_us_per_prompt_token,
    )?;
    let repeat = TraceRepeat::new(workload.trace_repeat, workload.trace_shuffle_seed)?;
    LoadedTrace::load_repeated(
        &workload.trace_files,
        &input_file_schema,
        arrival,
        capacity,
        repeat,
    )?
    .into_current_text_frontend()?
    .with_server_front_end(front_end)
}

/// A workload's trace files and declared input schema.
fn workload_schema(workload: &WorkloadSpec) -> Result<(Vec<PathBuf>, InputFileSchema)> {
    let input_file_format = InputFileFormat::parse(&workload.input_file_format)?;
    let input_file_tags = workload
        .input_file_tags
        .iter()
        .map(|tag| TraceTag::parse(tag))
        .collect::<anyhow::Result<Vec<_>>>()?;
    Ok((
        workload.trace_files.clone(),
        InputFileSchema::new(input_file_format, input_file_tags)?,
    ))
}

/// Compact wall-clock log timestamp: `[MM:SS.mmm]` (UTC minute-of-hour). Drops
/// the date/hour/microsecond noise from the default stamp so log lines read as
/// `[17:06.300] INFO …`. Uses `SystemTime` directly to avoid a chrono/time dep.
struct CompactTime;

impl tracing_subscriber::fmt::time::FormatTime for CompactTime {
    fn format_time(&self, w: &mut tracing_subscriber::fmt::format::Writer<'_>) -> std::fmt::Result {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default();
        let secs = now.as_secs();
        write!(
            w,
            "[{:02}:{:02}.{:03}]",
            (secs / 60) % 60,
            secs % 60,
            now.subsec_millis()
        )
    }
}

fn main() -> anyhow::Result<()> {
    // Heap profiler guard (opt-in): starts recording allocations now, dumps
    // `dhat-heap.json` when it drops at the end of main.
    #[cfg(feature = "dhat-heap")]
    let _dhat = dhat::Profiler::new_heap();

    // Timed/leveled logging (heartbeats, cache-build progress, run summary).
    // `RUST_LOG` overrides the default `info` level; e.g. `RUST_LOG=debug`.
    // Logs go to stderr so stdout stays pure data for the JSON-emitting
    // subcommands (`kernel-query`, `list-params`).
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .with_target(false)
        // Compact `[MM:SS.mmm]` stamp + no ANSI: the launcher pipes stderr into
        // `stdout.log` (a non-TTY), where the default RFC3339 stamp and color
        // escapes (`\e[2m…\e[0m`) become unreadable noise.
        .with_timer(CompactTime)
        .with_ansi(false)
        .with_writer(std::io::stderr)
        .init();

    let cli = Cli::parse();
    let result = dispatch(cli.cmd);
    if let (Err(error), Some(path)) = (&result, &cli.error_json) {
        // A request too long for its pool or arch also gives its limit and counts.
        let too_long = error
            .chain()
            .find_map(|cause| cause.downcast_ref::<TooLong>());
        let text = serde_json::json!({
            "schema_version": 1,
            "error": format!("{error:#}"),
            "too_long": too_long,
        });
        if let Err(write) = std::fs::write(path, text.to_string()) {
            tracing::error!("writing {}: {write}", path.display());
        }
    }
    result
}

fn dispatch(cmd: Cmd) -> Result<()> {
    match cmd {
        Cmd::Run(args) => cmd_run(&args.config),
        Cmd::BuildCacheOnly(args) => cmd_build_cache(&args.config),
        Cmd::BuildTraceCache(args) => {
            let (files, schema) = workload_schema(load_config(&args.config)?.workload())?;
            let path = simulator::sim::frontend::build_trace_cache(&files, &schema, args.rebuild)?;
            println!("{}", path.display());
            Ok(())
        }
        Cmd::ClearTraceCache(args) => {
            let (files, schema) = workload_schema(load_config(&args.config)?.workload())?;
            for path in simulator::sim::frontend::clear_trace_cache(&files, &schema)? {
                println!("removed {}", path.display());
            }
            Ok(())
        }
        Cmd::DryRun(args) => cmd_dry_run(&args.run.config, args.report_json.as_deref()),
        Cmd::EmitBackends(args) => cmd_emit_backends(&args.config),
        Cmd::KvCache(args) => cmd_kv_cache(&args.run.config, args.json),
        Cmd::Weights(args) => cmd_weights(&args.run.config, args.json),
        Cmd::ListParams => {
            // serde_json::Value serializes infallibly; pretty for `list-params`.
            println!(
                "{}",
                serde_json::to_string_pretty(&list_params()).expect("list_params JSON")
            );
            Ok(())
        }
        Cmd::KernelQuery => simulator::commands::introspect::run_kernel_query(),
        Cmd::KernelList => simulator::commands::introspect::run_kernel_list(),
        Cmd::CostTrees(args) => {
            let path = &args.archs;
            let text = if path.as_os_str() == "-" {
                std::io::read_to_string(std::io::stdin()).context("reading stdin")?
            } else {
                std::fs::read_to_string(path)
                    .with_context(|| format!("reading {}", path.display()))?
            };
            let blocks: Vec<simulator::arch_selector::build::ArchBlock> =
                serde_json::from_str(&text).context("parsing the arch blocks")?;
            let builds = simulator::arch_selector::build::build_arch_blocks(&blocks, args.kernel_configs);
            println!("{}", serde_json::to_string(&builds)?);
            Ok(())
        }
        Cmd::TimingPredict(args) => simulator::commands::timing_predict::run_timing_predict(
            &args.config,
            if args.dry_run {
                PredictMode::DryRun
            } else {
                PredictMode::Run
            },
            args.report_json.as_deref(),
        ),
        Cmd::WorkloadPlan(args) => {
            let frontend = match (&args.config, &args.workload) {
                (Some(config), _) => {
                    let cfg = load_config(config)?;
                    let frontend = load_frontend(cfg.workload())?;
                    check_trace(&cfg, &frontend)?;
                    frontend
                }
                (None, Some(workload)) => {
                    load_frontend(&parse_file::<WorkloadSpec>(workload, "workload")?)?
                }
                (None, None) => unreachable!("clap requires a workload or --config"),
            };
            let requests = frontend.plan_rows();
            println!("{}", serde_json::json!({ "requests": requests }));
            Ok(())
        }
        Cmd::TraceFormats => {
            println!("{}", serde_json::to_string_pretty(&trace_formats())?);
            Ok(())
        }
        Cmd::UnisonExport(case) => {
            let summary = simulator::commands::export_case::generate(&case).map_err(anyhow::Error::msg)?;
            println!("{}", serde_json::to_string_pretty(&summary)?);
            Ok(())
        }
        Cmd::UnisonKernels { config } => {
            println!("{}", simulator::commands::timing_predict::list_kernels(&config)?);
            Ok(())
        }
        Cmd::UnisonTrace(case) => {
            let summary = simulator::commands::trace_case::generate(&case).map_err(anyhow::Error::msg)?;
            println!("{}", serde_json::to_string_pretty(&summary)?);
            Ok(())
        }
    }
}

/// `run` — load and type-check the trace, then start the strict bridge (JIT off),
/// build the deployment Flow, drive the tick loop, and log parquet.
fn cmd_run(config: &Path) -> anyhow::Result<()> {
    let cfg = load_config(config)?;

    // Parse into a concrete request family and narrow to the currently
    // supported text path before starting the bridge or building L4.
    let workload = cfg.workload();
    let mut frontend = load_frontend(workload)?;
    check_trace(&cfg, &frontend)?;
    let tick_cfg = TickCfg::new(
        workload.duration_ms,
        workload.run_to_end,
        workload.tick_dt_us,
    );
    let store: SharedRequests = Rc::new(RefCell::new(RequestStore::new()));
    // No slots are reserved up front: the store opens them as replay releases
    // ids, so it grows with what the run admits rather than with the trace.

    let bridge = PerfApiBridge::new().context("starting the PyO3 perf_api bridge")?;
    let log_dir = &cfg.io().log_dir;
    anyhow::ensure!(
        !log_dir
            .join("raw")
            .join(PREDICTION_PROVENANCE_FILE)
            .exists(),
        "{} holds a timing prediction; use another log_dir",
        log_dir.display()
    );
    simulator::log::clear_previous_run(log_dir)?;
    let mut flow = build_flow(&cfg, &bridge, Rc::clone(&store))?;

    let mut logger = LoggerSession::open(
        log_dir,
        cfg.io().log_output_token_times,
        cfg.io().log_stage_transitions,
    );
    // Run-level GPU facts sidecar (L7): written before the tick loop so the
    // analyzer can normalize per-GPU even if the run later fails.
    simulator::sim::report::write_run_meta(
        log_dir,
        &flow.cluster().borrow(),
        cfg.stage_vocab(),
        cfg.io().cost_log_policy()?,
    )?;
    simulator::sim::report::write_kv_cache(log_dir, &flow.cluster().borrow())?;
    let summary = run_sim(flow.as_mut(), &store, &mut frontend, &mut logger, &tick_cfg)?;
    // Kernel lookups that left measured data (off-grid, masked cell, no
    // coverage): one line per key, and `raw/lookup_warnings.json`.
    let lookup_warnings = kernel::lookup_warn::log_summary();
    kernel::lookup_warn::write_json(log_dir, &lookup_warnings)?;
    let cluster = Rc::clone(flow.cluster());
    drop(flow);
    if cluster
        .borrow()
        .kv_pools()
        .any(|(.., facts)| !facts.tiers.borrow().is_empty())
    {
        simulator::sim::report::write_kv_cache(log_dir, &cluster.borrow())?;
    }
    // With the workers and the cluster gone every log stream is closed; one that
    // failed fails the run here instead of hiding behind a successful exit.
    drop(cluster);
    let failures = simulator::log::take_log_failures(log_dir);
    anyhow::ensure!(
        failures.is_empty(),
        "writing the logs failed: {}",
        failures.join("; ")
    );
    // `summary.json` says the run is complete, so it comes last.
    summary.write_json(log_dir)?;
    tracing::info!(
        cause = ?summary.cause,
        log_dir = %log_dir.display(),
        "run complete"
    );
    Ok(())
}

/// The config of a command that builds the flow but runs no simulation, logging
/// into a scratch directory ([`RunConfig::log_to_scratch`]) so the run's own
/// `log_dir` keeps its evidence. The directory goes when the guard drops.
fn probe_config(path: &Path) -> anyhow::Result<(RunConfig, tempfile::TempDir)> {
    let mut cfg = load_config(path)?;
    let scratch = cfg.log_to_scratch().context("creating a scratch log directory")?;
    Ok((cfg, scratch))
}

/// `build-cache-only` — collect every miss in one walk, then measure them all in
/// one pass, then exit before the tick loop.
///
/// This used to enable JIT and let the L4 cascade profile on demand, node by
/// node. An instrumented tp4/ep4/spec5 fill showed the cost of that: 23
/// `(kind, backend)` units became 55 separate profiling calls (`elementwise` 14
/// times, `single_gemm` 11), each fanned across four GPUs and joined, for 208
/// worker launches and 208 cold JIT/autotune caches. Nothing overlapped across
/// calls, so all four cards idled together 20% of the run. Measured end to end,
/// collecting first and running each unit whole on one card does the same 6308
/// rows in 2595 GPU-seconds instead of 6256.
///
/// The collect walk is the bridge's dry-run mode, which calls only
/// `count_missing` and never fits, so no kernel time is needed to discover what
/// is missing. JIT stays off throughout: nothing is profiled on demand, and
/// `issue_collected` does all the measuring. The walk-then-issue sequence is
/// [`fill_missing_profiles`], shared with `timing-predict`.
fn cmd_build_cache(config: &Path) -> anyhow::Result<()> {
    let (cfg, _scratch) = probe_config(config)?;
    fill_missing_profiles(|bridge| {
        let store: SharedRequests = Rc::new(RefCell::new(RequestStore::new()));
        drop(build_flow(&cfg, bridge, store)?);
        Ok(())
    })?;
    tracing::info!("cache build complete: profile.db populated");
    Ok(())
}

/// `dry-run` — put the bridge in dry-run mode, run the same build cascade (which
/// then only `count_missing`s, never fits), and print one line per kernel showing
/// how many of its specs are absent from `profile.db` (the JIT work a real cache
/// build would do). Exits before the tick loop. JIT stays off so nothing is
/// profiled — this is a read-only coverage probe.
fn cmd_dry_run(config: &Path, report_json: Option<&Path>) -> anyhow::Result<()> {
    let (cfg, _scratch) = probe_config(config)?;
    let bridge = PerfApiBridge::new().context("starting the PyO3 perf_api bridge")?;
    bridge.enable_dry_run();
    let store: SharedRequests = Rc::new(RefCell::new(RequestStore::new()));
    let flow = build_flow(&cfg, &bridge, store)?;

    let report = bridge.take_dry_run_report();
    println!("dry run: {} kernels", report.len());
    print_dry_run(&report);
    if let Some(path) = report_json {
        let mut document = dry_run_document(&report);
        document["pools"] = serde_json::to_value(pool_bounds(&cfg)?)?;
        document["kv_cache"] = simulator::sim::report::kv_cache_document(&flow.cluster().borrow());
        write_dry_run_report(path, &document)?;
    }
    Ok(())
}

/// `kv-cache` — build the flow structure only (no Python, `profile.db` or GPU)
/// and print every KV pool's report (`raw/kv_cache.json`'s document with
/// `--json`). Logs into a scratch directory ([`probe_config`]).
fn cmd_kv_cache(config: &Path, json: bool) -> anyhow::Result<()> {
    let (cfg, _scratch) = probe_config(config)?;
    // KV capacity needs the layout and the worker options, never a kernel time:
    // build structure only, with no Python, profile.db or GPU.
    let bridge = PerfApiBridge::structure_only();
    let store: SharedRequests = Rc::new(RefCell::new(RequestStore::new()));
    let printed = build_flow(&cfg, &bridge, store).map(|flow| {
        let cluster = flow.cluster().borrow();
        if json {
            serde_json::to_string_pretty(&simulator::sim::report::kv_cache_document(&cluster))
                .expect("kv_cache document serializes")
        } else {
            simulator::sim::report::kv_cache_text(&cluster)
        }
    });
    print!("{}", printed?);
    if json {
        println!();
    }
    Ok(())
}

fn cmd_weights(config: &Path, json: bool) -> anyhow::Result<()> {
    let cfg = load_config(config)?;
    if json {
        let document = simulator::sim::report::weights_document(&cfg)?;
        println!(
            "{}",
            serde_json::to_string_pretty(&document).expect("weights document serializes")
        );
    } else {
        print!("{}", simulator::sim::report::weights_text(&cfg)?);
    }
    Ok(())
}

/// `emit-backends` — put the bridge in enumerate mode, run the same build cascade
/// (which records one `KernelEnum` per `Kernel::build` and skips all profiling /
/// GPU work), and print the raw records as JSON on stdout. The launcher consumes
/// this to render the per-kernel `backends` skeleton and to validate a backend
/// map (dedup by `(pool, name)`, dtype parsed from `config`, options from the
/// Python capability table). Structural only — no `profile.db`, no CUDA device.
fn cmd_emit_backends(config: &Path) -> anyhow::Result<()> {
    let (cfg, _scratch) = probe_config(config)?;
    let bridge = PerfApiBridge::new().context("starting the PyO3 perf_api bridge")?;
    bridge.enable_enumerate();
    let store: SharedRequests = Rc::new(RefCell::new(RequestStore::new()));
    let _flow = build_flow(&cfg, &bridge, store)?;

    let report = bridge.take_enum_report();
    // Pure data on stdout (logs are on stderr) so the launcher can parse it.
    println!(
        "{}",
        serde_json::to_string(&report).expect("KernelEnum records serialize")
    );
    Ok(())
}
