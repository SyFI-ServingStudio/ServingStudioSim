//! Deployment registry — each deployment deserializes a structured run config
//! and assembles the L6b `Flow` it represents.
//!
//! Per the L6 design, the `deployment` tag (top-level serde tag on
//! `config::RunConfig`) fixes the orchestrator (L6, 1:1), the topology, and each
//! pool's contract class. A `Deployment` impl turns its concrete config into a
//! `Box<dyn Flow>`; the per-arch/worker providers inside the config carry their
//! own params (no global param union). The launcher-facing param schema lives in
//! `schema::dump` (a structural registry), not on this trait.

pub mod afd;
pub mod config;
pub mod pd;
pub mod pp;
pub mod unified;

pub use config::{
    AfdConfig, BackendOverrides, IoSpec, LogLevel, NetworkSpec, PdConfig, PpConfig, RunConfig,
    UnifiedConfig, WorkloadSpec,
};

use anyhow::{bail, ensure, Context};

use crate::arch_selector::config::IterArchSel;
use common::{SharedRequests, TooLong};
use crate::orchestrator::{Flow, PoolSpec};
use crate::sim::TraceFrontend;
use kernel::PerfApiBridge;
use crate::worker::IterWorkerSel;

/// Dispatch a deserialized `RunConfig` to its deployment's `build`. The single
/// place the `deployment` tag routes to a concrete topology. `unified`, `pd`,
/// `afd`, and `pp` are all wired. What a pool requires of the trace it serves is
/// checked by [`check_trace`], before a run builds anything.
pub fn build_flow(
    cfg: &RunConfig,
    bridge: &PerfApiBridge,
    store: SharedRequests,
) -> anyhow::Result<Box<dyn Flow>> {
    match cfg {
        RunConfig::Unified(c) => unified::UnifiedDeployment::build(c, bridge, store),
        RunConfig::Pd(c) => pd::PdDeployment::build(c, bridge, store),
        RunConfig::Afd(c) => afd::AfdDeployment::build(c, bridge, store),
        RunConfig::Pp(c) => pp::PpDeployment::build(c, bridge, store),
    }
}

/// One pool group's bound on the requests it serves: the pool's role, its
/// arch's longest request, and a speculative worker's draft width (`None` for
/// any other worker). `simulator dry-run --report-json` writes these under
/// `pools`, so a service reads the bounds a run enforces instead of
/// re-deriving them from the preset.
#[derive(Debug, Clone, serde::Serialize)]
pub struct PoolBound {
    pub role: &'static str,
    pub max_model_len: u32,
    pub draft_tokens: Option<u32>,
}

/// Every request-serving pool group's [`PoolBound`], in pool order.
pub fn pool_bounds(cfg: &RunConfig) -> anyhow::Result<Vec<PoolBound>> {
    fn iter_pool(
        role: &'static str,
        pool: &PoolSpec<IterArchSel, IterWorkerSel>,
        out: &mut Vec<PoolBound>,
    ) -> anyhow::Result<()> {
        for group in &pool.groups {
            out.push(PoolBound {
                role,
                max_model_len: group
                    .arch
                    .max_model_len()
                    .with_context(|| format!("pool {role}"))?,
                draft_tokens: match group.worker {
                    IterWorkerSel::Speculative { draft_tokens, .. } => Some(draft_tokens),
                    _ => None,
                },
            });
        }
        Ok(())
    }
    let mut out = Vec::new();
    match cfg {
        RunConfig::Unified(c) => iter_pool("main", &c.pools.main, &mut out)?,
        RunConfig::Pd(c) => {
            iter_pool("prefill", &c.pools.prefill, &mut out)?;
            iter_pool("decode", &c.pools.decode, &mut out)?;
        }
        // The ffn pool holds no request context.
        RunConfig::Afd(c) => {
            for group in &c.pools.attn.groups {
                out.push(PoolBound {
                    role: "attn",
                    max_model_len: group.arch.max_model_len().context("pool attn")?,
                    draft_tokens: None,
                });
            }
        }
        // Every stage carries the same arch; the bound is the pipeline's.
        RunConfig::Pp(c) => iter_pool("stage", &c.pools.stage, &mut out)?,
    }
    Ok(out)
}

/// Refuse a trace a pool cannot serve, before anything runs, rather than fail
/// mid-run on its first such request:
///
/// - a speculative worker draws each request's accepted draft length from the
///   request's own `accept_rate`, which only a `speculative`-tagged trace
///   carries (the tag makes the column required on every row); an untagged
///   trace's standard requests would panic the worker at its first decode;
/// - every request's whole context (its declared prefix, its input and its
///   output, at least one token) must fit each pool's
///   [`IterArchSel::max_model_len`]. That is vLLM's own admission: the engine
///   refuses a prompt with no room for one output token and the server one
///   whose `max_tokens` does not fit. A speculative worker needs no draft
///   room: vLLM clips the verify of a request at the limit
///   ([`SpeculativeDecodeInput::verify_query_len`](contract::SpeculativeDecodeInput::verify_query_len));
/// - a per-position `accept_rate` must have one probability per draft
///   position of each speculative worker (a single probability fits any).
///
/// The message names the pool, its bound, how many requests break it and the
/// first of their ids. `simulator run` checks before its tick loop, and
/// `simulator workload-plan --config` with the same function, so a service can
/// refuse the trace before queueing a run.
pub fn check_trace(cfg: &RunConfig, trace: &TraceFrontend) -> anyhow::Result<()> {
    const SHOWN: usize = 5;
    let total = trace.expected_count();
    let speculative = cfg
        .workload()
        .input_file_tags
        .iter()
        .any(|tag| tag == "speculative");
    for pool in pool_bounds(cfg)? {
        let role = pool.role;
        ensure!(
            speculative || pool.draft_tokens.is_none(),
            "pool {role}: the speculative worker needs each request's accept_rate; tag the \
             trace `speculative` (workload.input_file_tags) and give every row an accept_rate"
        );
        let (mut long, mut long_ids) = (0usize, Vec::new());
        let (mut misfit, mut misfit_ids) = (0usize, Vec::new());
        trace.for_each_shape(|id, prefix, prompt, output, by_position| {
            let context = u64::from(prefix) + u64::from(prompt) + u64::from(output.max(1));
            if context > u64::from(pool.max_model_len) {
                long += 1;
                if long_ids.len() < SHOWN {
                    long_ids.push(trace.source_identities().request_source_id(id));
                }
            }
            if let (Some(draft_tokens), Some(rates)) = (pool.draft_tokens, by_position) {
                if rates != draft_tokens as usize {
                    misfit += 1;
                    if misfit_ids.len() < SHOWN {
                        misfit_ids.push(trace.source_identities().request_source_id(id));
                    }
                }
            }
        });
        if long > 0 {
            return Err(TooLong {
                max_model_len: pool.max_model_len,
                pool: Some(role),
                requests: Some(long),
                total: Some(total),
                message: format!(
                    "{long} of {total} requests exceed pool {role}'s max_model_len {} \
                     (prefix_len + input_len + max(output_len, 1)), first ids {long_ids:?}",
                    pool.max_model_len
                ),
            }
            .into());
        }
        if misfit > 0 {
            let draft = pool.draft_tokens.unwrap_or(0);
            bail!(
                "{misfit} of {total} requests give pool {role}'s speculative worker, which \
                 drafts {draft} tokens, an accept_rate vector that is not {draft} \
                 probabilities long (one per draft position), first ids {misfit_ids:?}"
            );
        }
    }
    Ok(())
}

/// One simulation topology. `Config` is the deserialized per-deployment config
/// (a variant of `config::RunConfig`); `build` runs the L4 cascade (via the
/// `bridge`) and assembles the L6b `Flow` the tick driver runs. `store` is the
/// shared `RequestStore` injected into every worker.
pub trait Deployment {
    /// serde `deployment` tag value + `list-params` grammar key (e.g. `"unified"`).
    const NAME: &'static str;

    /// The deserialized config this deployment consumes.
    type Config;

    fn build(
        cfg: &Self::Config,
        bridge: &PerfApiBridge,
        store: SharedRequests,
    ) -> anyhow::Result<Box<dyn Flow>>;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_worker_supplies_model_build_limits() {
        let parse = |extra: &str, limits: &str| serde_yaml::from_str::<config::UnifiedPools>(&format!(
            "main:
  placement: least-queued
  groups:
    - gpu: test
      replicas: 1
      arch: {{type: deepseek_v41_vllm, routing: uniform, cudagraph_capture_sizes: [], model_config: m.json, fp8: true{extra}}}
      worker: {{type: chunked_prefill, batch_policy: mix, attn_gpu_memory_gb: 80, max_batch_tokens: 4096{limits}}}"
        ));
        let cap = ", max_num_seqs: 32";
        let pool = parse("", cap).unwrap();
        let group = &pool.main.groups[0];
        assert_eq!(group.worker.max_num_seqs(), Some(32));
        let IterArchSel::DeepseekV41Vllm(model) = &group.arch else { panic!("unexpected arch") };
        assert_eq!(model.max_num_batched_tokens, 4096);
        assert_eq!(model.max_num_seqs, 32);
        assert!(parse("", "").unwrap_err().to_string().contains("worker.max_num_seqs"));
        assert!(parse("", ", max_num_seqs: 0").unwrap_err().to_string().contains("positive"));
        for extra in [", max_num_batched_tokens: 4096", ", max_num_seqs: 32"] {
            assert!(parse(extra, cap).unwrap_err().to_string().contains("move arch."));
        }
    }

    /// SGLang's two launch values size its graphs and pools and are its scheduler's limits too, so a run writes them once, on the worker,
    /// also in the decode pool of a `pd`. A prediction has no worker and writes them on the arch, which no run can.
    #[test]
    fn the_worker_supplies_sglangs_launch_values() {
        const ARCH: &str = "type: deepseek_v41_sglang_dspark, routing: uniform, draft_routing: uniform, model_config: m.json, fp8: true, \
            draft_tokens: 6, engram_placement: host_shared, fabric: pcie";
        const PREFILL: &str = "{type: ergo_vllm_mxfp4_pp, routing: uniform, model_config: m.json, fp8: false, \
            prefill_cudagraph_capture_token_sizes: [], decode_cudagraph_capture_request_sizes: []}";
        let group = |arch: &str, worker: &str| format!("  placement: least-queued\n  groups:\n    - {{gpu: test, replicas: 1, arch: {arch}, worker: {worker}}}\n");
        let decode = |extra: &str, limits: &str| group(&format!("{{{ARCH}{extra}}}"), &format!("{{type: speculative, attn_gpu_memory_gb: 80, draft_tokens: 6{limits}}}"));
        let unified = |extra: &str, limits: &str| serde_yaml::from_str::<config::UnifiedPools>(&format!("main:\n{}", decode(extra, limits)))
            .map(|pools| pools.main.groups[0].arch.clone());
        let pd = |extra: &str, limits: &str| serde_yaml::from_str::<config::PdPools>(&format!("prefill:\n{}decode:\n{}",
            group(PREFILL, "{type: pipeline_chunked_prefill, attn_gpu_memory_gb: 80, max_batch_tokens: 8192}"), decode(extra, limits)))
            .map(|pools| pools.decode.groups[0].arch.clone());

        let limits = ", max_batch_tokens: 2048, max_num_seqs: 16";
        for parse in [&unified as &dyn Fn(&str, &str) -> Result<IterArchSel, serde_yaml::Error>, &pd] {
            let IterArchSel::DeepseekV41SglangDspark(arch) = parse("", limits).unwrap() else { panic!("unexpected arch") };
            assert_eq!((arch.chunked_prefill_size, arch.max_running_requests), (2048, 16));
            let refusal = |extra: &str, limits: &str| parse(extra, limits).unwrap_err().to_string();
            assert!(refusal(", max_running_requests: 16", limits).contains("move arch.max_running_requests to worker.max_num_seqs"));
            assert!(refusal(", chunked_prefill_size: 2048", limits).contains("move arch.chunked_prefill_size to worker.max_batch_tokens"));
            assert!(refusal("", ", max_batch_tokens: 2048").contains("requires worker.max_num_seqs"));
            assert!(refusal("", ", max_num_seqs: 16").contains("max_batch_tokens"));
        }

        let alone = |fields: &str| serde_yaml::from_str::<IterArchSel>(&format!("{{{ARCH}{fields}}}"));
        assert!(alone(", max_running_requests: 16, chunked_prefill_size: 2048").is_ok());
        assert!(alone(", max_running_requests: 16").unwrap_err().to_string().contains("chunked_prefill_size"));
    }

    #[test]
    fn official_dcp8_requires_a_single_request_per_worker() {
        let yaml = "main:
  placement: least-queued
  groups:
    - gpu: test
      replicas: 1
      arch: {type: minimax_m4_official_dcp8, routing: uniform, model_config: m.json, draft_config: d.json, fp8: true, draft_tokens: 7, max_model_len: 8192}
      worker: {type: speculative, attn_gpu_memory_gb: 80, max_batch_tokens: 1024, draft_tokens: 7, max_num_seqs: 1}";
        serde_yaml::from_str::<config::UnifiedPools>(yaml).unwrap();
        for replacement in ["", ", max_num_seqs: 2"] {
            let invalid = yaml.replace(", max_num_seqs: 1", replacement);
            let error = serde_yaml::from_str::<config::UnifiedPools>(&invalid).unwrap_err();
            assert!(error.to_string().contains("requires worker.max_num_seqs = 1"));
        }
    }

    const WORKLOAD: &str = "workload: { trace_files: [t.csv], input_file_format: \
        text-generation-independent, arrival_mode: trace_timed, duration_ms: 1000.0, run_to_end: true, request_rate: 1.0, \
        input_file_tags: [TAGS] }\n";
    const IO: &str = "io: { log_dir: logs, log_level: info, \
        log_output_token_times: false }\n";
    /// A Llama 3 8B arch (`max_position_embeddings` 131072).
    const ARCH: &str = concat!(
        "{type: llama3_dense_tp, model_config: ",
        env!("CARGO_MANIFEST_DIR"),
        "/model/config/llama3_8b.json, fp8: false, tp_size: 1}"
    );
    const SPECULATIVE: &str = "{type: speculative, attn_gpu_memory_gb: 80.0, \
        max_batch_tokens: 8192, draft_tokens: 3}";

    fn config(tags: &str, pools: &str) -> RunConfig {
        let yaml = format!("{}{IO}{pools}", WORKLOAD.replace("TAGS", tags));
        serde_yaml::from_str(&yaml).expect("the config parses")
    }

    fn pool(role: &str, worker: &str) -> String {
        format!(
            "  {role}:\n    placement: least-queued\n    groups:\n      - {{ gpu: H200, replicas: 1, arch: {ARCH}, \
             worker: {worker} }}\n"
        )
    }

    /// A unified pool with `worker`.
    fn llama_config(tags: &str, worker: &str) -> RunConfig {
        config(
            tags,
            &format!("deployment: unified\npools:\n{}", pool("main", worker)),
        )
    }

    fn trace(dir: &std::path::Path, tags: &[&str], rows: &str) -> TraceFrontend {
        use crate::sim::{
            ArrivalSchedule, CapacityLimit, InputFileFormat, InputFileSchema, TraceTag,
        };
        let accept = if tags.contains(&"speculative") {
            ",accept_rate"
        } else {
            ""
        };
        let path = dir.join("trace.csv");
        std::fs::write(
            &path,
            format!("id,input_len,output_len,arrival_time{accept}\n{rows}"),
        )
        .unwrap();
        let schema = InputFileSchema::new(
            InputFileFormat::parse("text-generation-independent").unwrap(),
            tags.iter()
                .map(|tag| TraceTag::parse(tag).unwrap())
                .collect(),
        )
        .unwrap();
        TraceFrontend::load(
            &[path],
            &schema,
            ArrivalSchedule::parse("trace_timed", 1.0).unwrap(),
            CapacityLimit::parse(None).unwrap(),
        )
        .unwrap()
    }

    #[test]
    fn a_speculative_worker_in_any_pool_refuses_a_trace_without_acceptance() {
        let dir = tempfile::tempdir().unwrap();
        let unified = format!("deployment: unified\npools:\n{}", pool("main", SPECULATIVE));
        let pd = format!(
            "deployment: pd\npools:\n{}{}",
            pool("prefill", "{type: pipeline_chunked_prefill, attn_gpu_memory_gb: 80.0, max_batch_tokens: 8192}"),
            pool("decode", SPECULATIVE),
        );
        let standard = trace(dir.path(), &[], "a,8,4,0.0\n");
        let speculative = trace(dir.path(), &["speculative"], "a,8,4,0.0,0.7\n");
        for (pools, role) in [(&unified, "main"), (&pd, "decode")] {
            let error = check_trace(&config("", pools), &standard)
                .unwrap_err()
                .to_string();
            assert!(error.contains(&format!("pool {role}")), "{error}");
            assert!(error.contains("accept_rate"), "{error}");
            check_trace(&config("speculative", pools), &speculative)
                .expect("a speculative trace carries acceptance");
        }
        // Other workers read no acceptance.
        let whole = llama_config("", "{type: whole_prompt, attn_gpu_memory_gb: 80.0}");
        check_trace(&whole, &standard).expect("not speculative");
    }

    #[test]
    fn each_pool_group_reports_its_bound_as_the_dry_run_writes_it() {
        let bounds = |worker| serde_json::to_value(pool_bounds(&llama_config("", worker)).unwrap());
        assert_eq!(
            bounds(SPECULATIVE).unwrap(),
            serde_json::json!([{"role": "main", "max_model_len": 131072, "draft_tokens": 3}])
        );
        assert_eq!(
            bounds("{type: whole_prompt, attn_gpu_memory_gb: 80.0}").unwrap(),
            serde_json::json!([{"role": "main", "max_model_len": 131072, "draft_tokens": null}])
        );
    }

    #[test]
    fn a_request_longer_than_the_pools_max_model_len_is_refused_before_the_run() {
        let dir = tempfile::tempdir().unwrap();
        let whole = llama_config("", "{type: whole_prompt, attn_gpu_memory_gb: 80.0}");
        let fits = trace(dir.path(), &[], "a,130872,200,0.0\n");
        check_trace(&whole, &fits).expect("131072 tokens is the limit itself");

        let long = trace(
            dir.path(),
            &[],
            "a,100,10,0.0\nb,131000,200,0.0\nc,131000,73,0.0\nd,131000,72,0.0\n",
        );
        let error = check_trace(&whole, &long).unwrap_err();
        assert_eq!(
            error.to_string(),
            "2 of 4 requests exceed pool main's max_model_len 131072 \
             (prefix_len + input_len + max(output_len, 1)), first ids [\"b\", \"c\"]"
        );
        let too_long = error.downcast_ref::<TooLong>().expect("a TooLong refusal");
        assert_eq!(
            (
                too_long.max_model_len,
                too_long.pool,
                too_long.requests,
                too_long.total
            ),
            (131072, Some("main"), Some(2), Some(4))
        );
    }

    #[test]
    fn a_speculative_worker_admits_what_vllm_admits_and_checks_its_acceptance_width() {
        let dir = tempfile::tempdir().unwrap();
        let speculative = llama_config("speculative", SPECULATIVE);
        // No draft room: vLLM clips the last verifies of a request ending at
        // the limit, so prompt + output may reach max_model_len exactly.
        let fits = trace(
            dir.path(),
            &["speculative"],
            "a,131000,72,0.0,0.7\nb,122879,8192,0.0,0.7\nc,131070,1,0.0,0.7\n",
        );
        check_trace(&speculative, &fits).expect("prompt + output fits max_model_len");
        let long = trace(dir.path(), &["speculative"], "a,131000,73,0.0,0.7\n");
        let error = check_trace(&speculative, &long).unwrap_err().to_string();
        assert!(
            error.contains("max_model_len 131072 (prefix_len + input_len + max(output_len, 1))"),
            "{error}"
        );

        // A per-position vector needs one probability per draft position; a
        // single probability fits any width.
        let rows = "a,8,4,0.0,0.7\nb,8,4,0.0,\"[0.9,0.8,0.7]\"\nc,8,4,0.0,\"[0.9,0.8]\"\n";
        let error = check_trace(&speculative, &trace(dir.path(), &["speculative"], rows))
            .unwrap_err()
            .to_string();
        assert_eq!(
            error,
            "1 of 3 requests give pool main's speculative worker, which drafts 3 tokens, \
             an accept_rate vector that is not 3 probabilities long (one per draft \
             position), first ids [\"c\"]"
        );
        let rows = "a,8,4,0.0,0.7\nb,8,4,0.0,\"[0.9,0.8,0.7]\"\n";
        check_trace(&speculative, &trace(dir.path(), &["speculative"], rows))
            .expect("every vector is three long");
    }
}
