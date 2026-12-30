//! `workload-conservation` — run-wide work-accounting invariants.
//!
//! Two independent computation paths must agree:
//!   - **actual**: summed from `cost_log` `groups` (what the cost model was
//!     actually asked to compute).
//!   - **expected**: closed forms over each request's immutable fresh/declared
//!     prefill contract plus its terminal computed/hit/decode observations in
//!     `request_slo`.
//!
//! `request_slo` covers every arrived request (completed rows at their completion
//! tick + sim-end-flush partial rows for incomplete reqs). Never-admitted rows
//! contribute zero expected work. They are excluded from the positive boundary
//! allowance, which applies only after a request has emitted its first token and
//! may therefore have one uncommitted decode pass at sim-end.
//!
//! For one context-ready request, let `fresh` be its new suffix, `declared` its
//! reusable-prefix requirement, `hit` the resident prefix found at admission,
//! `p` the initial-prefill tokens actually computed, `rp` the tokens from any
//! decode-retraction re-prefill episodes, `r` the number of completed episodes,
//! and `d` the emitted output tokens.
//! Prefix-aware requests must conserve `hit + p = fresh + declared`; the common
//! logical context after prefill is therefore `context = hit + p` regardless of
//! the dynamic cache result.
//!
//! Checks for iter-wise deployments:
//!   1. `prefill_tokens`        Σ prefill_tokens            vs Σ (p + rp)
//!   2. prefix telemetry presence, `hit <= declared`, and both aggregate and
//!      per-request forms of `hit + p = fresh + declared`
//!   3. `decode_passes`         Σ decode_request_count      vs Σ max(d-1-r, 0)
//!      (the first output token is produced by the prefill pass, not a decode
//!      pass, and every completed re-prefill likewise produces one output)
//!   4. `ffn_token_pass`        Σ batch_tokens
//!         vs Σ [p + rp + max(d-1-r,0)]
//!   5. `prefill_causal_attn_work`
//!         Σ_chunks [a·prefix + a(a+1)/2]
//!             vs Σ [p·hit + p(p+1)/2]
//!      The causal per-chunk work telescopes to the single-shot value
//!      `p·hit + p(p+1)/2` regardless of how prefill is chunked (the `Σ aᵢ²`
//!      terms cancel) — so this is exact even with `ChunkedPrefill`. NOTE: this
//!      is the *causal* count (≈ p²/2), NOT the dense `a·kv_len` (= p²) the ref
//!      moesim validator uses; ref gets away with dense only because it never
//!      sub-chunks a prefill.
//!   6. `prefill_cold_equivalent_work` adds the causally skipped prefix triangle
//!      `hit(hit+1)/2` back to actual work and compares against the cold
//!      `context(context+1)/2` baseline. `context = fresh + declared` for a
//!      context-ready request; a sim-end partial prefill uses only its observed
//!      `hit + p` context so unfinished future work is not invented.
//!   7. `decode_kv_sum` starts from the no-retraction baseline
//!         Σ [m·context + m(m-1)/2], m = max(d-1, 0),
//!      then subtracts the ordinary decode KV read replaced by each completed
//!      re-prefill.
//!      (decode reads the full post-prefill context, independent of how much of
//!      that context was a cache hit.)
//!   8. `cost_log_batch_self_consistency`  Σ batch_tokens vs Σ(prefill_tokens +
//!      decode_request_count) — a cost_log-internal invariant (no request side).
//!
//! AFD logs attention once per layer and FFN once per section. For
//! `deployment=afd`, attention checks therefore use only
//! `(pool_tag=attn, section=attn)` and multiply request-side expected work by
//! the observed layer count; FFN checks use `pool_tag=ffn` and expect
//! `Σ[p + rp + max(d-1-r,0)] × (layers + 3)` section-token passes.
//!
//! A `deployment=pp` request passes every stage of its pipeline, and each stage
//! logs the same microbatch, so every check sums all stages' rows and multiplies
//! request-side expected work by the pipeline depth (`pp_size` of the stage
//! pool's arch). A stage that dropped or repeated a microbatch fails the check.
//!
//! When EP/HP multi-group lands, the per-group reduction needs the same revisit
//! as `batch::composition` (sum for partition-style, pick-one for replicate-style
//! HP) — one group today (unified dense asserts a single HP group).

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt;
use std::ops::Range;
use std::path::Path;

use anyhow::{anyhow, ensure, Result};
use arrow_array::{
    Array, BooleanArray, ListArray, RecordBatch, StringArray, StructArray, UInt16Array, UInt32Array,
};
use datafusion::prelude::SessionContext;
use rayon::prelude::*;
use serde::{Serialize, Serializer};
use serde_json::{json, Value};

use crate::io::{read_deployment, resolve_artifact_path, SCHEMA_VERSION};
use crate::session::{
    col, collect, column_f64, register_cost_log, register_if_exists, require_columns, value_f64,
    COST_LOG_TABLE,
};

mod speculative;

/// cost_log columns this subject depends on (drift guard).
const COST_COLS: &[&str] = &["pool_tag", "section", "layer", "groups"];
/// request_slo columns this subject depends on (drift guard). Older logs that
/// predate the independent prefix/fresh observations fail the guard loudly
/// rather than silently reverting to a no-prefix expected-work formula.
const SLO_COLS: &[&str] = &[
    "completed",
    "fresh_prompt_tokens",
    "declared_prefix_tokens",
    "prefix_cache_hit_tokens",
    "prefill_processed",
    "num_output_tokens",
];

/// |unexplained Δ| ≤ this fraction of expected ⇒ OK; ≤ [`WARN_PCT`] ⇒ WARN; else
/// FAIL. Every quantity is integer-exact when the sim is correct, so OK is
/// effectively an exact match except for the explicit positive-only boundary
/// allowance on DurationReached pipeline tails.
const TOLERANCE_PCT: f64 = 0.01;
const WARN_PCT: f64 = 5.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WorkloadMode {
    Iterwise,
    Afd,
    /// Pipeline stages: each stage logs every microbatch once.
    Pp {
        stages: usize,
    },
}

impl WorkloadMode {
    fn from_run(deployment: Option<&str>, params: Option<&Value>) -> Result<Self> {
        Ok(match deployment {
            Some("afd") => Self::Afd,
            Some("pp") => Self::Pp {
                stages: pipeline_depth(params)?,
            },
            _ => Self::Iterwise,
        })
    }

    fn label(self) -> &'static str {
        match self {
            Self::Iterwise => "iterwise",
            Self::Afd => "afd-layered",
            Self::Pp { .. } => "pp-stages",
        }
    }

    /// How many times one request's attention work appears in `cost_log`.
    fn layer_multiplier(self, num_layers: usize) -> f64 {
        match self {
            Self::Iterwise => 1.0,
            Self::Afd => num_layers as f64,
            Self::Pp { stages } => stages as f64,
        }
    }

    /// How many times one request's FFN token pass appears in `cost_log`.
    fn ffn_multiplier(self, num_layers: usize) -> f64 {
        match self {
            Self::Iterwise => 1.0,
            Self::Afd => num_layers as f64 + 3.0,
            Self::Pp { stages } => stages as f64,
        }
    }
}

/// `pp_size` of the `stage` pool's arch: every request passes that many stages.
fn pipeline_depth(params: Option<&Value>) -> Result<usize> {
    let groups = params
        .and_then(|p| p["pools"]["stage"]["groups"].as_array())
        .ok_or_else(|| anyhow!("pp run has no `pools.stage.groups` in params.json"))?;
    let depths: BTreeSet<u64> = groups
        .iter()
        .map(|group| {
            group["arch"]["pp_size"]
                .as_u64()
                .ok_or_else(|| anyhow!("pp stage group has no integer `arch.pp_size`"))
        })
        .collect::<Result<_>>()?;
    ensure!(
        depths.len() == 1,
        "pp stage groups disagree on pp_size: {depths:?}"
    );
    Ok(*depths.first().unwrap() as usize)
}

/// Run-wide actuals summed from `cost_log` groups. f64 is exact for these integer
/// sums on realistic runs (all well under 2^53).
#[derive(Default)]
struct Actual {
    prefill_tokens: f64,
    decode_passes: f64,
    attn_batch_tokens: f64,
    batch_tokens: f64,
    decode_kv: f64,
    causal: f64,
    iters: usize,
    num_layers: usize,
}

/// Run-wide expecteds and request-contract violations from `request_slo`.
#[derive(Default)]
struct Expected {
    prefill_tokens: f64,
    decode_passes: f64,
    batch_tokens: f64,
    decode_kv: f64,
    causal: f64,
    saved_causal: f64,
    cold_causal: f64,
    prefix_token_balance_actual: f64,
    prefix_token_balance_expected: f64,
    missing_prefix_resolution_requests: usize,
    prefix_hit_bound_violations: usize,
    prefix_token_balance_violations: usize,
    reprocessed_token_balance_violations: usize,
    reprocessed_prefill_episodes: usize,
    requests: usize,
    context_ready_requests: usize,
    incomplete_requests: usize,
    boundary_decode_requests: usize,
    max_context_len: f64,
}

// Conservation follows the worker's execution contract, independent of model family.
fn uses_speculative_worker(params: &Value) -> bool {
    params
        .get("pools")
        .and_then(Value::as_object)
        .is_some_and(|pools| {
            pools.values().any(|pool| {
                pool.get("groups")
                    .and_then(Value::as_array)
                    .is_some_and(|groups| {
                        groups
                            .iter()
                            .any(|group| group["worker"]["type"] == "speculative")
                    })
            })
        })
}

pub async fn run_workload(ctx: &SessionContext, log_dir: &Path) -> Result<(Value, Value)> {
    let params_path = resolve_artifact_path(log_dir, "params.json");
    let params: Option<Value> = if params_path.is_file() {
        // Read whole: `from_reader` on an unbuffered `File` reads one byte per syscall.
        Some(serde_json::from_slice(&std::fs::read(params_path)?)?)
    } else {
        None
    };
    let speculative = params.as_ref().is_some_and(uses_speculative_worker);
    if !register_cost_log(ctx, log_dir).await? {
        let reason = crate::io::read_cost_log_coverage(log_dir).absent_reason();
        return Ok((
            unavailable(log_dir, reason),
            unavailable_payload(log_dir, reason),
        ));
    }
    // Conservation compares every logged iteration with every request's work, so a
    // sampled log would read as missing work.
    if let Some(reason) = crate::io::read_cost_log_coverage(log_dir).needs_every_iteration_reason()
    {
        return Ok((
            unavailable(log_dir, &reason),
            unavailable_payload(log_dir, &reason),
        ));
    }
    require_columns(ctx, COST_LOG_TABLE, COST_COLS).await?;

    let slo_path = resolve_artifact_path(log_dir, "request_slo.parquet");
    if !register_if_exists(ctx, "slo", slo_path).await? {
        let reason = "request_slo.parquet not found";
        return Ok((
            unavailable(log_dir, reason),
            unavailable_payload(log_dir, reason),
        ));
    }
    require_columns(ctx, "slo", SLO_COLS).await?;

    let deployment = read_deployment(log_dir);
    let mode = WorkloadMode::from_run(deployment.as_deref(), params.as_ref())?;
    let actual = collect_actual(ctx, mode).await?;
    let mut expected = collect_expected(ctx, mode, actual.num_layers).await?;

    let checks = if speculative {
        match speculative::checks(ctx, &actual, &mut expected).await {
            Ok(checks) => checks,
            Err(error) => {
                let reason = format!("speculative conservation unavailable: {error:#}");
                return Ok((
                    unavailable(log_dir, &reason),
                    unavailable_payload(log_dir, &reason),
                ));
            }
        }
    } else {
        checks_for_mode(mode, &actual, &expected)
    };
    let all_ok = checks.iter().all(|c| c["status"] == "OK");

    let report = json!({
        "schema_version": SCHEMA_VERSION,
        "meta": {
            "log_dir": log_dir.display().to_string(),
            "deployment": deployment.as_deref().unwrap_or("unknown"),
            "mode": if speculative { "speculative" } else { mode.label() },
            "num_iterations": actual.iters,
            "num_layers": actual.num_layers,
            "num_requests": expected.requests,
            "num_context_ready_requests": expected.context_ready_requests,
            "num_incomplete_requests": expected.incomplete_requests,
            "num_boundary_decode_requests": expected.boundary_decode_requests,
            "num_reprocessed_prefill_episodes": expected.reprocessed_prefill_episodes,
            "max_context_len": expected.max_context_len,
        },
        "available": true,
        "tolerance_pct": TOLERANCE_PCT,
        "warn_pct": WARN_PCT,
        "all_ok": all_ok,
        "checks": checks,
        "definitions": definitions(),
    });

    // Payload mirrors the checks as parallel arrays for the Δ% bar chart.
    let payload = json!({
        "schema_version": SCHEMA_VERSION,
        "meta": {
            "log_dir": log_dir.display().to_string(),
            "available": true,
            "deployment": deployment.as_deref().unwrap_or("unknown"),
            "mode": if speculative { "speculative" } else { mode.label() },
            "tolerance_pct": TOLERANCE_PCT,
            "warn_pct": WARN_PCT,
            "all_ok": all_ok,
        },
        "checks": checks,
        "definitions": definitions(),
    });

    Ok((report, payload))
}

fn checks_for_mode(mode: WorkloadMode, actual: &Actual, expected: &Expected) -> Vec<Value> {
    let layer_multiplier = mode.layer_multiplier(actual.num_layers);
    let ffn_multiplier = mode.ffn_multiplier(actual.num_layers);
    let boundary_decode_requests = expected.boundary_decode_requests as f64;
    let decode_boundary_allowance = boundary_decode_requests * layer_multiplier;
    let ffn_boundary_allowance = boundary_decode_requests * ffn_multiplier;
    let decode_kv_boundary_allowance =
        (actual.decode_passes - expected.decode_passes).max(0.0) * expected.max_context_len;

    let mut specs: Vec<(&str, &str, f64, f64, f64)> = vec![
        (
            "prefill_tokens",
            match mode {
                WorkloadMode::Iterwise => {
                    "tokens prefilled: Σ cost_log prefill_tokens vs Σ request_slo prefill_processed"
                }
                WorkloadMode::Pp { .. } => "PP stage prefill work: Σ cost_log prefill_tokens over stages vs Σ p × stages",
                WorkloadMode::Afd => {
                    "AFD attention-layer prefill work: Σ attn cost_log prefill_tokens vs Σ p × layers"
                }
            },
            actual.prefill_tokens,
            expected.prefill_tokens,
            0.0,
        ),
        (
            "prefix_resolution_presence",
            "context-ready requests missing an admission-time prefix-cache observation vs 0",
            expected.missing_prefix_resolution_requests as f64,
            0.0,
            0.0,
        ),
        (
            "prefix_hit_bounds",
            "requests whose prefix_cache_hit_tokens exceeds declared_prefix_tokens vs 0",
            expected.prefix_hit_bound_violations as f64,
            0.0,
            0.0,
        ),
        (
            "prefix_token_balance",
            "context-ready token balance: Σ(hit + computed) vs Σ(fresh + declared)",
            expected.prefix_token_balance_actual,
            expected.prefix_token_balance_expected,
            0.0,
        ),
        (
            "prefix_token_balance_violations",
            "context-ready requests violating hit + computed = fresh + declared vs 0",
            expected.prefix_token_balance_violations as f64,
            0.0,
            0.0,
        ),
        (
            "reprocessed_prefill_token_balance_violations",
            "completed reprocessed-prefill episodes violating hit + processed = initial context + prior outputs vs 0",
            expected.reprocessed_token_balance_violations as f64,
            0.0,
            0.0,
        ),
        (
            "decode_passes",
            match mode {
                WorkloadMode::Iterwise => {
                    "decode forward passes: Σ cost_log decode_request_count vs Σ max(d-1-r,0), r=completed re-prefills"
                }
                WorkloadMode::Pp { .. } => "PP stage decode passes: Σ cost_log decode_request_count over stages vs Σ max(d-1-r,0) × stages",
                WorkloadMode::Afd => {
                    "AFD attention-layer decode passes: Σ attn cost_log decode_request_count vs Σ max(d-1-r,0) × layers"
                }
            },
            actual.decode_passes,
            expected.decode_passes,
            decode_boundary_allowance,
        ),
        (
            "ffn_token_pass",
            match mode {
                WorkloadMode::Iterwise => {
                    "tokens through FFN: Σ cost_log batch_tokens vs Σ [p + rp + max(d-1-r,0)]"
                }
                WorkloadMode::Pp { .. } => "PP stage token pass: Σ cost_log batch_tokens over stages vs Σ[p + rp + max(d-1-r,0)] × stages",
                WorkloadMode::Afd => {
                    "AFD FFN section token pass: Σ ffn cost_log batch_tokens vs Σ[p + rp + max(d-1-r,0)] × (layers+3)"
                }
            },
            actual.batch_tokens,
            expected.batch_tokens,
            ffn_boundary_allowance,
        ),
        (
            "prefill_causal_attn_work",
            match mode {
                WorkloadMode::Iterwise => {
                    "causal prefill attn work: Σ [a·prefix + a(a+1)/2] vs Σ [p·hit + p(p+1)/2]"
                }
                WorkloadMode::Pp { .. } => "PP stage causal prefill work: Σ [a·prefix + a(a+1)/2] vs Σ [p·hit + p(p+1)/2] × stages",
                WorkloadMode::Afd => {
                    "AFD attention-layer causal prefill work: Σ [a·prefix + a(a+1)/2] vs Σ [p·hit + p(p+1)/2] × layers"
                }
            },
            actual.causal,
            expected.causal,
            0.0,
        ),
        (
            "prefill_cold_equivalent_work",
            match mode {
                WorkloadMode::Iterwise => {
                    "cold-equivalent causal prefill work: actual + Σ hit(hit+1)/2 vs Σ (fresh+declared)(fresh+declared+1)/2"
                }
                WorkloadMode::Pp { .. } => "PP stage cold-equivalent causal prefill work: actual + saved prefix triangle vs immutable cold baseline × stages",
                WorkloadMode::Afd => {
                    "AFD cold-equivalent causal prefill work: actual + saved prefix triangle vs immutable cold baseline × layers"
                }
            },
            actual.causal + expected.saved_causal,
            expected.cold_causal,
            0.0,
        ),
        (
            "decode_kv_sum",
            match mode {
                WorkloadMode::Iterwise => {
                    "decode KV read: no-retraction baseline minus the ordinary decode read replaced by each completed re-prefill"
                }
                WorkloadMode::Pp { .. } => "PP stage decode KV read: Σ cost_log decode_kv_total over stages vs Σ [m·(hit+p) + m(m-1)/2] × stages",
                WorkloadMode::Afd => {
                    "AFD attention-layer decode KV read: Σ attn cost_log decode_kv_total vs Σ [m·(hit+p) + m(m-1)/2] × layers"
                }
            },
            actual.decode_kv,
            expected.decode_kv,
            decode_kv_boundary_allowance,
        ),
    ];

    let self_actual = match mode {
        WorkloadMode::Iterwise | WorkloadMode::Pp { .. } => actual.batch_tokens,
        WorkloadMode::Afd => actual.attn_batch_tokens,
    };
    specs.push((
        "cost_log_batch_self_consistency",
        match mode {
            WorkloadMode::Iterwise | WorkloadMode::Pp { .. } => {
                "cost_log internal: Σ batch_tokens vs Σ(prefill_tokens + decode_request_count)"
            }
            WorkloadMode::Afd => {
                "AFD attn cost_log internal: Σ attn batch_tokens vs Σ(attn prefill_tokens + attn decode_request_count)"
            }
        },
        self_actual,
        actual.prefill_tokens + actual.decode_passes,
        0.0,
    ));

    specs
        .iter()
        .map(|&(n, d, a, e, allowance)| check(n, d, a, e, allowance))
        .collect()
}

/// One check as JSON: Δ = actual − expected. For DurationReached-style partial
/// pipeline tails, callers may pass a positive-only allowance; negative deltas
/// still indicate missing work and are never absorbed by that allowance.
fn check(name: &str, desc: &str, actual: f64, expected: f64, positive_allowance: f64) -> Value {
    let delta = actual - expected;
    let unexplained_delta = if delta > 0.0 {
        (delta - positive_allowance).max(0.0)
    } else {
        delta
    };
    let raw_pct = pct_of(delta, expected);
    let unexplained_pct = pct_of(unexplained_delta, expected);
    let status = if unexplained_pct.abs() <= TOLERANCE_PCT {
        "OK"
    } else if unexplained_pct.abs() <= WARN_PCT {
        "WARN"
    } else {
        "FAIL"
    };
    let mut out = json!({
        "name": name,
        "description": desc,
        "actual": actual,
        "expected": expected,
        "delta": delta,
        "delta_pct": if raw_pct.is_finite() { json!(raw_pct) } else { Value::Null },
        "status": status,
    });
    if positive_allowance > 0.0 {
        out["positive_boundary_allowance"] = json!(positive_allowance);
        out["unexplained_delta"] = json!(unexplained_delta);
        out["unexplained_delta_pct"] = if unexplained_pct.is_finite() {
            json!(unexplained_pct)
        } else {
            Value::Null
        };
    }
    out
}

fn pct_of(delta: f64, expected: f64) -> f64 {
    if expected.abs() > 0.0 {
        delta / expected * 100.0
    } else if delta == 0.0 {
        0.0
    } else {
        delta.signum() * f64::INFINITY
    }
}

/// Sum the actuals from `cost_log`'s `groups`. AFD logs attention per layer and FFN
/// per section, so its formulas use different row subsets — split at the SQL layer
/// (a `WHERE` per side) instead of a per-row pool_tag/section string compare across
/// tens of millions of rows. Each side then sums over the flattened `groups` child
/// in one typed pass per column (see [`sum_field`] / [`column_f64`]).
async fn collect_actual(ctx: &SessionContext, mode: WorkloadMode) -> Result<Actual> {
    let mut a = Actual::default();
    // `num_iterations` in the report stays the raw cost_log row count (every worker
    // × layer × section row) for continuity — a cheap COUNT(*), not a full scan.
    a.iters = count_rows(ctx, "SELECT COUNT(*) AS c FROM cost_log").await?;

    match mode {
        WorkloadMode::Iterwise | WorkloadMode::Pp { .. } => {
            // One row = one iteration (one stage's microbatch under PP); sum every
            // field over the flattened groups.
            let batches = collect(ctx, "SELECT groups FROM cost_log").await?;
            for batch in &batches {
                let gs = groups_struct(groups_list(batch)?)?;
                a.prefill_tokens += sum_field(gs, "prefill_tokens")?;
                a.decode_passes += sum_field(gs, "decode_request_count")?;
                a.batch_tokens += sum_field(gs, "batch_tokens")?;
                a.decode_kv += sum_field(gs, "decode_kv_total")?;
                a.causal += causal_work(gs)?;
            }
            a.attn_batch_tokens = a.batch_tokens;
        }
        WorkloadMode::Afd => {
            // Attention side: sum over `(pool_tag=attn, section=attn)` rows and count
            // the distinct layers (the expected side multiplies request work by it).
            let attn = collect(
                ctx,
                "SELECT layer, groups FROM cost_log \
                 WHERE pool_tag = 'attn' AND section = 'attn'",
            )
            .await?;
            let mut layers = BTreeSet::new();
            for batch in &attn {
                for l in column_f64(col(batch, "layer")?)? {
                    if l.is_finite() && l >= 0.0 {
                        layers.insert(l as i16);
                    }
                }
                let gs = groups_struct(groups_list(batch)?)?;
                a.prefill_tokens += sum_field(gs, "prefill_tokens")?;
                a.decode_passes += sum_field(gs, "decode_request_count")?;
                a.attn_batch_tokens += sum_field(gs, "batch_tokens")?;
                a.decode_kv += sum_field(gs, "decode_kv_total")?;
                a.causal += causal_work(gs)?;
            }
            a.num_layers = layers.len();
            if a.num_layers == 0 {
                return Err(anyhow!(
                    "AFD workload conservation found no attention layer rows in cost_log"
                ));
            }
            // FFN section-token pass: sum batch_tokens over the ffn pool's rows.
            let ffn = collect(ctx, "SELECT groups FROM cost_log WHERE pool_tag = 'ffn'").await?;
            for batch in &ffn {
                let gs = groups_struct(groups_list(batch)?)?;
                a.batch_tokens += sum_field(gs, "batch_tokens")?;
            }
        }
    }
    Ok(a)
}

/// Per-(pool_tag, worker_id) workload aggregate for the optimality floors. The same
/// `groups` quantities [`collect_actual`] sums run-wide, plus the two extra fields the
/// labeler roofline needs (prefill KV read + request count). All fields are additive,
/// so pool / cluster levels are plain rollups of this map. A rollup of every worker
/// reproduces the run-wide conservation `actual`, which is the cross-check.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct WorkloadTotals {
    pub(crate) matmul_tokens: f64,             // Σ batch_tokens
    pub(crate) prefill_tokens: f64,            // Σ prefill_tokens
    pub(crate) decode_passes: f64,             // Σ decode_request_count
    pub(crate) prefill_pairs: f64, // Σ_chunk [a·prefix + a(a+1)/2]  (causal, = labeler prefill pairs)
    pub(crate) prefill_cached: f64, // Σ prefix                        (prefill KV read)
    pub(crate) decode_kv: f64, // Σ decode_kv_total               (= labeler decode pairs / cached)
    pub(crate) prefill_requests: f64, // Σ prefill chunk count (lm_head sampled positions)
    pub(crate) prefill_stateful_requests: f64, // Σ chunks with prefix > 0 (state read)
    /// Raw group geometries and multiplicities; no model-specific work formulas.
    pub(crate) speculative_geometry: BTreeMap<String, f64>,
    /// Exact per-request attention geometry and multiplicities, present only for
    /// groups whose model logs `decode_kv_lens` (work not linear in the KV total).
    /// Additive like the scalars, which it refines, not replaces.
    pub(crate) request_geometry: RequestCounts,
}

/// Hashing dominates counting requests, and the keys are the run's own lengths, so this
/// uses ahash instead of the standard library's flooding-resistant hash.
pub(crate) type RequestCounts = HashMap<RequestGeometry, f64, ahash::RandomState>;

/// What one request attends in one iteration. The labeler reads it as
/// `"prefill:<prefix>:<append>"` or `"decode:<kv_len>"`; a run aggregates hundreds of
/// millions of them, so they stay numbers until the request is written.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub(crate) enum RequestGeometry {
    Prefill { prefix: u32, append: u32 },
    Decode { kv_len: u32 },
}

impl fmt::Display for RequestGeometry {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Prefill { prefix, append } => write!(formatter, "prefill:{prefix}:{append}"),
            Self::Decode { kv_len } => write!(formatter, "decode:{kv_len}"),
        }
    }
}

impl Serialize for RequestGeometry {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        serializer.collect_str(self)
    }
}

/// One exact fixed-batch workload and the number of iterations with that shape.
/// The labeler evaluates each distinct shape once; callers multiply its roofline
/// result by `occurrences`, preserving batch boundaries without one subprocess row
/// per iteration.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct WeightedWorkload {
    pub(crate) totals: WorkloadTotals,
    pub(crate) occurrences: u64,
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
struct WorkloadShape {
    matmul_tokens: u64,
    prefill_tokens: u64,
    decode_passes: u64,
    prefill_pairs: u64,
    prefill_cached: u64,
    decode_kv: u64,
    prefill_requests: u64,
    prefill_stateful_requests: u64,
    speculative_geometry: BTreeMap<String, u64>,
    request_geometry: BTreeMap<RequestGeometry, u64>,
}

impl WorkloadShape {
    fn from_totals(totals: WorkloadTotals) -> Result<Self> {
        Ok(Self {
            matmul_tokens: exact_count(totals.matmul_tokens, "matmul_tokens")?,
            prefill_tokens: exact_count(totals.prefill_tokens, "prefill_tokens")?,
            decode_passes: exact_count(totals.decode_passes, "decode_passes")?,
            prefill_pairs: exact_count(totals.prefill_pairs, "prefill_pairs")?,
            prefill_cached: exact_count(totals.prefill_cached, "prefill_cached")?,
            decode_kv: exact_count(totals.decode_kv, "decode_kv")?,
            prefill_requests: exact_count(totals.prefill_requests, "prefill_requests")?,
            prefill_stateful_requests: exact_count(
                totals.prefill_stateful_requests,
                "prefill_stateful_requests",
            )?,
            speculative_geometry: totals
                .speculative_geometry
                .into_iter()
                .map(|(geometry, count)| Ok((geometry, exact_count(count, "geometry count")?)))
                .collect::<Result<_>>()?,
            request_geometry: totals
                .request_geometry
                .into_iter()
                .map(|(geometry, count)| Ok((geometry, exact_count(count, "request count")?)))
                .collect::<Result<_>>()?,
        })
    }

    fn totals(self) -> WorkloadTotals {
        WorkloadTotals {
            matmul_tokens: self.matmul_tokens as f64,
            prefill_tokens: self.prefill_tokens as f64,
            decode_passes: self.decode_passes as f64,
            prefill_pairs: self.prefill_pairs as f64,
            prefill_cached: self.prefill_cached as f64,
            decode_kv: self.decode_kv as f64,
            prefill_requests: self.prefill_requests as f64,
            prefill_stateful_requests: self.prefill_stateful_requests as f64,
            speculative_geometry: self
                .speculative_geometry
                .into_iter()
                .map(|(geometry, count)| (geometry, count as f64))
                .collect(),
            request_geometry: self
                .request_geometry
                .into_iter()
                .map(|(geometry, count)| (geometry, count as f64))
                .collect(),
        }
    }
}

fn exact_count(value: f64, field_name: &str) -> Result<u64> {
    if !value.is_finite() || value < 0.0 || value.fract() != 0.0 || value > u64::MAX as f64 {
        return Err(anyhow!(
            "workload field {field_name:?} is not a non-negative exact u64: {value}"
        ));
    }
    Ok(value as u64)
}

impl WorkloadTotals {
    pub(crate) fn add(&mut self, other: &WorkloadTotals) {
        self.matmul_tokens += other.matmul_tokens;
        self.prefill_tokens += other.prefill_tokens;
        self.decode_passes += other.decode_passes;
        self.prefill_pairs += other.prefill_pairs;
        self.prefill_cached += other.prefill_cached;
        self.decode_kv += other.decode_kv;
        self.prefill_requests += other.prefill_requests;
        self.prefill_stateful_requests += other.prefill_stateful_requests;
        for (geometry, count) in &other.speculative_geometry {
            *self
                .speculative_geometry
                .entry(geometry.clone())
                .or_default() += count;
        }
        for (geometry, count) in &other.request_geometry {
            *self.request_geometry.entry(*geometry).or_default() += count;
        }
    }

    /// Replicate independent copies of one workload without changing sequence
    /// geometry. Every stored quantity is additive across batch entries, so this
    /// models rebatching; it must never be interpreted as lengthening context.
    pub(crate) fn scale(&mut self, factor: f64) {
        self.matmul_tokens *= factor;
        self.prefill_tokens *= factor;
        self.decode_passes *= factor;
        self.prefill_pairs *= factor;
        self.prefill_cached *= factor;
        self.decode_kv *= factor;
        self.prefill_requests *= factor;
        self.prefill_stateful_requests *= factor;
        for count in self
            .speculative_geometry
            .values_mut()
            .chain(self.request_geometry.values_mut())
        {
            *count *= factor;
        }
    }
}

/// Threads that count a run's requests. Each keeps its own counts, which are then added
/// up, so more threads cost more memory and more adding.
const COUNTING_THREADS: usize = 16;

/// Aggregate `cost_log` `groups` per (pool_tag, worker_id) in one scan. Every quantity is
/// a sum of integers, so the batches are counted in parallel parts and the parts added.
pub(crate) async fn collect_workload_by_worker(
    ctx: &SessionContext,
) -> Result<HashMap<(String, u16), WorkloadTotals>> {
    let batches = collect(
        ctx,
        "SELECT CAST(pool_tag AS VARCHAR) AS pool_tag, worker_id, groups FROM cost_log",
    )
    .await?;
    let parts: Vec<HashMap<(String, u16), WorkloadTotals>> = batches
        .par_chunks(batches.len().div_ceil(COUNTING_THREADS).max(1))
        .map(sum_workload_by_worker)
        .collect::<Result<_>>()?;
    let mut parts_by_worker: HashMap<(String, u16), Vec<WorkloadTotals>> = HashMap::new();
    for (worker, totals) in parts.into_iter().flatten() {
        parts_by_worker.entry(worker).or_default().push(totals);
    }
    Ok(parts_by_worker
        .into_par_iter()
        .map(|(worker, parts)| {
            let total = parts.into_iter().reduce(|mut total, part| {
                total.add(&part);
                total
            });
            (worker, total.unwrap_or_default())
        })
        .collect())
}

/// Walks the list offsets so each flattened group maps back to its row's worker, whose
/// totals are looked up only when the worker changes (a string key is hashed ~once per run
/// of rows, not per row). Reuses the exact same `groups` parsing as the run-wide path — the
/// two cannot drift.
fn sum_workload_by_worker(
    batches: &[RecordBatch],
) -> Result<HashMap<(String, u16), WorkloadTotals>> {
    let mut index_by_worker: HashMap<(String, u16), usize> = HashMap::new();
    let mut totals_by_index: Vec<WorkloadTotals> = Vec::new();
    for batch in batches {
        let pool_tags = col(batch, "pool_tag")?
            .as_any()
            .downcast_ref::<StringArray>()
            .ok_or_else(|| anyhow!("`pool_tag` is not a String array"))?;
        let worker_ids = col(batch, "worker_id")?
            .as_any()
            .downcast_ref::<UInt16Array>()
            .ok_or_else(|| anyhow!("`worker_id` is not a UInt16 array"))?;
        let groups = groups_list(batch)?;
        let gs = groups_struct(groups)?;
        let offsets = groups.value_offsets();
        let workload_columns = WorkloadGroupColumns::new(gs)?;

        let mut current: Option<((&str, u16), usize)> = None;
        for row in 0..batch.num_rows() {
            let worker = (pool_tags.value(row), worker_ids.value(row));
            let index = match current {
                Some((current_worker, index)) if current_worker == worker => index,
                _ => *index_by_worker
                    .entry((worker.0.to_owned(), worker.1))
                    .or_insert_with(|| {
                        totals_by_index.push(WorkloadTotals::default());
                        totals_by_index.len() - 1
                    }),
            };
            current = Some((worker, index));
            workload_columns.add_range(
                (offsets[row] as usize)..(offsets[row + 1] as usize),
                &mut totals_by_index[index],
            )?;
        }
    }
    Ok(index_by_worker
        .into_iter()
        .map(|(worker, index)| (worker, std::mem::take(&mut totals_by_index[index])))
        .collect())
}

/// Exact fixed-batch workload for one worker iteration. Unlike
/// [`collect_workload_by_worker`], this does not combine separate iterations, so
/// `model.work` reads each weight matrix once for this observed batch rather than
/// once for a run-wide mega-batch.
pub(crate) async fn collect_iteration_workload(
    ctx: &SessionContext,
    pool_tag: &str,
    worker_id: u16,
    iter_id: u64,
) -> Result<WorkloadTotals> {
    let escaped_pool_tag = pool_tag.replace('\'', "''");
    let sql = format!(
        "SELECT groups FROM cost_log \
         WHERE CAST(pool_tag AS VARCHAR) = '{escaped_pool_tag}' \
         AND worker_id = {worker_id} AND iter_id = {iter_id}"
    );
    let batches = collect(ctx, &sql).await?;
    let mut totals = WorkloadTotals::default();
    for batch in &batches {
        let groups = groups_list(batch)?;
        let workload_columns = WorkloadGroupColumns::new(groups_struct(groups)?)?;
        workload_columns.add_range(0..groups.values().len(), &mut totals)?;
    }
    Ok(totals)
}

/// One worker's labelable shape set, and what it stands for.
pub(crate) struct WorkerShapeSample {
    pub(crate) shapes: Vec<WeightedWorkload>,
    /// Iterations the weights add up to — the worker's exact total, by construction.
    pub(crate) iterations: u64,
    /// Distinct shapes drawn from both strata. This is what the labeler's cost
    /// scales with.
    pub(crate) labeled_iterations: u64,
    /// Stride applied to the decode-only stratum (1 = that stratum is exact too).
    pub(crate) decode_stride: u64,
    /// Prefill-carrying iterations, and how many of them the sample kept.
    pub(crate) prefill_iterations: u64,
    pub(crate) sampled_prefill_iterations: u64,
}

/// Collect fixed-batch workloads for a run and deduplicate equal iteration shapes
/// per worker. Rows sharing an `iter_id` are summed before shape comparison, which
/// keeps AFD/layered logs correct as well as one-row iterwise logs.
///
/// Shapes barely deduplicate on a real run — `decode_kv` is a running sum, so the 8h
/// GLM-5.2 trace had 911,149 distinct shapes across 978,623 iterations — which makes
/// "label every distinct shape" cost one label per iteration. So the iterations are
/// **stratified**, not sampled flat:
///
/// - **Prefill-carrying iterations are sampled by a hash of `iter_id`** to about
///   `target_sampled_prefill_iterations`. On a decode-heavy run they are 0.76% of
///   iterations but carry 70.7% of the matmul-token mass, and they recur on a
///   quasi-periodic schedule that an `iter_id % stride` sample aliases against:
///   flat stride 50 moved the floors +0.37% while flat stride 19 — a *denser*
///   sample — moved them +1.04%, because the phase, not the sample size, decided
///   how many prefill steps were caught. A hash has no phase. A prefill-only run
///   (a PP stage at saturation) has every iteration here — 404,476 distinct shapes
///   per stage on an 8 h GLM-5.3 run — so this stratum must be sampled too.
/// - **Decode-only iterations are sampled** to about
///   `target_sampled_decode_iterations`. They are numerous, cheap, and drift smoothly
///   with context length, so a systematic sample tracks them closely.
///
/// Each stratum's kept shapes are then reweighted so its weights sum to its exact
/// iteration count, which leaves the caller nothing to anchor.
///
/// `logged_every` is the cost-log stride: the log holds iterations whose id is a
/// multiple of it, and each one stands for that many, so the strata are counted
/// and reweighted to the run's iteration total.
pub(crate) async fn collect_workload_shapes_by_worker(
    ctx: &SessionContext,
    logged_every: u64,
    target_sampled_decode_iterations: u64,
    target_sampled_prefill_iterations: u64,
) -> Result<HashMap<(String, u16), WorkerShapeSample>> {
    let batches = collect(
        ctx,
        "SELECT CAST(pool_tag AS VARCHAR) AS pool_tag, worker_id, iter_id, groups FROM cost_log",
    )
    .await?;
    // Two passes: which stratum each iteration is in takes a few numbers per row, its
    // whole workload (per-request geometry included) is built only when sampled. A long
    // run logs millions of iterations and keeps tens of thousands.
    //
    // Iterations are keyed on an interned pool index, not the tag itself: a run has a
    // handful of pools and ~1e6 iterations, so a `String` per row was allocating (and
    // hashing) the same few names a million times.
    let mut pool_tag_by_index: Vec<String> = Vec::new();
    let mut index_by_pool_tag: HashMap<String, u16> = HashMap::new();
    let mut iteration_key_by_row: Vec<Vec<(u16, u16, u64)>> = Vec::with_capacity(batches.len());
    let mut prefill_by_iteration: HashMap<(u16, u16, u64), bool> = HashMap::new();
    for batch in &batches {
        let pool_tags = col(batch, "pool_tag")?
            .as_any()
            .downcast_ref::<StringArray>()
            .ok_or_else(|| anyhow!("`pool_tag` is not a String array"))?;
        let worker_ids = col(batch, "worker_id")?
            .as_any()
            .downcast_ref::<UInt16Array>()
            .ok_or_else(|| anyhow!("`worker_id` is not a UInt16 array"))?;
        let iteration_ids = col(batch, "iter_id")?;
        let groups = groups_list(batch)?;
        let offsets = groups.value_offsets();
        let workload_columns = WorkloadGroupColumns::new(groups_struct(groups)?)?;
        let mut iteration_keys = Vec::with_capacity(batch.num_rows());
        for row_index in 0..batch.num_rows() {
            let iteration_id = exact_count(value_f64(iteration_ids, row_index)?, "iter_id")?;
            let pool_tag = pool_tags.value(row_index);
            let pool_index = match index_by_pool_tag.get(pool_tag) {
                Some(index) => *index,
                None => {
                    let index = pool_tag_by_index.len() as u16;
                    pool_tag_by_index.push(pool_tag.to_owned());
                    index_by_pool_tag.insert(pool_tag.to_owned(), index);
                    index
                }
            };
            let iteration_key = (pool_index, worker_ids.value(row_index), iteration_id);
            iteration_keys.push(iteration_key);
            *prefill_by_iteration.entry(iteration_key).or_default() |= workload_columns
                .range_carries_prefill(
                    (offsets[row_index] as usize)..(offsets[row_index + 1] as usize),
                );
        }
        iteration_key_by_row.push(iteration_keys);
    }

    // Each stratum's size per worker, so each worker's sampling rate is sized from
    // its own strata rather than from whichever worker ran longest.
    let mut decode_iterations_by_worker: HashMap<(u16, u16), u64> = HashMap::new();
    let mut prefill_iterations_by_worker: HashMap<(u16, u16), u64> = HashMap::new();
    for ((pool_index, worker_id, _iteration_id), prefill) in &prefill_by_iteration {
        let stratum = if *prefill {
            &mut prefill_iterations_by_worker
        } else {
            &mut decode_iterations_by_worker
        };
        *stratum.entry((*pool_index, *worker_id)).or_default() += logged_every;
    }
    // Keep a prefill iteration when its hash falls under this cutoff.
    let prefill_cutoff_by_worker: HashMap<(u16, u16), u64> = prefill_iterations_by_worker
        .iter()
        .map(|(worker_key, prefill_iterations)| {
            // Sized from the logged iterations, which are what the hash draws from.
            let keep = target_sampled_prefill_iterations.max(1) as f64
                / (*prefill_iterations / logged_every).max(1) as f64;
            let cutoff = if keep >= 1.0 {
                u64::MAX
            } else {
                (keep * u64::MAX as f64) as u64
            };
            (*worker_key, cutoff)
        })
        .collect();
    let stride_by_worker: HashMap<(u16, u16), u64> = decode_iterations_by_worker
        .iter()
        .map(|(worker_key, decode_iterations)| {
            let stride = (decode_iterations / target_sampled_decode_iterations.max(1)).max(1);
            (
                *worker_key,
                stride.div_ceil(logged_every).max(1) * logged_every,
            )
        })
        .collect();

    let mut iterations_by_worker: HashMap<(u16, u16), u64> = HashMap::new();
    let mut sampled_decode_by_worker: HashMap<(u16, u16), u64> = HashMap::new();
    let mut sampled_prefill_by_worker: HashMap<(u16, u16), u64> = HashMap::new();
    prefill_by_iteration.retain(|(pool_index, worker_id, iteration_id), prefill| {
        let worker_key = (*pool_index, *worker_id);
        *iterations_by_worker.entry(worker_key).or_default() += logged_every;
        let (sampled, sampled_by_worker) = if *prefill {
            let cutoff = prefill_cutoff_by_worker
                .get(&worker_key)
                .copied()
                .unwrap_or(u64::MAX);
            (
                cutoff == u64::MAX || splitmix64(*iteration_id) <= cutoff,
                &mut sampled_prefill_by_worker,
            )
        } else {
            let stride = stride_by_worker.get(&worker_key).copied().unwrap_or(1);
            (*iteration_id % stride == 0, &mut sampled_decode_by_worker)
        };
        if sampled {
            *sampled_by_worker.entry(worker_key).or_default() += 1;
        }
        sampled
    });
    let mut totals_by_iteration: HashMap<(u16, u16, u64), WorkloadTotals> =
        HashMap::with_capacity(prefill_by_iteration.len());
    for (batch, iteration_keys) in batches.iter().zip(&iteration_key_by_row) {
        let groups = groups_list(batch)?;
        let offsets = groups.value_offsets();
        let workload_columns = WorkloadGroupColumns::new(groups_struct(groups)?)?;
        for (row_index, iteration_key) in iteration_keys.iter().enumerate() {
            if prefill_by_iteration.contains_key(iteration_key) {
                workload_columns.add_range(
                    (offsets[row_index] as usize)..(offsets[row_index + 1] as usize),
                    totals_by_iteration.entry(*iteration_key).or_default(),
                )?;
            }
        }
    }

    let mut occurrence_by_shape: HashMap<((u16, u16), WorkloadShape), u64> = HashMap::new();
    let mut prefill_shapes: HashSet<((u16, u16), WorkloadShape)> = HashSet::new();
    for (iteration_key, totals) in totals_by_iteration {
        let worker_key = (iteration_key.0, iteration_key.1);
        let shape = WorkloadShape::from_totals(totals)?;
        if prefill_by_iteration[&iteration_key] {
            prefill_shapes.insert((worker_key, shape.clone()));
        }
        *occurrence_by_shape.entry((worker_key, shape)).or_default() += 1;
    }

    let mut shapes_by_worker: HashMap<(u16, u16), Vec<WeightedWorkload>> = HashMap::new();
    let mut prefill_flags_by_worker: HashMap<(u16, u16), Vec<bool>> = HashMap::new();
    for ((worker_key, shape), occurrences) in occurrence_by_shape {
        let prefill = prefill_shapes.contains(&(worker_key, shape.clone()));
        prefill_flags_by_worker
            .entry(worker_key)
            .or_default()
            .push(prefill);
        shapes_by_worker
            .entry(worker_key)
            .or_default()
            .push(WeightedWorkload {
                totals: shape.totals(),
                occurrences,
            });
    }
    let mut samples_by_worker = HashMap::new();
    for (worker_key, mut shapes) in shapes_by_worker {
        let mut prefill_flags = prefill_flags_by_worker
            .remove(&worker_key)
            .unwrap_or_default();
        sort_shapes_with_flags(&mut shapes, &mut prefill_flags);
        let decode_iterations = decode_iterations_by_worker
            .get(&worker_key)
            .copied()
            .unwrap_or(0);
        let sampled_decode = sampled_decode_by_worker
            .get(&worker_key)
            .copied()
            .unwrap_or(0);
        reweight_stratum(
            &mut shapes,
            &prefill_flags,
            false,
            decode_iterations,
            sampled_decode,
        );
        let prefill_iterations = prefill_iterations_by_worker
            .get(&worker_key)
            .copied()
            .unwrap_or(0);
        let sampled_prefill_iterations = sampled_prefill_by_worker
            .get(&worker_key)
            .copied()
            .unwrap_or(0);
        reweight_stratum(
            &mut shapes,
            &prefill_flags,
            true,
            prefill_iterations,
            sampled_prefill_iterations,
        );
        let iterations = iterations_by_worker
            .get(&worker_key)
            .copied()
            .unwrap_or_default();
        let labeled_iterations = shapes.len() as u64;
        let decode_stride = stride_by_worker.get(&worker_key).copied().unwrap_or(1);
        let (pool_index, worker_id) = worker_key;
        samples_by_worker.insert(
            (pool_tag_by_index[pool_index as usize].clone(), worker_id),
            WorkerShapeSample {
                shapes,
                iterations,
                labeled_iterations,
                decode_stride,
                prefill_iterations,
                sampled_prefill_iterations,
            },
        );
    }
    Ok(samples_by_worker)
}

/// Sort shapes into the stable order the labeler request uses, carrying each
/// shape's prefill flag along so the two stay index-aligned.
fn sort_shapes_with_flags(shapes: &mut [WeightedWorkload], prefill_flags: &mut [bool]) {
    let mut order: Vec<usize> = (0..shapes.len()).collect();
    let scalar_key = |totals: &WorkloadTotals| {
        (
            totals.matmul_tokens as u64,
            totals.prefill_tokens as u64,
            totals.decode_passes as u64,
            totals.decode_kv as u64,
            totals.prefill_pairs as u64,
            totals.prefill_cached as u64,
            totals.prefill_requests as u64,
            totals.prefill_stateful_requests as u64,
        )
    };
    order.sort_by(|&left, &right| {
        let left = &shapes[left].totals;
        let right = &shapes[right].totals;
        let geometry_key = |geometry: &'_ BTreeMap<String, f64>| {
            geometry
                .iter()
                .map(|(key, count)| (key.clone(), count.to_bits()))
                .collect::<Vec<_>>()
        };
        let request_key = |geometry: &RequestCounts| {
            let mut key: Vec<(String, u64)> = geometry
                .iter()
                .map(|(request, count)| (request.to_string(), count.to_bits()))
                .collect();
            key.sort();
            key
        };
        scalar_key(left)
            .cmp(&scalar_key(right))
            .then_with(|| {
                geometry_key(&left.speculative_geometry)
                    .cmp(&geometry_key(&right.speculative_geometry))
            })
            .then_with(|| {
                request_key(&left.request_geometry).cmp(&request_key(&right.request_geometry))
            })
    });
    let sorted_shapes: Vec<WeightedWorkload> =
        order.iter().map(|&index| shapes[index].clone()).collect();
    let sorted_flags: Vec<bool> = order.iter().map(|&index| prefill_flags[index]).collect();
    shapes.clone_from_slice(&sorted_shapes);
    prefill_flags.copy_from_slice(&sorted_flags);
}

/// Scale the sampled decode shapes up to the whole decode stratum, in integers.
///
/// Each kept decode iteration stands for `decode_iterations / sampled_decode` of
/// them. Largest-remainder distribution over the (already sorted, so deterministic)
/// shape list makes the weights sum to `decode_iterations` exactly, which is what
/// lets the caller treat the returned weights as the run's true iteration counts.
/// Scale one stratum's sampled occurrences (`prefill_flags[i] == prefill`) up to
/// its exact iteration count, in integers.
fn reweight_stratum(
    shapes: &mut [WeightedWorkload],
    prefill_flags: &[bool],
    prefill: bool,
    stratum_iterations: u64,
    sampled_iterations: u64,
) {
    if sampled_iterations == 0 || stratum_iterations == sampled_iterations {
        return;
    }
    let stratum_indices: Vec<usize> = (0..shapes.len())
        .filter(|&index| prefill_flags[index] == prefill)
        .collect();
    let mut assigned = 0u64;
    let mut remainders: Vec<(u64, usize)> = Vec::with_capacity(stratum_indices.len());
    for &index in &stratum_indices {
        let numerator = shapes[index].occurrences * stratum_iterations;
        let weight = numerator / sampled_iterations;
        remainders.push((numerator % sampled_iterations, index));
        shapes[index].occurrences = weight;
        assigned += weight;
    }
    // Hand the shortfall to the largest fractional parts; ties break on shape order.
    remainders.sort_by(|left, right| right.0.cmp(&left.0).then(left.1.cmp(&right.1)));
    for (_, index) in remainders
        .iter()
        .take((stratum_iterations - assigned) as usize)
    {
        shapes[*index].occurrences += 1;
    }
}

/// A fixed 64-bit mix of `iter_id` (SplitMix64's finalizer): uniform, and with no
/// period an iteration schedule can line up with.
fn splitmix64(value: u64) -> u64 {
    let mut z = value.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Typed, once-per-record-batch view of the fields needed by `model.work`.
/// Keeping range accumulation here makes the run aggregate and exact-iteration
/// paths share one workload formula without paying Arrow downcasts per row.
struct WorkloadGroupColumns<'a> {
    batch_tokens: Vec<f64>,
    prefill_tokens: Vec<f64>,
    decode_requests: Vec<f64>,
    decode_kv: Vec<f64>,
    prefill_prefix_lists: &'a ListArray,
    prefill_append_lists: &'a ListArray,
    speculative_geometry: Option<&'a StringArray>,
    decode_kv_lens: Option<&'a ListArray>,
}

impl<'a> WorkloadGroupColumns<'a> {
    fn new(groups: &'a StructArray) -> Result<Self> {
        Ok(Self {
            batch_tokens: column_f64(field(groups, "batch_tokens")?)?,
            prefill_tokens: column_f64(field(groups, "prefill_tokens")?)?,
            decode_requests: column_f64(field(groups, "decode_request_count")?)?,
            decode_kv: column_f64(field(groups, "decode_kv_total")?)?,
            prefill_prefix_lists: list_field(groups, "prefill_prefix_lens")?,
            prefill_append_lists: list_field(groups, "prefill_append_lens")?,
            speculative_geometry: groups
                .column_by_name("speculative_geometry")
                .map(|column| {
                    column
                        .as_any()
                        .downcast_ref::<StringArray>()
                        .ok_or_else(|| anyhow!("speculative_geometry must be Utf8"))
                })
                .transpose()?,
            // Optional: older logs and models that do not opt in lack it or leave it null.
            decode_kv_lens: groups
                .column_by_name("decode_kv_lens")
                .map(|column| {
                    column
                        .as_any()
                        .downcast_ref::<ListArray>()
                        .ok_or_else(|| anyhow!("decode_kv_lens must be a List"))
                })
                .transpose()?,
        })
    }

    /// Whether these groups ran any prefill: prefill tokens, or a chunk in the lists.
    fn range_carries_prefill(&self, mut elements: Range<usize>) -> bool {
        elements.any(|element| {
            let chunks = |lists: &ListArray| {
                if lists.is_null(element) {
                    0
                } else {
                    lists.value_length(element)
                }
            };
            self.prefill_tokens[element] > 0.0
                || chunks(self.prefill_prefix_lists).min(chunks(self.prefill_append_lists)) > 0
        })
    }

    fn add_range(&self, elements: Range<usize>, totals: &mut WorkloadTotals) -> Result<()> {
        for element in elements {
            if let Some(geometry) = self.speculative_geometry {
                if !geometry.is_null(element) {
                    *totals
                        .speculative_geometry
                        .entry(geometry.value(element).to_owned())
                        .or_default() += 1.0;
                }
            }
            totals.matmul_tokens += self.batch_tokens[element];
            totals.prefill_tokens += self.prefill_tokens[element];
            totals.decode_passes += self.decode_requests[element];
            totals.decode_kv += self.decode_kv[element];
            let request_geometry = self.decode_kv_lens.filter(|lists| !lists.is_null(element));
            if let Some(lists) = request_geometry {
                let kv_lens = lists.value(element);
                let kv_lens = u32_values(&kv_lens, "decode_kv_lens")?;
                if kv_lens.len() as f64 != self.decode_requests[element] {
                    return Err(anyhow!(
                        "decode_kv_lens has {} entries but decode_request_count is {}",
                        kv_lens.len(),
                        self.decode_requests[element]
                    ));
                }
                for kv_len in kv_lens.values() {
                    *totals
                        .request_geometry
                        .entry(RequestGeometry::Decode { kv_len: *kv_len })
                        .or_default() += 1.0;
                }
            }
            if self.prefill_prefix_lists.is_null(element)
                || self.prefill_append_lists.is_null(element)
            {
                continue;
            }
            let prefix_values = self.prefill_prefix_lists.value(element);
            let append_values = self.prefill_append_lists.value(element);
            let prefix_values = u32_values(&prefix_values, "prefill_prefix_lens")?;
            let append_values = u32_values(&append_values, "prefill_append_lens")?;
            for index in 0..prefix_values.len().min(append_values.len()) {
                let prefix_length = prefix_values.value(index);
                let append_length = append_values.value(index);
                if request_geometry.is_some() {
                    *totals
                        .request_geometry
                        .entry(RequestGeometry::Prefill {
                            prefix: prefix_length,
                            append: append_length,
                        })
                        .or_default() += 1.0;
                }
                add_prefill_request(totals, prefix_length as f64, append_length as f64);
            }
        }
        Ok(())
    }
}

fn add_prefill_request(totals: &mut WorkloadTotals, prefix_length: f64, append_length: f64) {
    totals.prefill_pairs +=
        append_length * prefix_length + append_length * (append_length + 1.0) / 2.0;
    totals.prefill_cached += prefix_length;
    totals.prefill_requests += 1.0;
    if prefix_length > 0.0 {
        totals.prefill_stateful_requests += 1.0;
    }
}

/// A scalar struct field of the flattened `groups` child by name.
fn field<'a>(gs: &'a StructArray, name: &str) -> Result<&'a arrow_array::ArrayRef> {
    gs.column_by_name(name)
        .ok_or_else(|| anyhow!("`groups` struct missing field `{name}`"))
}

/// The `groups` column of a batch as a `ListArray`.
fn groups_list(batch: &arrow_array::RecordBatch) -> Result<&ListArray> {
    col(batch, "groups")?
        .as_any()
        .downcast_ref::<ListArray>()
        .ok_or_else(|| anyhow!("`groups` is not a List array"))
}

/// The flattened struct child of a `groups` list — one entry per (row, group).
/// Summing/looping over it equals the per-row per-group nesting but pays each column
/// downcast once, not once per element. Null list rows contribute no child entries,
/// so the flattened sum matches the old per-row loop that skipped null `groups`.
fn groups_struct(list: &ListArray) -> Result<&StructArray> {
    list.values()
        .as_any()
        .downcast_ref::<StructArray>()
        .ok_or_else(|| anyhow!("`groups` elements are not Structs"))
}

/// Sum a scalar struct field over a whole batch's flattened `groups` child in one
/// typed pass. Fields are `not null`, so the plain sum matches the old accumulate.
fn sum_field(gs: &StructArray, field: &str) -> Result<f64> {
    let arr = gs
        .column_by_name(field)
        .ok_or_else(|| anyhow!("`groups` struct missing field `{field}`"))?;
    Ok(column_f64(arr)?.iter().sum())
}

/// Read a single-row `COUNT(*)` result as `usize`.
async fn count_rows(ctx: &SessionContext, sql: &str) -> Result<usize> {
    let batches = collect(ctx, sql).await?;
    match batches.first() {
        Some(b) if b.num_rows() > 0 => Ok(value_f64(col(b, "c")?, 0)? as usize),
        _ => Ok(0),
    }
}

/// Causal prefill attention work for one iteration's groups: over each group's
/// parallel `(prefill_prefix_lens, prefill_append_lens)` chunk lists, accumulate
/// `a·prefix + a(a+1)/2`.
fn causal_work(gs: &StructArray) -> Result<f64> {
    let prefix = list_field(gs, "prefill_prefix_lens")?;
    let append = list_field(gs, "prefill_append_lens")?;
    let mut work = 0.0;
    for gi in 0..gs.len() {
        if prefix.is_null(gi) || append.is_null(gi) {
            continue;
        }
        let pv = prefix.value(gi);
        let av = append.value(gi);
        let pv = u32_values(&pv, "prefill_prefix_lens")?;
        let av = u32_values(&av, "prefill_append_lens")?;
        for k in 0..pv.len().min(av.len()) {
            let prefix_len = pv.value(k) as f64;
            let a = av.value(k) as f64;
            work += a * prefix_len + a * (a + 1.0) / 2.0;
        }
    }
    Ok(work)
}

fn list_field<'a>(gs: &'a StructArray, field: &str) -> Result<&'a ListArray> {
    gs.column_by_name(field)
        .ok_or_else(|| anyhow!("`groups` struct missing list field `{field}`"))?
        .as_any()
        .downcast_ref::<ListArray>()
        .ok_or_else(|| anyhow!("`{field}` is not a List array"))
}

fn u32_values<'a>(arr: &'a arrow_array::ArrayRef, field: &str) -> Result<&'a UInt32Array> {
    arr.as_any()
        .downcast_ref::<UInt32Array>()
        .ok_or_else(|| anyhow!("`{field}` items are not UInt32"))
}

#[derive(Clone, Copy, Debug, Default)]
struct ReprocessedPrefillWorkInput {
    output_tokens_before: f64,
    prefix_cache_hit_tokens: f64,
    prefill_tokens_processed: f64,
    completed: bool,
}

#[derive(Clone, Debug, Default)]
struct RequestSloWorkInput {
    completed: bool,
    fresh_prompt_tokens: f64,
    declared_prefix_tokens: f64,
    prefix_cache_hit_tokens: Option<f64>,
    prefill_tokens_processed: f64,
    num_output_tokens: f64,
    reprocessed_prefills: Vec<ReprocessedPrefillWorkInput>,
}

impl Expected {
    fn add_request(&mut self, mode: WorkloadMode, num_layers: usize, input: RequestSloWorkInput) {
        self.requests += 1;
        if !input.completed {
            self.incomplete_requests += 1;
        }
        if contributes_boundary_allowance(input.completed, input.num_output_tokens) {
            self.boundary_decode_requests += 1;
        }

        if input
            .prefix_cache_hit_tokens
            .is_some_and(|hit_tokens| hit_tokens > input.declared_prefix_tokens)
        {
            self.prefix_hit_bound_violations += 1;
        }

        let context_ready = input.num_output_tokens > 0.0;
        let prefix_cache_hit_tokens = input.prefix_cache_hit_tokens.unwrap_or(0.0);
        let logical_context_tokens = prefix_cache_hit_tokens + input.prefill_tokens_processed;
        if context_ready {
            self.context_ready_requests += 1;
            if input.prefix_cache_hit_tokens.is_none() {
                self.missing_prefix_resolution_requests += 1;
            }
            let requested_context_tokens = input.fresh_prompt_tokens + input.declared_prefix_tokens;
            self.prefix_token_balance_actual += logical_context_tokens;
            self.prefix_token_balance_expected += requested_context_tokens;
            if logical_context_tokens != requested_context_tokens {
                self.prefix_token_balance_violations += 1;
            }
        }

        let layer_multiplier = mode.layer_multiplier(num_layers);
        let ffn_multiplier = mode.ffn_multiplier(num_layers);
        let completed_reprocessed = input
            .reprocessed_prefills
            .iter()
            .filter(|episode| episode.completed)
            .count() as f64;
        let decode_forward_passes =
            (input.num_output_tokens - 1.0 - completed_reprocessed).max(0.0);
        let reprocessed_prefill_tokens: f64 = input
            .reprocessed_prefills
            .iter()
            .map(|episode| episode.prefill_tokens_processed)
            .sum();
        self.reprocessed_prefill_episodes += input.reprocessed_prefills.len();
        self.max_context_len = self
            .max_context_len
            .max(logical_context_tokens + input.num_output_tokens);
        self.prefill_tokens +=
            (input.prefill_tokens_processed + reprocessed_prefill_tokens) * layer_multiplier;
        self.decode_passes += decode_forward_passes * layer_multiplier;
        self.batch_tokens +=
            (input.prefill_tokens_processed + reprocessed_prefill_tokens + decode_forward_passes)
                * ffn_multiplier;
        let base_decode_passes = (input.num_output_tokens - 1.0).max(0.0);
        let mut decode_kv = base_decode_passes * logical_context_tokens
            + base_decode_passes * (base_decode_passes - 1.0) / 2.0;
        for episode in &input.reprocessed_prefills {
            if episode.completed {
                decode_kv -= (logical_context_tokens + episode.output_tokens_before - 1.0).max(0.0);
            }
        }
        self.decode_kv += decode_kv * layer_multiplier;
        self.causal += (input.prefill_tokens_processed * prefix_cache_hit_tokens
            + triangular(input.prefill_tokens_processed))
            * layer_multiplier;

        self.saved_causal += triangular(prefix_cache_hit_tokens) * layer_multiplier;
        let cold_equivalent_context_tokens = if context_ready {
            input.fresh_prompt_tokens + input.declared_prefix_tokens
        } else {
            logical_context_tokens
        };
        self.cold_causal += triangular(cold_equivalent_context_tokens) * layer_multiplier;

        for episode in &input.reprocessed_prefills {
            let episode_context =
                episode.prefix_cache_hit_tokens + episode.prefill_tokens_processed;
            let expected_context = logical_context_tokens + episode.output_tokens_before;
            if episode.completed && episode_context != expected_context {
                self.reprocessed_token_balance_violations += 1;
            }
            self.causal += (episode.prefill_tokens_processed * episode.prefix_cache_hit_tokens
                + triangular(episode.prefill_tokens_processed))
                * layer_multiplier;
            self.saved_causal += triangular(episode.prefix_cache_hit_tokens) * layer_multiplier;
            self.cold_causal += triangular(if episode.completed {
                expected_context
            } else {
                episode_context
            }) * layer_multiplier;
        }
    }
}

fn triangular(tokens: f64) -> f64 {
    tokens * (tokens + 1.0) / 2.0
}

/// Per-request expected work from immutable request facts plus runtime observations.
async fn collect_expected(
    ctx: &SessionContext,
    mode: WorkloadMode,
    num_layers: usize,
) -> Result<Expected> {
    let has_reprocessed =
        has_column(ctx, "slo", "reprocessed_prefill_output_tokens_before").await?;
    let select = if has_reprocessed {
        "SELECT completed, fresh_prompt_tokens, declared_prefix_tokens, \
         prefix_cache_hit_tokens, prefill_processed, num_output_tokens, \
         reprocessed_prefill_output_tokens_before, \
         reprocessed_prefill_prefix_hit_tokens, \
         reprocessed_prefill_processed_tokens, \
         reprocessed_prefill_completed FROM slo"
    } else {
        "SELECT completed, fresh_prompt_tokens, declared_prefix_tokens, \
         prefix_cache_hit_tokens, prefill_processed, num_output_tokens FROM slo"
    };
    let batches = collect(ctx, select).await?;
    let mut expected = Expected::default();
    for batch in &batches {
        let completed = col(batch, "completed")?
            .as_any()
            .downcast_ref::<BooleanArray>()
            .ok_or_else(|| anyhow!("`completed` is not a Boolean array"))?;
        let fresh_prompt_tokens =
            u32_values(col(batch, "fresh_prompt_tokens")?, "fresh_prompt_tokens")?;
        let declared_prefix_tokens = u32_values(
            col(batch, "declared_prefix_tokens")?,
            "declared_prefix_tokens",
        )?;
        let prefix_cache_hit_tokens = u32_values(
            col(batch, "prefix_cache_hit_tokens")?,
            "prefix_cache_hit_tokens",
        )?;
        let prefill_tokens_processed = col(batch, "prefill_processed")?;
        let num_output_tokens = col(batch, "num_output_tokens")?;
        for row in 0..batch.num_rows() {
            let reprocessed_prefills = if has_reprocessed {
                reprocessed_prefills_at(batch, row)?
            } else {
                Vec::new()
            };
            expected.add_request(
                mode,
                num_layers,
                RequestSloWorkInput {
                    completed: completed.value(row),
                    fresh_prompt_tokens: fresh_prompt_tokens.value(row) as f64,
                    declared_prefix_tokens: declared_prefix_tokens.value(row) as f64,
                    prefix_cache_hit_tokens: (!prefix_cache_hit_tokens.is_null(row))
                        .then(|| prefix_cache_hit_tokens.value(row) as f64),
                    prefill_tokens_processed: value_f64(prefill_tokens_processed, row)?,
                    num_output_tokens: value_f64(num_output_tokens, row)?,
                    reprocessed_prefills,
                },
            );
        }
    }
    Ok(expected)
}

async fn has_column(ctx: &SessionContext, table: &str, column: &str) -> Result<bool> {
    let data_frame = ctx.table(table).await?;
    Ok(data_frame.schema().field_with_name(None, column).is_ok())
}

fn reprocessed_prefills_at(
    batch: &arrow_array::RecordBatch,
    row: usize,
) -> Result<Vec<ReprocessedPrefillWorkInput>> {
    let output = col(batch, "reprocessed_prefill_output_tokens_before")?
        .as_any()
        .downcast_ref::<ListArray>()
        .ok_or_else(|| anyhow!("reprocessed output tokens are not a List array"))?;
    let hit = col(batch, "reprocessed_prefill_prefix_hit_tokens")?
        .as_any()
        .downcast_ref::<ListArray>()
        .ok_or_else(|| anyhow!("reprocessed prefix hits are not a List array"))?;
    let processed = col(batch, "reprocessed_prefill_processed_tokens")?
        .as_any()
        .downcast_ref::<ListArray>()
        .ok_or_else(|| anyhow!("reprocessed tokens are not a List array"))?;
    let completed = col(batch, "reprocessed_prefill_completed")?
        .as_any()
        .downcast_ref::<ListArray>()
        .ok_or_else(|| anyhow!("reprocessed completion is not a List array"))?;
    let output_values = output.value(row);
    let hit_values = hit.value(row);
    let processed_values = processed.value(row);
    let completed_values = completed.value(row);
    let output_values = u32_values(&output_values, "reprocessed output tokens")?;
    let hit_values = u32_values(&hit_values, "reprocessed prefix hits")?;
    let processed_values = u32_values(&processed_values, "reprocessed tokens")?;
    let completed_values = completed_values
        .as_any()
        .downcast_ref::<BooleanArray>()
        .ok_or_else(|| anyhow!("reprocessed completion items are not Boolean"))?;
    ensure!(
        output_values.len() == hit_values.len()
            && output_values.len() == processed_values.len()
            && output_values.len() == completed_values.len(),
        "request_slo row {row} has unequal reprocessed-prefill episode columns"
    );
    Ok((0..output_values.len())
        .map(|index| ReprocessedPrefillWorkInput {
            output_tokens_before: output_values.value(index) as f64,
            prefix_cache_hit_tokens: hit_values.value(index) as f64,
            prefill_tokens_processed: processed_values.value(index) as f64,
            completed: completed_values.value(index),
        })
        .collect())
}

fn contributes_boundary_allowance(completed: bool, num_output_tokens: f64) -> bool {
    !completed && num_output_tokens > 0.0
}

fn definitions() -> Value {
    json!({
        "scope": "whole run — cost_log actuals vs request_slo per-request expected",
        "fresh": "request_slo.fresh_prompt_tokens (immutable new suffix)",
        "declared": "request_slo.declared_prefix_tokens (immutable reusable-prefix requirement)",
        "hit": "request_slo.prefix_cache_hit_tokens (nullable admission-time resident-prefix observation)",
        "p": "request_slo.prefill_processed (tokens actually computed by prefill)",
        "d": "request_slo.num_output_tokens (terminal decode length)",
        "rp": "request_slo reprocessed-prefill episode lists after decode retraction",
        "context": "hit + p = fresh + declared after prefill completes",
        "status": "OK |unexplained Δ%| <= tolerance_pct; WARN <= warn_pct; FAIL otherwise",
        "prefix_scope_note": "a request with d > 0 has completed prefill and must have a non-null hit observation plus exact hit+p=fresh+declared balance; never-admitted and sim-end prefill-only rows are partial observations and are excluded from that full-context equation",
        "boundary_allowance_note": "positive-only allowance for DurationReached pipeline tails: \
                                   an incomplete request that has emitted at least one output \
                                   token may have at most one additional decode token partially \
                                   through the layer/section pipeline; never-admitted and prefill-only \
                                   requests do not enlarge the allowance; negative deltas are never absorbed",
        "afd_note": "for deployment=afd, attention actuals are summed from pool_tag=attn, \
                     section=attn and multiplied by observed layer count; FFN actuals are \
                     summed from pool_tag=ffn section rows and expected as Σ[p+m]×(layers+3)",
        "causal_note": "cache-aware prefill work is p*hit+p(p+1)/2 and remains chunk-invariant; each reprocessed-prefill episode contributes the same form over its own hit/processed pair. Adding each saved hit triangle recovers the corresponding cold context.",
        "decode_kv_note": "the no-retraction baseline is m*(hit+p)+m(m-1)/2. A completed reprocessed-prefill produces one output itself, so its would-be decode KV read is subtracted using output_tokens_before.",
        "decode_boundary_note": "a positive Δ on decode_passes / decode_kv_sum can be the \
                                 sim-end truncation boundary: an in-flight request's final \
                                 decode iteration is counted in cost_log but its token \
                                 postdates the terminal request_slo snapshot; the positive \
                                 boundary allowance makes only that explained tail OK",
    })
}

fn unavailable(log_dir: &Path, reason: &str) -> Value {
    json!({
        "schema_version": SCHEMA_VERSION,
        "meta": {"log_dir": log_dir.display().to_string()},
        "available": false,
        "reason": reason,
        "definitions": definitions(),
    })
}

fn unavailable_payload(log_dir: &Path, reason: &str) -> Value {
    json!({
        "schema_version": SCHEMA_VERSION,
        "meta": {"log_dir": log_dir.display().to_string(), "available": false, "reason": reason},
        "checks": [],
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conservation_mode_follows_explicit_worker_not_model_name() {
        for arch in ["glm52_vllm_nvfp4_dsa_moe_speculative", "another_model"] {
            for worker in ["speculative", "chunked_prefill"] {
                let params = json!({"pools": {"main": {"groups": [{
                    "arch": {"type": arch}, "worker": {"type": worker}
                }]}}});
                assert_eq!(uses_speculative_worker(&params), worker == "speculative");
            }
        }
        assert!(!uses_speculative_worker(&json!({})));
        assert!(!uses_speculative_worker(
            &json!({"pools": {"main": {"groups": [{
                "arch": {"type": "glm52_vllm_nvfp4_dsa_moe_speculative"}
            }]}}})
        ));
    }

    #[test]
    fn reweighting_one_stratum_sums_to_its_count_and_leaves_the_other() {
        let shape = |occurrences| WeightedWorkload {
            totals: WorkloadTotals::default(),
            occurrences,
        };
        let mut shapes = vec![shape(2), shape(1), shape(5)];
        let prefill_flags = [true, true, false];
        // 3 of 10 prefill iterations kept; the decode shape keeps its weight.
        reweight_stratum(&mut shapes, &prefill_flags, true, 10, 3);
        let weights: Vec<u64> = shapes.iter().map(|shape| shape.occurrences).collect();
        assert_eq!(weights, vec![7, 3, 5]);
    }

    #[test]
    fn the_prefill_hash_keeps_about_its_share_without_a_phase() {
        // Catches a hash with a period: every 7th iteration is a prefill step
        // here, and a phase-locked draw would keep all or none of them.
        let cutoff = (0.1 * u64::MAX as f64) as u64;
        let kept = (0..700_000u64)
            .step_by(7)
            .filter(|iteration| splitmix64(*iteration) <= cutoff)
            .count();
        assert!((9_000..11_000).contains(&kept), "kept {kept} of 100000");
    }

    #[test]
    fn conservation_mode_scans_all_pools_and_groups() {
        let params = json!({"pools": {
            "first": {"groups": [{"worker": {"type": "chunked_prefill"}}]},
            "second": {"groups": [{}, {"worker": {"type": "speculative"}}]}
        }});
        assert!(uses_speculative_worker(&params));
    }

    #[tokio::test]
    async fn speculative_run_requires_observed_work() {
        let directory = tempfile::tempdir().unwrap();
        std::fs::create_dir(directory.path().join("raw")).unwrap();
        std::fs::write(
            directory.path().join("raw/params.json"),
            json!({
                "pools": {"main": {"groups": [{
                    "arch": {"type": "another_model"},
                    "worker": {"type": "speculative", "draft_tokens": 5}
                }]}}
            })
            .to_string(),
        )
        .unwrap();
        let (report, _) = run_workload(&SessionContext::new(), directory.path())
            .await
            .unwrap();
        assert_eq!(report["available"], false);
        assert!(report.to_string().contains("cost_log/ dir not found"));
    }

    #[test]
    fn boundary_allowance_excludes_pending_and_completed_requests() {
        assert!(!contributes_boundary_allowance(false, 0.0));
        assert!(contributes_boundary_allowance(false, 1.0));
        assert!(!contributes_boundary_allowance(true, 1.0));
    }

    #[test]
    fn boundary_allowance_uses_eligible_count_not_all_incomplete_requests() {
        let expected = Expected {
            requests: 4,
            incomplete_requests: 3,
            boundary_decode_requests: 1,
            ..Expected::default()
        };

        let checks = checks_for_mode(WorkloadMode::Iterwise, &Actual::default(), &expected);
        let decode = checks
            .iter()
            .find(|check| check["name"] == "decode_passes")
            .unwrap();
        let ffn = checks
            .iter()
            .find(|check| check["name"] == "ffn_token_pass")
            .unwrap();

        assert_eq!(decode["positive_boundary_allowance"], 1.0);
        assert_eq!(ffn["positive_boundary_allowance"], 1.0);
    }

    #[test]
    fn prefix_hit_conserves_tokens_and_attention_work() {
        let mut expected = Expected::default();
        expected.add_request(
            WorkloadMode::Iterwise,
            0,
            RequestSloWorkInput {
                completed: true,
                fresh_prompt_tokens: 32.0,
                declared_prefix_tokens: 64.0,
                prefix_cache_hit_tokens: Some(64.0),
                prefill_tokens_processed: 32.0,
                num_output_tokens: 4.0,
                reprocessed_prefills: Vec::new(),
            },
        );

        assert_eq!(expected.context_ready_requests, 1);
        assert_eq!(expected.prefix_token_balance_actual, 96.0);
        assert_eq!(expected.prefix_token_balance_expected, 96.0);
        assert_eq!(expected.missing_prefix_resolution_requests, 0);
        assert_eq!(expected.prefix_hit_bound_violations, 0);
        assert_eq!(expected.prefix_token_balance_violations, 0);
        assert_eq!(expected.prefill_tokens, 32.0);
        assert_eq!(expected.decode_passes, 3.0);
        assert_eq!(expected.batch_tokens, 35.0);
        assert_eq!(expected.causal, 2_576.0);
        assert_eq!(expected.saved_causal, 2_080.0);
        assert_eq!(expected.cold_causal, 4_656.0);
        assert_eq!(
            expected.causal + expected.saved_causal,
            expected.cold_causal
        );

        assert_eq!(expected.decode_kv, 291.0);

        let actual = Actual {
            prefill_tokens: 32.0,
            decode_passes: 3.0,
            attn_batch_tokens: 35.0,
            batch_tokens: 35.0,
            decode_kv: 291.0,
            causal: 2_576.0,
            ..Actual::default()
        };
        let checks = checks_for_mode(WorkloadMode::Iterwise, &actual, &expected);
        assert_eq!(checks.len(), 12);
        assert!(checks.iter().all(|check| check["status"] == "OK"));
    }

    #[test]
    fn pp_expects_every_stage_to_log_each_prefill_once() {
        let params = json!({"deployment": "pp", "pools": {"stage": {"groups": [{
            "arch": {"type": "glm52_vllm_nvfp4_pp_dsa_moe", "pp_size": 4}
        }]}}});
        let mode = WorkloadMode::from_run(Some("pp"), Some(&params)).unwrap();
        assert_eq!(mode, WorkloadMode::Pp { stages: 4 });
        assert!(WorkloadMode::from_run(Some("pp"), Some(&json!({}))).is_err());

        let mut expected = Expected::default();
        expected.add_request(
            mode,
            0,
            RequestSloWorkInput {
                completed: true,
                fresh_prompt_tokens: 100.0,
                declared_prefix_tokens: 0.0,
                prefix_cache_hit_tokens: Some(0.0),
                prefill_tokens_processed: 100.0,
                num_output_tokens: 1.0,
                reprocessed_prefills: Vec::new(),
            },
        );
        // Four stages each log the 100-token prompt, split into two chunks.
        let stage_causal = (60.0 * 61.0 / 2.0) + (40.0 * 60.0 + 40.0 * 41.0 / 2.0);
        let actual = Actual {
            prefill_tokens: 400.0,
            attn_batch_tokens: 400.0,
            batch_tokens: 400.0,
            causal: 4.0 * stage_causal,
            ..Actual::default()
        };
        let checks = checks_for_mode(mode, &actual, &expected);
        assert!(checks.iter().all(|check| check["status"] == "OK"));

        // A stage that skipped one chunk is caught.
        let short = Actual {
            prefill_tokens: 360.0,
            batch_tokens: 360.0,
            ..actual
        };
        let checks = checks_for_mode(mode, &short, &expected);
        let prefill = checks
            .iter()
            .find(|check| check["name"] == "prefill_tokens")
            .unwrap();
        assert_ne!(prefill["status"], "OK");
    }

    #[test]
    fn prefix_contract_violations_are_counted_per_request() {
        let mut expected = Expected::default();
        expected.add_request(
            WorkloadMode::Iterwise,
            0,
            RequestSloWorkInput {
                completed: true,
                fresh_prompt_tokens: 32.0,
                declared_prefix_tokens: 64.0,
                prefix_cache_hit_tokens: Some(65.0),
                prefill_tokens_processed: 32.0,
                num_output_tokens: 1.0,
                reprocessed_prefills: Vec::new(),
            },
        );
        expected.add_request(
            WorkloadMode::Iterwise,
            0,
            RequestSloWorkInput {
                completed: true,
                fresh_prompt_tokens: 16.0,
                declared_prefix_tokens: 0.0,
                prefix_cache_hit_tokens: None,
                prefill_tokens_processed: 16.0,
                num_output_tokens: 1.0,
                reprocessed_prefills: Vec::new(),
            },
        );

        assert_eq!(expected.context_ready_requests, 2);
        assert_eq!(expected.prefix_hit_bound_violations, 1);
        assert_eq!(expected.missing_prefix_resolution_requests, 1);
        assert_eq!(expected.prefix_token_balance_violations, 1);
    }

    #[test]
    fn reprocessed_prefill_replaces_one_decode_pass_and_conserves_extra_work() {
        let mut expected = Expected::default();
        expected.add_request(
            WorkloadMode::Iterwise,
            0,
            RequestSloWorkInput {
                completed: true,
                fresh_prompt_tokens: 10.0,
                declared_prefix_tokens: 0.0,
                prefix_cache_hit_tokens: Some(0.0),
                prefill_tokens_processed: 10.0,
                num_output_tokens: 5.0,
                reprocessed_prefills: vec![ReprocessedPrefillWorkInput {
                    output_tokens_before: 2.0,
                    prefix_cache_hit_tokens: 0.0,
                    prefill_tokens_processed: 12.0,
                    completed: true,
                }],
            },
        );

        assert_eq!(expected.reprocessed_prefill_episodes, 1);
        assert_eq!(expected.reprocessed_token_balance_violations, 0);
        assert_eq!(expected.prefill_tokens, 22.0);
        assert_eq!(expected.decode_passes, 3.0);
        assert_eq!(expected.batch_tokens, 25.0);
        assert_eq!(expected.causal, 133.0);
        assert_eq!(expected.decode_kv, 35.0);
    }

    #[test]
    fn prefill_only_partial_request_does_not_claim_full_context_balance() {
        let mut expected = Expected::default();
        expected.add_request(
            WorkloadMode::Iterwise,
            0,
            RequestSloWorkInput {
                completed: false,
                fresh_prompt_tokens: 32.0,
                declared_prefix_tokens: 64.0,
                prefix_cache_hit_tokens: Some(64.0),
                prefill_tokens_processed: 8.0,
                num_output_tokens: 0.0,
                reprocessed_prefills: Vec::new(),
            },
        );

        assert_eq!(expected.requests, 1);
        assert_eq!(expected.incomplete_requests, 1);
        assert_eq!(expected.context_ready_requests, 0);
        assert_eq!(expected.missing_prefix_resolution_requests, 0);
        assert_eq!(expected.prefix_token_balance_actual, 0.0);
        assert_eq!(expected.prefix_token_balance_expected, 0.0);
        assert_eq!(expected.prefix_token_balance_violations, 0);
        assert_eq!(expected.prefill_tokens, 8.0);
        assert_eq!(expected.causal, 548.0);
        assert_eq!(expected.saved_causal, 2_080.0);
        assert_eq!(expected.cold_causal, 2_628.0);
        assert_eq!(
            expected.causal + expected.saved_causal,
            expected.cold_causal
        );

        let actual = Actual {
            prefill_tokens: 8.0,
            attn_batch_tokens: 8.0,
            batch_tokens: 8.0,
            causal: 548.0,
            ..Actual::default()
        };
        let checks = checks_for_mode(WorkloadMode::Iterwise, &actual, &expected);
        assert!(checks.iter().all(|check| check["status"] == "OK"));
    }

    #[test]
    fn workload_replication_scales_additive_geometry_without_recomputing_it() {
        let mut totals = WorkloadTotals {
            matmul_tokens: 3.0,
            prefill_tokens: 2.0,
            decode_passes: 1.0,
            prefill_pairs: 7.0,
            prefill_cached: 4.0,
            decode_kv: 16.0,
            prefill_requests: 1.0,
            prefill_stateful_requests: 1.0,
            ..WorkloadTotals::default()
        };
        totals.scale(1_000.0);
        assert_eq!(totals.matmul_tokens, 3_000.0);
        assert_eq!(totals.prefill_pairs, 7_000.0);
        assert_eq!(totals.decode_kv, 16_000.0);
        assert_eq!(totals.prefill_stateful_requests, 1_000.0);
    }

    #[tokio::test]
    async fn logged_decode_kv_lens_carry_exact_request_geometry() {
        use std::sync::Arc;

        use arrow_schema::{DataType, Field, Schema};
        use datafusion::arrow::json::ReaderBuilder;

        let list_u32 = || DataType::List(Arc::new(Field::new("item", DataType::UInt32, false)));
        let groups = DataType::Struct(
            vec![
                Field::new("batch_tokens", DataType::UInt32, false),
                Field::new("prefill_tokens", DataType::UInt32, false),
                Field::new("decode_request_count", DataType::UInt32, false),
                Field::new("decode_kv_total", DataType::UInt32, false),
                Field::new("prefill_prefix_lens", list_u32(), false),
                Field::new("prefill_append_lens", list_u32(), false),
                Field::new("decode_kv_lens", list_u32(), true),
            ]
            .into(),
        );
        let schema = Schema::new(vec![
            Field::new("pool_tag", DataType::Utf8, false),
            Field::new("worker_id", DataType::UInt16, false),
            Field::new("iter_id", DataType::UInt64, false),
            Field::new(
                "groups",
                DataType::List(Arc::new(Field::new("item", groups, false))),
                false,
            ),
        ]);
        // Iteration 1 opts in (two decodes at 3000, one at 10, a 29-token chunk);
        // iteration 2 is an older-style row with the column null.
        let rows = [
            json!({"pool_tag":"main","worker_id":0,"iter_id":1,"groups":[{
                "batch_tokens":32,"prefill_tokens":29,"decode_request_count":3,
                "decode_kv_total":6010,"prefill_prefix_lens":[2019],"prefill_append_lens":[29],
                "decode_kv_lens":[3000,10,3000]}]}),
            json!({"pool_tag":"main","worker_id":0,"iter_id":2,"groups":[{
                "batch_tokens":1,"prefill_tokens":0,"decode_request_count":1,
                "decode_kv_total":50,"prefill_prefix_lens":[],"prefill_append_lens":[],
                "decode_kv_lens":null}]}),
        ];
        let encoded = rows
            .iter()
            .map(Value::to_string)
            .collect::<Vec<_>>()
            .join("\n");
        let batch = ReaderBuilder::new(Arc::new(schema))
            .build(encoded.as_bytes())
            .unwrap()
            .next()
            .unwrap()
            .unwrap();
        let ctx = SessionContext::new();
        ctx.register_batch("cost_log", batch).unwrap();

        let exact = collect_iteration_workload(&ctx, "main", 0, 1)
            .await
            .unwrap();
        assert_eq!(exact.decode_kv, 6010.0);
        assert_eq!(exact.prefill_pairs, 29.0 * 2019.0 + 29.0 * 30.0 / 2.0);
        assert_eq!(
            exact.request_geometry,
            RequestCounts::from_iter([
                (RequestGeometry::Decode { kv_len: 10 }, 1.0),
                (RequestGeometry::Decode { kv_len: 3000 }, 2.0),
                (
                    RequestGeometry::Prefill {
                        prefix: 2019,
                        append: 29,
                    },
                    1.0,
                ),
            ])
        );
        let legacy = collect_iteration_workload(&ctx, "main", 0, 2)
            .await
            .unwrap();
        assert!(legacy.request_geometry.is_empty());
        assert_eq!(legacy.decode_kv, 50.0);

        let mut rollup = exact.clone();
        rollup.add(&exact);
        rollup.scale(0.5);
        assert_eq!(rollup.request_geometry, exact.request_geometry);
    }

    #[test]
    fn prefill_request_derives_stateful_count_from_prefix_not_tokens() {
        let mut totals = WorkloadTotals::default();
        add_prefill_request(&mut totals, 0.0, 128.0);
        add_prefill_request(&mut totals, 64.0, 64.0);
        assert_eq!(totals.prefill_requests, 2.0);
        assert_eq!(totals.prefill_stateful_requests, 1.0);
        assert_eq!(totals.prefill_cached, 64.0);
    }
}
