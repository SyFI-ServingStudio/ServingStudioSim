//! `timing-predict` — offline per-building-block timing prediction.
//!
//! This is the same family as `dry-run` / `build-cache-only` / `kernel-query`:
//! it does NOT run the discrete-event sim (no scheduler, no trace, no clock). It
//! takes a batch of explicit batch shapes and, for each, runs the cost model over
//! the compiled `CostTree(s)`, predicting timings WITHOUT a GPU (a warm
//! `profile.db`) or after measuring every missing row in one collect pass (a
//! cold one; see [`run_timing_predict`]).
//!
//! Three arch kinds, one tool (the `arch` selector picks):
//!   - `iter` — ONE [`IterwiseUnifiedModel::eval_iter`] over the whole forward
//!     pass (embedding → all layers via the `Scale{n}` fold → lm_head). One row
//!     per case, `section = "iter"`, `layer = -1`.
//!   - `attn` — the AFD attn side ([`qwen3_attn`]): one `attn_cost` per case
//!     (`section = "attn"`). One DP shard = one group.
//!   - `ffn` — the AFD ffn side ([`qwen3_ffn_moe`]): the per-section building
//!     blocks of one iteration — `prologue` (embed), `pre_attn` (layer-0 qkv),
//!     a representative mid-layer `post_attn` (o_proj + router + MoE + fused
//!     next-layer qkv), the terminal `post_attn_last`, and `epilogue`
//!     (final_norm + lm_head). One row per section.
//!
//! **One arch, not a bundle.** AFD is predicted by running this tool TWICE — once
//! with the attn arch, once with the ffn arch — each independent. The cross-pool
//! attn↔ffn handoff is a `GpuCluster` transfer (not a cost-tree leaf) and is out
//! of scope here; the MoE EP dispatch/combine comm, by contrast, IS an in-tree
//! compute leaf inside the ffn `post_attn` section and is logged automatically.
//!
//! The output is not a bespoke format: every case/section is emitted as one row of
//! the standard `raw/cost_log/worker_predict_0.parquet` + the matching
//! `raw/cost_manifest/worker_predict_0.json` — byte-for-byte the artifacts a real
//! `run` writes (one worker, `iter_id` = case index). All three paths reuse the
//! worker's [`CostBuffers`]: the iter path via [`CostBuffers::run_iter`], the
//! layer-wise attn/ffn paths via [`CostBuffers::run_section`], whose rows carry
//! the `section` + `layer` fields.
//!
//! Config (a minimal file, NOT a `RunConfig`): ONE arch selector + its GPU + an
//! optional per-role backend policy + a log dir + a batched cases file. No
//! workload / pools / io — those belong to `run`.

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{anyhow, bail, ensure, Context, Result};
use schema_derive::ParamStruct;
use serde::de::{DeserializeOwned, Error as _};
use serde::{Deserialize, Deserializer, Serialize};

use crate::sim::RunSummary;
use crate::arch_selector::build::{
    build_attn_model, build_ffn_model, build_iter_model, build_speculative_iter_model,
    AFD_MODEL_NAME, UNIFIED_MODEL_NAME,
};
use contract::{
    ArchGroupInput, AttnArchInput, AttnLayerwiseModel, FfnArchInput, FfnLayerwiseModel,
    IterwiseUnifiedModel, PrefixRedistribution, SpeculativeArchGroupInput, SpeculativeArchInput,
    SpeculativeDecodeInput, SpeculativeUnifiedModel, UnifiedArchInput,
};
use crate::arch_selector::config::{AttnArchSel, FfnArchSel, IterArchSel};
use common::{Time, TooLong, WorkerId};
use crate::deployment::BackendOverrides;
use crate::log::CostLogPolicy;
use kernel::bridge::{
    dry_run_document, fill_missing_profiles, print_dry_run, write_dry_run_report,
};
use kernel::{CostManifestDoc, PerfApiBridge};
use language::compile::listing;
use language::workspace::WorkspaceParams;
use crate::worker::CostBuffers;

/// All predict streams write under one writer/file tag; the building block is the
/// per-row `section` field, NOT the pool tag (which only names pool/worker identity).
const PREDICT_POOL_TAG: &str = "predict";
/// Narrow execution provenance consumed by the launcher when publishing the
/// first-class prediction resource. Timing-predict has no L5 worker allocation,
/// so it must not manufacture `run_meta.json`; L4 remains authoritative for the
/// physical GPU extent of the model replica being costed.
pub const PREDICTION_PROVENANCE_FILE: &str = "prediction_provenance.json";

#[derive(Serialize)]
struct PredictionProvenance<'a> {
    schema_version: u32,
    gpu_name: &'a str,
    gpu_count: u16,
}

/// Which arch to predict. The wire representation is the same single-key map in
/// JSON and YAML: `{ iter: {...} } | { attn: {...} } | { ffn: {...} }`.
/// `serde_yaml` otherwise encodes an externally tagged enum as `!iter`, which
/// Python's safe YAML loader deliberately rejects. The explicit map adapter
/// keeps the launcher and simulator on one portable, tag-free document shape.
#[derive(Debug)]
enum PredictArchSel {
    /// A whole-iteration arch — costed as one fused `eval_iter`.
    Iter(IterArchSel),
    /// A draft/verify iteration with explicit per-request query widths.
    SpeculativeIter(IterArchSel),
    /// The AFD attn side — costed as one `attn_cost` per case.
    Attn(AttnArchSel),
    /// The AFD ffn side — costed as the per-section building blocks of one iteration.
    Ffn(FfnArchSel),
}

impl<'de> Deserialize<'de> for PredictArchSel {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let selectors = serde_json::Map::deserialize(deserializer)?;
        let names = selectors.keys().cloned().collect::<Vec<_>>().join(", ");
        let mut selectors = selectors.into_iter();
        let (Some((name, arch)), None) = (selectors.next(), selectors.next()) else {
            return Err(D::Error::custom(format!("arch takes one of iter, speculative_iter, attn, ffn; got [{names}]")));
        };
        match name.as_str() {
            "iter" => serde_json::from_value(arch).map(Self::Iter),
            "speculative_iter" => serde_json::from_value(arch).map(Self::SpeculativeIter),
            "attn" => serde_json::from_value(arch).map(Self::Attn),
            "ffn" => serde_json::from_value(arch).map(Self::Ffn),
            other => return Err(D::Error::unknown_field(other, &["iter", "speculative_iter", "attn", "ffn"])),
        }
        .map_err(D::Error::custom)
    }
}

impl PredictArchSel {
    /// The pool whose `backends` entry holds this arch's overrides.
    fn pool(&self) -> &'static str {
        match self {
            Self::Iter(_) | Self::SpeculativeIter(_) => "main",
            Self::Attn(_) => "attn",
            Self::Ffn(_) => "ffn",
        }
    }
}

/// Minimal offline config for `timing-predict`. `arch` is the generalized
/// [`PredictArchSel`]; the rest mirror the legacy iter config.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct PredictConfig {
    arch: PredictArchSel,
    gpu: String,
    /// Same pool→role backend override contract as `RunConfig`. Iter prediction
    /// uses pool `main`; AFD attn/ffn prediction uses its matching pool name.
    /// Absent keeps the arch-declared defaults for standalone predict configs.
    #[serde(default)]
    backends: BackendOverrides,
    /// The slot-name prefix `backends` is written with, when not the one this tool uses.
    #[serde(default)]
    model_name: Option<String>,
    /// `unison-kernels` only: list this rank's own program ([`listing::collect`]).
    #[serde(default)]
    listed_rank: Option<Vec<u32>>,
    /// `unison-kernels` only: tokens per tile of the fused MoE kernel, for its workspace.
    #[serde(default)]
    moe_tile_tokens: Option<u32>,
    log_dir: PathBuf,
    /// Path to the batched cases JSON/YAML (a top-level array of [`PredictCase`]).
    /// Resolved relative to this config file's directory when not absolute.
    cases_file: PathBuf,
}

impl PredictConfig {
    fn model_name<'a>(&'a self, default: &'a str) -> &'a str {
        self.model_name.as_deref().unwrap_or(default)
    }
}

/// One predicted case: a list of attention-DP shards. The expected count depends
/// on the arch — `iter`/`ffn` want `num_attn_dp_groups`/`num_dp_groups` shards,
/// `attn` wants exactly one (one model instance = one DP shard).
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct PredictCase {
    /// Prefix tokens the arch's ranks redistribute between them this step
    /// (`UnifiedArchInput::redistributed_prefix_tokens`), one per request.
    #[serde(default, alias = "cp_prefix_broadcast_tokens")]
    redistributed_prefix_tokens: Vec<u32>,
    groups: Vec<PredictGroup>,
}

/// The most decode requests one case group may hold, either form. No arch-wide
/// batch limit (a worker's `max_num_seqs`) is known when a case is lowered, so
/// this bounds the `decode_count` shorthand before it is expanded: far above
/// any engine's concurrent sequences, and small enough that the expansion stays
/// a few hundred KiB.
pub const MAX_DECODE_REQUESTS: u32 = 65_536;

/// Refuse a group of more than [`MAX_DECODE_REQUESTS`] decode requests.
fn ensure_decode_requests(count: usize) -> Result<()> {
    ensure!(
        count <= MAX_DECODE_REQUESTS as usize,
        "{count} decode requests in one group; at most {MAX_DECODE_REQUESTS}"
    );
    Ok(())
}

/// One attention-DP shard's batch shape. Prefill is the exact per-request
/// `[prefix_len, append_len]` list (a fresh prefill has `prefix_len = 0`); decode
/// is EITHER the exact per-request KV-length list (`decode_kv_lens`) OR the
/// uniform shorthand (`decode_count` + `average_decode_length`) — never both.
/// Its fields are published by `list-params` (`predict_cases`).
#[derive(Debug, Deserialize, ParamStruct)]
#[serde(deny_unknown_fields)]
pub(crate) struct PredictGroup {
    /// Prefill requests, one `[prefix_len, append_len]` each: the tokens already
    /// in the KV cache and the tokens this iteration computes (`prefix_len` 0
    /// for a fresh prompt).
    #[serde(default)]
    prefill_chunk_pairs: Vec<[u32; 2]>,
    /// Decode requests, one KV length each: the context its new token attends
    /// to. Give this or `decode_count`, not both; at most 65536 per group.
    #[serde(default)]
    decode_kv_lens: Vec<u32>,
    /// Shorthand for `decode_kv_lens`: this many decode requests (at most
    /// 65536), each `average_decode_length` long.
    #[serde(default)]
    decode_count: Option<u32>,
    /// The KV length of each `decode_count` request; required with it.
    #[serde(default)]
    average_decode_length: Option<u32>,
}

impl PredictGroup {
    /// Lower to an [`ArchGroupInput`], deriving `batch_tokens` / `prefill_tokens`
    /// / `total_kv_len` exactly as the worker does in
    /// `worker/execution/unified_iter_execution.rs::build_input`, so a predicted iteration costs
    /// identically to the same shape inside a real run. Every request must fit
    /// the arch's `max_model_len`.
    fn into_arch_group(self, max_model_len: u32) -> Result<ArchGroupInput> {
        // decode source: exact list xor uniform shorthand xor neither.
        let decode_kv_lens = match (self.decode_kv_lens.is_empty(), self.decode_count) {
            (_, None) => {
                ensure!(
                    self.average_decode_length.is_none(),
                    "average_decode_length requires decode_count"
                );
                self.decode_kv_lens
            }
            (true, Some(count)) => {
                let avg = self
                    .average_decode_length
                    .context("decode_count requires average_decode_length")?;
                ensure!(avg > 0, "average_decode_length must be > 0");
                ensure_decode_requests(count as usize)?;
                vec![avg; count as usize]
            }
            (false, Some(_)) => {
                bail!("group sets both decode_kv_lens and decode_count; use exactly one")
            }
        };
        ensure_decode_requests(decode_kv_lens.len())?;

        let mut prefill_chunk_pairs = Vec::with_capacity(self.prefill_chunk_pairs.len());
        let mut prefill_tokens = 0_u32;
        for [prefix, append] in self.prefill_chunk_pairs {
            prefill_tokens = add_prefill(prefill_tokens, prefix, append, max_model_len)?;
            prefill_chunk_pairs.push((prefix, append));
        }
        for &kv_len in &decode_kv_lens {
            ensure!(kv_len > 0, "decode_kv_lens holds a 0: a decode attends to at least its own token");
            ensure_fits("decode KV length", kv_len, max_model_len)?;
        }
        let decode_tokens = decode_kv_lens.len() as u32;
        let total_kv: u64 = decode_kv_lens.iter().map(|&k| u64::from(k)).sum();
        let total_kv_len = u32::try_from(total_kv).context("decode KV sum overflows u32")?;
        let batch_tokens = prefill_tokens
            .checked_add(decode_tokens)
            .context("batch token sum overflows u32")?;

        Ok(ArchGroupInput {
            batch_tokens,
            prefill_tokens,
            decode_tokens,
            prefill_chunk_pairs,
            decode_kv_lens,
            total_kv_len,
        })
    }
}

impl PredictCase {
    /// Validate the group count against the model's expected DP degree and lower
    /// every group to its [`ArchGroupInput`]. This is the attention-shaped lowering
    /// shared by the iter and attn drivers — both of whose input types wrap
    /// `Vec<ArchGroupInput>`. It is NOT a universal case→input step: each driver
    /// owns the construction of its own input type from these groups (iter wraps
    /// them in a [`UnifiedArchInput`], attn in an [`AttnArchInput`]), and the ffn
    /// side does not pass through here at all — its case is the lean [`FfnArchInput`]
    /// itself, whose token counts the ffn cost reads directly. We do not assume a
    /// future arch's input aligns with this `Vec<ArchGroupInput>` shape.
    fn into_groups(
        self,
        expected_groups: usize,
        max_model_len: u32,
    ) -> Result<Vec<ArchGroupInput>> {
        ensure!(
            self.groups.len() == expected_groups,
            "case has {} group(s) but the model expects {}",
            self.groups.len(),
            expected_groups,
        );
        self.groups
            .into_iter()
            .map(|group| group.into_arch_group(max_model_len))
            .collect()
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct SpeculativePredictCase {
    groups: Vec<SpeculativePredictGroup>,
    /// `SpeculativeArchInput::drafts_unused`: no request can use drafts proposed
    /// after this step.
    #[serde(default)]
    drafts_unused: bool,
}

/// Decode is EITHER the exact `[final verify-row KV length, query width]` pairs
/// (`decode_requests`) OR the uniform shorthand (`decode_count` +
/// `average_decode_length`), which keeps request cardinality by spelling each
/// request at the full verify width — never both.
/// Its fields are published by `list-params` (`predict_cases`).
#[derive(Debug, Default, Deserialize, ParamStruct)]
#[serde(deny_unknown_fields)]
pub(crate) struct SpeculativePredictGroup {
    /// Prefill requests, one `[prefix_len, append_len]` each: the tokens already
    /// in the KV cache and the tokens this iteration computes. Their sum is at
    /// most `max_model_len`.
    #[serde(default)]
    prefill_chunk_pairs: Vec<[u32; 2]>,
    /// Decode (verify) requests, one `[kv_len, query_len]` each: the KV length
    /// once the verify step has run, and its query width, `draft_tokens + 1`,
    /// or fewer for a row clipped at `max_model_len` (which then ends at
    /// `max_model_len - 1`). At most 65536 per group.
    #[serde(default)]
    decode_requests: Vec<[u32; 2]>,
    /// Shorthand for `decode_requests`: this many decode requests (at most
    /// 65536), each `[average_decode_length, draft_tokens + 1]` (the full
    /// verify width). Give this or `decode_requests`, not both.
    #[serde(default)]
    decode_count: Option<u32>,
    /// The final verify-row KV length of each `decode_count` request; required
    /// with it, and at least `draft_tokens + 1`.
    #[serde(default)]
    average_decode_length: Option<u32>,
    /// Of each decode request's query rows, how many the verify accepts, one
    /// entry per request in order: the target's own token plus the leading
    /// accepted drafts, 1 to `query_len`. Left out, every draft is accepted.
    /// Read by a model that folds the accepted rows into recurrent state.
    #[serde(default)]
    committed_rows: Vec<u32>,
}

impl SpeculativePredictGroup {
    fn into_arch_group(
        self,
        draft_tokens: u32,
        max_model_len: u32,
    ) -> Result<SpeculativeArchGroupInput> {
        // decode source: exact pairs xor uniform shorthand xor neither.
        let decode_requests = match (self.decode_requests.is_empty(), self.decode_count) {
            (_, None) => {
                ensure!(
                    self.average_decode_length.is_none(),
                    "average_decode_length requires decode_count"
                );
                self.decode_requests
            }
            (true, Some(count)) => {
                let kv_len = self
                    .average_decode_length
                    .context("decode_count requires average_decode_length")?;
                ensure!(kv_len > 0, "average_decode_length must be > 0");
                let width = draft_tokens
                    .checked_add(1)
                    .context("verify width overflows u32")?;
                ensure_decode_requests(count as usize)?;
                vec![[kv_len, width]; count as usize]
            }
            (false, Some(_)) => {
                bail!("group sets both decode_requests and decode_count; use exactly one")
            }
        };
        ensure_decode_requests(decode_requests.len())?;
        let committed_rows = if self.committed_rows.is_empty() {
            decode_requests.iter().map(|&[_, query_len]| query_len).collect()
        } else {
            self.committed_rows
        };
        ensure!(
            committed_rows.len() == decode_requests.len(),
            "committed_rows has {} entries for {} decode requests",
            committed_rows.len(),
            decode_requests.len()
        );
        let mut group = SpeculativeArchGroupInput::default();
        for [prefix, append] in self.prefill_chunk_pairs {
            group.prefill_tokens = add_prefill(group.prefill_tokens, prefix, append, max_model_len)?;
            group.prefill_chunk_pairs.push((prefix, append));
        }
        for ([kv_len, query_len], committed_rows) in decode_requests.into_iter().zip(committed_rows) {
            ensure_fits("final verify KV length", kv_len, max_model_len)?;
            let row = SpeculativeDecodeInput {
                kv_len,
                query_len,
                committed_rows,
            };
            row.check_verify_row(draft_tokens, max_model_len)
                .map_err(|reason| anyhow!(reason))?;
            group.decode_tokens = group
                .decode_tokens
                .checked_add(query_len)
                .context("decode query sum overflows u32")?;
            group.total_kv_len = group
                .total_kv_len
                .checked_add(kv_len - query_len)
                .context("decode KV sum overflows u32")?;
            group.decode_requests.push(row);
        }
        group.batch_tokens = group
            .prefill_tokens
            .checked_add(group.decode_tokens)
            .context("batch token sum overflows u32")?;
        Ok(group)
    }
}

/// Refuse a case request longer than the arch serves: `what` names the
/// request's context (a decode's KV length, a prefill's prefix plus append) and
/// `max_model_len` is the selector's [`IterArchSel::max_model_len`] (or
/// [`AttnArchSel::max_model_len`]).
fn ensure_fits(what: &str, context: u32, max_model_len: u32) -> Result<()> {
    if context > max_model_len {
        return Err(TooLong {
            max_model_len,
            pool: None,
            requests: None,
            total: None,
            message: format!("{what} {context} exceeds max_model_len {max_model_len}"),
        }
        .into());
    }
    Ok(())
}

/// Check one `prefill_chunk_pairs` entry and add its tokens to `prefill_tokens`.
fn add_prefill(prefill_tokens: u32, prefix: u32, append: u32, max_model_len: u32) -> Result<u32> {
    ensure!(append > 0, "prefill_chunk_pairs [{prefix}, 0] computes no tokens");
    let context = prefix
        .checked_add(append)
        .context("prefill context overflows u32")?;
    ensure_fits(
        &format!("prefill context {prefix} + {append} ="),
        context,
        max_model_len,
    )?;
    prefill_tokens
        .checked_add(append)
        .context("prefill token sum overflows u32")
}

/// How `run_timing_predict` treats the cases once they are validated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PredictMode {
    /// Fill the `profile.db` rows the model is missing in one collect pass, then
    /// cost every case and write the artifacts.
    Run,
    /// Build the model on the dry-run bridge and validate every case, then report
    /// the `profile.db` specs a real run would have to measure. Evaluates nothing
    /// and writes nothing, so it needs no GPU.
    DryRun,
}

/// Entry point for `simulator timing-predict <config>` — the generalized tool.
/// Dispatches on the arch kind: `iter` drives [`CostBuffers::run_iter`];
/// `attn` / `ffn` build the AFD layer-wise model and drive the per-section evals
/// through [`CostBuffers::run_section`].
///
/// Every case is lowered and checked against the model before the first one is
/// costed, so a bad case fails the run before any row is written.
///
/// A real run builds the model twice, the same way `build-cache-only` followed
/// by `run` does. The first build is [`fill_missing_profiles`]' collect walk:
/// it records every missing spec, checks the cases, and then measures all the
/// misses in one batch across the GPUs. The second build, on a strict bridge
/// (JIT off), fits the caches and costs the cases. Both builds enumerate the
/// same specs — a kernel's sweep grid is a pure function of its config, and
/// the dry-run branch of `Kernel::build` walks the same grid, backends, and
/// infeasible mask the fitting branch does — and `issue_collected` fails if any
/// spec went unmeasured, so after a successful fill the second build finds
/// every row. A miss there is a collect/build disagreement and fails loudly,
/// instead of being hidden by a slow kernel-at-a-time JIT.
pub fn run_timing_predict(
    config_path: &Path,
    mode: PredictMode,
    report_json: Option<&Path>,
) -> Result<()> {
    let cfg: PredictConfig = parse_config_file(config_path)?;
    ensure!(cfg.listed_rank.is_none(), "listed_rank is read by unison-kernels only");
    ensure!(cfg.moe_tile_tokens.is_none(), "moe_tile_tokens is read by unison-kernels only");
    if mode == PredictMode::DryRun {
        let bridge = PerfApiBridge::new().context("starting the PyO3 perf_api bridge")?;
        bridge.enable_dry_run();
        let (num_cases, gpu_count) = predict_cases(&cfg, config_path, &bridge, CaseRun::Check)?;
        let report = bridge.take_dry_run_report();
        println!(
            "timing-predict dry run: {num_cases} case(s) valid, {gpu_count} GPU(s) per replica"
        );
        print_dry_run(&report);
        if let Some(path) = report_json {
            write_dry_run_report(path, &dry_run_document(&report))?;
        }
        return Ok(());
    }

    ensure!(
        !RunSummary::path(&cfg.log_dir).exists(),
        "{} holds a simulation's results; use another log_dir",
        cfg.log_dir.display()
    );
    fill_missing_profiles(|collect_bridge| {
        predict_cases(&cfg, config_path, collect_bridge, CaseRun::Check).map(|_| ())
    })?;
    let bridge = PerfApiBridge::new().context("starting the PyO3 perf_api bridge")?;
    crate::log::clear_previous_run(&cfg.log_dir)?;
    let (num_cases, gpu_count) =
        predict_cases(&cfg, config_path, &bridge, CaseRun::Log(&cfg.log_dir))?;
    write_prediction_provenance(&cfg.log_dir, &cfg.gpu, gpu_count)?;
    let lookup_warnings = kernel::lookup_warn::log_summary();
    kernel::lookup_warn::write_json(&cfg.log_dir, &lookup_warnings)?;
    // Each `run_*_cases` dropped its `CostBuffers`, flushing and joining the writer.
    let failures = crate::log::take_log_failures(&cfg.log_dir);
    ensure!(
        failures.is_empty(),
        "writing the logs failed: {}",
        failures.join("; ")
    );

    tracing::info!(
        log_dir = %cfg.log_dir.display(),
        "timing-predict wrote {num_cases} case(s)"
    );
    Ok(())
}

fn write_prediction_provenance(log_dir: &Path, gpu_name: &str, gpu_count: u16) -> Result<()> {
    ensure!(gpu_count > 0, "timing-predict model has no physical GPUs");
    let raw_dir = log_dir.join("raw");
    fs::create_dir_all(&raw_dir)
        .with_context(|| format!("creating prediction raw directory {}", raw_dir.display()))?;
    let output_path = raw_dir.join(PREDICTION_PROVENANCE_FILE);
    let temporary_path = raw_dir.join(format!(".{PREDICTION_PROVENANCE_FILE}.tmp"));
    let bytes = serde_json::to_vec_pretty(&PredictionProvenance {
        schema_version: 1,
        gpu_name,
        gpu_count,
    })?;
    fs::write(&temporary_path, bytes)
        .with_context(|| format!("writing prediction provenance {}", temporary_path.display()))?;
    fs::rename(&temporary_path, &output_path)
        .with_context(|| format!("publishing prediction provenance {}", output_path.display()))?;
    Ok(())
}

#[cfg(test)]
mod provenance_tests {
    use serde_json::Value;
    use tempfile::tempdir;

    use super::{write_prediction_provenance, PREDICTION_PROVENANCE_FILE};

    #[test]
    fn prediction_provenance_preserves_l4_gpu_extent() {
        let directory = tempdir().expect("temporary prediction directory");

        write_prediction_provenance(directory.path(), "NVIDIA H200", 4)
            .expect("write prediction provenance");

        let provenance: Value = serde_json::from_slice(
            &std::fs::read(
                directory
                    .path()
                    .join("raw")
                    .join(PREDICTION_PROVENANCE_FILE),
            )
            .expect("read prediction provenance"),
        )
        .expect("parse prediction provenance");
        assert_eq!(provenance["schema_version"], 1);
        assert_eq!(provenance["gpu_name"], "NVIDIA H200");
        assert_eq!(provenance["gpu_count"], 4);
        assert!(!directory.path().join("raw/run_meta.json").exists());
    }
}

/// `unison-kernels`: what the program of a predict config launches for each case, without profile.db. An arch that drafts takes the
/// speculative case format.
pub fn list_kernels(config_path: &Path) -> Result<serde_json::Value> {
    let mut cfg: PredictConfig = parse_config_file(config_path)?;
    cfg.arch = match cfg.arch {
        PredictArchSel::Iter(sel) if sel.draft_tokens().is_some() => {
            PredictArchSel::SpeculativeIter(sel)
        }
        arch => arch,
    };
    let bridge = PerfApiBridge::structure_only();
    let (cases, runs) =
        listing::collect(cfg.listed_rank.clone(), WorkspaceParams { moe_tile_tokens: cfg.moe_tile_tokens }, || {
            predict_cases(&cfg, config_path, &bridge, CaseRun::List)
        });
    cases?;
    ensure!(
        !runs.is_empty(),
        "the cases ran no program"
    );
    let slots: HashSet<&str> = runs
        .iter()
        .flat_map(|run| run["slots"].as_array().unwrap())
        .filter_map(|slot| slot.as_str())
        .collect();
    let mut unused: Vec<&String> = cfg
        .backends
        .values()
        .flat_map(|roles| roles.keys())
        .filter(|role| !slots.contains(role.as_str()))
        .collect();
    unused.sort();
    Ok(serde_json::json!({ "unused_backend_overrides": unused, "runs": runs }))
}

/// What [`predict_cases`] does with the checked cases.
#[derive(Clone, Copy)]
enum CaseRun<'a> {
    /// Nothing more: the collect walk and the dry run, whose bridge has no
    /// fitted caches to evaluate.
    Check,
    /// Cost each case into this log dir.
    Log(&'a Path),
    /// Evaluate each case for `listing::collect`; the times are misses.
    List,
}

/// Build the configured arch on `bridge`, load the cases, and check every one
/// against the model, then do with them what `run` says. Returns the case count
/// and the model's GPUs per replica.
fn predict_cases(
    cfg: &PredictConfig,
    config_path: &Path,
    bridge: &PerfApiBridge,
    run: CaseRun,
) -> Result<(usize, u16)> {
    // Cases are loaded per arch family — each arch owns its own case type, so we do
    // not assume a shared shape: iter/attn take the attention-shaped [`PredictCase`];
    // ffn takes [`FfnArchInput`] itself (token counts only), which rejects the
    // attention vocabulary the ffn cost never reads.
    let (mut slots, mut scratch) = (Vec::new(), Vec::new());
    let pool = cfg.arch.pool();
    if let Some(other) = cfg.backends.keys().find(|name| *name != pool) {
        bail!("backends names pool {other}, but this arch runs in pool {pool}");
    }
    let overrides = cfg.backends.get(pool);
    Ok(match &cfg.arch {
        PredictArchSel::Iter(sel) => {
            let _scope = bridge.with_backend_overrides(pool, overrides);
            let model = build_iter_model(sel, &cfg.gpu, cfg.model_name(UNIFIED_MODEL_NAME), bridge)
                .context("building the iter-wise arch model")?;
            let cases: Vec<PredictCase> = load_cases(&cfg.cases_file, config_path)?;
            let inputs = iter_inputs(&*model, sel.max_model_len()?, cases)?;
            let case_count = inputs.len();
            match run {
                CaseRun::Check => {}
                CaseRun::Log(log_dir) => run_iter_cases(&*model, inputs, log_dir),
                CaseRun::List => inputs.iter().for_each(|input| {
                    model.eval_iter(input, &mut slots, &mut scratch);
                }),
            }
            (case_count, model.gpus_per_replica())
        }
        PredictArchSel::SpeculativeIter(sel) => {
            let _scope = bridge.with_backend_overrides(pool, overrides);
            let (model, draft_tokens) = build_speculative_iter_model(
                sel,
                &cfg.gpu,
                cfg.model_name(UNIFIED_MODEL_NAME),
                bridge,
            )
            .context("building the speculative iter-wise model")?;
            let cases: Vec<SpeculativePredictCase> = load_cases(&cfg.cases_file, config_path)?;
            let inputs =
                speculative_iter_inputs(&*model, draft_tokens, sel.max_model_len()?, cases)?;
            let case_count = inputs.len();
            match run {
                CaseRun::Check => {}
                CaseRun::Log(log_dir) => run_speculative_iter_cases(&*model, inputs, log_dir),
                CaseRun::List => inputs.iter().for_each(|input| {
                    model.eval_speculative_iter(input, &mut slots, &mut scratch);
                }),
            }
            (case_count, model.gpus_per_replica())
        }
        PredictArchSel::Attn(sel) => {
            let _scope = bridge.with_backend_overrides(pool, overrides);
            let model = build_attn_model(sel, &cfg.gpu, cfg.model_name(AFD_MODEL_NAME), bridge)?;
            let cases: Vec<PredictCase> = load_cases(&cfg.cases_file, config_path)?;
            let inputs = attn_inputs(&*model, sel.max_model_len()?, cases)?;
            let case_count = inputs.len();
            match run {
                CaseRun::Check => {}
                CaseRun::Log(log_dir) => run_attn_cases(&*model, inputs, log_dir),
                CaseRun::List => inputs.iter().for_each(|input| {
                    model.attn_cost(0, input, &mut slots, &mut scratch);
                }),
            }
            (case_count, model.gpus_per_replica())
        }
        PredictArchSel::Ffn(sel) => {
            let _scope = bridge.with_backend_overrides(pool, overrides);
            let model = build_ffn_model(sel, &cfg.gpu, cfg.model_name(AFD_MODEL_NAME), bridge)?;
            let cases: Vec<FfnArchInput> = load_cases(&cfg.cases_file, config_path)?;
            check_ffn_cases(&*model, &cases)?;
            let case_count = cases.len();
            match run {
                CaseRun::Check => {}
                CaseRun::Log(log_dir) => run_ffn_cases(&*model, cases, log_dir),
                CaseRun::List => cases.iter().for_each(|input| {
                    let last = model.num_layers().saturating_sub(1) as usize;
                    model.prologue_cost(input, &mut slots, &mut scratch);
                    model.pre_attn_cost(0, input, &mut slots, &mut scratch);
                    if last > 0 {
                        model.post_attn_cost(last / 2, input, &mut slots, &mut scratch);
                    }
                    model.post_attn_cost(last, input, &mut slots, &mut scratch);
                    model.epilogue_cost(input, &mut slots, &mut scratch);
                }),
            }
            (case_count, model.gpus_per_replica())
        }
    })
}

/// Lower the iter-wise cases to the model's input, checking each against it.
fn iter_inputs(
    model: &dyn IterwiseUnifiedModel,
    max_model_len: u32,
    cases: Vec<PredictCase>,
) -> Result<Vec<UnifiedArchInput>> {
    let expected_groups = model.num_attn_dp_groups() as usize;
    cases
        .into_iter()
        .enumerate()
        .map(|(idx, mut case)| {
            let redistributed_prefix_tokens = std::mem::take(&mut case.redistributed_prefix_tokens);
            ensure!(
                redistributed_prefix_tokens.is_empty()
                    || model.prefix_redistribution() != PrefixRedistribution::None,
                "case {idx}: redistributed_prefix_tokens needs an arch that redistributes prefixes"
            );
            // Mirror `UnifiedIterExecution`: exact ragged EP source sizes are a
            // model-declared input capability, derived from the same DP groups.
            let groups = case
                .into_groups(expected_groups, max_model_len)
                .with_context(|| format!("case {idx}"))?;
            let tokens_per_source_rank = if groups.len() > 1 {
                groups.iter().map(|group| group.batch_tokens).collect()
            } else {
                Vec::new()
            };
            let input = UnifiedArchInput {
                redistributed_prefix_tokens,
                groups,
                tokens_per_source_rank,
                back_pass: None,
            };
            model
                .check_input(&input)
                .map_err(|reason| anyhow!("case {idx}: {reason}"))?;
            Ok(input)
        })
        .collect()
}

/// Run the iter-wise cases: one [`CostBuffers::run_iter`] per case (one parquet row
/// each, `section = "iter"`). Lays cases back-to-back on the wall-clock axis.
fn run_iter_cases(model: &dyn IterwiseUnifiedModel, inputs: Vec<UnifiedArchInput>, log_dir: &Path) {
    // The shared `CostBuffers` bundle every iter-wise worker carries: it owns the
    // eval scratch + the cost_log writer (pool_tag "predict", worker 0) and per
    // case runs `eval_iter_with_inputs` and writes one byte-identical parquet row.
    let mut cost = CostBuffers::new_iter(
        Some(log_dir.to_path_buf()),
        CostLogPolicy::Full,
        PREDICT_POOL_TAG,
        WorkerId(0),
        model,
        1.0, // predict = pure building-block cost; no inter-kernel overhead
    );
    let mut now = Time::from_ms(0.0);
    for (idx, arch_input) in inputs.iter().enumerate() {
        now += cost.run_iter(model, arch_input, idx as u64, now);
    }
    // Flush the writer's tail + join on drop (`CostLogger`'s `Drop`), same as a
    // worker at sim end; force it before reporting success.
    drop(cost);
}

/// Lower the draft/verify cases to the model's input, checking each against it.
fn speculative_iter_inputs(
    model: &dyn SpeculativeUnifiedModel,
    draft_tokens: u32,
    max_model_len: u32,
    cases: Vec<SpeculativePredictCase>,
) -> Result<Vec<SpeculativeArchInput>> {
    ensure!(draft_tokens < u32::MAX, "verify width overflows u32");
    cases
        .into_iter()
        .enumerate()
        .map(|(index, case)| {
            ensure!(
                case.groups.len() == usize::from(model.num_attn_dp_groups()),
                "case {index}: group count does not match speculative model"
            );
            let groups: Vec<_> = case
                .groups
                .into_iter()
                .map(|group| group.into_arch_group(draft_tokens, max_model_len))
                .collect::<Result<_>>()
                .with_context(|| format!("case {index}"))?;
            let tokens_per_source_rank = if groups.len() > 1 {
                groups.iter().map(|group| group.batch_tokens).collect()
            } else {
                Vec::new()
            };
            let input = SpeculativeArchInput {
                draft_tokens,
                groups,
                tokens_per_source_rank,
                drafts_unused: case.drafts_unused,
                dsa_cp: Vec::new(),
            };
            model
                .check_input(&input)
                .map_err(|reason| anyhow!("case {index}: {reason}"))?;
            Ok(input)
        })
        .collect()
}

fn run_speculative_iter_cases(
    model: &dyn SpeculativeUnifiedModel,
    inputs: Vec<SpeculativeArchInput>,
    log_dir: &Path,
) {
    let mut cost = CostBuffers::new(
        Some(log_dir.to_path_buf()),
        CostLogPolicy::Full,
        PREDICT_POOL_TAG,
        WorkerId(0),
        &CostManifestDoc::single("iter", model.cost_log_manifest()),
        1.0,
    );
    let mut now = Time::from_ms(0.0);
    for (index, input) in inputs.iter().enumerate() {
        now += cost.run_speculative_iter(model, input, index as u64, now);
    }
    drop(cost);
}

/// Lower the AFD attn-side cases to the model's input, checking each against it.
fn attn_inputs(
    model: &dyn AttnLayerwiseModel,
    max_model_len: u32,
    cases: Vec<PredictCase>,
) -> Result<Vec<AttnArchInput>> {
    let expected_groups = model.num_attn_dp_groups() as usize;
    cases
        .into_iter()
        .enumerate()
        .map(|(idx, case)| {
            ensure!(
                case.redistributed_prefix_tokens.is_empty(),
                "case {idx}: redistributed_prefix_tokens is not priced by an attn arch"
            );
            let groups = case
                .into_groups(expected_groups, max_model_len)
                .with_context(|| format!("case {idx}"))?;
            Ok(AttnArchInput { groups })
        })
        .collect()
}

/// Run the AFD attn-side cases: one `attn_cost` per case (`section = "attn"`,
/// `layer = 0` — every layer sees the same batch within an iteration, so the
/// per-layer cost is homogeneous). One model instance = one DP shard, so each
/// case carries exactly one group.
fn run_attn_cases(model: &dyn AttnLayerwiseModel, inputs: Vec<AttnArchInput>, log_dir: &Path) {
    let manifest = model.cost_log_manifest();
    let mut cost = CostBuffers::new(
        Some(log_dir.to_path_buf()),
        CostLogPolicy::Full,
        PREDICT_POOL_TAG,
        WorkerId(0),
        &manifest,
        1.0, // predict = pure building-block cost; no inter-kernel overhead
    );
    let mut now = Time::from_ms(0.0);
    for (idx, input) in inputs.iter().enumerate() {
        let seg = cost.run_section(
            "attn",
            0,
            idx as u64,
            0,
            &input.groups,
            None,
            now,
            |slots, scratch, inputs| match inputs {
                Some(i) => model.attn_cost_with_inputs(0, input, slots, scratch, i),
                None => model.attn_cost(0, input, slots, scratch),
            },
        );
        now += seg;
    }
    drop(cost);
}

/// Run the AFD ffn-side cases: emit the per-section building blocks of one
/// iteration, each as one row. The repeating per-mid-layer `post_attn` cost is
/// homogeneous, so a single representative mid layer stands for all of them; the
/// terminal layer (`post_attn_last`, post-only) is emitted once. `prologue` and
/// `epilogue` are the once-per-iteration embed / lm_head, `layer = -1`.
///
/// The ffn case IS its input: [`FfnArchInput`] deserializes straight from the cases
/// file (a list of `{ "tokens_per_group": [...] }`), so there is no separate case
/// type and no lowering — the ffn cost reads the token counts directly. This is the
/// deliberate counterpoint to the iter/attn drivers' shared attention-shaped case:
/// each arch's case→input matches the shape its cost actually depends on.
fn run_ffn_cases(model: &dyn FfnLayerwiseModel, cases: Vec<FfnArchInput>, log_dir: &Path) {
    let num_layers = model.num_layers();
    let last = num_layers.saturating_sub(1) as usize;
    let manifest = model.cost_log_manifest();
    let mut cost = CostBuffers::new(
        Some(log_dir.to_path_buf()),
        CostLogPolicy::Full,
        PREDICT_POOL_TAG,
        WorkerId(0),
        &manifest,
        1.0, // predict = pure building-block cost; no inter-kernel overhead
    );
    let mut now = Time::from_ms(0.0);
    for (idx, input) in cases.into_iter().enumerate() {
        let iid = idx as u64;

        // prologue (embedding), once per iteration.
        let seg = cost.run_section(
            "prologue",
            -1,
            iid,
            0,
            &input.tokens_per_group,
            None,
            now,
            |slots, scratch, inputs| match inputs {
                Some(i) => model.prologue_cost_with_inputs(&input, slots, scratch, i),
                None => model.prologue_cost(&input, slots, scratch),
            },
        );
        now += seg;

        // pre_attn bootstrap: layer-0 qkv (layers > 0 are fused into the prior
        // layer's post_attn, so only layer 0 has a standalone pre cost).
        let seg = cost.run_section(
            "pre_attn",
            0,
            iid,
            0,
            &input.tokens_per_group,
            None,
            now,
            |slots, scratch, inputs| match inputs {
                Some(i) => model.pre_attn_cost_with_inputs(0, &input, slots, scratch, i),
                None => model.pre_attn_cost(0, &input, slots, scratch),
            },
        );
        now += seg;

        // post_attn for a representative mid layer (Bridge: post(L) + fused pre(L+1)),
        // standing for every layer in [0, last). Only when there IS a mid layer.
        if num_layers >= 2 {
            let mid = (num_layers as usize - 1) / 2; // clearly < last for num_layers >= 2
            let seg = cost.run_section(
                "post_attn",
                mid as i16,
                iid,
                0,
                &input.tokens_per_group,
                None,
                now,
                |slots, scratch, inputs| match inputs {
                    Some(i) => model.post_attn_cost_with_inputs(mid, &input, slots, scratch, i),
                    None => model.post_attn_cost(mid, &input, slots, scratch),
                },
            );
            now += seg;
        }

        // post_attn terminal (last layer, post-only).
        let seg = cost.run_section(
            "post_attn_last",
            last as i16,
            iid,
            0,
            &input.tokens_per_group,
            None,
            now,
            |slots, scratch, inputs| match inputs {
                Some(i) => model.post_attn_cost_with_inputs(last, &input, slots, scratch, i),
                None => model.post_attn_cost(last, &input, slots, scratch),
            },
        );
        now += seg;

        // epilogue (final_norm + lm_head), once per iteration.
        let seg = cost.run_section(
            "epilogue",
            -1,
            iid,
            0,
            &input.tokens_per_group,
            None,
            now,
            |slots, scratch, inputs| match inputs {
                Some(i) => model.epilogue_cost_with_inputs(&input, slots, scratch, i),
                None => model.epilogue_cost(&input, slots, scratch),
            },
        );
        now += seg;
    }
    drop(cost);
}

/// Check each ffn case's group count against the model.
fn check_ffn_cases(model: &dyn FfnLayerwiseModel, cases: &[FfnArchInput]) -> Result<()> {
    let expected_groups = model.num_dp_groups() as usize;
    for (idx, input) in cases.iter().enumerate() {
        ensure!(
            input.tokens_per_group.len() == expected_groups,
            "ffn case {idx} has {} group(s) but the model expects {expected_groups} (num_dp_groups)",
            input.tokens_per_group.len(),
        );
        ensure!(
            input.tokens_per_group.iter().try_fold(0_u32, |sum, &tokens| sum.checked_add(tokens)).is_some_and(|sum| sum > 0),
            "ffn case {idx}: tokens_per_group must sum to a u32 above 0"
        );
    }
    Ok(())
}

/// Parse a predict config (JSON via the JSON parser for clearer errors, else
/// YAML — YAML is a JSON superset). Generic over the config type so the legacy
/// iter config and the generalized one share it. Mirrors `main::load_config`.
fn parse_config_file<T: DeserializeOwned>(path: &Path) -> Result<T> {
    let text = fs::read_to_string(path)
        .with_context(|| format!("reading predict config {}", path.display()))?;
    if path.extension().and_then(|e| e.to_str()) == Some("json") {
        serde_json::from_str(&text)
            .with_context(|| format!("parsing JSON predict config {}", path.display()))
    } else {
        serde_yaml::from_str(&text)
            .with_context(|| format!("parsing YAML predict config {}", path.display()))
    }
}

/// Load the batched cases (a top-level array). `cases_file` resolves relative to
/// the config file's directory so a hand-written config + sibling cases file work
/// regardless of the launch CWD.
fn load_cases<T: DeserializeOwned>(cases_file: &Path, config_path: &Path) -> Result<Vec<T>> {
    let resolved = if cases_file.is_absolute() {
        cases_file.to_path_buf()
    } else {
        config_path
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .join(cases_file)
    };
    let text = fs::read_to_string(&resolved)
        .with_context(|| format!("reading cases file {}", resolved.display()))?;
    let cases: Vec<T> = if resolved.extension().and_then(|e| e.to_str()) == Some("json") {
        serde_json::from_str(&text)
            .with_context(|| format!("parsing JSON cases file {}", resolved.display()))?
    } else {
        serde_yaml::from_str(&text)
            .with_context(|| format!("parsing YAML cases file {}", resolved.display()))?
    };
    ensure!(
        !cases.is_empty(),
        "cases file {} is empty",
        resolved.display()
    );
    Ok(cases)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn group(json: &str) -> PredictGroup {
        serde_json::from_str(json).unwrap()
    }

    #[test]
    fn speculative_prediction_keeps_requests_separate_from_query_rows() {
        let group: SpeculativePredictGroup = serde_json::from_str(
            r#"{"prefill_chunk_pairs": [[32, 8]], "decode_requests": [[106, 6], [206, 6]]}"#,
        )
        .unwrap();
        let lowered = group.into_arch_group(5, 8192).unwrap();
        assert_eq!(lowered.request_count(), 3);
        assert_eq!(lowered.decode_tokens, 12);
        assert_eq!(lowered.batch_tokens, 20);
        assert_eq!(lowered.total_kv_len, 300);
        assert_eq!(
            lowered.decode_requests[1],
            SpeculativeDecodeInput {
                kv_len: 206,
                query_len: 6,
                committed_rows: 6,
            }
        );
        assert!(
            serde_json::from_str::<PredictGroup>(r#"{"decode_requests": [[105, 6]]}"#).is_err()
        );
        let shorthand: SpeculativePredictGroup =
            serde_json::from_str(r#"{"decode_count": 2}"#).unwrap();
        let err = shorthand.into_arch_group(5, 8192).unwrap_err().to_string();
        assert!(err.contains("average_decode_length"), "got: {err}");
    }

    #[test]
    fn a_case_can_state_the_rows_each_verify_accepts() {
        let lower = |committed: &str| {
            serde_json::from_str::<SpeculativePredictGroup>(&format!(
                r#"{{"decode_requests": [[106, 6], [206, 6]], "committed_rows": {committed}}}"#
            ))
            .unwrap()
            .into_arch_group(5, 8192)
        };
        let rows: Vec<u32> = lower("[1, 4]").unwrap().decode_requests.iter().map(|row| row.committed_rows).collect();
        assert_eq!(rows, [1, 4]);
        for wrong in ["[1]", "[1, 0]", "[1, 7]"] {
            assert!(lower(wrong).unwrap_err().to_string().contains("committed_rows"), "{wrong}");
        }
    }

    /// `decode_count` + `average_decode_length` is `decode_count` full-width
    /// `[average_decode_length, draft_tokens + 1]` pairs.
    #[test]
    fn speculative_shorthand_equals_explicit_full_width_requests() {
        let parse = |json: &str| -> SpeculativeArchGroupInput {
            serde_json::from_str::<SpeculativePredictGroup>(json)
                .unwrap()
                .into_arch_group(7, 131_072)
                .unwrap()
        };
        let shorthand = parse(
            r#"{"prefill_chunk_pairs": [[0, 512]], "decode_count": 3, "average_decode_length": 4096}"#,
        );
        let explicit = parse(
            r#"{"prefill_chunk_pairs": [[0, 512]], "decode_requests": [[4096, 8], [4096, 8], [4096, 8]]}"#,
        );
        assert_eq!(shorthand.decode_requests, explicit.decode_requests);
        assert_eq!(
            (
                shorthand.batch_tokens,
                shorthand.prefill_tokens,
                shorthand.decode_tokens
            ),
            (
                explicit.batch_tokens,
                explicit.prefill_tokens,
                explicit.decode_tokens
            )
        );
        assert_eq!(shorthand.total_kv_len, explicit.total_kv_len);
        assert_eq!(shorthand.prefill_chunk_pairs, explicit.prefill_chunk_pairs);
        assert_eq!(shorthand.decode_tokens, 24);
    }

    #[test]
    fn speculative_shorthand_rejects_both_forms_and_short_contexts() {
        let lower = |json: &str| {
            serde_json::from_str::<SpeculativePredictGroup>(json)
                .unwrap()
                .into_arch_group(7, 131_072)
                .unwrap_err()
                .to_string()
        };
        let both = lower(
            r#"{"decode_requests": [[4096, 8]], "decode_count": 1, "average_decode_length": 4096}"#,
        );
        assert!(both.contains("exactly one"), "got: {both}");
        let alone = lower(r#"{"average_decode_length": 4096}"#);
        assert!(alone.contains("requires decode_count"), "got: {alone}");
        // A verify row of 8 queries needs a context of at least 8.
        let short = lower(r#"{"decode_count": 1, "average_decode_length": 4}"#);
        assert!(short.contains("kv_len 4"), "got: {short}");
        let long = lower(r#"{"decode_count": 1, "average_decode_length": 131073}"#);
        assert!(long.contains("exceeds max_model_len"), "got: {long}");
    }

    #[test]
    fn speculative_prediction_rejects_partial_or_out_of_range_verification() {
        for pair in [[105, 2], [5, 6], [8193, 6]] {
            let group = SpeculativePredictGroup {
                prefill_chunk_pairs: vec![],
                decode_requests: vec![pair],
                ..Default::default()
            };
            assert!(group.into_arch_group(5, 8192).is_err());
        }
        let group = SpeculativePredictGroup {
            prefill_chunk_pairs: vec![[u32::MAX, 1]],
            decode_requests: vec![],
            ..Default::default()
        };
        assert!(group.into_arch_group(5, 8192).is_err());
    }

    #[test]
    fn speculative_prediction_takes_a_verify_row_clipped_at_max_model_len() {
        // vLLM clips the last verifies so the sampled position stays inside
        // max_model_len: a clipped row ends at max_model_len - 1.
        for pair in [[8191, 1], [8191, 5]] {
            let group = SpeculativePredictGroup {
                prefill_chunk_pairs: vec![],
                decode_requests: vec![pair],
                ..Default::default()
            };
            let lowered = group.into_arch_group(5, 8192).unwrap();
            assert_eq!(lowered.decode_tokens, pair[1]);
            assert_eq!(lowered.total_kv_len, pair[0] - pair[1]);
        }
        // A full-width row may end at the limit itself.
        let full = SpeculativePredictGroup {
            prefill_chunk_pairs: vec![],
            decode_requests: vec![[8192, 6]],
            ..Default::default()
        };
        assert_eq!(full.into_arch_group(5, 8192).unwrap().decode_tokens, 6);
        // Clipped anywhere else, empty, or wider than the window is refused.
        for pair in [[8190, 5], [8192, 5], [8191, 0], [8191, 7]] {
            let group = SpeculativePredictGroup {
                prefill_chunk_pairs: vec![],
                decode_requests: vec![pair],
                ..Default::default()
            };
            assert!(group.into_arch_group(5, 8192).is_err(), "{pair:?}");
        }
    }

    #[test]
    fn a_request_longer_than_max_model_len_is_refused_like_a_speculative_one() {
        let decode = group(r#"{"decode_kv_lens": [100, 8193]}"#)
            .into_arch_group(8192)
            .unwrap_err();
        let too_long = decode.downcast_ref::<TooLong>().expect("a TooLong refusal");
        assert_eq!((too_long.max_model_len, too_long.requests), (8192, None));
        assert_eq!(
            decode.to_string(),
            "decode KV length 8193 exceeds max_model_len 8192"
        );
        let prefill = group(r#"{"prefill_chunk_pairs": [[8000, 193]]}"#)
            .into_arch_group(8192)
            .unwrap_err()
            .to_string();
        assert_eq!(
            prefill,
            "prefill context 8000 + 193 = 8193 exceeds max_model_len 8192"
        );
        // The same check, so the same words, on the speculative side.
        let speculative = SpeculativePredictGroup {
            prefill_chunk_pairs: vec![[8000, 193]],
            decode_requests: vec![],
            ..Default::default()
        };
        assert_eq!(
            speculative
                .into_arch_group(5, 8192)
                .unwrap_err()
                .to_string(),
            prefill
        );
        // At the limit is in.
        group(r#"{"prefill_chunk_pairs": [[8000, 192]], "decode_kv_lens": [8192]}"#)
            .into_arch_group(8192)
            .expect("a request of exactly max_model_len fits");
    }

    #[test]
    fn iter_cases_name_the_case_that_does_not_fit() {
        let cases: Vec<PredictCase> = serde_json::from_str(
            r#"[{"groups": [{"decode_kv_lens": [131072]}]},
                {"groups": [{"decode_kv_lens": [99999999]}]}]"#,
        )
        .unwrap();
        let model = crate::test_helpers::FakeModel::for_ms(1.0);
        let err = format!("{:#}", iter_inputs(&model, 131_072, cases).unwrap_err());
        assert_eq!(
            err,
            "case 1: decode KV length 99999999 exceeds max_model_len 131072"
        );
    }

    #[test]
    fn exact_decode_list_is_used_verbatim() {
        let g = group(
            r#"{"prefill_chunk_pairs": [[0, 1025], [1024, 8]], "decode_kv_lens": [100, 200, 300]}"#,
        )
        .into_arch_group(u32::MAX)
        .unwrap();
        // prefill_tokens = Σ append_len; decode from the explicit list.
        assert_eq!(g.prefill_tokens, 1025 + 8);
        assert_eq!(g.decode_tokens, 3);
        assert_eq!(g.total_kv_len, 600);
        assert_eq!(g.batch_tokens, 1025 + 8 + 3);
        assert_eq!(g.prefill_chunk_pairs, vec![(0, 1025), (1024, 8)]);
    }

    #[test]
    fn uniform_shorthand_expands_to_a_flat_decode_list() {
        let g = group(r#"{"decode_count": 4, "average_decode_length": 50}"#)
            .into_arch_group(u32::MAX)
            .unwrap();
        assert_eq!(g.decode_tokens, 4);
        assert_eq!(g.decode_kv_lens, vec![50, 50, 50, 50]);
        assert_eq!(g.total_kv_len, 200);
        assert_eq!(g.prefill_tokens, 0);
    }

    #[test]
    fn a_field_that_would_not_be_priced_is_refused_by_name() {
        let refused = |json: &str| group(json).into_arch_group(u32::MAX).unwrap_err().to_string();
        assert_eq!(refused(r#"{"average_decode_length": 50}"#), "average_decode_length requires decode_count");
        assert_eq!(
            refused(r#"{"decode_kv_lens": [10], "average_decode_length": 50}"#),
            "average_decode_length requires decode_count"
        );
        assert!(refused(r#"{"decode_kv_lens": [10, 0]}"#).contains("decode_kv_lens"));
        assert!(refused(r#"{"prefill_chunk_pairs": [[8, 0]]}"#).contains("prefill_chunk_pairs"));
        assert!(refused(r#"{"prefill_chunk_pairs": [[0, 4294967295], [0, 1]]}"#).contains("prefill token sum overflows"));
        assert!(refused(r#"{"prefill_chunk_pairs": [[0, 4294967295]], "decode_kv_lens": [1]}"#).contains("batch token sum overflows"));
    }

    #[test]
    fn an_attn_case_with_redistributed_prefixes_is_refused() {
        struct OneLayer;
        impl AttnLayerwiseModel for OneLayer {
            fn num_layers(&self) -> u32 {
                1
            }
            fn gpus_per_replica(&self) -> u16 {
                1
            }
            fn attn_to_ffn_bytes_per_token(&self) -> u64 {
                0
            }
            fn attn_cost(&self, _: usize, _: &AttnArchInput, _: &mut Vec<kernel::LeafMetrics>, _: &mut Vec<kernel::LeafMetrics>) -> kernel::LeafMetrics {
                unreachable!("lowering prices nothing")
            }
            fn kv_cache_layout(&self) -> contract::kv_layout::KvCacheLayout {
                unreachable!("lowering reads no layout")
            }
        }
        let case = r#"[{"redistributed_prefix_tokens": [64], "groups": [{"decode_kv_lens": [10]}]}]"#;
        let error = attn_inputs(&OneLayer, 8192, serde_json::from_str(case).unwrap()).unwrap_err().to_string();
        assert!(error.contains("redistributed_prefix_tokens"), "{error}");
    }

    #[test]
    fn both_decode_forms_is_an_error() {
        let err =
            group(r#"{"decode_kv_lens": [10], "decode_count": 1, "average_decode_length": 10}"#)
                .into_arch_group(u32::MAX)
                .unwrap_err()
                .to_string();
        assert!(err.contains("exactly one"), "got: {err}");
    }

    #[test]
    fn decode_count_without_average_is_an_error() {
        let err = group(r#"{"decode_count": 4}"#)
            .into_arch_group(u32::MAX)
            .unwrap_err()
            .to_string();
        assert!(err.contains("average_decode_length"), "got: {err}");
    }

    /// A huge `decode_count` is refused before it is expanded, in both forms
    /// and both case shapes; the bound itself is accepted.
    #[test]
    fn decode_count_past_the_bound_is_refused_before_expanding() {
        let err = group(r#"{"decode_count": 4294967295, "average_decode_length": 8}"#)
            .into_arch_group(u32::MAX)
            .unwrap_err()
            .to_string();
        assert!(err.contains("at most 65536"), "got: {err}");
        let speculative = |count: u32| {
            serde_json::from_str::<SpeculativePredictGroup>(&format!(
                r#"{{"decode_count": {count}, "average_decode_length": 64}}"#
            ))
            .unwrap()
            .into_arch_group(5, 8192)
        };
        let err = speculative(u32::MAX).unwrap_err().to_string();
        assert!(err.contains("at most 65536"), "got: {err}");
        assert_eq!(
            speculative(MAX_DECODE_REQUESTS)
                .unwrap()
                .decode_requests
                .len(),
            MAX_DECODE_REQUESTS as usize
        );
        let explicit = PredictGroup {
            prefill_chunk_pairs: vec![],
            decode_kv_lens: vec![1; MAX_DECODE_REQUESTS as usize + 1],
            decode_count: None,
            average_decode_length: None,
        };
        assert!(explicit.into_arch_group(u32::MAX).is_err());
    }

    /// A group's KV sum past u32 is refused, not wrapped.
    #[test]
    fn decode_kv_sum_past_u32_is_refused() {
        let err = group(r#"{"decode_count": 2, "average_decode_length": 4294967295}"#)
            .into_arch_group(u32::MAX)
            .unwrap_err()
            .to_string();
        assert!(err.contains("overflows u32"), "got: {err}");
    }

    #[test]
    fn group_count_must_match_dp_degree() {
        let case: PredictCase = serde_json::from_str(
            r#"{"groups": [{"decode_count": 1, "average_decode_length": 8}]}"#,
        )
        .unwrap();
        // Model expects 2 DP shards but the case gave 1.
        let err = case.into_groups(2, u32::MAX).unwrap_err().to_string();
        assert!(err.contains("expects 2"), "got: {err}");
    }

    #[test]
    fn model_rejection_names_the_case_before_any_eval() {
        use kernel::LeafMetrics;

        struct ContextCapped(crate::test_helpers::FakeModel);
        impl IterwiseUnifiedModel for ContextCapped {
            fn check_input(&self, batch: &UnifiedArchInput) -> Result<(), String> {
                match batch.groups[0].decode_kv_lens.iter().max() {
                    Some(&context) if context > 8192 => {
                        Err(format!("context {context} exceeds max_model_len 8192"))
                    }
                    _ => Ok(()),
                }
            }
            fn eval_iter(
                &self,
                _batch: &UnifiedArchInput,
                _slots: &mut Vec<LeafMetrics>,
                _scratch: &mut Vec<LeafMetrics>,
            ) -> LeafMetrics {
                unreachable!("a rejected case must not be costed")
            }
            fn kv_cache_layout(&self) -> contract::kv_layout::KvCacheLayout {
                self.0.kv_cache_layout()
            }
            fn gpus_per_replica(&self) -> u16 {
                self.0.gpus_per_replica()
            }
            fn num_attn_dp_groups(&self) -> u16 {
                self.0.num_attn_dp_groups()
            }
        }
        let cases: Vec<PredictCase> = serde_json::from_str(
            r#"[{"groups": [{"decode_kv_lens": [8192]}]},
                {"groups": [{"decode_kv_lens": [16384]}]}]"#,
        )
        .unwrap();
        let model = ContextCapped(crate::test_helpers::FakeModel::for_ms(1.0));
        let err = iter_inputs(&model, u32::MAX, cases)
            .unwrap_err()
            .to_string();
        assert_eq!(err, "case 1: context 16384 exceeds max_model_len 8192");
    }

    #[test]
    fn ffn_case_is_the_input_struct_directly() {
        // The ffn case deserializes straight into `FfnArchInput` — no separate case
        // type, no lowering. Token counts ARE the input.
        let input: FfnArchInput =
            serde_json::from_str(r#"{"tokens_per_group": [256, 256]}"#).unwrap();
        assert_eq!(input.tokens_per_group, vec![256, 256]);
        // deny_unknown_fields rejects stray attention vocabulary the ffn never reads.
        let bad: Result<FfnArchInput, _> =
            serde_json::from_str(r#"{"tokens_per_group": [1], "decode_count": 1}"#);
        assert!(bad.is_err());
    }

    #[test]
    fn unknown_field_in_group_is_rejected() {
        // deny_unknown_fields guards a typo like `decode_kv_len` (missing the `s`).
        let parsed: Result<PredictGroup, _> = serde_json::from_str(r#"{"decode_kv_len": [10]}"#);
        assert!(parsed.is_err());
    }

    #[test]
    fn predict_arch_sel_is_externally_tagged_by_kind() {
        // The generalized config selects the arch family by key; the inner selector
        // keeps its own `type` tag.
        let attn: PredictArchSel = serde_json::from_str(
            r#"{"attn": {"type": "qwen3_attn_tp", "model_config": "qwen3_235b", "fp8": false, "attn_tp_size": 4}}"#,
        )
        .expect("attn variant parses");
        assert!(matches!(attn, PredictArchSel::Attn(_)));

        let spec: PredictArchSel = serde_json::from_str(
            r#"{"speculative_iter": {"type": "glm52_vllm_nvfp4_dsa_moe_speculative", "model_config": "model/config/glm52_nvfp4.json", "ep_size": 4, "nvl_num_gpu": 4, "max_model_len": 8192, "fp8": false, "draft_tokens": 5, "routing": "uniform", "cudagraph_capture_sizes": []}}"#,
        ).unwrap();
        assert!(matches!(spec, PredictArchSel::SpeculativeIter(_)));

        // What is wrong inside the arch is said, not only that no kind matched.
        let unrouted: Result<PredictArchSel, _> = serde_json::from_str(
            r#"{"ffn": {"type": "qwen3_ffn_moe", "model_config": "m.json", "fp8": false}}"#,
        );
        let error = unrouted.unwrap_err().to_string();
        assert!(error.contains("requires `routing`, one of uniform, random"), "{error}");
        let two: Result<PredictArchSel, _> = serde_json::from_str(r#"{"iter": {}, "ffn": {}}"#);
        assert!(two.is_err());

        // An unknown kind is rejected (lists iter/attn/ffn).
        let bad: Result<PredictArchSel, _> = serde_json::from_str(r#"{"bogus": {"type": "x"}}"#);
        assert!(bad.is_err());
    }

    #[test]
    fn predict_arch_sel_uses_the_same_plain_map_in_yaml() {
        let iter: PredictArchSel = serde_yaml::from_str(
            r#"
iter:
  type: llama3_dense
  model_config: model/config/llama3_8b.json
  fp8: false
"#,
        )
        .expect("tag-free YAML iter selector parses");
        assert!(matches!(iter, PredictArchSel::Iter(_)));
    }

    #[test]
    fn predict_config_preserves_backend_overrides() {
        let cfg: PredictConfig = serde_json::from_str(
            r#"{
                "arch": {"iter": {
                    "type": "llama3_dense",
                    "model_config": "model/config/llama3_8b.json",
                    "fp8": false
                }},
                "gpu": "NVIDIA H200",
                "backends": {"main": {
                    "unified.pre_attn.qkv_proj": ["torch_linear"]
                }},
                "log_dir": "logs/predict",
                "cases_file": "cases.json"
            }"#,
        )
        .expect("predict config with backend overrides parses");
        assert_eq!(
            cfg.backends["main"]["unified.pre_attn.qkv_proj"],
            vec!["torch_linear"]
        );
    }
}
