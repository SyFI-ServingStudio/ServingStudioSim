//! What SGLang 9d547e19 decides about a DeepSeek-V4.1 deployment with DSpark on a GPU without NVLink (SM120), and how it turns a step into
//! the batches the program reads. Paths below are under `python/sglang/srt`.
//!
//! A step is a pure decode or a pure prefill. A decode replays two whole CUDA graphs, the draft and the verification. A prefill runs
//! without a graph up to the first layer of the decoder's sliding-window replay; the layers from there on run the last tokens of each
//! request ([`TAIL`]), from a graph once the server is warm.

use anyhow::{ensure, Result};
use common::Fabric;
use contract::kv_layout::{EngineOverhead, KvCacheLayout, KvCachePart, KvElements, KvPrecision, ModelRole, PartStorage};
use contract::SpeculativeArchInput;
use kernel::bridge::DType;
use language::batch::{graph_padded_tokens, DecodeRequest, IterationBatch, RowCountSource};
use serde::Deserialize;

use crate::config::DeepseekV41ModelCfg;
use crate::rules::dspark::DsparkCfg;

pub const GPUS: u32 = 4;

// ───── Names of the batches, conditions and row counts ─────

pub const DRAFT: &str = "draft";
pub const VERIFY: &str = "verify";
pub const PREFILL: &str = "prefill";
/// The rows the layers from the replay's first layer on run in a prefill. Only with `decoder_swa_bounded_replay`; without it they run
/// [`PREFILL`]'s.
pub const TAIL: &str = "tail";

/// The step decodes; otherwise it prefills.
pub const DECODES: &str = "decodes";
pub const PREFILLS: &str = "prefills";
/// Every request's context fits the candidate blocks, so every index layer scores all its keys.
pub const FITS_CANDIDATES: &str = "fits_candidates";
/// The tail runs from a graph, padded.
pub const TAIL_GRAPH: &str = "tail_graph";
/// The tail's rows are not contiguous in the chunk: more than one request.
pub const TAIL_GATHERS: &str = "tail_gathers";

/// Rows that reach experts: a graph's padding rows are masked out of the routing (`layers/moe/topk.py:2004`).
pub const ROUTED_ROWS: RowCountSource = RowCountSource::Named("routed_rows");
pub const PROVIDED_ROW_COUNTS: &[RowCountSource] = &[ROUTED_ROWS];

// ───── The engine's constants ─────

/// `page_size` that V4.1 sets (`arg_groups/model_overrides/deepseek_v4.py`).
pub const PAGE_TOKENS: u32 = 256;
/// A tail graph's row count is a multiple of this (`models/deepseek_v4_replay_tail.py:171`).
const TAIL_GRAPH_ROW_STEP: u32 = 128;
/// `SGLANG_DSV4_DECODER_TAIL_GRAPH_MAX_ROWS` (`environ.py:1931`).
pub const TAIL_GRAPH_MAX_ROWS: u32 = 2048;
/// Up to this many rows a decode graph writes the window KV on a side stream (`_multi_stream_bs_limit`, `models/deepseek_v4.py:1455`).
pub const MULTI_STREAM_MAX_ROWS: u32 = 128;
/// Bytes of one V4 KV row: 448 FP8 values, 64 BF16 values and 8 scale bytes (`SGLANG_DSV4_KV_LAYOUT`, `environ.py:1938`).
const KV_ROW_BYTES: u64 = 584;
/// A page of them is padded to a multiple of this.
const KV_PAGE_ALIGN: u64 = 576;
/// Bytes of one index key: 128 FP4 values and four scale bytes.
const INDEX_KEY_BYTES: u64 = 68;

/// Where the rows of the two Engram tables are. A table in GPU memory (`placement: gpu`) is not offered: 47.2 GiB of table on each of the
/// four cards does not fit beside 73.0 GiB of target and 2.1 GiB of draft in 94.0 GiB, and nothing in the simulator would refuse it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EngramPlacement {
    /// One table in host memory for the four ranks; each reads every column. `--engram-config '{"placement":"cpu","replication":"per_node"}'`.
    HostShared,
    /// [`Self::HostShared`] for the engine, but priced on an approximation: rows of one GPU that reads the whole table from its own process's
    /// anonymous huge pages. Some hosts give shared memory no huge pages, so the shared table cannot be measured there. The other three
    /// ranks' reads of the same host memory are not in these rows.
    HostWholeAnonymous,
    /// Each rank holds a quarter of the rows in host memory, and an all-reduce fills in the others' (`layers/engram.py:1296`). This is what
    /// `SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE=1` selects in 9d547e19 (`environ.py:1990`); in v0.5.23 the same variable shared one table.
    HostPrivate,
}

/// The engine's options that change what is launched. Each is independent of the others.
#[derive(Clone, Debug)]
pub struct SglangEngine {
    pub gpu_name: String,
    pub fabric: Fabric,
    /// Longest context of a request.
    pub max_model_len: u32,
    pub max_running_requests: u32,
    /// Most tokens of one prefill step.
    pub chunked_prefill_size: u32,
    /// Request counts of the draft and verification graphs, ascending.
    pub decode_graph_sizes: Vec<u32>,
    pub draft_tokens: u32,
    /// The layers after the last KV source run only each request's last window of tokens in a prefill.
    pub decoder_swa_bounded_replay: bool,
    /// Most tail rows that run from a graph; 0 never uses one.
    pub tail_graph_max_rows: u32,
    pub engram: EngramPlacement,
}

/// `generate_decode_cuda_graph_batch_sizes` with a draft (`arg_groups/cuda_graph_hook.py:534`).
pub fn default_decode_graph_sizes(max_running_requests: u32) -> Vec<u32> {
    let steps = [(1, 9, 1), (10, 33, 2), (40, 65, 4), (72, 257, 8), (272, max_running_requests.saturating_add(1), 16)];
    let mut sizes: Vec<u32> = steps.into_iter()
        .flat_map(|(first, end, step)| (first..end).step_by(step))
        .filter(|&size| size <= max_running_requests)
        .collect();
    if sizes.last() != Some(&max_running_requests) {
        sizes.push(max_running_requests);
    }
    sizes
}

impl SglangEngine {
    pub fn verify_rows(&self) -> u32 {
        self.draft_tokens + 1
    }

    /// Rows of the largest verification graph.
    pub fn max_verify_rows(&self) -> u32 {
        self.max_running_requests * self.verify_rows()
    }

    /// Most rows of a prefill launch, a tail graph's padding included.
    pub fn max_prefill_rows(&self) -> u32 {
        self.chunked_prefill_size.next_multiple_of(TAIL_GRAPH_ROW_STEP)
    }

    /// Columns of the request-to-token table: the context, the decode reserve and what rounding to pages can add (`mem_cache/allocation_sizing.py:96`).
    pub fn context_capacity(&self) -> u32 {
        self.max_model_len + self.decode_reserve() + PAGE_TOKENS - 1
    }

    /// Tokens the scheduler reserves for a decoding request: two verification steps.
    fn decode_reserve(&self) -> u32 {
        2 * self.verify_rows()
    }

    /// Tokens of the sliding-window cache: what the running requests can hold, two prefill steps, and four cached prefixes per request
    /// (`model_executor/pool_configurator.py:1437`).
    pub fn window_pool_tokens(&self, window: u32) -> u32 {
        let running = self.max_running_requests * (window + window * self.verify_rows() + PAGE_TOKENS + self.decode_reserve());
        let prefills = 2 * self.chunked_prefill_size + PAGE_TOKENS;
        let cached_prefixes = 4 * self.max_running_requests * (window + PAGE_TOKENS);
        (running + prefills + cached_prefixes).next_multiple_of(PAGE_TOKENS)
    }

    pub fn check(&self, model: &DeepseekV41ModelCfg, dspark: &DsparkCfg) -> Result<()> {
        ensure!(self.draft_tokens > 0 && self.max_running_requests > 0 && self.chunked_prefill_size > 0, "draft_tokens, max_running_requests and chunked_prefill_size must be positive");
        ensure!(self.max_model_len > self.verify_rows() && self.max_model_len <= model.max_position_embeddings,
            "max_model_len {} must hold a verification step and be at most the model's {}", self.max_model_len, model.max_position_embeddings);
        ensure!(self.decode_graph_sizes.windows(2).all(|pair| pair[0] < pair[1]) && self.decode_graph_sizes.first().is_some_and(|&size| size > 0),
            "decode_graph_sizes must be positive and ascend, got {:?}", self.decode_graph_sizes);
        ensure!(self.decode_graph_sizes.last() == Some(&self.max_running_requests),
            "the largest of decode_graph_sizes must be max_running_requests {}: a step without a graph makes other launches, which this program does not record; got {:?}",
            self.max_running_requests, self.decode_graph_sizes);
        ensure!(self.tail_graph_max_rows == 0 || self.decoder_swa_bounded_replay, "tail_graph_max_rows only applies with decoder_swa_bounded_replay; set it to 0");
        // Another rank count changes the padded query heads and which GEMM kernels apply.
        for (what, size) in [("attention heads", model.num_attention_heads), ("output groups", model.o_groups), ("experts", model.num_experts),
            ("draft experts", dspark.num_experts), ("vocabulary", model.vocab_size), ("shared expert", model.moe_intermediate_size)] {
            ensure!(size % GPUS == 0, "{size} {what} do not split over {GPUS} GPUs");
        }
        Ok(())
    }

    // ───── Batches ─────

    /// The batches of one step. An error for a step this deployment never runs.
    pub fn iteration_batch(&self, model: &DeepseekV41ModelCfg, input: &SpeculativeArchInput) -> Result<IterationBatch, String> {
        if input.draft_tokens != self.draft_tokens {
            return Err(format!("input draft_tokens {} must match the deployment's {}", input.draft_tokens, self.draft_tokens));
        }
        let [group] = input.groups.as_slice() else { return Err(format!("TP attention takes one group, got {}", input.groups.len())) };
        let (prefills, decodes) = (group.prefill_chunk_pairs.as_slice(), group.decode_requests.as_slice());
        if !prefills.is_empty() && !decodes.is_empty() {
            return Err("SGLang never mixes prefill and decode requests in one step".into());
        }
        if prefills.is_empty() && decodes.is_empty() {
            return Err("a step needs at least one request".into());
        }
        let mut contexts = Vec::with_capacity(decodes.len());
        for (index, request) in decodes.iter().enumerate() {
            request.check_verify_row(self.draft_tokens, self.max_model_len).map_err(|reason| format!("decode request {index}: {reason}"))?;
            contexts.push(request.kv_len - request.query_len);
        }
        for (index, &(prefix, append)) in prefills.iter().enumerate() {
            if append == 0 || prefix + append > self.max_model_len {
                return Err(format!("prefill request {index}: {append} tokens after {prefix} must be 1..={} together", self.max_model_len));
            }
        }
        let requests = (prefills.len() + decodes.len()) as u32;
        if requests > self.max_running_requests {
            return Err(format!("{requests} requests exceed max_running_requests {}", self.max_running_requests));
        }
        let prefill_tokens: u32 = prefills.iter().map(|&(_, append)| append).sum();
        if prefill_tokens > self.chunked_prefill_size {
            return Err(format!("{prefill_tokens} prefill tokens exceed chunked_prefill_size {}", self.chunked_prefill_size));
        }
        if group.prefill_tokens != prefill_tokens || group.decode_tokens != decodes.iter().map(|request| request.query_len).sum::<u32>()
            || group.batch_tokens != group.prefill_tokens + group.decode_tokens {
            return Err("group token accounting is inconsistent".into());
        }
        let batch = IterationBatch::from_speculative_group(group)
            .with_flag(DECODES, !decodes.is_empty())
            .with_flag(PREFILLS, !prefills.is_empty())
            .with_named_batch(DRAFT, self.decode_graph(&contexts, self.draft_tokens))
            .with_named_batch(VERIFY, self.decode_graph(&contexts, self.verify_rows())
                .with_flag(FITS_CANDIDATES, self.fits_candidates(model, &contexts)))
            .with_named_batch(PREFILL, prefill_batch(prefills.to_vec()));
        Ok(if self.decoder_swa_bounded_replay { batch.with_named_batch(TAIL, self.tail_batch(model, prefills)) } else { batch })
    }

    /// A graph of `rows` rows per request. It always runs the full width, also for a request whose context leaves room for fewer rows, and
    /// it runs its padding requests too. Those have a length of one in the engine (`get_cuda_graph_seq_len_fill_value`,
    /// `layers/attention/deepseek_v4_backend.py:3513`); here the shortest context that holds their rows.
    fn decode_graph(&self, contexts: &[u32], rows: u32) -> IterationBatch {
        let live = contexts.len() as u32;
        let requests = if live == 0 { 0 } else { graph_padded_tokens(&self.decode_graph_sizes, live) };
        IterationBatch {
            token_count: live * rows,
            padded_token_count: requests * rows,
            // The graph's sampler and gathers have its own request count.
            request_count: requests,
            decode_requests: contexts.iter()
                .map(|&context| DecodeRequest { kv_len: (context + rows).min(self.max_model_len), query_len: rows, committed_rows: 0 })
                .collect(),
            ..Default::default()
        }.with_whole_graph_replay(rows).with_row_count(name_of(ROUTED_ROWS), live * rows)
    }

    /// `models/deepseek_v4.py` picks the graph variant by the longest context of the step (`graph_variants.py:138`).
    fn fits_candidates(&self, model: &DeepseekV41ModelCfg, contexts: &[u32]) -> bool {
        contexts.iter().all(|&context| context + self.verify_rows() <= candidate_tokens(model))
    }

    fn tail_batch(&self, model: &DeepseekV41ModelCfg, prefills: &[(u32, u32)]) -> IterationBatch {
        let tails: Vec<(u32, u32)> = prefills.iter().map(|&(prefix, append)| {
            let rows = append.min(model.sliding_window);
            (prefix + append - rows, rows)
        }).collect();
        let mut batch = prefill_batch(tails);
        let from_graph = batch.token_count > 0 && batch.token_count <= self.tail_graph_max_rows;
        if from_graph {
            batch.padded_token_count = batch.token_count.next_multiple_of(TAIL_GRAPH_ROW_STEP);
        }
        batch.with_flag(TAIL_GRAPH, from_graph).with_flag(TAIL_GATHERS, prefills.len() > 1)
    }

    // ───── KV cache ─────

    /// What a request holds, on every rank: the latent cache is not split. Read from the engine's source, not compared with a server log.
    pub fn kv_cache_layout(&self, model: &DeepseekV41ModelCfg, dspark: &DsparkCfg) -> KvCacheLayout {
        let sources = |layers: &[u32], ratio: u32| layers.iter().filter(|&&layer| model.compress_ratios[layer as usize] == ratio).count() as u64;
        // Only the layers that write keys hold some; the others read the last writer's.
        let page_bytes = (u64::from(PAGE_TOKENS) * KV_ROW_BYTES).next_multiple_of(KV_PAGE_ALIGN);
        let latent = || KvPrecision::mixed(&[("latent", KvElements::of(DType::Fp8E4m3)), ("rope", KvElements::of(DType::Bf16))]);
        let mut layout = KvCacheLayout::new();
        for (ratio, latent_name, key_name) in [(2, "latent_ratio2", "index_key_ratio2"), (1, "latent_ratio1", "index_key_ratio1")] {
            let layers = sources(&model.kv_source_layer_ids, ratio);
            if layers == 0 {
                continue;
            }
            layout = layout
                .with_part(KvCachePart::compressed(latent_name, ratio, layers * KV_ROW_BYTES, latent())
                    .padded_to(layers * page_bytes / u64::from(PAGE_TOKENS)).replicated(GPUS))
                .with_part(KvCachePart::compressed(key_name, ratio, layers * INDEX_KEY_BYTES, KvPrecision::of(DType::Mxfp4E2m1)).replicated(GPUS));
        }
        let window_layers = u64::from(model.num_layers + dspark.num_draft_layers);
        let window = KvCachePart::sliding_window("window", model.sliding_window, window_layers * KV_ROW_BYTES, latent())
            .held_by(ModelRole::TargetAndDraft)
            .not_prefix_reusable()
            .stored_in(PartStorage::OwnPool)
            .replicated(GPUS);
        // A ratio-2 layer keeps the pending (value, score) rows of a verification step, two fp32 vectors each, in a ring.
        let ring_rows = u64::from((self.verify_rows() + 1).next_power_of_two());
        let ring_bytes = sources(&model.kv_source_layer_ids, 2) * ring_rows * 2 * u64::from(model.head_dim) * 4;
        let window_pool = u64::from(self.window_pool_tokens(model.sliding_window) / PAGE_TOKENS) * page_bytes * window_layers;
        layout.with_part(window)
            .with_part(KvCachePart::per_request("pending_pairs", ring_bytes, KvPrecision::FP32)
                .not_prefix_reusable().stored_in(PartStorage::PreallocatedSlots).replicated(GPUS))
            .with_engine(EngineOverhead {
                block_tokens: Some(PAGE_TOKENS),
                fixed_device_bytes: u64::from(GPUS) * (window_pool + u64::from(self.max_running_requests) * ring_bytes),
            })
    }
}

/// Tokens the published candidate blocks cover; with no longer context the engine scores every key.
pub fn candidate_tokens(model: &DeepseekV41ModelCfg) -> u32 {
    model.candidate_topk_blocks * model.candidate_block_size
}

fn prefill_batch(chunks: Vec<(u32, u32)>) -> IterationBatch {
    let tokens = chunks.iter().map(|&(_, append)| append).sum();
    IterationBatch { token_count: tokens, padded_token_count: tokens, request_count: chunks.len() as u32, prefill_chunk_pairs: chunks, ..Default::default() }
        .with_row_count(name_of(ROUTED_ROWS), tokens)
}

fn name_of(source: RowCountSource) -> &'static str {
    let RowCountSource::Named(name) = source else { unreachable!("only named row counts are given by a batch rule") };
    name
}
