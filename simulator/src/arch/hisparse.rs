//! A rough analytic model of SGLang HiSparse: hierarchical sparse-attention KV
//! offload for a DSA (DeepSeek-V3.2-style) model.
//!
//! Sources: the SGLang HiSparse docs and arXiv 2608.07009.
//!
//! ## What HiSparse does
//!
//! The decode side keeps each request's whole MLA latent cache in host pinned
//! DRAM. The GPU keeps:
//!
//! * the DSA indexer keys for the whole context, for the request's life; and
//! * a fixed per-request LRU device buffer of `buffer_tokens` latent slots per
//!   layer.
//!
//! Each step the indexer picks `top_k` positions per layer; those not in the
//! buffer are copied host -> device over PCIe, then sparse attention reads the
//! buffer. A context that fits in the buffer takes a no-miss fast path. GLM-5.2
//! IndexShare layers let selections be prefetched on a side stream, which hides
//! part of the copy.
//!
//! ## What this module models
//!
//! * **Capacity** ([`HisparseConfig::kv_host_offload`]): per-request GPU bytes
//!   are `ctx * indexer + buffer_tokens * latent` (plus whatever windowed
//!   cache the caller adds); host bytes are `ctx * latent`, capped per KV
//!   partition at its share of the node's host DRAM. The buffer is charged in
//!   full even when `ctx < buffer_tokens`: an upper bound for short requests.
//! * **Misses** ([`HisparseConfig::misses_per_layer`]): a step of verify width
//!   `w` queries `w` positions per request, each with its own top-k. Their
//!   union per layer is assumed to be `U = k (1 + (w - 1)(1 - o))`, `o` the
//!   intra-step overlap of consecutive positions' selections. The miss fraction
//!   of `U` follows the paper's LRU measurements at `r = buffer / U` (see
//!   [`miss_fraction`]). Every attention layer misses: an IndexShare layer
//!   reuses its leader's selection but holds its own latent.
//! * **IO cost** ([`HisparseConfig::rank_step`]): bytes are misses times the
//!   latent bytes per layer-token times the layers; the exposed time is
//!   `exposed_io_fraction * bytes / h2d bandwidth`. Kernels are unchanged. The
//!   device -> host backup of the step's new tokens is asynchronous and not
//!   billed.
//!
//! * **Prefill** ([`HisparsePrefill`], `hisparse_prefill`): how a prefill
//!   chunk reads a prefix whose latent is on the host.
//!   - `none` (default): no IO, the PD-prefill view (a prefill server keeps
//!     its prefix on the GPU, and the decode lane's folded trace presents
//!     its whole context as a 1-token chunk's prefix).
//!   - `union`: per chunk, the selection union `min(prefix, top_k * factor)`
//!     through the decode miss curve; a cheap code option, not calibrated.
//!   - `load_once` (a colocated server): at the round's first chunk the
//!     prefix latent is copied host -> GPU once and stays GPU resident until
//!     the round's prefill finishes. The model charges nothing per chunk; the
//!     worker's KV store reserves the full-context latent at admission
//!     ([`KvHostOffload::prefill_latent_bytes_per_token`]) and moves it on
//!     the host tiers' read channel.
//!
//! ## Calibration caveat
//!
//! The miss curve is three points from one GLM-5.1 trace (k = 2048, 100K
//! context, width-1 decode). The width-`w` union overlap `o` is an assumption,
//! not a measurement.
//!
//! ## Replay-measured misses (optional)
//!
//! With a [`MissTable`] (`hisparse_miss_table`), the misses per layer per
//! request-step come from replaying real GLM-5.3 DSA selections, captured by
//! a teacher-forced prefill over agentic coding transcripts, through an LRU
//! buffer (`tools/dsa-topk-capture/`): a function of context length, verify
//! width and buffer size that already contains the union of the `w` rows.
//! The table also gives the share of misses that land on IndexShare
//! follower layers, known one layer ahead and prefetchable; with
//! `hisparse_prefetch_hidden` (`h`) set, a request's exposed share of its
//! copy is `1 - h * prefetchable` instead of `exposed_io_fraction`. Without a
//! table the analytic curve above is used, unchanged.

use std::sync::Arc;

use serde::Deserialize;

use crate::arch::contract::KvHostOffload;
use crate::timing::slot_input::HisparseH2dIoLog;
use crate::timing::{CostNode, CostTreeBuilder, CoverageFlags, Evaluator, LeafMetrics, Metrics4};

/// The paper's LRU miss fraction of `top_k` per layer per step at buffer /
/// selection ratio 1, 2 and 4 (GLM-5.1, k = 2048, 100K context, width 1).
const MISS_CURVE: [(f64, f64); 3] = [(1.0, 0.30), (2.0, 0.134), (4.0, 0.067)];
/// Below ratio 1 the buffer cannot hold one step's selection and thrashes:
/// `f = 1 - slope * r`, continuous with the curve at `r = 1`.
const THRASH_SLOPE: f64 = 1.0 - MISS_CURVE[0].1;

/// The slot kind of the analytic host -> device IO leaf.
pub const HISPARSE_H2D_IO_KIND: &str = "hisparse_h2d_io";
/// Layout part of the per-request latent buffer an offloading arch keeps on the GPU.
pub const DEVICE_BUFFER_PART: &str = "hisparse_device_buffer";

const fn default_buffer_tokens() -> u32 {
    4096
}
const fn default_top_k() -> u32 {
    2048
}
const fn default_host_dram_gb_per_node() -> f64 {
    2000.0
}
const fn default_h2d_gb_per_s() -> f64 {
    50.0
}
const fn default_half() -> f64 {
    0.5
}

/// How a prefill chunk reads a host-resident prefix (module doc).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum HisparsePrefill {
    #[default]
    None,
    /// Per-chunk selection union `min(prefix, top_k * factor)`.
    Union { factor: f64 },
    /// The prefix latent copied once per round and held until its prefill
    /// ends (the KV store's charge).
    LoadOnce,
}

impl HisparsePrefill {
    /// Parse `hisparse_prefill` (`none` | `union` | `load_once`) with the
    /// union factor (default 4).
    pub fn parse(mode: Option<&str>, union_factor: Option<f64>) -> Result<Self, String> {
        match mode.unwrap_or("none") {
            "none" => Ok(Self::None),
            "union" => Ok(Self::Union {
                factor: union_factor.unwrap_or(4.0),
            }),
            "load_once" => Ok(Self::LoadOnce),
            other => Err(format!(
                "hisparse_prefill must be none, union or load_once, got {other}"
            )),
        }
    }
}

/// HiSparse parameters, from the arch's `hisparse_*` params
/// (`IterArchSel::hisparse`). Absent: the cache is GPU resident.
#[derive(Clone, Debug, PartialEq)]
pub struct HisparseConfig {
    /// Per-request LRU device buffer, in latent token slots per layer.
    pub buffer_tokens: u32,
    /// DSA indexer selection per layer per query position.
    pub top_k: u32,
    /// Host DRAM per node available to the offloaded latent cache, in GB (1e9).
    pub host_dram_gb_per_node: f64,
    /// GPUs sharing one node's host DRAM. Default: the arch's NVLink domain
    /// (`nvl_num_gpu`), which is one node on an HGX B200.
    pub gpus_per_node: Option<u16>,
    /// Effective host -> device bandwidth per GPU, GB/s (B200 PCIe Gen5 x16).
    pub h2d_gb_per_s: f64,
    /// Share of the copy not hidden by the IndexShare side-stream prefetch.
    pub exposed_io_fraction: f64,
    /// Overlap of consecutive query positions' top-k inside one verify step.
    pub intra_step_overlap: f64,
    /// Replay-measured misses; `None` keeps the analytic curve.
    pub miss_table: Option<Arc<MissTable>>,
    /// Share of the prefetchable (IndexShare follower) misses the side-stream
    /// prefetch hides. `Some` (table only) replaces `exposed_io_fraction` by
    /// `1 - prefetch_hidden * prefetchable_fraction` per request.
    pub prefetch_hidden: Option<f64>,
    /// How prefill chunks read a host-resident prefix.
    pub prefill: HisparsePrefill,
    /// Measured decode kernel cost (`hisparse_kernel_model`); `Some` prices a
    /// rank's decode misses with it instead of `bytes / h2d_gb_per_s`.
    pub kernel_model: Option<KernelModel>,
}

/// Exposed decode cost of a measured HiSparse kernel per rank-step, in us:
/// `anchors * (const + per_request * R + per_miss_row * R m) + follower_alpha *
/// max(0, R m - follower_knee)`, with `R` the rank's offloaded decode requests
/// and `R m` their misses per layer summed (one 78-layer step; fitted from the
/// frozen evaluator, `tools/hisparse-real/eval`).
#[derive(Clone, Debug, PartialEq)]
pub struct KernelModel {
    pub source: String,
    pub anchors: f64,
    pub anchor_const_us: f64,
    pub anchor_per_request_us: f64,
    pub anchor_per_miss_row_us: f64,
    pub follower_alpha_us: f64,
    pub follower_knee: f64,
}

impl KernelModel {
    /// Load `path` (the evaluator's `costmodel_*.json`) at the `by_buffer`
    /// entry closest to `buffer_tokens`.
    pub fn load(path: &str, buffer_tokens: u32) -> Result<Self, String> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("reading hisparse kernel model {path}: {e}"))?;
        let v: serde_json::Value = serde_json::from_str(&text)
            .map_err(|e| format!("parsing hisparse kernel model {path}: {e}"))?;
        let by = v["by_buffer"].as_object().ok_or(format!("{path}: no by_buffer"))?;
        let (key, e) = by
            .iter()
            .min_by_key(|(k, _)| k.parse::<i64>().map_or(i64::MAX, |b| (b - i64::from(buffer_tokens)).abs()))
            .ok_or(format!("{path}: empty by_buffer"))?;
        let f = |x: &serde_json::Value, what: &str| {
            x.as_f64().ok_or(format!("{path}: by_buffer.{key}: missing {what}"))
        };
        Ok(Self {
            source: format!("{} [B={key}]", v["candidate"].as_str().unwrap_or(path)),
            anchors: v["anchors"].as_f64().unwrap_or(21.0),
            anchor_const_us: f(&e["anchor"]["const"], "anchor.const")?,
            anchor_per_request_us: f(&e["anchor"]["per_request"], "anchor.per_request")?,
            anchor_per_miss_row_us: f(&e["anchor"]["per_miss_row"], "anchor.per_miss_row")?,
            follower_alpha_us: f(&e["follower"]["alpha_us_per_Rm"], "follower.alpha_us_per_Rm")?,
            follower_knee: f(&e["follower"]["knee_Rm"], "follower.knee_Rm")?,
        })
    }

    /// Exposed ms for `requests` offloaded decode requests with `rm` misses per
    /// layer summed over them.
    pub fn exposed_ms(&self, requests: u32, rm: f64) -> f64 {
        if requests == 0 {
            return 0.0;
        }
        let r = f64::from(requests);
        let anchor = self.anchors
            * (self.anchor_const_us + self.anchor_per_request_us * r + self.anchor_per_miss_row_us * rm);
        let follower = self.follower_alpha_us * (rm - self.follower_knee).max(0.0);
        (anchor + follower) * 1e-3
    }
}

impl Default for HisparseConfig {
    fn default() -> Self {
        Self {
            buffer_tokens: default_buffer_tokens(),
            top_k: default_top_k(),
            host_dram_gb_per_node: default_host_dram_gb_per_node(),
            gpus_per_node: None,
            h2d_gb_per_s: default_h2d_gb_per_s(),
            exposed_io_fraction: default_half(),
            intra_step_overlap: default_half(),
            miss_table: None,
            prefetch_hidden: None,
            prefill: HisparsePrefill::None,
            kernel_model: None,
        }
    }
}

/// Misses per layer per request-step, measured by replaying captured DSA
/// selections through an LRU buffer (`tools/dsa-topk-capture/miss_table.py`).
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct MissTable {
    /// Where the numbers come from (transcripts, model, replay policy).
    pub source: String,
    /// The indexer top-k the selections were captured at.
    pub top_k: u32,
    /// Verify widths (query rows per request-step), ascending.
    pub widths: Vec<u32>,
    /// Context lengths the values are given at, ascending.
    pub ctx_points: Vec<f64>,
    /// One block per replayed buffer size.
    pub buffers: Vec<MissTableBuffer>,
}

/// One buffer size's measurements, indexed `[width][ctx point]`.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct MissTableBuffer {
    pub buffer_tokens: u32,
    /// Misses per layer (mean over all attention layers) per request-step.
    pub misses_per_layer: Vec<Vec<f64>>,
    /// Share of those misses on IndexShare follower layers.
    pub prefetchable_fraction: Vec<Vec<f64>>,
}

/// Piecewise-linear interpolation of `ys` over ascending `xs`, clamped.
fn interp(xs: &[f64], ys: &[f64], x: f64) -> f64 {
    if x <= xs[0] {
        return ys[0];
    }
    for i in 1..xs.len() {
        if x <= xs[i] {
            let t = (x - xs[i - 1]) / (xs[i] - xs[i - 1]);
            return ys[i - 1] + t * (ys[i] - ys[i - 1]);
        }
    }
    ys[ys.len() - 1]
}

impl MissTable {
    /// Read and check a table from a JSON file.
    pub fn load(path: &str) -> Result<Self, String> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("reading hisparse miss table {path}: {e}"))?;
        let table: Self = serde_json::from_str(&text)
            .map_err(|e| format!("parsing hisparse miss table {path}: {e}"))?;
        table
            .check()
            .map_err(|e| format!("hisparse miss table {path}: {e}"))?;
        Ok(table)
    }

    fn check(&self) -> Result<(), String> {
        let ascending = |v: &[f64]| v.windows(2).all(|p| p[0] < p[1]);
        let widths: Vec<f64> = self.widths.iter().map(|&w| f64::from(w)).collect();
        if self.widths.is_empty() || self.ctx_points.is_empty() || self.buffers.is_empty() {
            return Err("empty axis".into());
        }
        if !ascending(&widths) || !ascending(&self.ctx_points) || self.widths[0] == 0 {
            return Err("widths and ctx_points must ascend (widths from 1)".into());
        }
        for b in &self.buffers {
            for grid in [&b.misses_per_layer, &b.prefetchable_fraction] {
                if grid.len() != self.widths.len()
                    || grid.iter().any(|row| {
                        row.len() != self.ctx_points.len()
                            || row.iter().any(|v| !v.is_finite() || *v < 0.0)
                    })
                {
                    return Err(format!("buffer {}: grid shape or value", b.buffer_tokens));
                }
            }
            if b.prefetchable_fraction.iter().flatten().any(|v| *v > 1.0) {
                return Err(format!("buffer {}: fraction above 1", b.buffer_tokens));
            }
        }
        Ok(())
    }

    fn buffer(&self, buffer_tokens: u32) -> Option<&MissTableBuffer> {
        self.buffers
            .iter()
            .find(|b| b.buffer_tokens == buffer_tokens)
    }

    /// `(misses per layer, prefetchable fraction)` for one request-step at
    /// `context` and `width`: linear in context between the table's points and
    /// in width between its widths, clamped at both ends of each axis.
    pub fn lookup(&self, buffer_tokens: u32, context: u32, width: u32) -> (f64, f64) {
        let b = self
            .buffer(buffer_tokens)
            .unwrap_or_else(|| panic!("miss table has no buffer {buffer_tokens}"));
        let at = |grid: &[Vec<f64>]| {
            let per_width: Vec<f64> = grid
                .iter()
                .map(|row| interp(&self.ctx_points, row, f64::from(context)))
                .collect();
            let widths: Vec<f64> = self.widths.iter().map(|&w| f64::from(w)).collect();
            interp(&widths, &per_width, f64::from(width))
        };
        (at(&b.misses_per_layer), at(&b.prefetchable_fraction))
    }
}

/// LRU miss fraction of the per-layer selection union at `ratio = buffer /
/// union`.
///
/// `ratio < 1`: `1 - 0.70 ratio` (the buffer thrashes). `1 <= ratio <= 4`:
/// piecewise log-log interpolation through the paper's three points, so each
/// segment is a power law (the 2 -> 4 segment is exactly `1 / ratio`).
/// `ratio > 4`: clamped at the last point, 0.067 -- no extrapolation.
pub fn miss_fraction(ratio: f64) -> f64 {
    assert!(ratio.is_finite() && ratio >= 0.0, "buffer ratio {ratio}");
    if ratio < MISS_CURVE[0].0 {
        return 1.0 - THRASH_SLOPE * ratio;
    }
    for pair in MISS_CURVE.windows(2) {
        let ((r0, f0), (r1, f1)) = (pair[0], pair[1]);
        if ratio <= r1 {
            let t = (ratio / r0).ln() / (r1 / r0).ln();
            return (f0.ln() + t * (f1 / f0).ln()).exp();
        }
    }
    MISS_CURVE[MISS_CURVE.len() - 1].1
}

/// One rank's HiSparse work in one step.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct HisparseRankStep {
    /// Decode requests on the rank.
    pub decode_requests: u32,
    /// Those whose context exceeds the buffer (the rest take the fast path).
    pub offloaded_requests: u32,
    /// Sum of the decode requests' KV lengths (the host tier's occupancy).
    pub context_tokens: u64,
    /// Misses per layer, summed over the rank's requests (decode and prefill).
    pub misses_per_layer: f64,
    /// The prefill chunks' share of `misses_per_layer`.
    pub prefill_misses_per_layer: f64,
    /// Host -> device bytes over all layers.
    pub io_bytes: f64,
    /// Exposed copy time added to the step.
    pub exposed_ms: f64,
}

impl HisparseConfig {
    /// Distinct positions one request selects per layer in a step of `width`
    /// query rows: `k (1 + (width - 1)(1 - overlap))`.
    pub fn selection_union(&self, width: u32) -> f64 {
        assert!(width >= 1, "a step queries at least one position");
        let extra = f64::from(width - 1) * (1.0 - self.intra_step_overlap);
        f64::from(self.top_k) * (1.0 + extra)
    }

    /// Host -> device misses per layer for one request of `context` tokens in
    /// a step of `width` query rows; zero when the context fits the buffer.
    pub fn misses_per_layer(&self, context: u32, width: u32) -> f64 {
        self.misses_and_prefetchable(context, width).0
    }

    /// Misses per layer and the prefetchable share of them (0 on the analytic
    /// curve, which has no notion of it).
    pub fn misses_and_prefetchable(&self, context: u32, width: u32) -> (f64, f64) {
        if context <= self.buffer_tokens {
            return (0.0, 0.0);
        }
        if let Some(table) = &self.miss_table {
            return table.lookup(self.buffer_tokens, context, width);
        }
        (self.analytic_misses_per_layer(width), 0.0)
    }

    fn analytic_misses_per_layer(&self, width: u32) -> f64 {
        let union = self.selection_union(width);
        miss_fraction(f64::from(self.buffer_tokens) / union) * union
    }

    /// Host -> device misses per layer for one prefill chunk of `append` rows
    /// over `prefix` cached tokens. Only `union` charges here: zero when the
    /// prefix fits the buffer, else the decode miss curve over
    /// `min(prefix, top_k * factor)`.
    pub fn prefill_misses_per_layer(&self, prefix: u32, append: u32) -> f64 {
        let HisparsePrefill::Union { factor } = self.prefill else {
            return 0.0;
        };
        if prefix <= self.buffer_tokens || append == 0 {
            return 0.0;
        }
        let union = (f64::from(self.top_k) * factor).min(f64::from(prefix));
        miss_fraction(f64::from(self.buffer_tokens) / union) * union
    }

    /// Reject a config no step or capacity can be priced from: a zero buffer
    /// or top-k, a non-positive bandwidth or host DRAM, or a fraction outside
    /// `0..=1`.
    pub fn validate(&self) -> Result<(), String> {
        let unit = |value: f64| (0.0..=1.0).contains(&value);
        if self.buffer_tokens == 0
            || self.top_k == 0
            || !(self.h2d_gb_per_s > 0.0)
            || !(self.host_dram_gb_per_node > 0.0)
            || !unit(self.exposed_io_fraction)
            || !unit(self.intra_step_overlap)
            || self.prefetch_hidden.is_some_and(|h| !unit(h))
            || matches!(self.prefill, HisparsePrefill::Union { factor } if !(factor >= 1.0))
        {
            return Err(format!("invalid hisparse config {self:?}"));
        }
        if let Some(table) = &self.miss_table {
            if table.top_k != self.top_k || table.buffer(self.buffer_tokens).is_none() {
                return Err(format!(
                    "hisparse miss table ({}) has top_k {} and buffers {:?}; this config wants \
                     top_k {} and buffer {}",
                    table.source,
                    table.top_k,
                    table
                        .buffers
                        .iter()
                        .map(|b| b.buffer_tokens)
                        .collect::<Vec<_>>(),
                    self.top_k,
                    self.buffer_tokens
                ));
            }
        } else if self.prefetch_hidden.is_some() {
            return Err("hisparse_prefetch_hidden needs hisparse_miss_table".into());
        }
        Ok(())
    }

    /// GPUs one node's host DRAM is split across.
    fn gpus_per_node(&self, nvl_num_gpu: u16) -> u16 {
        self.gpus_per_node.unwrap_or(nvl_num_gpu).max(1)
    }

    /// Capacity facts for one KV partition of `gpus_per_partition` GPUs.
    /// `latent_bytes_per_token` is the latent over every layer on that
    /// partition; `extra_device_bytes_per_request` any further fixed GPU cache
    /// (a windowed draft).
    pub fn kv_host_offload(
        &self,
        latent_bytes_per_token: u64,
        extra_device_bytes_per_request: u64,
        nvl_num_gpu: u16,
        gpus_per_partition: u16,
    ) -> KvHostOffload {
        let host_bytes_per_gpu =
            self.host_dram_gb_per_node * 1e9 / f64::from(self.gpus_per_node(nvl_num_gpu));
        KvHostOffload {
            device_bytes_per_request: u64::from(self.buffer_tokens) * latent_bytes_per_token
                + extra_device_bytes_per_request,
            host_bytes_per_token: latent_bytes_per_token,
            host_bytes_per_partition: (host_bytes_per_gpu * f64::from(gpus_per_partition)) as u64,
            prefill_latent_bytes_per_token: match self.prefill {
                HisparsePrefill::LoadOnce => latent_bytes_per_token,
                HisparsePrefill::None | HisparsePrefill::Union { .. } => 0,
            },
        }
    }

    /// One rank's step: `decode_kv_lens` are its decode requests' KV lengths,
    /// `width` the query rows each presents, `prefill_chunks` its `(prefix,
    /// append)` prefill chunks, `latent_bytes_per_layer_token` and `layers`
    /// the latent cache shape.
    pub fn rank_step(
        &self,
        decode_kv_lens: &[u32],
        width: u32,
        prefill_chunks: &[(u32, u32)],
        latent_bytes_per_layer_token: u64,
        layers: u32,
    ) -> HisparseRankStep {
        let mut step = HisparseRankStep {
            decode_requests: decode_kv_lens.len() as u32,
            ..HisparseRankStep::default()
        };
        // Misses weighted by each request's exposed share (table +
        // prefetch_hidden only; otherwise one fraction for the whole step).
        let mut exposed_misses = 0.0;
        for &context in decode_kv_lens {
            step.context_tokens += u64::from(context);
            let (misses, prefetchable) = self.misses_and_prefetchable(context, width);
            if misses > 0.0 {
                step.offloaded_requests += 1;
                step.misses_per_layer += misses;
                if let Some(hidden) = self.prefetch_hidden {
                    exposed_misses += misses * (1.0 - hidden * prefetchable);
                }
            }
        }
        // Kept in this operation order so the analytic path stays bit-identical.
        for &(prefix, append) in prefill_chunks {
            step.prefill_misses_per_layer += self.prefill_misses_per_layer(prefix, append);
        }
        step.misses_per_layer += step.prefill_misses_per_layer;
        step.io_bytes =
            step.misses_per_layer * latent_bytes_per_layer_token as f64 * f64::from(layers);
        let exposed_bytes = match self.prefetch_hidden {
            Some(_) => exposed_misses * latent_bytes_per_layer_token as f64 * f64::from(layers),
            None => self.exposed_io_fraction * step.io_bytes,
        };
        step.exposed_ms = match &self.kernel_model {
            None => exposed_bytes / (self.h2d_gb_per_s * 1e9) * 1e3,
            Some(km) => {
                // Decode misses through the measured kernel; prefill misses keep
                // the bandwidth pricing (the kernel model is decode-only).
                let decode_rm = step.misses_per_layer - step.prefill_misses_per_layer;
                let prefill_bytes = step.prefill_misses_per_layer
                    * latent_bytes_per_layer_token as f64
                    * f64::from(layers);
                km.exposed_ms(step.offloaded_requests, decode_rm)
                    + self.exposed_io_fraction * prefill_bytes / (self.h2d_gb_per_s * 1e9) * 1e3
            }
        };
        step
    }

    /// One leaf per rank under a `Max` over ranks: the ranks meet at the next
    /// expert-parallel collective, so the slowest rank's copy is exposed.
    pub fn compile(&self, name: &str, ranks: u16, builder: &mut CostTreeBuilder) -> CostNode {
        let mut config = serde_json::json!({
            "backends": [],
            "buffer_tokens": self.buffer_tokens,
            "top_k": self.top_k,
            "h2d_gb_per_s": self.h2d_gb_per_s,
            "exposed_io_fraction": self.exposed_io_fraction,
            "intra_step_overlap": self.intra_step_overlap,
        });
        let mut label = match &self.miss_table {
            None => format!(
                "hisparse host->device miss copy [analytic; B={} k={}; {}x exposed at {} GB/s; \
                 Max over DP ranks]",
                self.buffer_tokens, self.top_k, self.exposed_io_fraction, self.h2d_gb_per_s
            ),
            Some(table) => {
                config["miss_table"] = serde_json::json!(table.source);
                config["prefetch_hidden"] = serde_json::json!(self.prefetch_hidden);
                let exposed = match self.prefetch_hidden {
                    Some(h) => format!("1-{h}*prefetchable exposed"),
                    None => format!("{}x exposed", self.exposed_io_fraction),
                };
                format!(
                    "hisparse host->device miss copy [replay table; B={} k={}; {exposed} at {} \
                     GB/s; Max over DP ranks]",
                    self.buffer_tokens, self.top_k, self.h2d_gb_per_s
                )
            }
        };
        if let Some(km) = &self.kernel_model {
            config["kernel_model"] = serde_json::json!(km.source);
            label = format!("{label} [decode priced by measured kernel: {}]", km.source);
        }
        CostNode::Labeled {
            label,
            child: Box::new(CostNode::Max {
                overlap: 1.0,
                children: (0..ranks)
                    .map(|_| {
                        builder.leaf(
                            format!("{name}.hisparse.h2d_miss_io"),
                            HISPARSE_H2D_IO_KIND,
                            config.clone(),
                        )
                    })
                    .collect(),
            }),
        }
    }
}

/// Push one rank's leaf, in [`HisparseConfig::compile`] order.
pub fn push_rank_step(step: HisparseRankStep, ev: &mut Evaluator) {
    let metrics = LeafMetrics {
        m: Metrics4 {
            time_ms: step.exposed_ms as f32,
            flops: 0.0,
            bytes: step.io_bytes as f32,
            energy_j: 0.0,
        },
        coverage: CoverageFlags::EMPTY,
        backend_index: LeafMetrics::NO_BACKEND,
    };
    ev.push(metrics, || {
        HisparseH2dIoLog {
            decode_requests: step.decode_requests,
            offloaded_requests: step.offloaded_requests,
            context_tokens: step.context_tokens,
            misses_per_layer: step.misses_per_layer,
            io_bytes: step.io_bytes,
        }
        .into()
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() <= 1e-9 * b.abs().max(1.0)
    }

    #[test]
    fn the_miss_curve_passes_through_the_paper_points_and_clamps() {
        assert!(close(miss_fraction(1.0), 0.30));
        assert!(close(miss_fraction(2.0), 0.134));
        assert!(close(miss_fraction(4.0), 0.067));
        assert!(close(miss_fraction(8.0), 0.067));
        // Thrash branch, continuous at 1.
        assert!(close(miss_fraction(0.0), 1.0));
        assert!(close(miss_fraction(0.5), 0.65));
        // The 2 -> 4 segment is 1 / r.
        assert!(close(miss_fraction(3.0), 0.134 * 2.0 / 3.0));
        // Monotone non-increasing.
        let mut last = f64::INFINITY;
        for i in 0..=100 {
            let f = miss_fraction(f64::from(i) * 0.06);
            assert!(f <= last + 1e-12);
            last = f;
        }
    }

    #[test]
    fn width_one_reproduces_the_paper() {
        let at = |buffer_tokens| HisparseConfig {
            buffer_tokens,
            ..HisparseConfig::default()
        };
        // r = B / k at width 1.
        assert!(close(at(2048).misses_per_layer(100_000, 1), 0.30 * 2048.0));
        assert!(close(at(4096).misses_per_layer(100_000, 1), 0.134 * 2048.0));
        assert_eq!(at(4096).misses_per_layer(100_000, 1).round(), 274.0);
        assert!(close(at(8192).misses_per_layer(100_000, 1), 0.067 * 2048.0));
        // A context that fits the buffer never misses.
        assert_eq!(at(4096).misses_per_layer(4096, 1), 0.0);
        assert_eq!(at(4096).misses_per_layer(4096, 8), 0.0);
    }

    #[test]
    fn verify_widths_grow_the_union_and_the_misses() {
        let at = |buffer_tokens| HisparseConfig {
            buffer_tokens,
            ..HisparseConfig::default()
        };
        // w = 4: U = 2048 * 2.5 = 5120.
        let u4 = 5120.0;
        assert!(close(at(4096).selection_union(4), u4));
        // B = 4096: r = 0.8 thrashes, f = 1 - 0.7 * 0.8 = 0.44.
        assert!(close(at(4096).misses_per_layer(100_000, 4), 0.44 * u4));
        // B = 8192: r = 1.6, log-log between (1, .30) and (2, .134).
        let f = (0.30_f64.ln() + (1.6_f64).log2() * (0.134_f64 / 0.30).ln()).exp();
        assert!(close(at(8192).misses_per_layer(100_000, 4), f * u4));
        // w = 8: U = 2048 * 4.5 = 9216.
        let u8 = 9216.0;
        assert!(close(at(8192).selection_union(8), u8));
        let r = 4096.0 / u8;
        assert!(close(
            at(4096).misses_per_layer(100_000, 8),
            (1.0 - 0.7 * r) * u8
        ));
        let r = 8192.0 / u8;
        assert!(close(
            at(8192).misses_per_layer(100_000, 8),
            (1.0 - 0.7 * r) * u8
        ));
        // More query rows never miss less.
        for buffer in [4096, 8192] {
            let mut last = 0.0;
            for width in 1..=8 {
                let misses = at(buffer).misses_per_layer(100_000, width);
                assert!(misses >= last);
                last = misses;
            }
        }
    }

    #[test]
    fn capacity_splits_the_node_host_dram_and_charges_the_buffer() {
        let config = HisparseConfig::default();
        let offload = config.kv_host_offload(44_928, 25_165_824, 8, 1);
        assert_eq!(offload.device_bytes_per_request, 4096 * 44_928 + 25_165_824);
        assert_eq!(offload.host_bytes_per_token, 44_928);
        assert_eq!(offload.host_bytes_per_partition, 250_000_000_000);
        let explicit = HisparseConfig {
            gpus_per_node: Some(4),
            ..HisparseConfig::default()
        };
        assert_eq!(
            explicit
                .kv_host_offload(44_928, 0, 8, 2)
                .host_bytes_per_partition,
            1_000_000_000_000
        );
    }

    #[test]
    fn a_rank_step_sums_misses_and_bills_the_exposed_share() {
        let config = HisparseConfig::default();
        let step = config.rank_step(&[100_000, 1_000, 200_000], 1, &[], 576, 78);
        assert_eq!(step.decode_requests, 3);
        assert_eq!(step.offloaded_requests, 2);
        assert_eq!(step.context_tokens, 301_000);
        assert!(close(step.misses_per_layer, 2.0 * 0.134 * 2048.0));
        let bytes = step.misses_per_layer * 576.0 * 78.0;
        assert!(close(step.io_bytes, bytes));
        assert!(close(step.exposed_ms, 0.5 * bytes / 50e9 * 1e3));
        assert_eq!(
            config.rank_step(&[], 8, &[], 576, 78),
            HisparseRankStep::default()
        );
    }

    fn table() -> MissTable {
        MissTable {
            source: "test".into(),
            top_k: 2048,
            widths: vec![1, 8],
            ctx_points: vec![60_000.0, 100_000.0],
            buffers: vec![MissTableBuffer {
                buffer_tokens: 49_152,
                misses_per_layer: vec![vec![100.0, 200.0], vec![500.0, 900.0]],
                prefetchable_fraction: vec![vec![0.7, 0.7], vec![0.7, 0.8]],
            }],
        }
    }

    #[test]
    fn the_kernel_model_prices_decode_misses_and_keeps_prefill_on_bandwidth() {
        let km = KernelModel {
            source: "t".into(),
            anchors: 21.0,
            anchor_const_us: 8.0,
            anchor_per_request_us: 0.18,
            anchor_per_miss_row_us: 0.0129,
            follower_alpha_us: 1.09,
            follower_knee: 1800.0,
        };
        // R16 m50: 21*(8 + 2.88 + 0.0129*800) us, follower hidden.
        assert!(close(km.exposed_ms(16, 800.0), 21.0 * (8.0 + 2.88 + 0.0129 * 800.0) * 1e-3));
        // R16 m150: R m = 2400 is past the knee.
        let want = 21.0 * (8.0 + 2.88 + 0.0129 * 2400.0) * 1e-3 + 1.09 * 600.0 * 1e-3;
        assert!(close(km.exposed_ms(16, 2400.0), want));
        assert_eq!(km.exposed_ms(0, 0.0), 0.0);
        let config = HisparseConfig { kernel_model: Some(km.clone()), ..with_table(None) };
        let step = config.rank_step(&[100_000; 16], 8, &[], 576, 78);
        let rm = step.misses_per_layer - step.prefill_misses_per_layer;
        assert!(close(step.exposed_ms, km.exposed_ms(16, rm)));
    }

    fn with_table(prefetch_hidden: Option<f64>) -> HisparseConfig {
        HisparseConfig {
            buffer_tokens: 49_152,
            miss_table: Some(Arc::new(table())),
            prefetch_hidden,
            ..HisparseConfig::default()
        }
    }

    #[test]
    fn the_miss_table_interpolates_in_context_and_width_and_clamps() {
        let c = with_table(None);
        assert!(c.validate().is_ok());
        // Fast path below the buffer, whatever the table says.
        assert_eq!(c.misses_and_prefetchable(49_152, 8), (0.0, 0.0));
        // On the grid.
        assert!(close(c.misses_per_layer(60_000, 1), 100.0));
        assert!(close(c.misses_per_layer(100_000, 8), 900.0));
        // Linear in context, clamped outside.
        assert!(close(c.misses_per_layer(80_000, 1), 150.0));
        assert!(close(c.misses_per_layer(50_000, 1), 100.0));
        assert!(close(c.misses_per_layer(300_000, 8), 900.0));
        // Linear in width: w = 4 is 3/7 of the way from 1 to 8.
        let m = c.misses_and_prefetchable(100_000, 4);
        assert!(close(m.0, 200.0 + 3.0 / 7.0 * 700.0));
        assert!(close(m.1, 0.7 + 3.0 / 7.0 * 0.1));
    }

    #[test]
    fn a_table_rank_step_bills_the_unprefetched_share() {
        // Without prefetch_hidden the old exposed fraction applies.
        let step = with_table(None).rank_step(&[100_000, 1_000], 8, &[], 576, 78);
        assert_eq!(step.offloaded_requests, 1);
        assert!(close(step.misses_per_layer, 900.0));
        assert!(close(step.io_bytes, 900.0 * 576.0 * 78.0));
        assert!(close(step.exposed_ms, 0.5 * step.io_bytes / 50e9 * 1e3));
        // Fully hidden prefetch exposes only the leader layers' 20%.
        let step = with_table(Some(1.0)).rank_step(&[100_000], 8, &[], 576, 78);
        assert!(close(step.exposed_ms, 0.2 * step.io_bytes / 50e9 * 1e3));
        let step = with_table(Some(0.0)).rank_step(&[100_000], 8, &[], 576, 78);
        assert!(close(step.exposed_ms, step.io_bytes / 50e9 * 1e3));
    }

    #[test]
    fn a_table_must_cover_the_buffer_and_top_k() {
        let wrong_buffer = HisparseConfig {
            buffer_tokens: 4096,
            ..with_table(None)
        };
        assert!(wrong_buffer.validate().is_err());
        let wrong_k = HisparseConfig {
            top_k: 1024,
            ..with_table(None)
        };
        assert!(wrong_k.validate().is_err());
        let hidden_without_table = HisparseConfig {
            prefetch_hidden: Some(1.0),
            ..HisparseConfig::default()
        };
        assert!(hidden_without_table.validate().is_err());
        let mut bad = table();
        bad.buffers[0].misses_per_layer[0].pop();
        assert!(bad.check().is_err());
    }

    #[test]
    fn the_shipped_glm53_table_loads() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/model/hisparse/glm53_swe_rebench_lru_cold.json"
        );
        let table = MissTable::load(path).unwrap();
        assert_eq!(table.top_k, 2048);
        assert!(table.buffer(49_152).is_some());
    }

    #[test]
    fn only_union_prefill_charges_per_chunk() {
        let at = |prefill| HisparseConfig {
            buffer_tokens: 49_152,
            prefill,
            ..HisparseConfig::default()
        };
        // none and load_once charge no chunk IO in the model.
        for prefill in [HisparsePrefill::None, HisparsePrefill::LoadOnce] {
            assert_eq!(at(prefill).prefill_misses_per_layer(200_000, 2048), 0.0);
        }
        let union4 = at(HisparsePrefill::Union { factor: 4.0 });
        // A prefix that fits the buffer, or no prefix, never misses.
        assert_eq!(union4.prefill_misses_per_layer(49_152, 8192), 0.0);
        assert_eq!(union4.prefill_misses_per_layer(0, 8192), 0.0);
        // U = 2048 * 4 = 8192, r = 6 > 4: clamped at 0.067.
        assert!(close(
            union4.prefill_misses_per_layer(200_000, 2048),
            0.067 * 8192.0
        ));
        // Factor 16: U = 32768, r = 1.5, log-log between (1, .30) and (2, .134).
        let union16 = at(HisparsePrefill::Union { factor: 16.0 });
        let f = (0.30_f64.ln() + 1.5_f64.log2() * (0.134_f64 / 0.30).ln()).exp();
        assert!(close(
            union16.prefill_misses_per_layer(200_000, 2048),
            f * 32768.0
        ));
        // A step adds the chunk's misses to the decode ones.
        let step = union4.rank_step(&[100_000], 4, &[(200_000, 2048)], 576, 78);
        let decode = union4.misses_per_layer(100_000, 4);
        assert!(close(step.prefill_misses_per_layer, 0.067 * 8192.0));
        assert!(close(
            step.misses_per_layer,
            decode + step.prefill_misses_per_layer
        ));
        assert!(close(step.io_bytes, step.misses_per_layer * 576.0 * 78.0));
    }

    #[test]
    fn load_once_declares_the_latent_the_store_reserves() {
        let load_once = HisparseConfig {
            prefill: HisparsePrefill::LoadOnce,
            ..HisparseConfig::default()
        };
        let offload = load_once.kv_host_offload(44_928, 0, 8, 1);
        assert_eq!(offload.prefill_latent_bytes_per_token, 44_928);
        let none = HisparseConfig::default().kv_host_offload(44_928, 0, 8, 1);
        assert_eq!(none.prefill_latent_bytes_per_token, 0);
        assert_eq!(
            HisparsePrefill::parse(Some("union"), None),
            Ok(HisparsePrefill::Union { factor: 4.0 })
        );
        assert!(HisparsePrefill::parse(Some("bogus"), None).is_err());
    }
}
