//! SGLang HiSparse: hierarchical sparse-attention KV offload (the SGLang HiSparse docs, arXiv 2608.07009).
//!
//! The decode side keeps each request's K/V rows in host DRAM. The GPU keeps the indexer keys of the whole context and, per request and
//! layer, a buffer of `buffer_tokens` rows. Every step each layer selects its rows; those not in the buffer are copied over PCIe. A
//! context that fits in the buffer never misses.
//!
//! This file has what a deployment sets, the cache's capacity ([`HisparseConfig::kv_host_offload`]) and how many rows a step misses
//! ([`HisparseConfig::missing`]). The launches that load them are ops in [`host_row_cache`](crate::host_row_cache).
//!
//! - **Capacity**: the buffer is charged in full even when the context is shorter than it.
//! - **Misses** come from a [`MissTable`]: real selections replayed through a buffer with the kernel's own replacement rule
//!   (`tools/dsa-topk-capture/`). A deployment without a table for its buffer and top-k is refused.
//! - The device-to-host copy of the step's new rows is not billed.
//! - **Prefill** ([`HisparsePrefill`], `hisparse_prefill`): how a prefill chunk reads a prefix whose rows are on the host.
//!   - `none` (default): no copy, the PD-prefill view (a prefill server keeps its prefix on the GPU, and the decode lane's folded trace
//!     presents its whole context as a 1-token chunk's prefix).
//!   - `load_once` (a colocated server): at the round's first chunk the prefix is copied once and stays on the GPU until the round's
//!     prefill finishes. The model charges nothing per chunk; the worker's KV store reserves the rows at admission
//!     ([`KvHostOffload::prefill_latent_bytes_per_token`]) and moves them on the host tiers' read channel.

use std::sync::Arc;

use serde::Deserialize;

use contract::KvHostOffload;

/// Layout part of the per-request buffer an offloading arch keeps on the GPU.
pub const DEVICE_BUFFER_PART: &str = "hisparse_device_buffer";

/// How a prefill chunk reads a host-resident prefix (module doc).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HisparsePrefill {
    #[default]
    None,
    /// The prefix latent copied once per round and held until its prefill
    /// ends (the KV store's charge).
    LoadOnce,
}

impl HisparsePrefill {
    /// Parse `hisparse_prefill` (`none` | `load_once`; absent: `none`).
    pub fn parse(mode: Option<&str>) -> Result<Self, String> {
        match mode.unwrap_or("none") {
            "none" => Ok(Self::None),
            "load_once" => Ok(Self::LoadOnce),
            other => Err(format!(
                "hisparse_prefill must be none or load_once, got {other}"
            )),
        }
    }
}

/// The arch's `hisparse_*` params. Without them the cache is on the GPU.
#[derive(Clone, Debug, PartialEq)]
pub struct HisparseConfig {
    /// Rows of the per-request buffer in every layer, in tokens.
    pub buffer_tokens: u32,
    /// Host DRAM per node for the offloaded cache, in GB (1e9).
    pub host_dram_gb_per_node: f64,
    /// GPUs sharing one node's host DRAM. Default: the arch's NVLink domain (`nvl_num_gpu`), which is one node on an HGX B200.
    pub gpus_per_node: Option<u16>,
    pub miss_table: Arc<MissTable>,
    pub prefill: HisparsePrefill,
}

/// `hisparse_host_dram_gb_per_node` when a deployment does not set it.
const DEFAULT_HOST_DRAM_GB_PER_NODE: f64 = 2000.0;

/// Misses per layer per request-step, measured by replaying captured DSA
/// selections through the buffer (`tools/dsa-topk-capture/miss_table.py`).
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
            let row_fits = |row: &Vec<f64>| row.len() == self.ctx_points.len() && row.iter().all(|v| v.is_finite() && *v >= 0.0);
            if b.misses_per_layer.len() != self.widths.len() || !b.misses_per_layer.iter().all(row_fits) {
                return Err(format!("buffer {}: grid shape or value", b.buffer_tokens));
            }
        }
        Ok(())
    }

    fn buffer(&self, buffer_tokens: u32) -> Option<&MissTableBuffer> {
        self.buffers
            .iter()
            .find(|b| b.buffer_tokens == buffer_tokens)
    }

    /// Misses per layer for one request-step at `context` and `width`: linear
    /// in context between the table's points and in width between its widths,
    /// clamped at both ends of each axis.
    pub fn lookup(&self, buffer_tokens: u32, context: u32, width: u32) -> f64 {
        let b = self
            .buffer(buffer_tokens)
            .unwrap_or_else(|| panic!("miss table has no buffer {buffer_tokens}"));
        let per_width: Vec<f64> = b
            .misses_per_layer
            .iter()
            .map(|row| interp(&self.ctx_points, row, f64::from(context)))
            .collect();
        let widths: Vec<f64> = self.widths.iter().map(|&w| f64::from(w)).collect();
        interp(&widths, &per_width, f64::from(width))
    }
}

/// The rows a rank's decode requests miss in one layer in one step.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MissingRows {
    /// Requests whose context is longer than the buffer; the others never miss.
    pub requests: u32,
    /// Misses in tokens, summed over the requests.
    pub tokens: f64,
}

impl HisparseConfig {
    /// From an arch's `hisparse_*` params; `None` unless `hisparse_buffer_tokens` is set.
    pub fn from_params(buffer_tokens: Option<u32>, host_dram_gb_per_node: Option<f64>, gpus_per_node: Option<u16>, miss_table: Option<&str>,
        prefill: Option<&str>) -> Result<Option<Self>, String> {
        let Some(buffer_tokens) = buffer_tokens else {
            let unread = [("hisparse_host_dram_gb_per_node", host_dram_gb_per_node.is_some()), ("hisparse_gpus_per_node", gpus_per_node.is_some()),
                ("hisparse_miss_table", miss_table.is_some()), ("hisparse_prefill", prefill.is_some())];
            return match unread.iter().find(|(_, given)| *given) {
                Some((name, _)) => Err(format!("{name} would do nothing: KV offload is off without hisparse_buffer_tokens")),
                None => Ok(None),
            };
        };
        let miss_table = miss_table.ok_or("hisparse_buffer_tokens needs hisparse_miss_table: how many rows a step misses is only known from a replay")?;
        Ok(Some(HisparseConfig {
            buffer_tokens,
            host_dram_gb_per_node: host_dram_gb_per_node.unwrap_or(DEFAULT_HOST_DRAM_GB_PER_NODE),
            gpus_per_node,
            miss_table: Arc::new(MissTable::load(miss_table)?),
            prefill: HisparsePrefill::parse(prefill)?,
        }))
    }

    /// `contexts` are the KV lengths of the decode requests, each with `query_rows` query rows.
    pub fn missing(&self, contexts: impl IntoIterator<Item = u32>, query_rows: u32) -> MissingRows {
        let mut missing = MissingRows::default();
        for context in contexts.into_iter().filter(|&context| context > self.buffer_tokens) {
            missing.requests += 1;
            missing.tokens += self.miss_table.lookup(self.buffer_tokens, context, query_rows);
        }
        missing
    }

    /// `top_k` is what the model selects per query row, in tokens.
    pub fn validate(&self, top_k: u32) -> Result<(), String> {
        if !(self.host_dram_gb_per_node > 0.0) {
            return Err(format!("hisparse_host_dram_gb_per_node must be positive, got {}", self.host_dram_gb_per_node));
        }
        let table = &self.miss_table;
        if table.top_k != top_k || table.buffer(self.buffer_tokens).is_none() {
            return Err(format!(
                "the hisparse miss table ({}) has top_k {} and buffers {:?}; this deployment needs top_k {top_k} and buffer {}",
                table.source, table.top_k, table.buffers.iter().map(|b| b.buffer_tokens).collect::<Vec<_>>(), self.buffer_tokens
            ));
        }
        Ok(())
    }

    /// GPUs one node's host DRAM is split across.
    fn gpus_per_node(&self, nvl_num_gpu: u16) -> u16 {
        self.gpus_per_node.unwrap_or(nvl_num_gpu).max(1)
    }

    /// Capacity facts for one KV partition of `gpus_per_partition` GPUs.
    /// `latent_bytes_per_token` is the offloaded rows over every layer on that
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
                HisparsePrefill::None => 0,
            },
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[test]
    fn an_offload_option_without_a_buffer_is_refused() {
        assert!(HisparseConfig::from_params(None, None, None, None, None).unwrap().is_none());
        let error = HisparseConfig::from_params(None, None, Some(8), None, None).unwrap_err();
        assert!(error.starts_with("hisparse_gpus_per_node would do nothing"), "{error}");
    }

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() <= 1e-9 * b.abs().max(1.0)
    }

    pub(crate) fn config() -> HisparseConfig {
        let table = MissTable {
            source: "test".into(),
            top_k: 2048,
            widths: vec![1, 8],
            ctx_points: vec![60_000.0, 100_000.0],
            buffers: vec![MissTableBuffer { buffer_tokens: 49_152, misses_per_layer: vec![vec![100.0, 200.0], vec![500.0, 900.0]] }],
        };
        HisparseConfig {
            buffer_tokens: 49_152,
            host_dram_gb_per_node: DEFAULT_HOST_DRAM_GB_PER_NODE,
            gpus_per_node: None,
            miss_table: Arc::new(table),
            prefill: HisparsePrefill::None,
        }
    }

    #[test]
    fn capacity_splits_the_node_host_dram_and_charges_the_buffer() {
        let offload = config().kv_host_offload(44_928, 25_165_824, 8, 1);
        assert_eq!(offload.device_bytes_per_request, 49_152 * 44_928 + 25_165_824);
        assert_eq!(offload.host_bytes_per_token, 44_928);
        assert_eq!(offload.host_bytes_per_partition, 250_000_000_000);
        let explicit = HisparseConfig { gpus_per_node: Some(4), ..config() };
        assert_eq!(explicit.kv_host_offload(44_928, 0, 8, 2).host_bytes_per_partition, 1_000_000_000_000);
    }

    /// Catches a lookup past the table that extrapolates.
    #[test]
    fn the_miss_table_interpolates_in_context_and_width_and_clamps() {
        let table = config().miss_table;
        let lookup = |context, width| table.lookup(49_152, context, width);
        assert!(close(lookup(60_000, 1), 100.0));
        assert!(close(lookup(100_000, 8), 900.0));
        assert!(close(lookup(80_000, 1), 150.0));
        assert!(close(lookup(50_000, 1), 100.0));
        assert!(close(lookup(300_000, 8), 900.0));
        // Width 4 is 3/7 of the way from 1 to 8.
        assert!(close(lookup(100_000, 4), 200.0 + 3.0 / 7.0 * 700.0));
    }

    /// Catches a context the buffer holds counted as missing, whatever the table says.
    #[test]
    fn a_step_sums_the_misses_of_the_requests_longer_than_the_buffer() {
        assert_eq!(config().missing([100_000, 1_000, 49_152, 60_000], 8), MissingRows { requests: 2, tokens: 1400.0 });
        assert_eq!(config().missing([49_152], 8), MissingRows::default());
    }

    /// Catches a deployment without a miss table that gets some default number of misses.
    #[test]
    fn a_buffer_needs_a_miss_table() {
        assert_eq!(HisparseConfig::from_params(None, None, None, None, None), Ok(None));
        assert!(HisparseConfig::from_params(Some(65_536), None, None, None, None).is_err_and(|error| error.contains("hisparse_miss_table")));
    }

    /// Catches a table used at a buffer or top-k it was not replayed at.
    #[test]
    fn a_table_must_cover_the_buffer_and_top_k() {
        assert!(config().validate(2048).is_ok());
        assert!(config().validate(1024).is_err());
        assert!(HisparseConfig { buffer_tokens: 4096, ..config() }.validate(2048).is_err());
        let mut bad = (*config().miss_table).clone();
        bad.buffers[0].misses_per_layer[0].pop();
        assert!(bad.check().is_err());
    }

    /// Catches a shipped table that no longer parses, or lacks a width or a buffer the others have.
    #[test]
    fn the_shipped_glm53_tables_load() {
        for start in ["cold", "carry", "warm"] {
            let table = MissTable::load(&format!("{}/../../model/hisparse/glm53_swe_rebench_ring_{start}.json", env!("CARGO_MANIFEST_DIR"))).unwrap();
            assert_eq!((table.top_k, table.widths.as_slice()), (2048, [1, 2, 4, 8].as_slice()));
            let buffers: Vec<u32> = table.buffers.iter().map(|buffer| buffer.buffer_tokens).collect();
            assert_eq!(buffers, [16_384, 24_576, 32_768, 49_152, 65_536, 98_304], "{start}");
        }
    }

    /// Catches load_once not declaring the rows the store reserves, or an unknown prefill mode parsing.
    #[test]
    fn load_once_declares_the_rows_the_store_reserves() {
        let load_once = HisparseConfig { prefill: HisparsePrefill::LoadOnce, ..config() };
        assert_eq!(load_once.kv_host_offload(44_928, 0, 8, 1).prefill_latent_bytes_per_token, 44_928);
        assert_eq!(config().kv_host_offload(44_928, 0, 8, 1).prefill_latent_bytes_per_token, 0);
        assert_eq!(HisparsePrefill::parse(Some("load_once")), Ok(HisparsePrefill::LoadOnce));
        assert_eq!(HisparsePrefill::parse(None), Ok(HisparsePrefill::None));
        assert!(HisparsePrefill::parse(Some("union")).is_err());
    }
}
