//! SGLang HiSparse: the shared K/V vectors live in host memory, and each GPU keeps a fixed buffer of them per request.
//!
//! - Host: one 256-byte K/V vector per token and layer, a copy for every rank that attends to the request. The rank's share of its
//!   node's memory bounds how many tokens it holds.
//! - GPU: the index keys of the whole context, the draft's window, and per request `buffer_tokens` K/V slots in every layer.
//! - Every step, each layer selects its blocks, copies those the buffer misses from the host, then attends. Which blocks miss comes
//!   from a table replayed from real selections; the step waits for `exposed_io_fraction` of the copy time.
//!
//! The layers record the copy where it runs ([`HostKv::copy_missing_blocks`]); its price is one number for all layers of a rank
//! ([`HostKv::price_copies`]).

use crate::contract::KvHostOffload;
use crate::unison::op::hisparse::{DEVICE_BUFFER_PART, HisparseConfig};
use crate::contract::kv_layout::{KvCacheLayout, KvCachePart};
use crate::unison::model::minimax_m4::config::{AttentionPlacement, MSA2_KV_PART, MinimaxM4ModelCfg};
use crate::timing::bridge::DType;
use crate::timing::Dim;
use crate::unison::batch::RowCountSource;
use crate::unison::dsl::{self, Approximation, CallKind, Extent, Tensor};
use crate::unison::op;

use super::batch::{has_rows, HOST_KV_READERS, HOST_KV_REQUESTS};

/// The K/V cache of one deployment, split between host and GPU.
#[derive(Clone, Debug)]
pub struct HostKv {
    /// `top_k` and `buffer_tokens` are whole selection blocks of the model.
    config: HisparseConfig,
    /// One copy, on one rank.
    bytes_per_layer_token: u64,
    layers: u32,
    pub offload: KvHostOffload,
    /// The K/V vectors as a deployment without host memory keeps them on the GPU.
    pub offloaded_part: KvCachePart,
}

impl HostKv {
    /// `gpu_layout` is the cache with everything on the GPU.
    pub fn new(model: &MinimaxM4ModelCfg, attention: AttentionPlacement, mut config: HisparseConfig, gpu_layout: &KvCacheLayout) -> Result<Self, String> {
        if !matches!(attention, AttentionPlacement::HeadParallel | AttentionPlacement::RequestOwned) {
            return Err("MiniMax-M4 HiSparse is modeled for head-parallel and request-owned attention only".into());
        }
        let block_tokens = model.sparse_block_size;
        config.top_k = model.sparse_topk_blocks * block_tokens;
        config.buffer_tokens = config.buffer_tokens.div_ceil(block_tokens) * block_tokens;
        if config.kernel_model.is_some() {
            return Err("hisparse_kernel_model is fitted to GLM-5.3 on B200; MiniMax-M4 prices the copy by bandwidth only".into());
        }
        let Some(gpus_per_node) = config.gpus_per_node else {
            return Err("MiniMax-M4 HiSparse needs hisparse_gpus_per_node (GPUs sharing a node's host DRAM)".into());
        };
        if config.miss_table.is_none() {
            return Err("MiniMax-M4 HiSparse needs hisparse_miss_table: no miss curve is measured for its block selection".into());
        }
        config.validate()?;
        let kv = gpu_layout.parts.iter().find(|part| part.name == MSA2_KV_PART).ok_or("the KV layout has no msa2_kv part to offload")?.clone();
        let (ranks, layers) = (kv.placement.ranks(), model.num_hidden_layers);
        let bytes_per_layer_token = kv.bytes_per_entry / u64::from(ranks) / u64::from(layers);
        if bytes_per_layer_token * u64::from(ranks) * u64::from(layers) != kv.bytes_per_entry {
            return Err(format!("msa2_kv's {} bytes per token do not split evenly over {ranks} ranks and {layers} layers", kv.bytes_per_entry));
        }
        let offload = config.kv_host_offload(kv.bytes_per_entry, 0, gpus_per_node, ranks as u16);
        Ok(HostKv { config, bytes_per_layer_token, layers, offload, offloaded_part: kv })
    }

    /// `gpu_layout` with the per-request buffer in place of the K/V vectors.
    pub fn device_layout(&self, gpu_layout: &KvCacheLayout) -> KvCacheLayout {
        let mut layout = gpu_layout.clone();
        layout.parts.retain(|part| part.name != MSA2_KV_PART);
        let kv = &self.offloaded_part;
        layout.parts.push(
            KvCachePart::per_request(DEVICE_BUFFER_PART, u64::from(self.config.buffer_tokens) * kv.one_copy_bytes_per_entry(), kv.precision.clone())
                .placed(kv.placement)
                .not_prefix_reusable(),
        );
        layout
    }

    /// One layer's buffer on one rank.
    pub fn device_buffer(&self, layer: usize, head_dim: &Dim) -> Tensor {
        let slots = Dim::param("hisparse_buffer_tokens", self.config.buffer_tokens);
        dsl::request_state(&format!("layers.{layer}.attention.kv_device_buffer"),
            vec![Extent::BatchRows(RowCountSource::Requests), Extent::Fixed(slots), Extent::Fixed(head_dim.clone())], DType::Fp8E4m3)
    }

    /// One layer's copy on one rank, between its block selection and its attention. Host memory is not a tensor of the program, and the
    /// attention ops do not name the cache they read.
    pub fn copy_missing_blocks(&self, blocks: Tensor, device_buffer: Tensor) {
        dsl::when(&has_rows(HOST_KV_REQUESTS), || {
            dsl::record_call(CallKind::Identity, "host_kv_miss_copy", vec![blocks], vec![device_buffer], None);
            dsl::approximate_last_call(Approximation::Undefined(
                "copies the blocks the decode requests selected and their buffers miss from host memory over PCIe; the buffer lookup, the slots the \
                 blocks replace and the write-back of new rows to the host are not recorded; priced for all layers together in host_kv"));
        });
    }

    /// The part of one rank's copies the step waits for, all layers in one slot.
    pub fn price_copies(&self, rows_per_request: u32) {
        dsl::on_batch(HOST_KV_READERS, || op::host_kv_miss_copy("host_kv", &self.config, self.bytes_per_layer_token, self.layers, rows_per_request));
        dsl::approximate_last_call(Approximation::PriceOnly(
            "the price of the host_kv_miss_copy steps of every layer, not a launch of its own: replayed misses at the PCIe bandwidth, times the share \
             prefetching does not hide; that share is not measured for this model"));
    }
}
