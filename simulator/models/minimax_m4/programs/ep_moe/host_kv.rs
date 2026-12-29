//! SGLang HiSparse: the shared K/V vectors live in host memory, and each GPU keeps a fixed buffer of them per request.
//!
//! - Host: one 256-byte K/V vector per token and layer, a copy for every rank that attends to the request. The rank's share of its
//!   node's memory bounds how many tokens it holds.
//! - GPU: the index keys of the whole context, the draft's window, and per request `buffer_tokens` K/V slots in every layer.
//! - Every step, each layer selects its blocks and loads those its buffer misses from the host before it attends
//!   ([`HostKv::load_missing_blocks`]). How many miss comes from a table replayed from real selections.
//!
//! The kernel that loads them is compiled for rows of one token's latent, not for 4 KiB blocks, so L1 refuses to build this deployment.

use contract::KvHostOffload;
use op::hisparse::{DEVICE_BUFFER_PART, HisparseConfig};
use contract::kv_layout::{KvCacheLayout, KvCachePart};
use crate::config::{AttentionPlacement, MSA2_KV_PART, MinimaxM4ModelCfg};
use kernel::Dim;
use language::dsl::Tensor;
use op::{self, HostRowCache};

use super::batch::HOST_KV_READERS;

/// The K/V cache of one deployment, split between host and GPU.
#[derive(Clone, Debug)]
pub struct HostKv {
    /// One layer's buffer on one rank; a row is a selection block.
    cache: HostRowCache,
    pub offload: KvHostOffload,
    /// The K/V vectors as a deployment without host memory keeps them on the GPU.
    pub offloaded_part: KvCachePart,
}

impl HostKv {
    /// `gpu_layout` is the cache with everything on the GPU.
    pub fn new(model: &MinimaxM4ModelCfg, attention: AttentionPlacement, rows_per_request: u32, mut config: HisparseConfig, gpu_layout: &KvCacheLayout) -> Result<Self, String> {
        if !matches!(attention, AttentionPlacement::HeadParallel | AttentionPlacement::RequestOwned) {
            return Err("MiniMax-M4 HiSparse is modeled for head-parallel and request-owned attention only".into());
        }
        let block_tokens = model.sparse_block_size;
        config.buffer_tokens = config.buffer_tokens.div_ceil(block_tokens) * block_tokens;
        let Some(gpus_per_node) = config.gpus_per_node else {
            return Err("MiniMax-M4 HiSparse needs hisparse_gpus_per_node (GPUs sharing a node's host DRAM)".into());
        };
        config.validate(model.sparse_topk_blocks * block_tokens)?;
        let kv = gpu_layout.parts.iter().find(|part| part.name == MSA2_KV_PART).ok_or("the KV layout has no msa2_kv part to offload")?.clone();
        let (ranks, layers) = (kv.placement.ranks(), model.num_hidden_layers);
        let bytes_per_layer_token = kv.bytes_per_entry / u64::from(ranks) / u64::from(layers);
        if bytes_per_layer_token * u64::from(ranks) * u64::from(layers) != kv.bytes_per_entry {
            return Err(format!("msa2_kv's {} bytes per token do not split evenly over {ranks} ranks and {layers} layers", kv.bytes_per_entry));
        }
        let offload = config.kv_host_offload(kv.bytes_per_entry, 0, gpus_per_node, ranks as u16);
        let cache = HostRowCache {
            config,
            tokens_per_row: block_tokens,
            row_bytes: bytes_per_layer_token as u32 * block_tokens,
            top_k: model.sparse_topk_blocks,
            query_rows: rows_per_request,
            readers: HOST_KV_READERS,
        };
        Ok(HostKv { cache, offload, offloaded_part: kv })
    }

    /// `gpu_layout` with the per-request buffer in place of the K/V vectors.
    pub fn device_layout(&self, gpu_layout: &KvCacheLayout) -> KvCacheLayout {
        let mut layout = gpu_layout.clone();
        layout.parts.retain(|part| part.name != MSA2_KV_PART);
        let kv = &self.offloaded_part;
        layout.parts.push(
            KvCachePart::per_request(DEVICE_BUFFER_PART, u64::from(self.cache.config.buffer_tokens) * kv.one_copy_bytes_per_entry(), kv.precision.clone())
                .placed(kv.placement)
                .not_prefix_reusable(),
        );
        layout
    }

    /// One layer's buffer on one rank.
    pub fn device_buffer(&self, layer: usize, head_dim: &Dim) -> Tensor {
        self.cache.buffer(&format!("layers.{layer}.attention.kv_device_buffer"), head_dim.clone())
    }

    /// One layer on one rank, between its block selection and its attention. The attention ops do not name the cache they read.
    pub fn load_missing_blocks(&self, blocks: Tensor, device_buffer: Tensor) {
        op::host_row_cache_admit("host_kv_admit", &self.cache, blocks, device_buffer);
    }
}
