//! Compressed-key multi-head block indexer: one layer's block selection for
//! block-sparse attention whose index keys are pooled `compress_ratio`:1 and
//! whose candidates are fixed-size token blocks (MiniMax-M4 MSA2 Index Branch,
//! tech report §2.1 eq. 3-5, §3.1 "KV block size"), in the released MSA v2
//! format: NVFP4 keys (E2M1, E4M3 scale per 16) in 128-token pages and the
//! official selection contract (forced first + last 9 blocks, FP32 scores,
//! the BF16 index Q quantized to NVFP4 inside the selection call).
//!
//! Per step, after the index projections (priced by the caller as GEMMs):
//!
//! | leaf | kernel kind / backend | rows | what it stands for |
//! |---|---|---|---|
//! | `k_compress` | `compress_state_prefill` / `tilelang` | prefill rows | the learned-query softmax pooling of every `compress_ratio` keys (eq. 4) + partial-window state |
//! | `k_compress_decode` | `elementwise` placeholder, two launches | decode rows | the decode compressor's state update (as DeepInfer's V4.1 decode compressor is priced) |
//! | `k_store` | `fused_norm_rope_cast` / `tilelang` (`cache`) | compressed keys completed this step | norm, partial RoPE, FP4 quant and paged index-cache write |
//! | `prefill_fused` | `fused_block_indexer_prefill` / `persistent_tiles`, `msa2_official_q4kv4` | one call per causal request piece | the complete paged selection (scores, block max, top-k) |
//! | `decode_fused` | `fused_block_indexer_decode` / `msa2_official_q4kv4` | decode requests | MiniMax's official Q4KV4 indexer, decode and verify rows |
//! | `decode_stream` | `fused_block_indexer_decode` / `persistent_tiles` | decode requests | this repo's persistent selection on the official key, a request grid through 2048 |
//!
//! Decode keeps the faster of `decode_fused` and `decode_stream` at each
//! input (the other stays in the tree at zero); prefill takes the best of its
//! two backends per piece inside one leaf.
//!
//! The three key leaves exist only when the attention prologue does not write
//! the keys itself (`keys_written_in_prologue`: the one-launch
//! `qk_norm_rope_fp8_kv_write_pooled_index` of `super::attention_prologue`).
//! Their proxies (each a small memory-bound launch over the same data):
//!
//! - MSA2 normalizes and rotates every index key before pooling; DeepInfer's
//!   index-key path (which the key leaves are) pools first and then
//!   normalizes, rotates, quantizes and stores the pooled key. The pooling
//!   kernel also reads fp32 per-element scores where MSA2 has one scalar
//!   weight per key.
//! - The pooling launch runs at ratio 2 for wider windows (DeepInfer's
//!   TileLang compressor asserts ratio 1 or 2): the same per-row read and
//!   state store, twice the (small) pooled-row write.
//! - `k_store` is DeepInfer's MXFP4 cache store in 64-key pages (68 B a key)
//!   for the NVFP4 store (72 B a key).
//!
//! Not priced here: the conversion of selected block ids to cache pages. With
//! 16-token pages equal to the selection block, the attention kernel reads
//! `block_table[block]` itself (the attention op's concern).
//!
//! Prefill rows are cut like [`super::deepseek_v41_deepinfer_indexer`]'s
//! chunk plan (a request crossing a chunk cut is two pieces); a row with
//! context `x` (own token included) scores `floor(x / ratio)` compressed keys.

use std::sync::Arc;

use crate::common::gpu::compute_capability;
use crate::op::attention::byte_rate_placeholder_shape;
use crate::op::attention::deepseek_v41_deepinfer_indexer::{chunk_plan, chunk_rows};
use crate::timing::bridge::DType;
use crate::timing::kernels::{
    CompressStatePrefillKernel, CompressStatePrefillKernelConfig, CompressStatePrefillKernelInput,
    ElementwiseKernel, ElementwiseKernelConfig, ElementwiseKernelInput,
    FusedBlockIndexerDecodeKernel, FusedBlockIndexerDecodeKernelConfig,
    FusedBlockIndexerDecodeKernelInput, FusedBlockIndexerPrefillKernel,
    FusedBlockIndexerPrefillKernelConfig, FusedBlockIndexerPrefillKernelInput,
    FusedNormRopeCastKernel, FusedNormRopeCastKernelConfig, FusedNormRopeCastKernelInput,
};
use crate::timing::{
    BuildError, CostNode, CostTreeBuilder, CoverageFlags, Evaluator, LeafMetrics, PerfApiBridge,
    Probe, SlotInput,
};

/// The widest window DeepInfer's prefill compressor (`compress_state_prefill`)
/// takes (`compress_and_update_state_prefill_tl` asserts 1 or 2).
const MAX_COMPRESSOR_RATIO: u32 = 2;
/// Keys per page of DeepInfer's MXFP4 index-cache store, the `k_store` proxy.
const PROXY_STORE_PAGE_KEYS: u32 = 64;
/// Tokens per index-cache page of the official MSA v2 indexer (its `PAGE_SIZE`).
pub const OFFICIAL_INDEX_PAGE_TOKENS: u32 = 128;
/// The official MSA v2 Q4KV4 indexer backend of both fused selection kinds.
pub const OFFICIAL_INDEXER_BACKEND: &str = "msa2_official_q4kv4";
/// This repo's persistent selection on the official key.
const PERSISTENT_BACKEND: &str = "persistent_tiles";
/// Decode requests per launch of the persistent selection's profiled grid.
const PERSISTENT_DECODE_MAX_BATCH: u32 = 2048;

/// Decode requests per launch of the official indexer's profiled grid: nine
/// verify rows per request are profiled to 512 only.
fn official_decode_max_batch(next_n: u32) -> u32 {
    if next_n <= 8 {
        2048
    } else {
        512
    }
}

/// One layer's indexer geometry and backends. All dims are per rank: the
/// caller replicates the indexer (TP attention) or gives it the rank's own
/// requests (DP attention).
#[derive(Clone, Debug)]
pub struct CompressedBlockIndexerOpConfig {
    pub gpu_name: String,
    /// Index query heads (16) and the width of each head and key (128).
    pub num_heads: u32,
    pub head_dim: u32,
    /// Elements of each index head RoPE rotates (64).
    pub rope_dim: u32,
    /// Index keys pooled into one compressed key (4).
    pub compress_ratio: u32,
    /// Tokens per selection block (16) and blocks kept per row (128).
    pub select_block_size: u32,
    pub select_topk_blocks: u32,
    /// The attention prologue launch (`qk_norm_rope_fp8_kv_write_pooled_index`)
    /// writes the index keys: no key compression or index-cache store leaf
    /// here, for decode rows and prefill rows alike.
    pub keys_written_in_prologue: bool,
    /// Query rows per decode request: 1, or the speculative verify width.
    pub decode_next_n: u32,
    /// Longest context and the most rows one step puts on the rank.
    pub max_model_len: u32,
    pub max_tokens_per_rank: u32,
    /// `fused_norm_rope_cast` / `compress_state_prefill` (`tilelang`).
    pub kv_backends: Vec<&'static str>,
    /// The decode compressor placeholder (`elementwise`, e.g. `triton`).
    pub elementwise_backends: Vec<&'static str>,
}

/// One step's rows on the rank.
#[derive(Clone, Debug, Default)]
pub struct CompressedBlockIndexerOpInput {
    /// `(query_len, context_len)` per prefill request, context including the query.
    pub prefill_query_context_pairs: Vec<(u32, u32)>,
    /// Resident KV before each live decode row, in request order.
    pub decode_kv_lens: Vec<u32>,
    /// Decode rows the launches cover: a graph's padded rows, else the live rows.
    pub decode_rows: u32,
}

/// The sub-kernel configs [`CompressedBlockIndexerOpConfig`] expands into.
#[derive(Clone, Debug)]
pub struct CompressedBlockIndexerOpResolved {
    pub compress_ratio: u32,
    pub decode_next_n: u32,
    /// Prefill rows per chunk of the chunk plan.
    pub chunk_rows: u32,
    /// `None` when the attention prologue writes the keys.
    pub key_write: Option<IndexKeyWriteConfigs>,
    pub prefill_fused: FusedBlockIndexerPrefillKernelConfig,
    pub decode_fused: FusedBlockIndexerDecodeKernelConfig,
    pub decode_stream: FusedBlockIndexerDecodeKernelConfig,
}

/// The indexer's own key path: pool the step's keys and store the completed ones.
#[derive(Clone, Debug)]
pub struct IndexKeyWriteConfigs {
    pub k_compress: CompressStatePrefillKernelConfig,
    pub k_compress_decode: ElementwiseKernelConfig,
    pub k_store: FusedNormRopeCastKernelConfig,
}

struct IndexKeyWriteKernels {
    k_compress: Arc<CompressStatePrefillKernel>,
    k_compress_decode: Arc<ElementwiseKernel>,
    k_store: Arc<FusedNormRopeCastKernel>,
}

pub struct CompressedBlockIndexerOp {
    pub name: String,
    key_write: Option<IndexKeyWriteKernels>,
    prefill_fused: Arc<FusedBlockIndexerPrefillKernel>,
    decode_fused: Arc<FusedBlockIndexerDecodeKernel>,
    decode_stream: Arc<FusedBlockIndexerDecodeKernel>,
    resolved: CompressedBlockIndexerOpResolved,
}

impl CompressedBlockIndexerOp {
    pub fn resolve(cfg: &CompressedBlockIndexerOpConfig) -> CompressedBlockIndexerOpResolved {
        let ratio = cfg.compress_ratio;
        assert!(ratio >= 1, "compress_ratio must be positive");
        assert_eq!(
            cfg.select_block_size % ratio,
            0,
            "a selection block must hold whole compressed keys"
        );
        let gpu = cfg.gpu_name.clone();
        let page_keys = OFFICIAL_INDEX_PAGE_TOKENS / ratio;
        assert!(
            matches!(compute_capability(&gpu), Some((10, 0 | 3)))
                && (
                    cfg.num_heads,
                    cfg.head_dim,
                    ratio,
                    cfg.select_block_size,
                    cfg.select_topk_blocks,
                ) == (16, 128, 4, 16, 128)
                && cfg.max_model_len <= 1 << 20
                && (1..=9).contains(&cfg.decode_next_n),
            "the official MSA v2 indexer takes SM100/SM103, 16x128 heads, 4:1 keys, \
             16-token blocks, top-128, 1..=9 decode rows and <= 1M context"
        );
        let rows = cfg.max_tokens_per_rank;
        // A decode row reads its key and the fp32 window state and writes the
        // state back (DeepInfer's V4.1 decode compressor placeholder shape).
        let (state_in, state_out) =
            byte_rate_placeholder_shape(2 * cfg.head_dim * 4, 2 * cfg.head_dim * 4);
        let key_write = (!cfg.keys_written_in_prologue).then(|| IndexKeyWriteConfigs {
            k_compress: CompressStatePrefillKernelConfig {
                backends: cfg.kv_backends.clone(),
                gpu_name: gpu.clone(),
                head_dim: cfg.head_dim,
                compress_ratio: ratio.min(MAX_COMPRESSOR_RATIO),
                // The open window plus the tokens a rejected verify rolls back.
                state_size: ratio + cfg.decode_next_n - 1,
                max_tokens_per_rank: rows,
            },
            k_compress_decode: ElementwiseKernelConfig {
                backends: cfg.elementwise_backends.clone(),
                gpu_name: gpu.clone(),
                input_bytes_per_token: state_in.into(),
                output_bytes_per_token: state_out.into(),
            },
            k_store: FusedNormRopeCastKernelConfig {
                backends: cfg.kv_backends.clone(),
                gpu_name: gpu.clone(),
                num_heads: 1,
                head_dim: cfg.head_dim,
                rope_dim: cfg.rope_dim,
                norm: true,
                cast_format: "mxfp4".to_string(),
                output: "cache".to_string(),
                block_size: PROXY_STORE_PAGE_KEYS,
                dtype: DType::Bf16,
                max_tokens_per_rank: rows,
            },
        });
        let decode =
            |backend: &'static str, max_batch_size: u32| FusedBlockIndexerDecodeKernelConfig {
                backends: vec![backend],
                gpu_name: gpu.clone(),
                next_n: cfg.decode_next_n,
                max_batch_size,
                num_heads: cfg.num_heads,
                head_dim: cfg.head_dim,
                compress_ratio: ratio,
                block_size: cfg.select_block_size,
                page_size: page_keys,
                top_k: cfg.select_topk_blocks,
                dtype: DType::Nvfp4E2m1,
                max_context_len: cfg.max_model_len,
            };
        CompressedBlockIndexerOpResolved {
            compress_ratio: ratio,
            decode_next_n: cfg.decode_next_n,
            chunk_rows: chunk_rows((cfg.max_model_len / ratio).max(1)),
            key_write,
            prefill_fused: FusedBlockIndexerPrefillKernelConfig {
                backends: vec![PERSISTENT_BACKEND, OFFICIAL_INDEXER_BACKEND],
                gpu_name: gpu.clone(),
                num_heads: cfg.num_heads,
                head_dim: cfg.head_dim,
                compress_ratio: ratio,
                block_size: cfg.select_block_size,
                page_size: page_keys,
                top_k: cfg.select_topk_blocks,
                dtype: DType::Nvfp4E2m1,
                max_context_len: cfg.max_model_len,
            },
            decode_fused: decode(
                OFFICIAL_INDEXER_BACKEND,
                official_decode_max_batch(cfg.decode_next_n),
            ),
            decode_stream: decode(PERSISTENT_BACKEND, PERSISTENT_DECODE_MAX_BATCH),
        }
    }

    pub fn build(
        name: String,
        resolved: CompressedBlockIndexerOpResolved,
        bridge: &PerfApiBridge,
    ) -> Result<Self, BuildError> {
        let slot = |suffix: &str| format!("{name}.{suffix}");
        let r = &resolved;
        let key_write = r
            .key_write
            .as_ref()
            .map(|k| -> Result<_, BuildError> {
                Ok(IndexKeyWriteKernels {
                    k_compress: Arc::new(CompressStatePrefillKernel::build(
                        slot("k_compress"),
                        k.k_compress.clone(),
                        bridge,
                    )?),
                    k_compress_decode: Arc::new(ElementwiseKernel::build(
                        slot("k_compress_decode"),
                        k.k_compress_decode.clone(),
                        bridge,
                    )?),
                    k_store: Arc::new(FusedNormRopeCastKernel::build(
                        slot("k_store"),
                        k.k_store.clone(),
                        bridge,
                    )?),
                })
            })
            .transpose()?;
        Ok(Self {
            key_write,
            prefill_fused: Arc::new(FusedBlockIndexerPrefillKernel::build(
                slot("prefill_fused"),
                r.prefill_fused.clone(),
                bridge,
            )?),
            decode_fused: Arc::new(FusedBlockIndexerDecodeKernel::build(
                slot("decode_fused"),
                r.decode_fused.clone(),
                bridge,
            )?),
            decode_stream: Arc::new(FusedBlockIndexerDecodeKernel::build(
                slot("decode_stream"),
                r.decode_stream.clone(),
                bridge,
            )?),
            resolved,
            name,
        })
    }

    pub fn resolved(&self) -> &CompressedBlockIndexerOpResolved {
        &self.resolved
    }

    /// The key compression and cache-store leaves (none when the prologue
    /// writes the keys), for a caller that runs something between the key
    /// writes and the selection; filled by [`Self::eval_write`].
    pub(crate) fn compile_write(&self, b: &mut CostTreeBuilder) -> Vec<CostNode> {
        let name = &self.name;
        let Some(k) = &self.key_write else {
            return Vec::new();
        };
        vec![
            leaf(b, name, "k_compress", &*k.k_compress),
            // `compress_and_update_state_decode`: two launches.
            CostNode::Scale {
                n: 2,
                child: Box::new(leaf(b, name, "k_compress_decode", &*k.k_compress_decode)),
            },
            leaf(b, name, "k_store", &*k.k_store),
        ]
    }

    /// The prefill selection leaf; filled by [`Self::eval_prefill`].
    pub(crate) fn compile_prefill(&self, b: &mut CostTreeBuilder) -> CostNode {
        leaf(b, &self.name, "prefill_fused", &*self.prefill_fused)
    }

    pub fn compile(&self, b: &mut CostTreeBuilder) -> CostNode {
        let name = &self.name;
        let mut leaves = self.compile_write(b);
        leaves.extend([
            self.compile_prefill(b),
            leaf(b, name, "decode_fused", &*self.decode_fused),
            leaf(b, name, "decode_stream", &*self.decode_stream),
        ]);
        CostNode::Sum(leaves)
    }

    pub fn eval(&self, input: &CompressedBlockIndexerOpInput, ev: &mut Evaluator) {
        self.eval_split(input, input, ev);
    }

    /// [`Self::eval`] when the caller splits query rows across ranks: `query`
    /// is this rank's rows (scoring, top-k), `keys` every new token (the
    /// compressor and the index-cache store stay full on each rank, which
    /// keeps the whole compressed index cache).
    pub fn eval_split(
        &self,
        query: &CompressedBlockIndexerOpInput,
        keys: &CompressedBlockIndexerOpInput,
        ev: &mut Evaluator,
    ) {
        self.eval_write(keys, ev);
        self.eval_prefill(query, ev);
        self.eval_decode(query, ev);
    }

    /// Compression and store of every new token of `keys`.
    pub(crate) fn eval_write(&self, keys: &CompressedBlockIndexerOpInput, ev: &mut Evaluator) {
        let r = &self.resolved;
        if let Some(k) = &self.key_write {
            let key_prefill: u32 = keys
                .prefill_query_context_pairs
                .iter()
                .map(|&(q, _)| q)
                .sum();
            let key_decode = decode_work(keys, r.decode_next_n).map_or(0, |w| w.rows);
            push_or_zero(
                ev,
                &*k.k_compress,
                CompressStatePrefillKernelInput {
                    num_tokens: key_prefill,
                },
            );
            push_or_zero(
                ev,
                &*k.k_compress_decode,
                ElementwiseKernelInput {
                    num_tokens: key_decode,
                },
            );
            push_or_zero(
                ev,
                &*k.k_store,
                FusedNormRopeCastKernelInput {
                    num_tokens: stored_keys(keys, r.compress_ratio),
                },
            );
        }
    }

    /// One fused selection call per request piece of the chunk plan; the
    /// slot logs the first piece.
    pub(crate) fn eval_prefill(&self, input: &CompressedBlockIndexerOpInput, ev: &mut Evaluator) {
        let mut total = LeafMetrics::ZERO;
        let mut logged = None;
        for pieces in chunk_plan(&input.prefill_query_context_pairs, self.resolved.chunk_rows) {
            for (rows, context) in pieces {
                let call = FusedBlockIndexerPrefillKernelInput {
                    num_queries: rows,
                    context_len: context,
                };
                total.add_fanin(self.prefill_fused.eval(&call));
                logged.get_or_insert(call);
            }
        }
        ev.push(total, || {
            logged
                .unwrap_or(FusedBlockIndexerPrefillKernelInput {
                    num_queries: 0,
                    context_len: 0,
                })
                .into()
        });
    }

    /// The faster of the official indexer and the persistent selection; a
    /// side with no coverage never undercuts one that measured the input.
    fn eval_decode(&self, input: &CompressedBlockIndexerOpInput, ev: &mut Evaluator) {
        let w = decode_work(input, self.resolved.decode_next_n);
        let call = FusedBlockIndexerDecodeKernelInput {
            batch_size: w.map_or(0, |w| w.requests),
            context_len: w.map_or(0, |w| w.final_context),
        };
        let (mut fused, mut stream) = (LeafMetrics::ZERO, LeafMetrics::ZERO);
        if w.is_some() {
            fused = self.decode_fused.eval(&call);
            stream = self.decode_stream.eval(&call);
            if (missing(&stream), stream.m.time_ms) < (missing(&fused), fused.m.time_ms) {
                fused = LeafMetrics::ZERO;
            } else {
                stream = LeafMetrics::ZERO;
            }
        }
        ev.push(fused, || call.clone().into());
        ev.push(stream, || call.into());
    }
}

/// Compressed keys the step completes: each prefill request's new tokens close
/// `ctx / r - (ctx - q) / r` windows; a decode row closes one when its position
/// ends a window. (A decode request's verify rows beyond the accepted ones are
/// rolled back with the state, so the live rows are counted.)
fn stored_keys(input: &CompressedBlockIndexerOpInput, ratio: u32) -> u32 {
    let prefill: u32 = input
        .prefill_query_context_pairs
        .iter()
        .map(|&(q, ctx)| ctx / ratio - (ctx - q) / ratio)
        .sum();
    let decode = input
        .decode_kv_lens
        .iter()
        .filter(|&&kv| (kv + 1) % ratio == 0)
        .count() as u32;
    prefill + decode
}

/// One step's decode coordinates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DecodeWork {
    /// Rows the launches cover.
    rows: u32,
    /// `ceil(rows / next_n)`: the requests one selection call takes.
    requests: u32,
    /// Mean final row context (own row included) over the live requests.
    final_context: u32,
}

fn decode_work(input: &CompressedBlockIndexerOpInput, next_n: u32) -> Option<DecodeWork> {
    let live = input.decode_kv_lens.len() as u32;
    if live == 0 {
        return None;
    }
    let rows = input.decode_rows.max(live);
    let groups = input.decode_kv_lens.chunks(next_n as usize);
    let requests = groups.len() as u64;
    let final_context = groups
        .map(|rows| u64::from(rows[rows.len() - 1]) + 1)
        .sum::<u64>()
        .div_ceil(requests);
    Some(DecodeWork {
        rows,
        requests: rows.div_ceil(next_n),
        final_context: u32::try_from(final_context).expect("mean final context fits u32"),
    })
}

fn leaf<K: Probe>(b: &mut CostTreeBuilder, name: &str, suffix: &str, kernel: &K) -> CostNode {
    b.leaf(
        format!("{name}.{suffix}"),
        kernel.kind(),
        kernel.describe_config(),
    )
}

/// One leaf over a token count; zero (no lookup) without tokens.
fn push_or_zero<K>(ev: &mut Evaluator, kernel: &K, input: K::Input)
where
    K: Probe,
    K::Input: Clone + Into<SlotInput> + TokenCount,
{
    let metrics = if input.tokens() > 0 {
        kernel.eval(&input)
    } else {
        LeafMetrics::ZERO
    };
    ev.push(metrics, || input.into());
}

/// The row count of a one-axis token input.
trait TokenCount {
    fn tokens(&self) -> u32;
}

impl TokenCount for FusedNormRopeCastKernelInput {
    fn tokens(&self) -> u32 {
        self.num_tokens
    }
}

impl TokenCount for CompressStatePrefillKernelInput {
    fn tokens(&self) -> u32 {
        self.num_tokens
    }
}

impl TokenCount for ElementwiseKernelInput {
    fn tokens(&self) -> u32 {
        self.num_tokens
    }
}

fn missing(m: &LeafMetrics) -> bool {
    m.coverage.contains(CoverageFlags::NO_COVERAGE)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> CompressedBlockIndexerOpConfig {
        CompressedBlockIndexerOpConfig {
            gpu_name: "NVIDIA B300".to_string(),
            num_heads: 16,
            head_dim: 128,
            rope_dim: 64,
            compress_ratio: 4,
            select_block_size: 16,
            select_topk_blocks: 128,
            keys_written_in_prologue: false,
            decode_next_n: 8,
            max_model_len: 1 << 20,
            max_tokens_per_rank: 8192,
            kv_backends: vec!["tilelang"],
            elementwise_backends: vec!["triton"],
        }
    }

    fn slots(cfg: &CompressedBlockIndexerOpConfig) -> Vec<String> {
        let op = CompressedBlockIndexerOp::build(
            "indexer".to_string(),
            CompressedBlockIndexerOp::resolve(cfg),
            &PerfApiBridge::structure_only(),
        )
        .unwrap();
        let mut b = CostTreeBuilder::new();
        let root = op.compile(&mut b);
        b.finish(root)
            .manifest()
            .slots
            .into_iter()
            .map(|s| s.name)
            .collect()
    }

    /// Both selections key on the official NVFP4 index cache: 128-token pages
    /// of 4:1 keys = 32 keys a page; decode prices the official indexer and
    /// the persistent selection, prefill one leaf over both backends.
    #[test]
    fn selections_key_on_the_official_index_cache() {
        let r = CompressedBlockIndexerOp::resolve(&config());
        assert_eq!(
            (
                r.prefill_fused.dtype,
                r.prefill_fused.page_size,
                r.prefill_fused.backends.clone()
            ),
            (
                DType::Nvfp4E2m1,
                32,
                vec![PERSISTENT_BACKEND, OFFICIAL_INDEXER_BACKEND]
            )
        );
        assert_eq!(r.decode_fused.backends, vec![OFFICIAL_INDEXER_BACKEND]);
        assert_eq!(r.decode_stream.backends, vec![PERSISTENT_BACKEND]);
        assert_eq!((r.decode_fused.page_size, r.decode_fused.next_n), (32, 8));
        assert_eq!(r.decode_fused.max_batch_size, 2048);
        assert_eq!(official_decode_max_batch(9), 512);
        // 262144-key rows: the chunk caps at 8192 rows.
        assert_eq!(r.chunk_rows, 8192);
        let k = r.key_write.expect("separate prologue keeps the key leaves");
        assert_eq!(
            (k.k_compress.compress_ratio, k.k_compress.state_size),
            (2, 11)
        );
    }

    /// With the keys written in the attention prologue the indexer has no
    /// key compression or index-cache store leaf.
    #[test]
    fn keys_written_in_the_prologue_drop_the_key_leaves() {
        let separate = slots(&config());
        let fused = slots(&CompressedBlockIndexerOpConfig {
            keys_written_in_prologue: true,
            ..config()
        });
        for leaf in [
            "indexer.k_compress",
            "indexer.k_compress_decode",
            "indexer.k_store",
        ] {
            assert!(separate.iter().any(|s| s == leaf), "{leaf}");
            assert!(!fused.iter().any(|s| s == leaf), "{leaf}");
        }
        assert_eq!(
            fused,
            [
                "indexer.prefill_fused",
                "indexer.decode_fused",
                "indexer.decode_stream"
            ]
        );
    }

    #[test]
    #[should_panic(expected = "official MSA v2 indexer")]
    fn geometry_the_official_indexer_cannot_take_is_refused() {
        CompressedBlockIndexerOp::resolve(&CompressedBlockIndexerOpConfig {
            select_topk_blocks: 64,
            ..config()
        });
    }

    /// Catches a decode collapse that loses the verify rows' request grouping
    /// or prices the mean row instead of each request's final row.
    #[test]
    fn decode_work_groups_verify_rows_by_request() {
        let verify = CompressedBlockIndexerOpInput {
            decode_kv_lens: (2040..2048).chain(4000..4008).collect(),
            ..Default::default()
        };
        let w = decode_work(&verify, 8).unwrap();
        assert_eq!(
            (w.rows, w.requests, w.final_context),
            (16, 2, (2048 + 4008) / 2)
        );
        // Graph padding adds rows (and requests) to the launch.
        let padded = CompressedBlockIndexerOpInput {
            decode_rows: 32,
            ..verify
        };
        assert_eq!(decode_work(&padded, 8).unwrap().requests, 4);
        assert!(decode_work(&CompressedBlockIndexerOpInput::default(), 8).is_none());
    }

    #[test]
    fn stored_keys_count_closed_windows() {
        let input = CompressedBlockIndexerOpInput {
            // 10 new tokens ending at 13: windows ending at 4, 8, 12 close.
            prefill_query_context_pairs: vec![(10, 13)],
            // Rows at positions 4 and 6 (kv 3, 5): only position 4 closes one.
            decode_kv_lens: vec![3, 5],
            decode_rows: 2,
        };
        assert_eq!(stored_keys(&input, 4), 3 + 1);
    }
}
