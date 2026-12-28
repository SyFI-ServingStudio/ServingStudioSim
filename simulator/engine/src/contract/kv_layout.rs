//! What one request keeps in the KV cache, described part by part.
//!
//! A model's persistent attention state is not one per-token number. Global
//! attention grows with every token, a sliding-window layer keeps only its last
//! `W` tokens, a compressed cache (a DSA indexer, DeepSeek-V4's C4/C128) keeps
//! one entry per few tokens, and a recurrent layer (GDN, KDA) keeps one state per
//! request. An arch lists each kind as a [`KvCachePart`]; L5 turns the list into
//! capacity, admission and prefix-cache charges (`worker::kv::KvAccounting`).
//!
//! Bytes are summed over the part's layers **and over every rank of one KV
//! partition** (one attention TP group, or a PP replica's stages). Each part
//! says how it sits on those ranks ([`RankPlacement`]): the arch builds the part
//! from **one copy** of its state, then declares how many slices that copy is
//! cut into and how many copies the partition keeps:
//!
//! - **sharded** (`.sharded(n)`): one copy is cut over `n` ranks, such as GQA
//!   KV heads or KDA heads split by TP, or layers split by PP stage. The bytes
//!   stay one copy's.
//! - **replicated** (`.replicated(m)`): the partition keeps `m` copies, such as
//!   an MLA latent, a DSA index key or a single-head (MQA) cache that every TP
//!   rank stores whole, or a GQA head that TP ranks beyond the head count
//!   repeat ([`gqa_placement`]). The bytes scale by `m`.
//!
//! `shards × replicas` is the partition's rank count for every part
//! ([`KvCacheLayout::check_placement`]), unless the part names the first rank
//! of a contiguous subgroup it sits on ([`KvCachePart::starting_at_rank`]): an
//! engine that puts the indexer on one rank and attention on the others. A
//! part whose layers sit differently (some replicated, some split) is two
//! parts. So `bytes_per_entry` is what the
//! partition stores, [`KvCachePart::one_copy_bytes_per_entry`] what the model
//! stores once, and [`KvCachePart::per_gpu_bytes_per_entry`] what one GPU
//! stores; the replicas are the factor parallelism adds. A part serializes all
//! three, so a reader of the JSON never re-derives them from the placement.
//!
//! Each part carries two byte counts. `bytes_per_entry` is what the model must
//! store. [`PartOverhead`] and [`EngineOverhead`] add what the serving engine
//! allocates on top (padding, extra state copies, large blocks, fixed buffers);
//! the worker's `kv_overhead` option decides whether they are charged.
//!
//! Each part also says how its bytes are stored ([`KvPrecision`]: the element
//! type of every tensor it keeps and any block scales beside them) and which
//! model keeps it ([`ModelRole`]: the target, or a speculative draft). The
//! parts list everything a request holds in the model, target and draft alike.
//!
//! Where the engine keeps a part is engine overhead, not the model's:
//! [`PartOverhead::stored_in`] says whether it sits in the shared paged pool
//! (the default), in a pool of its own outside the KV budget (a draft's own
//! pool), or in per-sequence slots the engine preallocates before sizing the
//! pool (charged only as [`EngineOverhead::fixed_device_bytes`]). L5 charges
//! only the shared pool's parts ([`KvCacheLayout::pool_parts`]).

use serde::Serialize;

use crate::timing::bridge::DType;

/// One request's persistent attention state.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct KvCacheLayout {
    /// Everything one request holds, target and draft. L5 charges the ones
    /// the engine keeps in the shared pool ([`Self::pool_parts`]).
    pub parts: Vec<KvCachePart>,
    pub engine: EngineOverhead,
    /// Blocks of [`EngineOverhead::block_tokens`] in a pool the engine
    /// allocates at a fixed size (a captured decode plan's page pool) instead
    /// of sizing it from the KV budget. Capacity is the smaller of the two.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pool_blocks: Option<u64>,
}

/// One kind of cache in the layout, such as global attention, sliding-window
/// attention, a short-conv window, a DSA indexer or a GDN state.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(into = "KvCachePartJson")]
pub struct KvCachePart {
    pub name: &'static str,
    /// The model that keeps the part: the target, or a speculative draft.
    pub model: ModelRole,
    /// How the part's bytes are stored.
    pub precision: KvPrecision,
    pub growth: KvGrowth,
    /// Bytes of one entry: one token's KV for `PerToken { tokens_per_entry: 1 }`
    /// and `SlidingWindow`, one compressed row for a larger `tokens_per_entry`,
    /// the whole state for `PerRequest`.
    pub bytes_per_entry: u64,
    /// Whether a later request can resume from this part's retained state. A
    /// sliding window the engine always replays (DeepSeek-V4.1's bounded-replay
    /// SWA) is not reusable: a prefix hit stands, and that part recomputes its
    /// window.
    pub prefix_reusable: bool,
    /// What the engine adds to the part and where it keeps it.
    pub overhead: PartOverhead,
    /// How the part's bytes sit on the partition's ranks.
    pub placement: RankPlacement,
}

/// A part as JSON: the declared fields plus the bytes of one entry stored once
/// and on one GPU, so every consumer reads the three sizes the simulator
/// derives rather than dividing by the placement itself.
#[derive(Serialize)]
struct KvCachePartJson {
    name: &'static str,
    model: ModelRole,
    precision: KvPrecision,
    growth: KvGrowth,
    /// Over the whole KV partition, replicas included.
    bytes_per_entry: u64,
    /// The model's own bytes, stored once.
    one_copy_bytes_per_entry: u64,
    /// One GPU's share: the partition's bytes over its ranks. Fractional only
    /// when a pipeline stage split leaves the layers uneven, where it is the
    /// average GPU's.
    per_gpu_bytes_per_entry: f64,
    prefix_reusable: bool,
    /// What the engine adds to the part and where it keeps it.
    overhead: PartOverhead,
    placement: RankPlacement,
}

impl From<KvCachePart> for KvCachePartJson {
    fn from(part: KvCachePart) -> Self {
        Self {
            one_copy_bytes_per_entry: part.one_copy_bytes_per_entry(),
            per_gpu_bytes_per_entry: part.per_gpu_bytes_per_entry(),
            name: part.name,
            model: part.model,
            precision: part.precision,
            growth: part.growth,
            bytes_per_entry: part.bytes_per_entry,
            prefix_reusable: part.prefix_reusable,
            overhead: part.overhead,
            placement: part.placement,
        }
    }
}

/// How one part sits on the ranks of a KV partition: one copy of the part is
/// cut into `shards` slices on different ranks, and the partition keeps
/// `replicas` copies. `shards × replicas` is the partition's rank count; the
/// default (`1 × 1`) is a one-GPU partition. With a `first_rank`, the product
/// is the width of the contiguous subgroup the part sits on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct RankPlacement {
    pub shards: u32,
    pub replicas: u32,
    /// First rank of the subgroup; `None` spans the whole partition.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub first_rank: Option<u32>,
}

impl RankPlacement {
    pub fn ranks(&self) -> u32 {
        self.shards * self.replicas
    }
}

impl Default for RankPlacement {
    fn default() -> Self {
        Self {
            shards: 1,
            replicas: 1,
            first_rank: None,
        }
    }
}

/// The model that keeps a part's KV.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelRole {
    /// The served model.
    Target,
    /// A speculative-decoding draft (an MTP layer, a DSpark or DFlash2 head).
    Draft,
    /// Layers of both in one part: an MTP draft layer the engine pages with
    /// the target's layers of the same kind, which the part's bytes include.
    TargetAndDraft,
}

/// The element type of a cached tensor, or of the scales beside it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ElementType {
    Fp32,
    Bf16,
    Fp16,
    Fp8E4m3,
    Fp8E5m2,
    /// Two values packed per byte.
    Fp4E2m1,
    /// A power-of-two scale exponent (OCP MX block scales).
    Ue8m0,
}

impl ElementType {
    pub fn bits(self) -> u32 {
        match self {
            Self::Fp32 => 32,
            Self::Bf16 | Self::Fp16 => 16,
            Self::Fp8E4m3 | Self::Fp8E5m2 | Self::Ue8m0 => 8,
            Self::Fp4E2m1 => 4,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Fp32 => "fp32",
            Self::Bf16 => "bf16",
            Self::Fp16 => "fp16",
            Self::Fp8E4m3 => "fp8 e4m3",
            Self::Fp8E5m2 => "fp8 e5m2",
            Self::Fp4E2m1 => "fp4 e2m1",
            Self::Ue8m0 => "ue8m0",
        }
    }
}

/// One scale stored beside every `per_values` quantized values.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct BlockScale {
    pub dtype: ElementType,
    pub per_values: u32,
}

/// The values of one cached tensor: their element type and, when they are
/// block-quantized, the scale stored beside each block.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct KvElements {
    pub dtype: ElementType,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scale: Option<BlockScale>,
}

impl KvElements {
    /// Values with no per-block scale (a per-tensor scale, as vLLM's FP8 KV
    /// keeps, lives in the layer, not the cache).
    pub const fn plain(dtype: ElementType) -> Self {
        Self { dtype, scale: None }
    }

    /// Values with one `scale` scale per `per_values` values.
    pub const fn block_scaled(dtype: ElementType, scale: ElementType, per_values: u32) -> Self {
        Self {
            dtype,
            scale: Some(BlockScale {
                dtype: scale,
                per_values,
            }),
        }
    }

    /// The cached form of a compute dtype: the block formats (MXFP8, NVFP4,
    /// MXFP4) as their values plus their block scales. Panics on an integer
    /// type, which no KV cache stores.
    pub fn of(dtype: DType) -> Self {
        use ElementType as E;
        match dtype {
            DType::Fp32 => Self::plain(E::Fp32),
            DType::Bf16 => Self::plain(E::Bf16),
            DType::Fp16 => Self::plain(E::Fp16),
            DType::Fp8E4m3 => Self::plain(E::Fp8E4m3),
            DType::Fp8E5m2 => Self::plain(E::Fp8E5m2),
            DType::Mxfp8E4m3 => Self::block_scaled(E::Fp8E4m3, E::Ue8m0, 32),
            DType::Nvfp4E2m1 => Self::block_scaled(E::Fp4E2m1, E::Fp8E4m3, 16),
            DType::Mxfp4E2m1 => Self::block_scaled(E::Fp4E2m1, E::Ue8m0, 32),
            DType::Int8 | DType::Int4 => panic!("no KV cache stores {dtype:?}"),
        }
    }

    /// Bits of one block: `per_values` values and their scale (one value when
    /// unscaled). A run of these elements is a whole number of blocks.
    fn block_bits(&self) -> u64 {
        match self.scale {
            Some(scale) => {
                u64::from(scale.per_values) * u64::from(self.dtype.bits())
                    + u64::from(scale.dtype.bits())
            }
            None => u64::from(self.dtype.bits()),
        }
    }

    fn label(&self) -> String {
        match self.scale {
            Some(scale) => format!(
                "{} + {} scale per {}",
                self.dtype.label(),
                scale.dtype.label(),
                scale.per_values
            ),
            None => self.dtype.label().to_string(),
        }
    }
}

/// One tensor of a [`KvPrecision::Mixed`] part, named by what it holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct KvTensor {
    pub holds: &'static str,
    #[serde(flatten)]
    pub elements: KvElements,
}

/// How a part's bytes are stored.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(into = "KvPrecisionJson")]
pub enum KvPrecision {
    /// Every value one element type, maybe block-scaled.
    Uniform(KvElements),
    /// Tensors of different element types side by side in one entry (an MLA
    /// latent beside its BF16 rope, a conv window beside an FP32 SSM state).
    Mixed(Vec<KvTensor>),
}

/// A precision as JSON: a reader's label and the tensors it is made of.
#[derive(Serialize)]
struct KvPrecisionJson {
    /// Such as `fp8 e4m3 + fp32 scale per 128`, or `latent fp8 e4m3, rope bf16`.
    label: String,
    tensors: Vec<KvTensorJson>,
}

#[derive(Serialize)]
struct KvTensorJson {
    #[serde(skip_serializing_if = "Option::is_none")]
    holds: Option<&'static str>,
    #[serde(flatten)]
    elements: KvElements,
}

impl From<KvPrecision> for KvPrecisionJson {
    fn from(precision: KvPrecision) -> Self {
        let label = precision.label();
        let tensors = match precision {
            KvPrecision::Uniform(elements) => vec![KvTensorJson {
                holds: None,
                elements,
            }],
            KvPrecision::Mixed(tensors) => tensors
                .into_iter()
                .map(|tensor| KvTensorJson {
                    holds: Some(tensor.holds),
                    elements: tensor.elements,
                })
                .collect(),
        };
        Self { label, tensors }
    }
}

impl KvPrecision {
    pub const FP32: Self = Self::Uniform(KvElements::plain(ElementType::Fp32));
    pub const BF16: Self = Self::Uniform(KvElements::plain(ElementType::Bf16));
    pub const FP8_E4M3: Self = Self::Uniform(KvElements::plain(ElementType::Fp8E4m3));

    /// Every value in the cached form of `dtype` ([`KvElements::of`]).
    pub fn of(dtype: DType) -> Self {
        Self::Uniform(KvElements::of(dtype))
    }

    /// A single tensor of block-quantized values.
    pub const fn block_scaled(dtype: ElementType, scale: ElementType, per_values: u32) -> Self {
        Self::Uniform(KvElements::block_scaled(dtype, scale, per_values))
    }

    /// Tensors of different element types, each `(what it holds, elements)`.
    pub fn mixed(tensors: &[(&'static str, KvElements)]) -> Self {
        Self::Mixed(
            tensors
                .iter()
                .map(|&(holds, elements)| KvTensor { holds, elements })
                .collect(),
        )
    }

    /// A reader's label, such as `fp8 e4m3 + fp32 scale per 128`.
    pub fn label(&self) -> String {
        match self {
            Self::Uniform(elements) => elements.label(),
            Self::Mixed(tensors) => tensors
                .iter()
                .map(|tensor| format!("{} {}", tensor.holds, tensor.elements.label()))
                .collect::<Vec<_>>()
                .join(", "),
        }
    }

    /// Whether `bytes` can hold whole blocks of this precision: checked for a
    /// uniform precision, where the bytes are a run of one element type's
    /// blocks. A mixed precision's split is not recorded, so it passes.
    pub fn holds_whole_blocks(&self, bytes: u64) -> bool {
        match self {
            Self::Uniform(elements) => (bytes * 8) % elements.block_bits() == 0,
            Self::Mixed(_) => true,
        }
    }
}

/// How a part grows with the request's context.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum KvGrowth {
    /// One entry per `tokens_per_entry` context tokens, kept for the request's
    /// whole life. `1` for ordinary attention KV.
    PerToken { tokens_per_entry: u32 },
    /// One entry per token, only for the last `window_tokens` tokens.
    SlidingWindow { window_tokens: u32 },
    /// One entry per request, whatever its length.
    PerRequest,
}

/// Where the serving engine keeps a part's bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PartStorage {
    /// The paged KV pool the engine sizes from its KV budget: what capacity,
    /// admission, prefix reuse and tiering charge.
    #[default]
    SharedPool,
    /// A pool of the part's own, outside the budget the shared pool is sized
    /// from (vLLM `--draft-kv-pool` keeps a draft's KV in Pool 1). Never
    /// charged against the shared pool.
    OwnPool,
    /// A slot per sequence the engine reserves before it sizes the pool
    /// (DeepInfer's state slots): charged once, as
    /// [`EngineOverhead::fixed_device_bytes`], never per request.
    PreallocatedSlots,
}

/// What the serving engine adds to one part.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct PartOverhead {
    /// Bytes the engine allocates per entry when larger than the model's own,
    /// such as a head size padded to a power of two or a mamba page padded to
    /// the attention page.
    pub padded_bytes_per_entry: Option<u64>,
    /// State copies the engine keeps per running request whatever the cache
    /// mode: one plus vLLM's speculative blocks. `None` means one. L5 adds
    /// align mode's previous-step copy to vLLM's concurrency estimate only.
    pub copies: Option<u32>,
    /// Where the engine keeps the part. Anything but the shared pool is out of
    /// every L5 charge.
    pub stored_in: PartStorage,
}

/// What the serving engine adds to the whole pool.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct EngineOverhead {
    /// Block size, where it is large enough to matter: vLLM's hybrid allocator
    /// scales the attention block to fit a mamba page (1056 to 2304 tokens).
    /// Per-token parts are allocated in whole blocks, prefix hits and recurrent
    /// checkpoints land on block boundaries, and prefill chunks align to them.
    /// `None` leaves block rounding out, as it is for ordinary 16-token blocks.
    pub block_tokens: Option<u32>,
    /// Bytes the engine takes out of the KV budget before sizing the pool
    /// (null block, persistent device buffers).
    pub fixed_device_bytes: u64,
}

impl EngineOverhead {
    /// The engine run with `block_tokens`-token blocks instead. The fixed
    /// bytes scale with the block (they hold the null block) when a block was
    /// declared, and stay as they are otherwise.
    pub fn with_block_tokens(self, block_tokens: u32) -> Self {
        let fixed_device_bytes = match self.block_tokens {
            Some(declared) => u64::try_from(
                u128::from(self.fixed_device_bytes) * u128::from(block_tokens)
                    / u128::from(declared),
            )
            .expect("scaled fixed device bytes fit in u64"),
            None => self.fixed_device_bytes,
        };
        Self {
            block_tokens: Some(block_tokens),
            fixed_device_bytes,
        }
    }
}

impl KvCacheLayout {
    /// A layout with no parts yet and no engine overhead.
    pub fn new() -> Self {
        Self {
            parts: Vec::new(),
            engine: EngineOverhead::default(),
            pool_blocks: None,
        }
    }

    pub fn with_part(mut self, part: KvCachePart) -> Self {
        self.parts.push(part);
        self
    }

    /// The parts the engine keeps in its shared paged pool: the only ones L5
    /// charges (capacity, admission, unit size, prefix reuse, transfers and
    /// tiering). A part kept in its own pool or in preallocated slots is
    /// listed in `parts` but never charged here.
    pub fn pool_parts(&self) -> impl Iterator<Item = &KvCachePart> {
        self.parts.iter().filter(|part| part.in_shared_pool())
    }

    pub fn with_engine(mut self, engine: EngineOverhead) -> Self {
        self.engine = engine;
        self
    }

    /// Every part cut over `shards` more ranks: a pipeline-parallel replica,
    /// whose stages each cache only their own layers.
    pub fn sharded(mut self, shards: u32) -> Self {
        for part in &mut self.parts {
            part.placement.shards *= shards;
            if let Some(first) = &mut part.placement.first_rank {
                *first *= shards;
            }
        }
        self
    }

    /// The engine allocates `blocks` blocks of its block size, whatever the
    /// KV budget would hold ([`Self::pool_blocks`]).
    pub fn with_pool_blocks(mut self, blocks: u64) -> Self {
        self.pool_blocks = Some(blocks);
        self
    }

    /// Bytes one more token of context adds to the shared pool once every
    /// sliding window is full: its per-token parts only. Used to size
    /// transfers and logs that speak in tokens.
    pub fn per_token_bytes(&self) -> u64 {
        self.pool_parts()
            .filter_map(|part| match part.growth {
                KvGrowth::PerToken { tokens_per_entry } => {
                    Some(part.bytes_per_entry / u64::from(tokens_per_entry.max(1)))
                }
                _ => None,
            })
            .sum()
    }

    /// Reject a layout whose parts do not all sit on `attention_shards` ranks
    /// (`shards × replicas`), the GPUs one KV partition spans, or on a
    /// subgroup inside them when the part names its first rank. A one-GPU
    /// partition accepts only the default placement.
    pub fn check_placement(&self, attention_shards: u16) -> anyhow::Result<()> {
        let ranks = u32::from(attention_shards.max(1));
        for part in &self.parts {
            let width = part.placement.ranks();
            let fits = match part.placement.first_rank {
                Some(first) => width > 0 && first + width <= ranks,
                None => width == ranks,
            };
            anyhow::ensure!(
                fits,
                "KV cache part {} sits on {} shards x {} replicas, but the partition \
                 spans {ranks} ranks",
                part.name,
                part.placement.shards,
                part.placement.replicas
            );
        }
        Ok(())
    }

    /// Reject layouts L5 cannot account: no part in the shared pool, a zero-byte part, bytes
    /// that are not whole blocks of the part's declared precision, a zero
    /// window or entry span, or an engine block of zero tokens.
    pub fn validate(&self) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.pool_parts().next().is_some(),
            "KV cache layout has no part in the shared pool"
        );
        for part in &self.parts {
            anyhow::ensure!(
                part.bytes_per_entry > 0,
                "KV cache part {} has zero bytes per entry",
                part.name
            );
            anyhow::ensure!(
                part.precision
                    .holds_whole_blocks(part.one_copy_bytes_per_entry()),
                "KV cache part {} declares {} but its {} bytes per entry are not whole \
                 elements of it",
                part.name,
                part.precision.label(),
                part.one_copy_bytes_per_entry()
            );
            if let Some(padded) = part.overhead.padded_bytes_per_entry {
                anyhow::ensure!(
                    padded >= part.bytes_per_entry,
                    "KV cache part {} pads {} bytes down to {padded}",
                    part.name,
                    part.bytes_per_entry
                );
            }
            anyhow::ensure!(
                part.overhead.copies != Some(0),
                "KV cache part {} keeps zero copies",
                part.name
            );
            match part.growth {
                KvGrowth::PerToken { tokens_per_entry } => anyhow::ensure!(
                    tokens_per_entry > 0,
                    "KV cache part {} has zero tokens per entry",
                    part.name
                ),
                KvGrowth::SlidingWindow { window_tokens } => anyhow::ensure!(
                    window_tokens > 0,
                    "KV cache part {} has a zero-token window",
                    part.name
                ),
                KvGrowth::PerRequest => {}
            }
        }
        anyhow::ensure!(
            self.engine.block_tokens != Some(0),
            "KV cache layout has a zero-token engine block"
        );
        if let Some(blocks) = self.pool_blocks {
            let block = self.engine.block_tokens.unwrap_or(0);
            anyhow::ensure!(
                blocks > 0 && block > 0,
                "a fixed pool of {blocks} blocks needs a nonzero count and an engine block size"
            );
            for part in self.pool_parts() {
                anyhow::ensure!(
                    matches!(part.growth, KvGrowth::PerToken { tokens_per_entry }
                        if block % tokens_per_entry == 0),
                    "KV cache part {} is not per-token entries that fill a {block}-token block \
                     of the fixed pool",
                    part.name
                );
            }
        }
        Ok(())
    }
}

impl Default for KvCacheLayout {
    fn default() -> Self {
        Self::new()
    }
}

/// One pipeline replica's KV, stage by stage and stored once: what balanced
/// retention (`worker::kv::BalancedRetention`) splits a retained context by.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PipelineKvShares {
    /// Each stage's cache: every KV source its layers read, its own and the
    /// copies of sources another stage computes.
    pub stages: Vec<KvCacheLayout>,
    /// The whole model's per-token cache with each source once (no copies).
    /// Only its per-token parts are read.
    pub unique: KvCacheLayout,
}

impl PipelineKvShares {
    /// Stages that copy no source: the model's cache is the stages' per-token
    /// pool parts together.
    pub fn without_copies(stages: Vec<KvCacheLayout>) -> Self {
        let mut unique = KvCacheLayout::new();
        for part in stages.iter().flat_map(|stage| stage.pool_parts()) {
            if matches!(part.growth, KvGrowth::PerToken { .. }) {
                unique = unique.with_part(part.clone());
            }
        }
        Self { stages, unique }
    }
}

impl KvCachePart {
    /// Ordinary attention KV: one entry per token, kept for the whole request.
    pub fn per_token(name: &'static str, bytes_per_token: u64, precision: KvPrecision) -> Self {
        Self::compressed(name, 1, bytes_per_token, precision)
    }

    /// One entry per `tokens_per_entry` tokens (a DSA kpool indexer, a
    /// DeepSeek-V4 compressed cache).
    pub fn compressed(
        name: &'static str,
        tokens_per_entry: u32,
        bytes_per_entry: u64,
        precision: KvPrecision,
    ) -> Self {
        Self::new(
            name,
            KvGrowth::PerToken { tokens_per_entry },
            bytes_per_entry,
            precision,
        )
    }

    /// The last `window_tokens` tokens only (sliding-window attention, a
    /// short-conv window).
    pub fn sliding_window(
        name: &'static str,
        window_tokens: u32,
        bytes_per_token: u64,
        precision: KvPrecision,
    ) -> Self {
        Self::new(
            name,
            KvGrowth::SlidingWindow { window_tokens },
            bytes_per_token,
            precision,
        )
    }

    /// One state per request (GDN / KDA conv + SSM state, a circular buffer).
    pub fn per_request(name: &'static str, bytes_per_request: u64, precision: KvPrecision) -> Self {
        Self::new(name, KvGrowth::PerRequest, bytes_per_request, precision)
    }

    fn new(
        name: &'static str,
        growth: KvGrowth,
        bytes_per_entry: u64,
        precision: KvPrecision,
    ) -> Self {
        Self {
            name,
            model: ModelRole::Target,
            precision,
            growth,
            bytes_per_entry,
            prefix_reusable: true,
            overhead: PartOverhead::default(),
            placement: RankPlacement::default(),
        }
    }

    /// The model that keeps the part, when it is not the target alone.
    pub fn held_by(mut self, model: ModelRole) -> Self {
        self.model = model;
        self
    }

    /// The engine keeps the part somewhere other than the shared pool.
    pub fn stored_in(mut self, storage: PartStorage) -> Self {
        self.overhead.stored_in = storage;
        self
    }

    /// Whether the engine keeps the part in its shared paged pool, the one
    /// L5 charges.
    pub fn in_shared_pool(&self) -> bool {
        self.overhead.stored_in == PartStorage::SharedPool
    }

    pub fn padded_to(mut self, padded_bytes_per_entry: u64) -> Self {
        self.overhead.padded_bytes_per_entry = Some(padded_bytes_per_entry);
        self
    }

    pub fn with_copies(mut self, copies: u32) -> Self {
        self.overhead.copies = Some(copies);
        self
    }

    pub fn not_prefix_reusable(mut self) -> Self {
        self.prefix_reusable = false;
        self
    }

    /// One copy of this part is cut over `shards` ranks (heads split by TP,
    /// layers split by PP stage). The bytes are unchanged: they are still one
    /// copy's, now spread over more GPUs.
    pub fn sharded(mut self, shards: u32) -> Self {
        self.placement.shards *= shards;
        self
    }

    /// The partition keeps `replicas` copies of this part (an MLA latent or MQA
    /// cache on every TP rank). Every byte count, padding included, scales by
    /// `replicas`, so declare the placement after `padded_to`.
    pub fn replicated(mut self, replicas: u32) -> Self {
        self.placement.replicas *= replicas;
        self.bytes_per_entry *= u64::from(replicas);
        if let Some(padded) = &mut self.overhead.padded_bytes_per_entry {
            *padded *= u64::from(replicas);
        }
        self
    }

    /// Both factors of `placement`, as from [`gqa_placement`].
    pub fn placed(self, placement: RankPlacement) -> Self {
        let mut part = self
            .sharded(placement.shards)
            .replicated(placement.replicas);
        part.placement.first_rank = placement.first_rank;
        part
    }

    /// This part sits on the contiguous subgroup of `shards × replicas` ranks
    /// that starts at `rank`, not on the whole partition.
    pub fn starting_at_rank(mut self, rank: u32) -> Self {
        self.placement.first_rank = Some(rank);
        self
    }

    /// The model's own bytes of this part for one request of
    /// `context_tokens`, stored once: no replicas, padding, state copies,
    /// block rounding or in-flight tokens. The intrinsic size a report
    /// measures amplification against.
    pub fn one_copy_bytes_at(&self, context_tokens: u64) -> u64 {
        let entries = match self.growth {
            KvGrowth::PerToken { tokens_per_entry } => {
                context_tokens.div_ceil(u64::from(tokens_per_entry.max(1)))
            }
            KvGrowth::SlidingWindow { window_tokens } => {
                context_tokens.min(u64::from(window_tokens))
            }
            KvGrowth::PerRequest => 1,
        };
        entries * self.one_copy_bytes_per_entry()
    }

    /// One entry stored once: `bytes_per_entry` without the replicas.
    pub fn one_copy_bytes_per_entry(&self) -> u64 {
        self.bytes_per_entry / u64::from(self.placement.replicas.max(1))
    }

    /// One entry's bytes on one GPU the part sits on: `bytes_per_entry` over
    /// `shards × replicas` ranks. A GPU outside its subgroup holds none.
    pub fn per_gpu_bytes_per_entry(&self) -> f64 {
        self.bytes_per_entry as f64 / f64::from(self.placement.ranks().max(1))
    }
}

/// Per-token bytes of one copy of `layers` GQA layers: K and V of every KV
/// head. How a TP group holds that copy is [`gqa_placement`].
pub fn gqa_kv_bytes_per_token(
    layers: u64,
    num_kv_heads: u64,
    k_head_dim: u64,
    v_head_dim: u64,
    dtype_bytes: u64,
) -> u64 {
    layers * num_kv_heads * (k_head_dim + v_head_dim) * dtype_bytes
}

/// How an attention TP group of `attn_tp` ranks holds GQA KV of
/// `num_kv_heads` heads: split by head over `min(heads, tp)` ranks, and, when
/// TP exceeds the head count, every head repeated on `tp / heads` ranks (each
/// rank still stores one whole head; vLLM requires `tp` to be a multiple of the
/// head count then).
pub fn gqa_placement(num_kv_heads: u64, attn_tp: u64) -> RankPlacement {
    let tp = attn_tp.max(1);
    let shards = num_kv_heads.max(1).min(tp);
    RankPlacement {
        first_rank: None,
        shards: u32::try_from(shards).expect("KV head count exceeds u32"),
        replicas: u32::try_from(tp / shards).expect("attention TP exceeds u32"),
    }
}

/// vLLM's hybrid attention block (`_align_hybrid_block_size`): the smallest
/// multiple of the attention kernel's `kernel_block_tokens` whose per-layer
/// attention page (`attn_page_bytes_per_token` per token) holds one layer's
/// recurrent-state page. The state page is then padded up to that attention
/// page. Both operands are per layer and per rank.
pub fn hybrid_attention_block_tokens(
    kernel_block_tokens: u64,
    state_page_bytes: u64,
    attn_page_bytes_per_token: u64,
) -> u32 {
    let aligned_page = kernel_block_tokens * attn_page_bytes_per_token.max(1);
    let blocks = state_page_bytes.div_ceil(aligned_page).max(1);
    u32::try_from(kernel_block_tokens * blocks).expect("hybrid block size exceeds u32")
}

/// One request's cache in vLLM's hybrid allocator for a model of
/// `attn_layers` per-token attention layers and `state_layers` recurrent
/// layers (GDN): the attention KV per token, and one state page per
/// recurrent layer padded to the attention page of one hybrid block
/// ([`hybrid_attention_block_tokens`]). One null block of every attention
/// layer's page leaves the pool. With no recurrent layer it is plain
/// per-token attention. The attention KV is stored at `attn_precision`, the
/// state page at `state_precision`.
pub fn hybrid_attention_state_layout(
    kernel_block_tokens: u64,
    attn_page_bytes_per_token: u64,
    attn_layers: u64,
    attn_precision: KvPrecision,
    state_page_bytes: u64,
    state_layers: u64,
    state_precision: KvPrecision,
) -> KvCacheLayout {
    let kv_bytes_per_token = attn_page_bytes_per_token * attn_layers;
    let mut layout = KvCacheLayout::new();
    if kv_bytes_per_token > 0 {
        layout = layout.with_part(KvCachePart::per_token(
            "gqa",
            kv_bytes_per_token,
            attn_precision,
        ));
    }
    if state_layers == 0 {
        return layout;
    }
    let block_tokens = hybrid_attention_block_tokens(
        kernel_block_tokens,
        state_page_bytes,
        attn_page_bytes_per_token,
    );
    let padded_state_page = u64::from(block_tokens) * attn_page_bytes_per_token;
    layout
        .with_part(
            KvCachePart::per_request("gdn", state_page_bytes * state_layers, state_precision)
                .padded_to(padded_state_page * state_layers),
        )
        .with_engine(EngineOverhead {
            block_tokens: Some(block_tokens),
            fixed_device_bytes: u64::from(block_tokens) * kv_bytes_per_token,
        })
}

#[cfg(test)]
mod tests {
    use crate::contract::kv_layout::*;

    #[test]
    fn gqa_heads_split_up_to_the_head_count_and_repeat_beyond_it() {
        // Llama-3-8B: 32 layers, 8 KV heads of 128, bf16.
        let one_copy = gqa_kv_bytes_per_token(32, 8, 128, 128, 2);
        assert_eq!(one_copy, 131_072);
        let tp1 = gqa_placement(8, 1);
        assert_eq!((tp1.shards, tp1.replicas), (1, 1));
        let tp8 = gqa_placement(8, 8);
        assert_eq!((tp8.shards, tp8.replicas), (8, 1));
        // TP16 stores 16 heads: every head on two ranks.
        let tp16 = gqa_placement(8, 16);
        assert_eq!((tp16.shards, tp16.replicas), (8, 2));
        let part = KvCachePart::per_token("gqa", one_copy, KvPrecision::FP8_E4M3).placed(tp16);
        assert_eq!(part.bytes_per_entry, 2 * one_copy);
        assert_eq!(part.one_copy_bytes_at(1), one_copy);
    }

    #[test]
    fn a_part_serializes_its_entry_stored_once_over_the_partition_and_per_gpu() {
        // GLM-5.2's MLA latent on attention TP4: each rank holds the whole copy.
        let mla = KvCachePart::per_token("mla", 576, KvPrecision::FP8_E4M3).replicated(4);
        let json = serde_json::to_value(mla).unwrap();
        assert_eq!(json["bytes_per_entry"], 4 * 576);
        assert_eq!(json["one_copy_bytes_per_entry"], 576);
        assert_eq!(json["per_gpu_bytes_per_entry"], 576.0);
        // GQA heads split over TP16, each head on two ranks.
        let gqa =
            KvCachePart::per_token("gqa", 1024, KvPrecision::FP8_E4M3).placed(gqa_placement(8, 16));
        let json = serde_json::to_value(gqa).unwrap();
        assert_eq!(json["bytes_per_entry"], 2 * 1024);
        assert_eq!(json["one_copy_bytes_per_entry"], 1024);
        assert_eq!(json["per_gpu_bytes_per_entry"], 128.0);
        assert_eq!(json["placement"]["replicas"], 2);
    }

    #[test]
    fn replication_scales_bytes_and_padding_but_sharding_does_not() {
        let mla = KvCachePart::per_token("mla", 576, KvPrecision::FP8_E4M3)
            .padded_to(640)
            .replicated(4);
        assert_eq!(mla.bytes_per_entry, 4 * 576);
        assert_eq!(mla.overhead.padded_bytes_per_entry, Some(4 * 640));
        assert_eq!(mla.one_copy_bytes_at(1), 576);
        let state = KvCachePart::per_request("state", 1000, KvPrecision::FP8_E4M3)
            .with_copies(2)
            .sharded(4);
        assert_eq!(state.bytes_per_entry, 1000);
        assert_eq!(state.overhead.copies, Some(2));
        assert_eq!(state.placement.ranks(), 4);
        let layout = KvCacheLayout::new().with_part(mla).with_part(state);
        assert!(layout.check_placement(4).is_ok());
        assert!(layout.check_placement(2).is_err());
        let unplaced =
            KvCacheLayout::new().with_part(KvCachePart::per_token("kv", 8, KvPrecision::FP8_E4M3));
        assert!(unplaced.check_placement(1).is_ok());
        assert!(unplaced.check_placement(4).is_err());
    }

    #[test]
    fn one_copy_bytes_leave_out_replicas_and_engine_overhead() {
        let context_tokens = 1001;
        let mla = KvCachePart::per_token("mla", 576, KvPrecision::FP8_E4M3)
            .padded_to(640)
            .replicated(4);
        assert_eq!(mla.one_copy_bytes_at(context_tokens), 1001 * 576);
        let indexer =
            KvCachePart::compressed("indexer", 4, 132, KvPrecision::FP8_E4M3).replicated(4);
        assert_eq!(indexer.one_copy_bytes_at(context_tokens), 251 * 132);
        let swa = KvCachePart::sliding_window("swa", 128, 7, KvPrecision::FP8_E4M3).sharded(4);
        assert_eq!(swa.one_copy_bytes_at(context_tokens), 128 * 7);
        assert_eq!(swa.one_copy_bytes_at(100), 100 * 7);
        let state = KvCachePart::per_request("state", 1000, KvPrecision::FP8_E4M3)
            .with_copies(2)
            .sharded(4);
        assert_eq!(state.one_copy_bytes_at(context_tokens), 1000);
    }

    #[test]
    fn per_token_bytes_sum_only_the_parts_that_grow() {
        let layout = KvCacheLayout::new()
            .with_part(KvCachePart::per_token(
                "global",
                1000,
                KvPrecision::FP8_E4M3,
            ))
            .with_part(KvCachePart::compressed(
                "indexer",
                4,
                400,
                KvPrecision::FP8_E4M3,
            ))
            .with_part(KvCachePart::sliding_window(
                "swa",
                128,
                7,
                KvPrecision::FP8_E4M3,
            ))
            .with_part(KvCachePart::per_request(
                "state",
                1 << 20,
                KvPrecision::FP8_E4M3,
            ));
        assert_eq!(layout.per_token_bytes(), 1100);
    }

    /// A part may sit on a contiguous subgroup (the indexer on rank 0, K on
    /// ranks 1..8); it must fit inside the partition. Sharding the layout
    /// moves the subgroup with it.
    #[test]
    fn a_part_on_a_rank_subgroup_fits_inside_the_partition() {
        let part = |name| KvCachePart::per_token(name, 8, KvPrecision::FP8_E4M3);
        let layout = KvCacheLayout::new()
            .with_part(part("index").starting_at_rank(0))
            .with_part(part("k").replicated(7).starting_at_rank(1));
        assert!(layout.check_placement(8).is_ok());
        assert!(layout.check_placement(7).is_err());
        let k = &layout.parts[1];
        assert_eq!(k.per_gpu_bytes_per_entry(), 8.0);
        assert_eq!(k.one_copy_bytes_per_entry(), 8);
        let doubled = layout.clone().sharded(2);
        assert_eq!(doubled.parts[1].placement.first_rank, Some(2));
        assert!(doubled.check_placement(16).is_ok());
        let spilling = KvCacheLayout::new().with_part(part("k").replicated(7).starting_at_rank(2));
        assert!(spilling.check_placement(8).is_err());
        let whole = KvCacheLayout::new().with_part(part("k").replicated(8));
        assert!(whole.check_placement(8).is_ok());
    }

    #[test]
    fn a_fixed_pool_needs_block_filling_per_token_parts() {
        let block = |tokens| EngineOverhead {
            block_tokens: tokens,
            fixed_device_bytes: 0,
        };
        let per_token = KvCacheLayout::new().with_part(KvCachePart::compressed(
            "index",
            4,
            8,
            KvPrecision::FP8_E4M3,
        ));
        assert!(per_token
            .clone()
            .with_engine(block(Some(16)))
            .with_pool_blocks(3)
            .validate()
            .is_ok());
        assert!(per_token
            .clone()
            .with_engine(block(None))
            .with_pool_blocks(3)
            .validate()
            .is_err());
        assert!(per_token
            .clone()
            .with_engine(block(Some(6)))
            .with_pool_blocks(3)
            .validate()
            .is_err());
        assert!(per_token
            .with_engine(block(Some(16)))
            .with_pool_blocks(0)
            .validate()
            .is_err());
        let window = KvCacheLayout::new()
            .with_part(KvCachePart::sliding_window(
                "swa",
                64,
                8,
                KvPrecision::FP8_E4M3,
            ))
            .with_engine(block(Some(16)))
            .with_pool_blocks(3);
        assert!(window.validate().is_err());
    }

    #[test]
    fn validate_rejects_parts_l5_cannot_account() {
        assert!(KvCacheLayout::new().validate().is_err());
        let zero_window = KvCacheLayout::new().with_part(KvCachePart::sliding_window(
            "swa",
            0,
            8,
            KvPrecision::FP8_E4M3,
        ));
        assert!(zero_window.validate().is_err());
        let shrinking = KvCacheLayout::new()
            .with_part(KvCachePart::per_token("kv", 8, KvPrecision::FP8_E4M3).padded_to(4));
        assert!(shrinking.validate().is_err());
        let ok =
            KvCacheLayout::new().with_part(KvCachePart::per_token("kv", 8, KvPrecision::FP8_E4M3));
        assert!(ok.validate().is_ok());
    }

    #[test]
    fn a_precision_serializes_its_label_and_tensors() {
        let index = KvPrecision::block_scaled(ElementType::Fp8E4m3, ElementType::Fp32, 128);
        assert_eq!(index.label(), "fp8 e4m3 + fp32 scale per 128");
        assert_eq!(
            serde_json::to_value(&index).unwrap(),
            serde_json::json!({
                "label": "fp8 e4m3 + fp32 scale per 128",
                "tensors": [{"dtype": "fp8_e4m3", "scale": {"dtype": "fp32", "per_values": 128}}],
            })
        );
        let state = KvPrecision::mixed(&[
            ("ssm state", KvElements::plain(ElementType::Fp32)),
            ("conv window", KvElements::of(DType::Bf16)),
        ]);
        assert_eq!(state.label(), "ssm state fp32, conv window bf16");
        let json = serde_json::to_value(&state).unwrap();
        assert_eq!(
            json["tensors"][1],
            serde_json::json!({"holds": "conv window", "dtype": "bf16"})
        );
        assert_eq!(
            KvPrecision::of(DType::Nvfp4E2m1).label(),
            "fp4 e2m1 + fp8 e4m3 scale per 16"
        );
        assert_eq!(
            KvPrecision::of(DType::Mxfp8E4m3).label(),
            "fp8 e4m3 + ue8m0 scale per 32"
        );
    }

    #[test]
    fn a_part_serializes_whose_it_is_and_how_it_is_stored() {
        let draft = KvCachePart::sliding_window("draft_swa", 64, 4096, KvPrecision::BF16)
            .held_by(ModelRole::Draft);
        let json = serde_json::to_value(&draft).unwrap();
        assert_eq!(json["model"], "draft");
        assert_eq!(json["precision"]["label"], "bf16");
        let target = KvCachePart::per_token("kv", 8, KvPrecision::FP8_E4M3);
        assert_eq!(serde_json::to_value(&target).unwrap()["model"], "target");
    }

    #[test]
    fn declared_precision_must_fit_the_bytes() {
        let layout = |bytes, precision| {
            KvCacheLayout::new().with_part(KvCachePart::per_token("kv", bytes, precision))
        };
        assert!(layout(6, KvPrecision::BF16).validate().is_ok());
        assert!(layout(7, KvPrecision::BF16).validate().is_err());
        // An FP8 DSA index key: 128 values and one FP32 scale, 132 B a layer.
        let index = KvPrecision::block_scaled(ElementType::Fp8E4m3, ElementType::Fp32, 128);
        assert!(layout(3 * 132, index.clone()).validate().is_ok());
        assert!(layout(3 * 128, index).validate().is_err());
        // NVFP4 and MXFP8 records as DeepSeek-V4.1 stores them.
        assert!(layout(288, KvPrecision::of(DType::Nvfp4E2m1))
            .validate()
            .is_ok());
        assert!(layout(528, KvPrecision::of(DType::Mxfp8E4m3))
            .validate()
            .is_ok());
        assert!(layout(512, KvPrecision::of(DType::Mxfp8E4m3))
            .validate()
            .is_err());
        // A mixed entry's split is not recorded, so it is not checked.
        let mixed = KvPrecision::mixed(&[
            ("latent", KvElements::plain(ElementType::Fp8E4m3)),
            ("rope", KvElements::plain(ElementType::Bf16)),
        ]);
        assert!(layout(7, mixed).validate().is_ok());
        // A part outside the shared pool is checked too.
        let own_pool = layout(8, KvPrecision::FP8_E4M3).with_part(
            KvCachePart::per_token("draft", 7, KvPrecision::BF16)
                .held_by(ModelRole::Draft)
                .stored_in(PartStorage::OwnPool),
        );
        assert!(own_pool.validate().is_err());
    }

    #[test]
    fn parts_outside_the_shared_pool_are_listed_but_never_pooled() {
        let layout = KvCacheLayout::new()
            .with_part(KvCachePart::per_token("kv", 1000, KvPrecision::FP8_E4M3))
            .with_part(
                KvCachePart::per_token("draft", 500, KvPrecision::BF16)
                    .held_by(ModelRole::Draft)
                    .stored_in(PartStorage::OwnPool),
            )
            .with_part(
                KvCachePart::per_token("slot", 300, KvPrecision::BF16)
                    .stored_in(PartStorage::PreallocatedSlots),
            )
            .sharded(2);
        assert_eq!(layout.per_token_bytes(), 1000);
        assert_eq!(
            layout
                .pool_parts()
                .map(|part| part.name)
                .collect::<Vec<_>>(),
            ["kv"]
        );
        assert_eq!(layout.parts[1].placement.shards, 2);
        assert!(layout.check_placement(2).is_ok());
        let json = serde_json::to_value(&layout).unwrap();
        assert_eq!(json["parts"].as_array().unwrap().len(), 3);
        assert_eq!(json["parts"][0]["overhead"]["stored_in"], "shared_pool");
        assert_eq!(json["parts"][1]["overhead"]["stored_in"], "own_pool");
        assert_eq!(
            json["parts"][2]["overhead"]["stored_in"],
            "preallocated_slots"
        );
        // A layout with nothing in the shared pool has nothing to charge.
        let no_pool = KvCacheLayout::new().with_part(
            KvCachePart::per_token("draft", 500, KvPrecision::BF16).stored_in(PartStorage::OwnPool),
        );
        assert!(no_pool.validate().is_err());
    }
}
