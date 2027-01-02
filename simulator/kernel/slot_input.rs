//! `SlotInput` — one leaf's typed kernel input, captured for the `cost_log`
//! `slot_input` column (the per-kernel Perfetto trace). A **closed** enum over
//! every leaf input type, stored inline in the per-iter capture buffer (no
//! per-slot box) and serialized to JSON on the writer thread.
//!
//! This is a deliberate exception to the codebase's "no central enum, kernels
//! self-register via `inventory`" rule (`kernel/kernels/engine.rs`): a closed
//! enum is the price of inline capture — it removes the per-slot heap box the
//! `erased_serde` variant pays (measured ~28% sim-thread wall on a saturating
//! run; see memory `slot-input-capture-centralized-enum`). Adding a kernel whose
//! input reaches a leaf means one new `log_inputs!` line below; the
//! `K::Input: Into<SlotInput>` bound on `Op::eval` turns a missing entry into a
//! compile error, so the registry can't silently drift.

use serde::Serialize;

use crate::kernels::{
    BiasedTokenSelectKernelInput, ResidualStreamMapKernelInput, RopeRotateKernelInput,
    AllGatherKernelInput, ReduceScatterKernelInput, GemmDgradKernelInput, GemmWgradKernelInput, RmsNormBackwardKernelInput, AttentionStateMergeKernelInput, ContiguousVarlenAttentionKernelInput, MlaCacheGatherDequantKernelInput, FlashAttentionTrainForwardKernelInput, FlashAttentionTrainBackwardKernelInput, MultiTensorAdamKernelInput, MultiTensorL2normKernelInput,
    KdaChunkTrainBackwardKernelInput, DsaSparseMlaTrainBackwardKernelInput, GroupedGemmWgradKernelInput,
    AllReduceFusionKernelInput, AllReduceKernelInput, AllReduceResidualRmsNormKernelInput,
    BatchedGemmKernelInput, Bf16FusedMoeKernelInput, ClampedSwigluKernelInput,
    CompressedSparseMlaDecodeKernelInput, CompressedSparseMlaPrefillKernelInput,
    DsaCompressedPrefillKernelInput, DsaIndexCacheAppendKernelInput,
    DsaIndexerQRopeQuantKernelInput, DsaIndexerQRopeQuantWeightFoldKernelInput,
    DsaMqaLogitsPrefillKernelInput, DsaPagedMqaLogitsDecodeKernelInput,
    DsaPersistentTopkDecodeKernelInput, DsaPersistentTopkDecodeRequests, DsaSparseIndexRemapKernelInput,
    DsaSparseMlaAttentionKernelInput, DsaSparseMlaPrefillKernelInput, DsaTopkPrefillKernelInput,
    ElementwiseKernelInput, Fa3VarlenAttentionKernelInput, Fa4VarlenAttentionKernelInput, FlashinferAttnDecodeKernelInput, FlashinferAttnPrefillKernelInput,
    FlashinferAttnRectKernelInput, Fp8BlockQuantKernelInput, Fp8BlockscaleGroupedGemmKernelInput,
    Fp8PerTokenGroupQuantKernelInput, GdnCausalConvDecodeKernelInput,
    GdnCausalConvPrefillKernelInput, GdnChunkDeltaRuleKernelInput, GdnGatedRmsNormKernelInput,
    GdnPrefillConvPrepKernelInput, GdnPrefillPostConvKernelInput, GdnRecurrentDecodeGatedNormKernelInput,
    GdnRecurrentDecodeKernelInput, GemmFp32OutputKernelInput, GroupedGemmKernelInput,
    InvRopeFp8QuantKernelInput, KdaChunkPrefillKernelInput, KdaRecurrentDecodeKernelInput,
    KvCacheAppendKernelInput, KvCompressStoreKernelInput, LogitsTopkKernelInput,
    HcFusedPostPreRmsNormKernelInput, HcLowRankKernelInput, MhcRmsNormKernelInput, MlaCacheAppendKernelInput, MlaRopeQuantizeFp8KernelInput,
    MoeAlignBlockSizeKernelInput, MoeAlltoallKernelInput, MoeAlltoallPrepareKernelInput,
    MoeEpCollectiveKernelInput, MoeFinalizeFuseSharedKernelInput, MoeFinalizeRoutingKernelInput,
    MoeFusedTopkKernelInput, MoeSumKernelInput, MoeTopkSoftplusSqrtKernelInput,
    Mxfp4MarlinMoeGemmKernelInput, Nvfp4FusedMoeKernelInput, Nvfp4QuantKernelInput,
    SparseMlaShardQKernelInput,
    P2pInterKernelInput, P2pIntraKernelInput, PackedKvCacheGatherKernelInput,
    QKvRmsNormKernelInput, QnormRopeKvInsertKernelInput, RelBiasAttentionKernelInput,
    ResidualRmsNormKernelInput, RmsNormKernelInput, RsSconvAgResidualRmsNormKernelInput,
    SandwichGatedResidualRmsNormKernelInput, SingleGemmKernelInput, VllmFusedMoeKernelInput,
    VllmMlaRopeKernelInput,
};

use crate::kernels::BatchedGemmStaticFp8QuantKernelInput;
use crate::kernels::{DsaMqaTopkPrefillKernelInput, MoeGroupedTopkKernelInput};
use crate::kernels::{BatchedGemmGroupFp8QuantKernelInput, MlaNormRopeCacheWriteKernelInput, MlaQueryRopeFp8QuantKernelInput, MoeNvfp4InputStagingKernelInput};
use crate::kernels::CompressedSparseMlaRopeCastKernelInput;
use crate::kernels::DsaFp32SplitStateUpdateKernelInput;
use crate::kernels::DsaPooledIndexCacheUpdateKernelInput;
use crate::kernels::DsaPooledIndexCacheWriteKernelInput;
use crate::kernels::DsaPooledLogitsDecodeRequests;
use crate::kernels::DsaPooledLogitsPageTableKernelInput;
use crate::kernels::DsaPooledLogitsPrefillKernelInput;
use crate::kernels::DsaPooledTopkPageTableKernelInput;
use crate::kernels::LogitsTopkByWidthKernelInput;
use crate::kernels::SparseMlaNormRopeCastPrefillKernelInput;
use crate::kernels::EmbeddingRowGatherKernelInput;
use crate::kernels::EngramLookupKernelInput;
use crate::kernels::{
    DenseIndexerSelectDecodeKernelInput, DenseIndexerSelectPrefillKernelInput, PagedSparseMlaKernelInput,
};
use crate::kernels::QkNormRopeFp8KvWritePooledIndexKernelInput;
use crate::kernels::Fp32RowSplitLayerNormKernelInput;
use crate::kernels::HadamardFp8QuantKernelInput;
use crate::kernels::HadamardFp8QuantWeightScaleKernelInput;
use crate::kernels::{HostRowCacheAdmitKernelInput, HostRowCacheCopyKernelInput};
use crate::kernels::IndexedRowCopyKernelInput;
use crate::kernels::MegaMoeKernelInput;
use crate::kernels::KdaCpStateExchangeKernelInput;
use crate::kernels::NcclBroadcastKernelInput;
use crate::kernels::NcclReduceKernelInput;
use crate::kernels::RowScatterGatherKernelInput;
use crate::kernels::MegaMoeRelu2PostnormKernelInput;
use crate::kernels::MoeSinkGateSelectKernelInput;
use crate::kernels::MlaRopeCacheWriteQueryConcatKernelInput;
use crate::kernels::QPadKvRopeMxfp8InsertKernelInput;
use crate::kernels::SconvQkvrPrepKernelInput;
use crate::kernels::SigmoidGatedRmsNormKernelInput;
use crate::kernels::{
    GroupedConvResidualRmsNormKernelInput, LayeredKvNormRopeCacheWriteKernelInput,
    QkNormRopeFp8KvWriteKernelInput,
};
use crate::kernels::{EngramGateKernelInput, MegaGateKernelInput, MegaMhcKernelInput};
use crate::kernels::{
    CandidateCompactLensKernelInput,
    CandidateIndexRestoreKernelInput,
    CompiledDecoderGraphKernelInput,
    CompressStatePrefillKernelInput,
    ExpandSwaIndexKernelInput,
    FusedFp8QkvKvCacheKernelInput,
    FusedNormRopeCastKernelInput,
    KvIndexCatKernelInput,
    PagedKvCacheLoadKernelInput,
    PagedKvCacheStoreKernelInput,
    RmsNormMxfp8KernelInput,
};
use crate::kernels::{
    CandidateBlockKernelInput, CandidateBlockMaxKernelInput, DeepSelectTopkKernelInput, FixedCollectiveKernelInput,
    FusedBlockIndexerDecodeKernelInput, FusedBlockIndexerPrefillKernelInput,
    MqaLogitsPrefillChunkKernelInput, SparseMqaLogitsMetadataKernelInput, SparseMqaLogitsPrefillKernelInput,
    SparseSharedKvMqaAttentionKernelInput,
};
use crate::kernels::{
    GroupedRmsNormKernelInput, PairedRmsNormKernelInput, RecurrentStateCopyKernelInput, SpeculativeRejectionSampleKernelInput,
    MultiAddRmsNormKernelInput, QkRmsNormRopeGateKernelInput, ExpertWeightedSiluAndMulKernelInput, ScaledSiluKernelInput, SiluAndMulKernelInput,
    SparseGqaPagedAttentionKernelInput, SparseIndexerLogitsDecodeKernelInput, SparseIndexerLogitsPrefillKernelInput,
    BlockSparseGqaPrefillKernelInput, SparseAttentionPrepareKernelInput, StaticFp8QuantKernelInput,
};
use crate::kernels::{
    KdaRecoverSSMCommitKernelInput, KdaRecoverSSMConvVerifyKernelInput,
    KdaRecoverSSMVerifyKernelInput,
};
use crate::kernels::{PagedAttnBatchDecodeKernelInput, PagedAttnBatchPrefillKernelInput};
use crate::kernels::{
    PagedMqaLogitsMetadataKernelInput, SparseMqaLogitsDecodeKernelInput,
    SparseMqaLogitsDecodeMetadataKernelInput, DeepSelectLogitsTopkKernelInput,
    FusedSampleKernelInput, GemmFp32AccumulateKernelInput,
};
use crate::kernels::{PleGateKernelInput, PleNgramIdsKernelInput, PleShortConvKernelInput};
use crate::kernels::PartialOutputAllToAllKernelInput;
use crate::kernels::{CuteGemmRsKernelInput, FusedAgGemmKernelInput};
use crate::kernels::{
    OfficialDsparkKernelInput, OfficialTargetAttentionKernelInput, OfficialTargetMoeKernelInput,
    OfficialVerifyHeadKernelInput,
};

/// The official verify FFN leaf that stands for a run of target layers: each
/// layer's own distinct-expert union, looked up one by one and averaged.
#[derive(Clone, Serialize)]
pub struct OfficialMoeLayersLog {
    pub batch_size: u32,
    pub history_tokens: u32,
    pub first_layer: u32,
    pub distinct_experts_by_layer: Vec<u32>,
}

/// The prefill aggregating leaf's input: the full `(prefix_len, append_len)`
/// fan-out the attention op summed into one slot (many prefill requests fold to a
/// single leaf).
#[derive(Clone, Serialize)]
pub struct AttnPrefillLog {
    pub prefill_chunk_pairs: Vec<(u32, u32)>,
}

/// The DFlash2 draft-attention aggregating leaf's input: every request's
/// `(q_len, kv_len)` rectangle summed into one slot. Unlike prefill there is no
/// causal split -- the draft attends its whole query block over the whole
/// context -- so the faithful record is the rectangle list itself.
#[derive(Clone, Serialize)]
pub struct Dflash2DraftAttnLog {
    pub rectangles: Vec<(u32, u32)>,
}

/// Sparse-MLA prefill aggregating leaf input: every request-local `(Q, S)` cell
/// whose metrics were summed into the one fixed prefill slot.
#[derive(Clone, Serialize)]
pub struct DsaSparseMlaPrefillLog {
    pub prefill_query_cache_pairs: Vec<(u32, u32)>,
}

/// Sparse-MLA decode cache input. Preserve the exact request-local lengths in
/// the trace even though the low-dimensional cache evaluates their rounded
/// uniform-equivalent context.
#[derive(Clone, Serialize)]
pub struct DsaSparseMlaDecodeLog {
    pub context_lens: Vec<u32>,
    pub decode_next_n: u32,
    pub projected_context: u32,
}

/// Sparse GQA attention as the op prices it: one launch over `num_rows` rows,
/// the row-weighted mean of its context groups' times, each evaluated at
/// `num_rows`. `context_groups` is `(rows, context)` of each group.
#[derive(Clone, Serialize)]
pub struct SparseGqaAttentionLog {
    pub num_rows: u32,
    pub context_groups: Vec<(u32, u32)>,
}

/// DSA indexer prefill fan-in: every request-local `(Q, N)` cell aggregated by
/// cache gather, logits, or top-k into its corresponding fixed leaf slot.
#[derive(Clone, Serialize)]
pub struct DsaIndexerPrefillLog {
    pub prefill_query_key_pairs: Vec<(u32, u32)>,
}

/// Declare the `SlotInput` enum + a `From<Input>` per variant from one central
/// list. `#[serde(untagged)]` so each variant serializes as just its inner input
/// object (e.g. `{"m":512}`) — the slot's kernel kind is recovered from the
/// matching per-worker `cost_manifest/` sidecar, so no tag is needed in the row.
macro_rules! log_inputs {
    ($($variant:ident => $ty:ty),+ $(,)?) => {
        #[derive(Clone, Serialize)]
        #[serde(untagged)]
        pub enum SlotInput {
            $( $variant($ty), )+
        }
        $(
            impl From<$ty> for SlotInput {
                fn from(v: $ty) -> Self { SlotInput::$variant(v) }
            }
        )+
    };
}

log_inputs! {
    Gemm        => SingleGemmKernelInput,
    BatchedGemm => BatchedGemmKernelInput,
    GroupedGemm => GroupedGemmKernelInput,
    RmsNorm     => RmsNormKernelInput,
    ResidualRmsNorm => ResidualRmsNormKernelInput,
    Elementwise => ElementwiseKernelInput,
    Fp8BlockQuant => Fp8BlockQuantKernelInput,
    Fp8BlockscaleGroupedGemm => Fp8BlockscaleGroupedGemmKernelInput,
    Fp8PerTokenGroupQuant => Fp8PerTokenGroupQuantKernelInput,
    Fp32RowSplitLayerNorm => Fp32RowSplitLayerNormKernelInput,
    DsaFp32SplitStateUpdate => DsaFp32SplitStateUpdateKernelInput,
    Nvfp4FusedMoe => Nvfp4FusedMoeKernelInput,
    MegaMoe => MegaMoeKernelInput,
    MegaMoeRelu2Postnorm => MegaMoeRelu2PostnormKernelInput,
    MegaGate => MegaGateKernelInput,
    MegaMhc => MegaMhcKernelInput,
    RopeRotate => RopeRotateKernelInput,
    ResidualStreamMap => ResidualStreamMapKernelInput,
    BiasedTokenSelect => BiasedTokenSelectKernelInput,
    EngramGate => EngramGateKernelInput,
    FusedFp8QkvKvCache => FusedFp8QkvKvCacheKernelInput,
    FusedNormRopeCast => FusedNormRopeCastKernelInput,
    RmsNormMxfp8 => RmsNormMxfp8KernelInput,
    PagedKvCacheLoad => PagedKvCacheLoadKernelInput,
    PagedKvCacheStore => PagedKvCacheStoreKernelInput,
    KvIndexCat => KvIndexCatKernelInput,
    ExpandSwaIndex => ExpandSwaIndexKernelInput,
    CompiledDecoderGraph => CompiledDecoderGraphKernelInput,
    CompressStatePrefill => CompressStatePrefillKernelInput,
    CandidateCompactLens => CandidateCompactLensKernelInput,
    CandidateIndexRestore => CandidateIndexRestoreKernelInput,
    MqaLogitsPrefillChunk => MqaLogitsPrefillChunkKernelInput,
    SparseMqaLogitsPrefill => SparseMqaLogitsPrefillKernelInput,
    SparseMqaLogitsMetadata => SparseMqaLogitsMetadataKernelInput,
    SparseMqaLogitsDecode => SparseMqaLogitsDecodeKernelInput,
    SparseMqaLogitsDecodeMetadata => SparseMqaLogitsDecodeMetadataKernelInput,
    PagedMqaLogitsMetadata => PagedMqaLogitsMetadataKernelInput,
    DeepSelectLogitsTopk => DeepSelectLogitsTopkKernelInput,
    FusedSample => FusedSampleKernelInput,
    GemmFp32Accumulate => GemmFp32AccumulateKernelInput,
    CandidateBlock => CandidateBlockKernelInput,
    CandidateBlockMax => CandidateBlockMaxKernelInput,
    DeepSelectTopk => DeepSelectTopkKernelInput,
    FixedCollective => FixedCollectiveKernelInput,
    PartialOutputAllToAll => PartialOutputAllToAllKernelInput,
    FusedBlockIndexerDecode => FusedBlockIndexerDecodeKernelInput,
    FusedBlockIndexerPrefill => FusedBlockIndexerPrefillKernelInput,
    SparseSharedKvMqaAttention => SparseSharedKvMqaAttentionKernelInput,
    Bf16FusedMoe => Bf16FusedMoeKernelInput,
    Nvfp4Quant => Nvfp4QuantKernelInput,
    SparseMlaShardQ => SparseMlaShardQKernelInput,
    GdnCausalConvDecode => GdnCausalConvDecodeKernelInput,
    GdnCausalConvPrefill => GdnCausalConvPrefillKernelInput,
    GdnChunkDeltaRule => GdnChunkDeltaRuleKernelInput,
    GdnGatedRmsNorm => GdnGatedRmsNormKernelInput,
    SigmoidGatedRmsNorm => SigmoidGatedRmsNormKernelInput,
    GdnPrefillPostConv => GdnPrefillPostConvKernelInput,
    GdnPrefillConvPrep => GdnPrefillConvPrepKernelInput,
    GdnRecurrentDecode => GdnRecurrentDecodeKernelInput,
    GdnRecurrentDecodeGatedNorm => GdnRecurrentDecodeGatedNormKernelInput,
    KdaChunkPrefill => KdaChunkPrefillKernelInput,
    KdaRecoverSSMCommit => KdaRecoverSSMCommitKernelInput,
    KdaRecoverSSMConvVerify => KdaRecoverSSMConvVerifyKernelInput,
    KdaRecoverSSMVerify => KdaRecoverSSMVerifyKernelInput,
    KdaRecurrentDecode => KdaRecurrentDecodeKernelInput,
    MoeFinalizeRouting => MoeFinalizeRoutingKernelInput,
    MoeFusedTopk => MoeFusedTopkKernelInput,
    OfficialDspark => OfficialDsparkKernelInput,
    OfficialTargetAttention => OfficialTargetAttentionKernelInput,
    OfficialTargetMoe => OfficialTargetMoeKernelInput,
    OfficialMoeLayers => OfficialMoeLayersLog,
    OfficialVerifyHead => OfficialVerifyHeadKernelInput,
    LogitsTopk => LogitsTopkKernelInput,
    LogitsTopkByWidth => LogitsTopkByWidthKernelInput,
    MoeAlignBlockSize => MoeAlignBlockSizeKernelInput,
    MoeEpCollective => MoeEpCollectiveKernelInput,
    Mxfp4MarlinMoeGemm => Mxfp4MarlinMoeGemmKernelInput,
    MoeSum => MoeSumKernelInput,
    ClampedSwiglu => ClampedSwigluKernelInput,
    InvRopeFp8Quant => InvRopeFp8QuantKernelInput,
    DsaMqaTopkPrefill => DsaMqaTopkPrefillKernelInput,
    MoeGroupedTopk => MoeGroupedTopkKernelInput,
    BatchedGemmGroupFp8Quant => BatchedGemmGroupFp8QuantKernelInput,
    MlaNormRopeCacheWrite => MlaNormRopeCacheWriteKernelInput,
    MlaRopeCacheWriteQueryConcat => MlaRopeCacheWriteQueryConcatKernelInput,
    MlaQueryRopeFp8Quant => MlaQueryRopeFp8QuantKernelInput,
    MoeNvfp4InputStaging => MoeNvfp4InputStagingKernelInput,
    HadamardFp8Quant => HadamardFp8QuantKernelInput,
    HadamardFp8QuantWeightScale => HadamardFp8QuantWeightScaleKernelInput,
    BatchedGemmStaticFp8Quant => BatchedGemmStaticFp8QuantKernelInput,
    QKvRmsNorm => QKvRmsNormKernelInput,
    DsaIndexerQRopeQuantWeightFold => DsaIndexerQRopeQuantWeightFoldKernelInput,
    DsaIndexerQRopeQuant => DsaIndexerQRopeQuantKernelInput,
    DsaCompressedPrefill => DsaCompressedPrefillKernelInput,
    PackedKvCacheGather => PackedKvCacheGatherKernelInput,
    QnormRopeKvInsert => QnormRopeKvInsertKernelInput,
    KvCompressStore => KvCompressStoreKernelInput,
    CompressedSparseMlaDecode => CompressedSparseMlaDecodeKernelInput,
    CompressedSparseMlaPrefill => CompressedSparseMlaPrefillKernelInput,
    CompressedSparseMlaRopeCast => CompressedSparseMlaRopeCastKernelInput,
    SparseMlaNormRopeCastPrefill => SparseMlaNormRopeCastPrefillKernelInput,
    QPadKvRopeMxfp8Insert => QPadKvRopeMxfp8InsertKernelInput,
    EngramLookup => EngramLookupKernelInput,
    DenseIndexerSelectDecode => DenseIndexerSelectDecodeKernelInput,
    DenseIndexerSelectPrefill => DenseIndexerSelectPrefillKernelInput,
    PagedSparseMla => PagedSparseMlaKernelInput,
    EmbeddingRowGather => EmbeddingRowGatherKernelInput,
    PleNgramIds => PleNgramIdsKernelInput,
    PleGate => PleGateKernelInput,
    PleShortConv => PleShortConvKernelInput,
    SconvQkvrPrep => SconvQkvrPrepKernelInput,
    MoeTopkSoftplusSqrt => MoeTopkSoftplusSqrtKernelInput,
    MoeSinkGateSelect => MoeSinkGateSelectKernelInput,
    GemmFp32Output => GemmFp32OutputKernelInput,
    RelBiasAttention => RelBiasAttentionKernelInput,
    Fa3VarlenAttention => Fa3VarlenAttentionKernelInput,
    Fa4VarlenAttention => Fa4VarlenAttentionKernelInput,
    PagedAttnBatchDecode => PagedAttnBatchDecodeKernelInput,
    PagedAttnBatchPrefill => PagedAttnBatchPrefillKernelInput,
    MlaRopeQuantizeFp8 => MlaRopeQuantizeFp8KernelInput,
    MoeFinalizeFuseShared => MoeFinalizeFuseSharedKernelInput,
    MhcRmsNorm => MhcRmsNormKernelInput,
    HcLowRank => HcLowRankKernelInput,
    HcFusedPostPreRmsNorm => HcFusedPostPreRmsNormKernelInput,
    MoeAlltoall => MoeAlltoallKernelInput,
    MoeAlltoallPrepare => MoeAlltoallPrepareKernelInput,
    AttnPrefill => AttnPrefillLog,
    DsaIndexerPrefill => DsaIndexerPrefillLog,
    DsaSparseMlaPrefill => DsaSparseMlaPrefillLog,
    DsaSparseMlaDecode => DsaSparseMlaDecodeLog,
    AttnPrefillLaunch => FlashinferAttnPrefillKernelInput,
    AttnDecode  => FlashinferAttnDecodeKernelInput,
    AttnRect    => FlashinferAttnRectKernelInput,
    Dflash2DraftAttn => Dflash2DraftAttnLog,
    KvCacheAppend => KvCacheAppendKernelInput,
    MlaCacheAppend => MlaCacheAppendKernelInput,
    DsaIndexCacheAppend => DsaIndexCacheAppendKernelInput,
    DsaMqaLogitsPrefill => DsaMqaLogitsPrefillKernelInput,
    DsaPagedMqaLogitsDecode => DsaPagedMqaLogitsDecodeKernelInput,
    DsaPersistentTopkDecode => DsaPersistentTopkDecodeRequests,
    SparseIndexerTopk => DsaPersistentTopkDecodeKernelInput,
    DsaPooledIndexCacheUpdate => DsaPooledIndexCacheUpdateKernelInput,
    DsaPooledIndexCacheWrite => DsaPooledIndexCacheWriteKernelInput,
    DsaPooledLogitsDecode => DsaPooledLogitsDecodeRequests,
    DsaPooledLogitsPrefill => DsaPooledLogitsPrefillKernelInput,
    DsaPooledTopkPageTable => DsaPooledTopkPageTableKernelInput,
    DsaPooledLogitsPageTable => DsaPooledLogitsPageTableKernelInput,
    DsaSparseIndexRemap => DsaSparseIndexRemapKernelInput,
    DsaSparseMlaPrefillKernel => DsaSparseMlaPrefillKernelInput,
    DsaSparseMlaAttention => DsaSparseMlaAttentionKernelInput,
    DsaTopkPrefill => DsaTopkPrefillKernelInput,
    VllmFusedMoe => VllmFusedMoeKernelInput,
    VllmMlaRope => VllmMlaRopeKernelInput,
    MultiAddRmsNorm => MultiAddRmsNormKernelInput,
    SiluAndMul => SiluAndMulKernelInput,
    GroupedRmsNorm => GroupedRmsNormKernelInput,
    PairedRmsNorm => PairedRmsNormKernelInput,
    RecurrentStateCopy => RecurrentStateCopyKernelInput,
    SpeculativeRejectionSample => SpeculativeRejectionSampleKernelInput,
    GroupedConvResidualRmsNorm => GroupedConvResidualRmsNormKernelInput,
    LayeredKvNormRopeCacheWrite => LayeredKvNormRopeCacheWriteKernelInput,
    QkNormRopeFp8KvWrite => QkNormRopeFp8KvWriteKernelInput,
    QkNormRopeFp8KvWritePooledIndex => QkNormRopeFp8KvWritePooledIndexKernelInput,
    ExpertWeightedSiluAndMul => ExpertWeightedSiluAndMulKernelInput,
    ScaledSilu => ScaledSiluKernelInput,
    StaticFp8Quant => StaticFp8QuantKernelInput,
    HostRowCacheAdmit => HostRowCacheAdmitKernelInput,
    HostRowCacheCopy => HostRowCacheCopyKernelInput,
    IndexedRowCopy => IndexedRowCopyKernelInput,
    QkRmsNormRopeGate => QkRmsNormRopeGateKernelInput,
    SparseGqaPagedAttention => SparseGqaAttentionLog,
    SparseGqaPagedAttentionLaunch => SparseGqaPagedAttentionKernelInput,
    SparseIndexerLogitsDecode => SparseIndexerLogitsDecodeKernelInput,
    SparseIndexerLogitsPrefill => SparseIndexerLogitsPrefillKernelInput,
    SparseAttentionPrepare => SparseAttentionPrepareKernelInput,
    BlockSparseGqaPrefillLaunch => BlockSparseGqaPrefillKernelInput,
    AllReduce   => AllReduceKernelInput,
    AllGather => AllGatherKernelInput,
    ReduceScatter => ReduceScatterKernelInput,
    GemmDgrad => GemmDgradKernelInput,
    GemmWgrad => GemmWgradKernelInput,
    RmsNormBackward => RmsNormBackwardKernelInput,
    ContiguousVarlenAttention => ContiguousVarlenAttentionKernelInput,
    MlaCacheGatherDequant => MlaCacheGatherDequantKernelInput,
    AttentionStateMerge => AttentionStateMergeKernelInput,
    FlashAttentionTrainForward => FlashAttentionTrainForwardKernelInput,
    FlashAttentionTrainBackward => FlashAttentionTrainBackwardKernelInput,
    MultiTensorAdam => MultiTensorAdamKernelInput,
    MultiTensorL2norm => MultiTensorL2normKernelInput,
    KdaChunkTrainBackward => KdaChunkTrainBackwardKernelInput,
    DsaSparseMlaTrainBackward => DsaSparseMlaTrainBackwardKernelInput,
    GroupedGemmWgrad => GroupedGemmWgradKernelInput,
    AllReduceFusion => AllReduceFusionKernelInput,
    AllReduceResidualRmsNorm => AllReduceResidualRmsNormKernelInput,
    CuteGemmRs => CuteGemmRsKernelInput,
    FusedAgGemm => FusedAgGemmKernelInput,
    RsSconvAgResidualRmsNorm => RsSconvAgResidualRmsNormKernelInput,
    SandwichGatedResidualRmsNorm => SandwichGatedResidualRmsNormKernelInput,
    P2pIntra    => P2pIntraKernelInput,
    P2pInter    => P2pInterKernelInput,
    NcclBroadcast => NcclBroadcastKernelInput,
    NcclReduce  => NcclReduceKernelInput,
    RowScatterGather => RowScatterGatherKernelInput,
    KdaCpStateExchange => KdaCpStateExchangeKernelInput,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aggregate_prefill_log_serializes_the_complete_pair_vector() {
        let slot: SlotInput = DsaIndexerPrefillLog {
            prefill_query_key_pairs: vec![(1, 1), (128, 2049)],
        }
        .into();
        assert_eq!(
            serde_json::to_value(slot).unwrap(),
            serde_json::json!({"prefill_query_key_pairs":[[1,1],[128,2049]]})
        );
    }

    #[test]
    fn aggregate_prefill_slot_input_serializes_the_complete_pair_vector() {
        let slot: SlotInput = DsaSparseMlaPrefillLog {
            prefill_query_cache_pairs: vec![(1, 1), (128, 2049)],
        }
        .into();
        assert_eq!(
            serde_json::to_value(slot).unwrap(),
            serde_json::json!({"prefill_query_cache_pairs":[[1,1],[128,2049]]})
        );
    }
}
