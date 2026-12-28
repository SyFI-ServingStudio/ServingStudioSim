//! `op/attention` — compound attention ops. See doc/detailed_design/L2.md.

pub mod attention_prologue;
pub mod compressed_block_indexer;
pub mod deepseek_v41_mega_attn;
pub mod dsa_indexer;
pub mod dsa_sparse_mla;

pub use attention_prologue::{
    pooled_index_prologue_config, shared_kv_norm_rope_write_config, AttentionPrologueConfig,
    AttentionPrologueOp, PooledIndexKeys,
};
pub use compressed_block_indexer::{
    CompressedBlockIndexerOp, CompressedBlockIndexerOpConfig, CompressedBlockIndexerOpInput,
    CompressedBlockIndexerOpResolved,
};
pub use deepseek_v41_mega_attn::{
    DeepseekV41MegaAttnOp, DeepseekV41MegaAttnOpConfig, DeepseekV41MegaAttnOpInput,
};
pub use dsa_indexer::{
    DsaIndexerConfig, DsaIndexerDecodeInput, DsaIndexerInput, DsaIndexerLaunchGraph, DsaIndexerOp,
};
pub use dsa_sparse_mla::{
    DsaSparseMlaAttentionConfig, DsaSparseMlaAttentionInput, DsaSparseMlaAttentionOp,
    DsaSparseMlaExactVarlenConfig, DsaSparseMlaLaunchGraph,
};
