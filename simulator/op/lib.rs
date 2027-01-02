//! Op signatures: each function records a call that launches L1 kernels. The config comes from the input tensors' shapes and
//! dtypes, the GPU from the recording ([`Recording::gpu_name`](language::dsl::Recording::gpu_name)). While recording, the
//! config's `backends` stays empty; `OpDescription::build` fills it from the deployment's [`BackendDefaults`] by (call name, L1
//! kind, compute dtype), then builds the kernel.
//!
//! How a call connects to the Sim's L1: every call that launches a kernel carries an [`OpDescription`], which gives its L1 kind, its fixed
//! config (with the `Dim` formulas) and how to compute each iteration's Input from the [`IterationBatch`].
//!
//! `OpDescription::build` creates the real L1 kernel (`Kernel::<S>::build` queries profile.db) and returns a [`BuiltOp`].
//! `BuiltOp::compile` creates the slots in the cost tree; `BuiltOp::eval` computes the Input per iteration and writes the slots'
//! time/flops/bytes. flops and bytes come from the L1 measurement (tflops × time, bw × time); the DSL does not compute them.
//!
//! Each op signature has its own OpDescription in its own file, so one file shows which L1 it connects to. An op with a
//! single launch implements [`SingleKernelOp`], the others [`OpDescription`].

mod all_reduce_norm;
mod attention;
mod biased_token_select;
mod block_draft;
pub mod block_sparse_attention;
mod dense_indexer_select;
mod dense_latent_attention;
pub mod dsa;
pub mod dsa_fused;
pub mod dsa_train;
mod communication;
mod communication_across_nodes;
mod composition;
pub mod compound;
mod compiled_graph;
mod compressed_latent_attention;
mod compressed_sparse_mla;
mod compressed_token_indexer;
mod context_parallel;
mod elementwise;
mod engram;
mod flash_attention_train;
mod gdn;
mod gemm;
mod hyper_connection;
mod identity;
mod group_exchange;
mod fused_all_reduce_limit;
mod host_row_cache;
mod grouped_gemm;
pub mod hisparse;
mod kda;
mod kda_spec_verify;
pub mod kda_train;
mod logits_sampling;
mod marlin_moe;
mod mega_moe;
mod mhc;
mod mhc_carried_mixes;
mod mla_fused_launches;
mod mla_rope;
mod moe;
mod moe_alltoall;
mod moe_ep;
mod moe_finalize_shared;
mod moe_p2p;
mod moe_select;
pub mod moe_train;
mod multi_add_norm;
pub mod official_decode_graph;
mod ngram_embedding;
mod optimizer;
mod paged_attention;
mod paged_sparse_mla;
mod quant;
mod rectangular_attention;
mod residual_norm;
mod residual_stream_map;
mod rope_rotate;
mod paired_norm;
mod pooled_key_index;
mod recurrent_state_copy;
mod speculative_sampling;
mod rms_norm;
mod silu_and_mul;
mod short_conv_sublayer;
mod sparse_gqa;
mod sparse_mla_spec;
mod speculative_draft;
mod swa_kv;
mod tensor_parallel;
mod varlen_attention;
#[cfg(test)]
mod workspace_tests;

pub use all_reduce_norm::{all_reduce_residual_rms_norm, all_reduce_then_norm, fused_all_reduce_norm_max_rows, AllReduceNormNames};
pub use attention::{attention, AttentionHeads, PagedKvCache};
pub use communication::{
    all_gather, all_gather_as_all_reduce, all_gather_parameters, all_reduce, all_reduce_fixed_shape, all_reduce_gradients, all_reduce_scalars, all_to_all_as_all_reduce, copy_to_tensor_parallel_region,
    fused_all_reduce, fusion_or_nccl_all_reduce, fusion_or_nccl_all_reduce_up_to, fusion_or_nccl_all_reduce_with_fused_limit, reduce_scatter, reduce_scatter_gradients, reshard_parameters, CommunicationGroup,
};
pub use communication_across_nodes::{
    all_gather_parameters_across_nodes, all_reduce_gradients_across_nodes, moe_alltoall_across_nodes, reduce_scatter_gradients_across_nodes,
    remote_nodes_per_token, DEFAULT_CROSS_NODE_PROFILE_GPU,
};
pub use biased_token_select::{select_tokens, store_biased_logits, store_logits};
pub use block_draft::{grouped_conv_residual_rms_norm, latent_norm_rope_cache_write, layered_kv_norm_rope_cache_write, logits_topk, pairwise_candidate_scores, BlockGroupedConv};
pub use context_parallel::{gather_rows, kda_state_scan, nccl_broadcast_prefixes, scatter_rows, send_request_state};
pub use group_exchange::{broadcast_rows, reduce_rows};
pub use compressed_latent_attention::{
    compressed_index_logits_prefill, compressed_index_topk_prefill, index_query_rope_quant, inverse_rope_fp8_quant, kv_compress_store, qnorm_rope_kv_insert,
    windowed_latent_attention_decode, windowed_latent_attention_prefill, CompressedEntry, CompressedIndexer, StepLimits, WindowedLatentAttention,
};
pub use compressed_sparse_mla::{
    compressed_sparse_mla_decode, compressed_sparse_mla_prefill, sparse_mla_norm_rope_cast_prefill, PrefillChunkPlanner, WindowedSparseMla,
};
pub use compressed_token_indexer::{chunked_token_indexer, paged_token_indexer, CandidateRole, ChunkedIndexerSchedule, CompressedTokenIndexer};
pub use compiled_graph::compiled_decoder_graph;
pub use composition::{fastest, repeat, Candidate};
pub use dense_indexer_select::{dense_indexer_select_decode, dense_indexer_select_prefill, CandidateBlockUse, DecodeIndexRequests, DenseTokenIndexer, SelectedKeys};
pub use dense_latent_attention::{dense_attention, gather_latent_cache, merge_attention_states, DenseAttentionHeads};
pub use engram::{engram_gate, engram_lookup, EngramTable};
pub use fused_all_reduce_limit::{fused_all_reduce_refusal, FusedAllReduceLimit};
pub use host_row_cache::{host_row_cache_admit, host_row_cache_copy, HostRowCache};
pub use moe_alltoall::{moe_alltoall_prepare, moe_alltoall_with_rows, ExpertAlltoall};
pub use identity::{approximate_dtype, approximate_view, packed, quantized_by_consumer, quantized_by_producer, reshape};
pub use gdn::{
    gdn_causal_conv_decode, gdn_chunk_delta_rule, gdn_gated_rms_norm, gdn_prefill, gdn_prefill_conv_prep, gdn_recurrent_decode, gdn_recurrent_decode_gated_norm, indexed_row_copy, GdnHeads, GdnState,
    GdnVerifyLaunch, RowCopyOutput,
};
pub use paired_norm::paired_rms_norm;
pub use recurrent_state_copy::{recurrent_state_copy, RecurrentStateBytes};
pub use speculative_sampling::speculative_rejection_sample;
pub use hyper_connection::{
    grouped_rms_norm, hc_combine, hc_combine_norm, hc_down_silu, hc_fused_post_pre_rms_norm, hc_up_gate_mix, scaled_silu, GatedAddend, PendingCombine, StreamGateWeights, SublayerOutput,
};
pub use ngram_embedding::{embedding_row_gather, ple_gate, ple_ngram_ids, ple_short_conv, PleShortConvRequests, RowGatherTable};
pub use sparse_gqa::{sparse_attention_prepare, sparse_gqa_attention, sparse_gqa_indexer, PreparedSparseAttention, SparseGqaDecode, SparseGqaIndexer};
pub use grouped_gemm::{fp8_block_quant, fp8_blockscale_grouped_gemm, grouped_gemm, moe_finalize_routing, vllm_fused_moe, ExpertLoad, FusedMoeLaunch};
pub use kda::{kda_beta_sigmoid, kda_chunk_prefill, kda_recurrent_decode, short_conv, KdaDecay, ShortConvWeight};
pub use kda_spec_verify::{
    kda_packed_prefill, kda_recoverssm_commit, kda_recoverssm_conv_verify, kda_recoverssm_verify, short_conv_packed_prefill,
};
pub use logits_sampling::{fused_sample, select_logits_topk, SamplingFilters};
pub use marlin_moe::{clamped_swiglu, marlin_expert_fc1, marlin_expert_fc2, sqrt_softplus_topk, sum_expert_outputs, LocalExperts};
pub use mega_moe::{mega_gate, mega_moe, mega_moe_relu2_postnorm, mega_moe_relu2_postnorm_gathered, moe_fused_topk, ExpertGroup, FusedSharedExperts, MegaMoeRankInputs, Relu2SharedExperts};
pub use mhc::{
    mega_mhc, mhc_fused_post_pre_rms_norm, mhc_fused_sum_post_pre_rms_norm, mhc_post, mhc_pre_rms_norm, mhc_pre_rms_norm_without_weights, mhc_shifted_pre, mhc_sum_post, mhc_terminal_head,
    residual_stream_shape, MhcBoundary, MhcHeadWeights, MhcMix, StreamUpdate,
};
pub use mhc_carried_mixes::{mhc_combine_rms_norm, mhc_mix_stats_sinkhorn, mhc_post_combine_rms_norm, MhcCarriedMixes, MhcMixWeights};
pub use mla_fused_launches::{
    batched_gemm_group_fp8_quant, merge_key_banks, mla_latent_norm_rope_cache_write, mla_query_norm_fp8_quant, mla_query_rope_fp8_quant, mla_rope_cache_write_query_concat, moe_nvfp4_input_staging,
    IndexKey, IndexQuery,
};
pub use mla_rope::{dsa_index_query_rope_hadamard_quant, dsa_index_query_rope_quant, mla_query_rope, mla_rope_quantize, QuantizedMla};
pub use moe_finalize_shared::moe_finalize_fuse_shared;
pub use moe::{bf16_fused_moe, fused_moe, ExpertRouting, ExpertWeights, MoeOutputs};
pub use moe_ep::{sigmoid_topk_select, gathered_fused_moe, grouped_topk_select, moe_ep_all_gather, moe_ep_quantized_all_gather, moe_ep_reduce_scatter, ExpertParallelGroup};
pub use moe_p2p::{moe_p2p_combine, moe_p2p_dispatch, PointToPointExchange};
pub use moe_select::{moe_align_block_size, moe_sink_gate_select, ExpertBlockRows};
pub use pooled_key_index::{
    expand_selected_pools, pooled_key_logits_prefill, pooled_key_logits_verify, pooled_key_topk_prefill, pooled_key_topk_verify, update_pooled_keys, write_pooled_keys, PooledKeyIndex, PoolRows,
};
pub use paged_sparse_mla::{paged_sparse_mla, CompressedKeys, PagedLatentAttention};
pub use paged_attention::{DecodeWindow, fused_fp8_qkv_kv_cache, paged_batch_decode, paged_batch_prefill, qk_rms_norm_rope_gate};
pub use quant::{attach_expert_weight_scale, attach_packed_weight_scale, fp8_quant_with_scale_layout, fp8_per_token_group_quant, gated_static_fp8_quant, hadamard_fp8_quant, nvfp4_quant, static_fp8_quant, transpose_block_scale};
pub use rectangular_attention::rectangular_attention;
pub use residual_stream_map::{broadcast_to_streams, mean_over_streams};
pub use rope_rotate::{rope_rotate_in_place, rope_rotate_into, RopeDirection, RopeHeads};
pub use residual_norm::{
    residual_rms_norm, residual_rms_norm_cast, rms_norm_cast, sandwich_gated_residual_rms_norm, NormCast, NormCastOutputs, SandwichNormWeights,
};
pub use silu_and_mul::{expert_weighted_silu_and_mul, silu_and_mul};
pub use swa_kv::{
    candidate_compact_lens, candidate_index_restore, compress_state_prefill, expand_swa_index, fused_norm_rope_cast, kv_index_cat, paged_kv_cache_load,
    paged_kv_cache_store, q_pad_kv_rope_mxfp8_insert, CandidateBlocks, NormRopeCast,
};
pub use tensor_parallel::{
    all_gather_prefixes, broadcast_prefixes, direct_write_all_gather, fixed_collective, fused_all_gather_gemm, fused_gemm_reduce_scatter, partial_output_all_to_all, row_all_gather, row_reduce_scatter,
    tensor_parallel_all_reduce, AllReducePath, MessageRows, RowsPerRank,
};
pub use elementwise::{
    add, copy_layout, copy_request_state, copy_streams, mean_of_streams, cross_entropy, cross_entropy_backward, cross_entropy_chunk_backward, cross_entropy_chunk_forward, elementwise, elementwise_in_units,
    elementwise_with_bytes, embedding, embedding_backward, embedding_backward_new_gradient, embedding_with_token_ids, rope_backward, row_reduction, row_stream, store_rows, swiglu, StateCopy,
};
pub use flash_attention_train::{flash_attention_train_backward, flash_attention_train_forward};
pub use optimizer::{multi_tensor_adam, multi_tensor_l2norm};
pub use gemm::{gemm, gemm_fp32_accumulate, gemm_fp32_output, gemm_with_quantized_weight, gemm_wgrad_new_gradient, router_gate, GemmOutput};
pub use language::dsl::GemmOperand;
pub use language::math::QueryShardExchange;
pub use multi_add_norm::{multi_add_rms_norm, MultiAddNormOutput, MultiAddNormStores};
pub use short_conv_sublayer::{rs_sconv_ag_residual_rms_norm, sconv_qkvr_prep, PreparedQuery, RelativeFeature};
pub use varlen_attention::{fa3_varlen_attention, kv_cache_append, rel_bias_attention, varlen_attention, VarlenAttentionHeads, VarlenKvCache};
pub use rms_norm::{per_head_rms_norm, rms_norm, rms_norm_backward, rms_norm_backward_new_gradient, rms_norm_with_rstd, sigmoid_gated_rms_norm};
pub use sparse_mla_spec::{
    RECENT_CONTIGUOUS, UNIQUE_SCATTERED,
    causal_tail_mqa_logits, causal_tail_mqa_logits_with, causal_tail_topk, causal_tail_topk_with, dsa_index_cache_append, gather_prefill_index_keys, mla_cache_append,
    sparse_index_remap, sparse_mla_prefill, sparse_mla_shard_exchange, sparse_mla_spec_verify, sparse_mla_causal_tail_prefill, sparse_mla_packed_prefill, sparse_mla_request_groups, sparse_mla_spec_verify_with, sparse_mla_window_prefill, fused_index_topk_prefill,
    paged_index_logits_decode, paged_index_topk_decode, DecodeIndexing, LaunchLog, PagedIndexCache, SparseDecodeContext, SparseLatentAttention, TokenIndexer,
};
pub use speculative_draft::{dspark_markov_steps, sliding_window_block_attention, BlockQueryKv};

use kernel::{Evaluator, LeafMetrics, Probe, SlotInput};
// What an op implements, for the files here and for whoever writes an op elsewhere.
pub use language::single_kernel_op::SingleKernelOp;
pub use language::op_description::{BuiltOp, OpDescription, OperandNames, OpLaunches};

/// The price of a slot whose launches run one after another.
pub(crate) fn sum_launches<K: Probe>(kernel: &K, inputs: impl IntoIterator<Item = K::Input>) -> LeafMetrics {
    let mut total = LeafMetrics::ZERO;
    inputs.into_iter().for_each(|input| total.add_fanin(kernel.eval(&input)));
    total
}

/// Writes the slot of a single-kernel op: queries L1 when active, else writes zero; the Input is recorded either way.
pub fn eval_atomic_op<K: Probe>(kernel: &K, input: K::Input, active: bool, evaluator: &mut Evaluator)
where
    K::Input: Into<SlotInput>,
{
    let metrics = if active { kernel.eval(&input) } else { LeafMetrics::ZERO };
    evaluator.push(metrics, || input.into());
}
