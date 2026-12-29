//! Which kernel kinds are communication.

/// Collective / point-to-point leaves: their resource is the network, so the
/// analyzer limits their bytes by a link rate, and the simulator's work maps do not list them.
///
/// `sparse_mla_shard_q` is here: it is one Triton kernel that only stores
/// query / output rows into the peers' symmetric-memory buffers between two
/// barriers (the ShardQ token/head exchange), with no arithmetic of its own.
///
/// A kind that fuses communication into compute (`fused_ag_gemm`,
/// `cute_gemm_rs`, `mega_moe*`, its DOC's `fuses_communication`) is not: it is
/// a local leaf whose network bytes only bound it from below.
///
/// `moe_alltoall` is here because it is the MoE expert-parallel exchange itself:
/// leaving it out of this list would limit hundreds of milliseconds of MNNVL
/// traffic by HBM, as optimizable local compute.
///
/// `moe_alltoall_prepare` deliberately stays on the compute side. Its time is
/// dominated by the local atomics/index kernels that build the send layout
/// (`computeCountAndIndice` and friends); it only wraps a tiny metadata exchange,
/// so classifying it as communication would erase real local work.
pub fn is_communication_kind(kind: &str) -> bool {
    matches!(
        kind,
        "all_reduce"
            | "all_reduce_fusion"
            | "all_reduce_residual_rms_norm"
            | "all_gather"
            | "reduce_scatter"
            | "all_to_all"
            | "fixed_collective"
            | "moe_alltoall"
            | "moe_ep_all_gather"
            | "moe_ep_quantized_all_gather"
            | "row_all_gather"
            | "row_scatter_gather"
            | "partial_output_all_to_all"
            | "kda_cp_state_exchange"
            | "moe_ep_reduce_scatter"
            | "broadcast"
            | "gather"
            | "scatter"
            | "send"
            | "recv"
            | "sparse_mla_shard_q"
    ) || kind.starts_with("p2p")
        || kind.starts_with("nccl")
        || kind.starts_with("comm")
}
