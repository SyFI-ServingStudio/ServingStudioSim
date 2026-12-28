//! Whole-model programs: the layer order, the communication and the batch rules. An [`arch`](crate::archs) picks one.
//!
//! - [`ep_moe`]: one network for every attention placement (TP, DP, request-owned, context-parallel), EP over all GPUs, optionally with
//!   DSpark or HiSparse;
//! - [`pipeline`]: `ep_moe`'s layers cut into stages, each DP attention + EP MoE;
//! - [`official`]: MiniMax's own captured decode graphs on eight GPUs.
//!
//! `ep_moe` and `official` have no block in common: `official` prices whole captured segments.

pub mod ep_moe;
pub mod official;
pub mod pipeline;
