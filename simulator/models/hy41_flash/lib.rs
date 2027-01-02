//! Tencent Hy4.1-flash: 42 hyper-connected layers of sparse MLA (12 search a pooled token index, 30 read a window), NVFP4 experts on a
//! narrower hidden state, four Engram layers, and the DFly draft of five dense layers.
//!
//! `arch.type` → the file of that name in [`archs`] → a [`Deployment`](program::Deployment) → the one forward in [`program`].
//! [`rules`] holds what the engine decides before a layer runs: batches, graph sizes and the KV cache.

pub mod archs;
pub mod config;
pub mod program;
pub mod rules;
