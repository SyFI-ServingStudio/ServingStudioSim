//! What the engines decide about a deployment and an iteration, before any layer is recorded: what they accept, graph padding, bounded
//! replay, stage splits, the draft's rows. [`batch`] turns the result into the named batches and row counts the programs read.

pub mod batch;
pub mod data_parallel;
pub mod deepinfer_dflash;
pub mod dspark;
pub mod engram_fetch;
pub mod pipeline;
pub mod sglang;
pub mod vllm;
