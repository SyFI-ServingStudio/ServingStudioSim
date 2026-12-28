//! Unison: model programs written in Rust (forward for inference; forward / backward / optimizer for training), recorded into a call
//! graph and compiled into a cost tree priced by L1 kernels.
//!
//! - [`dsl`]: the recording core (tensors, programs, calls).
//! - [`op`]: op signatures, each connected to an L1 kind or a composite L2 op, and how calls connect to L1.
//! - [`batch`]: the per-iteration batch, as symbols and as concrete values.
//! - [`compile`]: program → cost tree, evaluated per iteration.
//! - [`blocks`]: a program cut at async starts and waits into a DAG of blocks; the start and end of every call.
//! - [`config_constants`]: mathematical constants of config.json that do not affect the price, for the recording and the execution IR.
//! - [`deployment`]: from tag to Unison model when the arch selector's `unison` is on; deployments and workers get the model here.
//! - [`export`]: compiled program + one iteration → execution IR (JSON), whose kernels `profiling/program_exec` launches one by one on a
//!   GPU.
//! - [`listing`]: what a program launches in one iteration, call by call (`simulator unison-kernels`).
//! - [`report`]: consistency checks on a recording (gradient writes and stash in training) and the memory account.
//! - [`trace`]: every call's start and end as a Chrome trace (Perfetto, lanes as in nsys), with measured and placeholder durations.
//! - [`trace_case`]: what `simulator unison-trace` runs: a case's parameters → trace JSON + summary.
//!
//! Design notes: `unison-plan.md` in the workspace root.

pub mod batch;
pub mod blocks;
#[cfg(test)]
mod checkpoint_dtype_tests;
pub mod compile;
pub mod config_constants;
pub mod deployment;
#[cfg(test)]
mod deployment_tests;
pub mod dsl;
pub mod export;
pub mod listing;
pub mod model;
pub mod op;
pub mod report;
pub mod trace;
pub mod trace_case;
#[cfg(test)]
mod weight_crosscheck;
#[cfg(test)]
mod work_map_tests;
