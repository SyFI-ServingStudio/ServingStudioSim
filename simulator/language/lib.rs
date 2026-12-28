//! Unison: model programs written in Rust (forward for inference; forward / backward / optimizer for training), recorded into a call
//! graph and compiled into a cost tree priced by L1 kernels. The programs call ops ([`op`]: signatures, each connected to an L1
//! kind or a composite L2 op) and are in `simulator/models/`,
//! one folder per model.
//!
//! - [`dsl`]: the recording core (tensors, programs, calls).
//! - [`batch`]: the per-iteration batch, as symbols and as concrete values.
//! - [`compile`]: program → cost tree, evaluated per iteration.
//! - [`blocks`]: a program cut at async starts and waits into a DAG of blocks; the start and end of every call.
//! - [`config_constants`]: mathematical constants of config.json that do not affect the price, for the recording and the execution IR.
//! - [`export`]: compiled program + one iteration → execution IR (JSON), whose kernels `profiling/program_exec` launches one by one on a
//!   GPU.
//! - [`listing`]: what a program launches in one iteration, call by call (`simulator unison-kernels`).
//! - [`report`]: consistency checks on a recording (gradient writes and stash in training) and the memory account.
//! - [`trace`]: every call's start and end as a Chrome trace (Perfetto, lanes as in nsys), with measured and placeholder durations.

// The derive macros emit `::language::...` paths; this makes them resolve inside this crate too.
extern crate self as language;

pub mod compile;
mod recording;

pub use recording::{batch, config_constants, dsl, math, op_description, query_shard, single_kernel_op, workspace};
