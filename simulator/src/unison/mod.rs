//! The Unison language and compiler are in the `engine` crate. Here is what names concrete models:
//!
//! - [`deployment`]: from an arch selector's tag to its model; deployments and workers get the model here.
//! - [`export_case`]: what `simulator unison-export` runs: a case's parameters → execution IR.
//! - [`trace_case`]: what `simulator unison-trace` runs: a case's parameters → trace JSON + summary.

pub use engine::unison::*;

#[cfg(test)]
mod checkpoint_dtype_tests;
pub mod deployment;
#[cfg(test)]
mod deployment_tests;
pub mod export_case;
#[cfg(test)]
mod kv_layout_tests;
pub mod trace_case;
#[cfg(test)]
mod weight_crosscheck;
#[cfg(test)]
mod work_map_tests;
