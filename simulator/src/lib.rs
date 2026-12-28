pub mod arch_selector;
pub mod deployment;
pub mod introspect;
pub mod log;
pub mod model;
pub mod orchestrator;
pub mod schema;
pub mod sim;
pub mod timing_predict;
pub mod unison;
pub mod worker;

pub use engine::{common, contract, op, timing};

/// Shared helpers for unit-test modules across the crate (FakeModel,
/// `test_cluster`, request-store builders). Test-only; not exported.
#[cfg(test)]
mod test_helpers;
