//! The simulator from the model layer up. README.md in this folder maps the folders to the layers.

pub mod arch_selector;
pub mod commands;
pub mod deployment;
pub mod log;
pub mod models;
pub mod orchestrator;
pub mod sim;
pub mod worker;

/// Shared helpers for unit-test modules across the crate (FakeModel,
/// `test_cluster`, request-store builders). Test-only; not exported.
#[cfg(test)]
mod test_helpers;
