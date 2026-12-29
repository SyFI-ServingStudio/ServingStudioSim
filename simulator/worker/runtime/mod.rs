//! The worker built around the ledger: [`LocalWorker`] serves whole requests
//! on one replica.
//!
//! It runs beside `workers/iter/` until it covers the same deployments; no
//! preset selects it yet.

mod build;
mod exec;
mod local_worker;
mod place;
mod record;

#[cfg(test)]
mod against_old;
#[cfg(test)]
mod speed;
#[cfg(test)]
mod tests;

pub use build::{build_local_worker, Policy};
pub use local_worker::LocalWorker;
pub use place::Place;
