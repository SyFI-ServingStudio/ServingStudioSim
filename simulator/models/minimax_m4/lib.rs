//! MiniMax-M4 (the MSA v2 release, see `model/config/minimax_m4.README.md`), target alone or with the DSpark block proposer.
//!
//! From a config to its forward: `arch.type` → the file of that name in [`archs`] → the [`programs`] entry its `build` calls.

pub mod archs;
pub mod config;
pub mod programs;
pub mod weights;
#[cfg(test)]
mod tests;
