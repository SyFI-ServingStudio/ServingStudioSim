//! The only implementation of the timing rules, as plain data and algorithms. The simulator (every iteration), Unison
//! (the DAG of blocks for training) and the analyzer (recomputing cost_log from the manifest) all call it; none has its
//! own copy.
//!
//! - [`node`]: node types and flattening;
//! - [`fold`]: bottom-up evaluation, and how contention applies ([`node::StreamContention`]);
//! - [`attribution`]: top-down, gives the total time to the leaves on the critical path;
//! - [`dag`]: the DAG of blocks. Each block is a cost tree and ends at max(end of the blocks it waits for) + its time;
//!   inference is one block;
//! - [`communication`]: which kernel kinds are communication;
//! - [`manifest`]: the format of `cost_manifest/*.json`.
//!
//! Design: `simulator/kernel/COST_TREE.md`.

pub mod attribution;
pub mod communication;
pub mod dag;
pub mod fold;
pub mod manifest;
pub mod node;

pub use attribution::{Attribution, TieBreak};
pub use communication::is_communication_kind;
pub use dag::{Block, BlockDag, BlockTimes};
pub use fold::{aggregate, subtree_value, Duration, NodeValue, RankFold, Slowest};
pub use manifest::{CostManifest, CostManifestDoc, CostManifestSection, LeafDesc, SlotOrigin};
pub use node::{ContentionRule, CostNode, FlatCostNode, StreamClock, StreamContention};
