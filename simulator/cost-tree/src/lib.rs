//! 计时规则的唯一实现，纯数据和算法。simulator（每迭代求值）、Unison（训练的块级 DAG）和 analyzer（用 manifest 重算
//! cost_log）都调用这里，任何一方都不另写一份。
//!
//! - [`node`]：节点类型和铺平；
//! - [`fold`]：自底向上求值，争用规则只在这里（[`fold::contention_divisor`]）；
//! - [`attribution`]：自顶向下，把总时间分给占着关键路径的叶子；
//! - [`dag`]：块级 DAG。每个块是一棵 cost tree，块结束 = max(所等各块的结束) + 块耗时；推理就是单个块；
//! - [`manifest`]：`cost_manifest/*.json` 的格式。
//!
//! 设计说明见 `simulator/src/timing/COST_TREE.md`。

pub mod attribution;
pub mod dag;
pub mod fold;
pub mod manifest;
pub mod node;

pub use attribution::{Attribution, TieBreak};
pub use dag::{Block, BlockDag, BlockTimes};
pub use fold::{aggregate, subtree_value, Duration, NodeValue, RankFold, Slowest};
pub use manifest::{CostManifest, CostManifestDoc, CostManifestSection, LeafDesc, SlotOrigin};
pub use node::{ContentionRule, CostNode, FlatCostNode};
