//! Unison：用 Rust 代码写模型的程序（推理的 forward；训练的 forward / backward / optimizer），录制成调用图，
//! 再编译成现有的 cost tree，由 L1 kernel 计价。
//!
//! - [`dsl`]：录制核心（张量、程序、调用）。
//! - [`op`]：op 签名，每个连到一个 L1 kind 或现有复合 L2 op；以及调用和 L1 的连接。
//! - [`batch`]：每迭代的批次符号和具体值。
//! - [`compile`]：程序 → cost tree，按迭代求值。
//! - [`blocks`]：程序在 async 的发出点和 wait 处切成块级 DAG，每个调用的起止时间。
//! - [`config_constants`]：config.json 里不影响计价的数学常数，写进录制和执行 IR。
//! - [`deployment`]：arch selector 的 `unison` 开关打开时，tag 到 Unison 模型的映射（部署和 worker 从这里拿模型）。
//! - [`export`]：编译好的程序 + 一次迭代 → 执行 IR（JSON），`profiling/program_exec` 按它在 GPU 上逐个发射真实 kernel。
//! - [`listing`]: what a program launches in one iteration, call by call (`simulator unison-kernels`).
//! - [`report`]：录制结果的一致性检查（训练的梯度写入、stash）和内存账。
//! - [`trace`]：每个调用的起止时间导出成 Chrome trace（Perfetto 打开，nsys 式泳道），实测 / 占位混合时长。
//! - [`trace_case`]：`simulator unison-trace` 的生成入口：一个 case 的参数 → trace JSON + 摘要。
//!
//! 设计记录见 workspace 根的 `unison-plan.md`。

pub mod batch;
pub mod blocks;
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
