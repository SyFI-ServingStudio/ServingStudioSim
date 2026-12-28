//! L2 (Operation) — names one or more L1 kernels into an op with `compile` /
//! `eval` entry points (CostTree). See `doc/detailed_design/L2.md`.
//!
//! This module holds the generic single-kernel wrapper `Op<K>` (L2 design §2.2).
//! Atomic ops (qkv / o_proj / gate_up / down / lm_head / rms_norm …) are all
//! `Op<SomeKernel>` and so occupy *no file* — L4 wiring instantiates them with
//! `Op::new(name, kernel)`. Only compound ops (multi-kernel + custom cost math,
//! e.g. attention / moe) get their own files under `op/<family>/`.

pub mod attention;
pub mod comm;
pub mod gemm;
pub mod mhc;
pub mod moe;
pub mod spec;
pub mod ssm;
