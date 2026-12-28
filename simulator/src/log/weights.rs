//! `simulator weights` — every pool group's weight report (L7).
//!
//! One entry per pool group of the run config, each its arch's
//! [`WeightLayout`] restated by [`WeightLayout::report`]: per layer and per
//! component the parameters and bytes at the served precision, active
//! parameters per token, each layer's attention and how it differs from the
//! majority layer, per-GPU bytes, and the inputs of per-step weight reads
//! against the decode batch. Built from the arch alone (structure only: no
//! Python, profile.db, GPU or run); `launcher <preset> --weight-report-json`
//! collects it per distinct candidate.

use std::fmt::Write as _;

use anyhow::Result;
use serde::Serialize;
use serde_json::json;

use crate::arch_selector::build::iter_weight_layout;
use crate::arch_selector::config::IterArchSel;
use crate::contract::weight_layout::{WeightLayout, WeightReport};
use crate::deployment::RunConfig;
use crate::orchestrator::PoolSpec;
use crate::timing::PerfApiBridge;
use crate::worker::IterWorkerSel;

const SCHEMA_VERSION: u32 = 1;

#[derive(Serialize)]
struct PoolEntry {
    pool_tag: &'static str,
    group: usize,
    gpu: String,
    replicas: u16,
    /// The arch selector's `type`.
    arch: String,
    /// `None` when the arch declares no weights; `reason` says why.
    weights: Option<WeightReport>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reason: Option<String>,
}

/// One pool group's arch, built structure only.
struct Group {
    pool_tag: &'static str,
    group: usize,
    gpu: String,
    replicas: u16,
    arch: String,
    layout: Result<Option<WeightLayout>, String>,
}

/// The `type` tag of a selector, from its variant name.
fn selector_tag(selector: &impl std::fmt::Debug) -> String {
    let debug = format!("{selector:?}");
    let variant = debug
        .split(|c: char| !c.is_alphanumeric())
        .next()
        .unwrap_or_default();
    let mut tag = String::new();
    for (i, c) in variant.chars().enumerate() {
        if c.is_uppercase() {
            if i > 0 {
                tag.push('_');
            }
            tag.extend(c.to_lowercase());
        } else {
            tag.push(c);
        }
    }
    tag
}

fn groups(cfg: &RunConfig) -> Vec<Group> {
    let bridge = PerfApiBridge::structure_only();
    let mut out = Vec::new();
    let mut iter_pool = |pool_tag: &'static str, pool: &PoolSpec<IterArchSel, IterWorkerSel>| {
        for (group, spec) in pool.groups.iter().enumerate() {
            out.push(Group {
                pool_tag,
                group,
                gpu: spec.gpu.clone(),
                replicas: spec.replicas,
                arch: selector_tag(&spec.arch),
                layout: iter_weight_layout(&spec.arch, &spec.gpu, &bridge)
                    .map_err(|e| format!("{e:#}")),
            });
        }
    };
    match cfg {
        RunConfig::Unified(c) => iter_pool("main", &c.pools.main),
        RunConfig::Pd(c) => {
            iter_pool("prefill", &c.pools.prefill);
            iter_pool("decode", &c.pools.decode);
        }
        RunConfig::Pp(c) => iter_pool("stage", &c.pools.stage),
        RunConfig::Afd(c) => {
            let none = |pool_tag, group, gpu: &String, replicas, arch| Group {
                pool_tag,
                group,
                gpu: gpu.clone(),
                replicas,
                arch,
                layout: Ok(None),
            };
            for (i, g) in c.pools.attn.groups.iter().enumerate() {
                out.push(none("attn", i, &g.gpu, g.replicas, selector_tag(&g.arch)));
            }
            for (i, g) in c.pools.ffn.groups.iter().enumerate() {
                out.push(none("ffn", i, &g.gpu, g.replicas, selector_tag(&g.arch)));
            }
        }
    }
    out
}

/// `{"schema_version": 1, "pools": [{pool_tag, group, gpu, replicas, arch,
/// weights, reason?}]}`, in pool order. An arch that fails to build is an
/// error; one that declares no weights has `weights: null` and a `reason`.
pub fn weights_document(cfg: &RunConfig) -> Result<serde_json::Value> {
    let mut pools = Vec::new();
    for g in groups(cfg) {
        let layout = g
            .layout
            .map_err(|e| anyhow::anyhow!("pool {} group {}: {e}", g.pool_tag, g.group))?;
        let reason = layout
            .is_none()
            .then(|| format!("arch {} declares no weight layout", g.arch));
        pools.push(PoolEntry {
            pool_tag: g.pool_tag,
            group: g.group,
            gpu: g.gpu,
            replicas: g.replicas,
            arch: g.arch,
            weights: layout.map(|l| l.report()),
            reason,
        });
    }
    Ok(json!({
        "schema_version": SCHEMA_VERSION,
        "pools": pools,
    }))
}

/// The reports as text: per pool group, its totals, per-role sums, per-GPU
/// bytes and the layers that differ from the majority.
pub fn weights_text(cfg: &RunConfig) -> Result<String> {
    let document = weights_document(cfg)?;
    let mut out = String::new();
    let gb = |v: &serde_json::Value| v.as_f64().unwrap_or(0.0) / 1e9;
    for pool in document["pools"].as_array().into_iter().flatten() {
        let _ = writeln!(
            out,
            "Weights · pool {} group {} · {} on {} × {}",
            pool["pool_tag"].as_str().unwrap_or_default(),
            pool["group"],
            pool["arch"].as_str().unwrap_or_default(),
            pool["replicas"],
            pool["gpu"].as_str().unwrap_or_default(),
        );
        let Some(weights) = pool["weights"].as_object() else {
            let _ = writeln!(out, "  {}\n", pool["reason"].as_str().unwrap_or_default());
            continue;
        };
        let _ = writeln!(
            out,
            "  {} GPUs per replica, {} pipeline stage(s)",
            weights["gpus_per_replica"], weights["stages"]
        );
        for model in weights["models"].as_array().into_iter().flatten() {
            let s = &model["summary"];
            let _ = writeln!(
                out,
                "  {}: {} layers, {:.3} B params, {:.2} GB, active {:.3} B/token \
                 ({:.3} B without the embedding); per GPU {} GB",
                model["role"].as_str().unwrap_or_default(),
                s["layers"],
                gb(&s["params"]),
                gb(&s["bytes"]),
                gb(&s["active_params_per_token"]),
                gb(&s["active_params_per_token_excluding_embedding"]),
                s["per_gpu_bytes_by_stage"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .map(|v| format!("{:.2}", gb(v)))
                    .collect::<Vec<_>>()
                    .join(" / "),
            );
            for role in model["by_role"].as_array().into_iter().flatten() {
                let _ = writeln!(
                    out,
                    "    {:<15} {:>9.3} B params {:>9.2} GB  active {:>8.3} B",
                    role["role"].as_str().unwrap_or_default(),
                    gb(&role["params"]),
                    gb(&role["bytes"]),
                    gb(&role["active_params_per_token"]),
                );
            }
            for bank in model["decode_reads"]["expert_banks"]
                .as_array()
                .into_iter()
                .flatten()
            {
                let _ = writeln!(
                    out,
                    "    {} layers × {} of {} experts per GPU (top-{}), {:.2} MB each per GPU",
                    bank["layers"],
                    bank["experts_per_gpu"],
                    bank["experts"],
                    bank["top_k"],
                    bank["bytes_per_expert_per_gpu"].as_f64().unwrap_or(0.0) / 1e6,
                );
            }
            let _ = writeln!(
                out,
                "    majority layer: {}",
                s["majority_kind"].as_str().unwrap_or_default()
            );
            for layer in model["layers"].as_array().into_iter().flatten() {
                let differs = layer["differs_from_majority"].as_array();
                if differs.is_some_and(|d| !d.is_empty()) {
                    let notes: Vec<&str> = differs
                        .into_iter()
                        .flatten()
                        .filter_map(|v| v.as_str())
                        .collect();
                    let _ = writeln!(
                        out,
                        "    layer {:>3} {}: {}",
                        layer["index"],
                        layer["kind"].as_str().unwrap_or_default(),
                        notes.join("; ")
                    );
                }
            }
        }
        let _ = writeln!(out);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::selector_tag;

    #[derive(Debug)]
    #[allow(dead_code)]
    enum Sel {
        Glm53FlashVllmFp8KdaDsaMoe { tp: u32 },
        Llama3DenseTp,
    }

    #[test]
    fn a_selector_tag_is_its_variant_in_snake_case() {
        assert_eq!(
            selector_tag(&Sel::Glm53FlashVllmFp8KdaDsaMoe { tp: 4 }),
            "glm53_flash_vllm_fp8_kda_dsa_moe"
        );
        assert_eq!(selector_tag(&Sel::Llama3DenseTp), "llama3_dense_tp");
    }
}
