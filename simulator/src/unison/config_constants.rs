//! Mathematical constants of a model's `config.json` that do not affect its price, read straight from the JSON. The config structs only
//! have the fields pricing needs.

use std::path::Path;

use anyhow::{Context, Result};
use serde_json::Value;

use crate::unison::op::math::RoutingRule;

/// Only fills [`OpMath`](crate::unison::op::math::OpMath). A field missing in the JSON is None; `default()` is for a model without a
/// config.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ConfigConstants {
    pub rms_norm_eps: Option<f64>,
    pub hc_eps: Option<f64>,
    pub hc_sinkhorn_iterations: Option<u32>,
    pub swiglu_limit: Option<f64>,
    pub kda_gate_lower_bound: Option<f64>,
    pub routing: RoutingRule,
}

impl ConfigConstants {
    pub fn from_json(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path).with_context(|| format!("reading model config {}", path.display()))?;
        let root: Value = serde_json::from_str(&text).with_context(|| format!("parsing model config {}", path.display()))?;
        Ok(Self::from_value(&root))
    }

    fn from_value(root: &Value) -> Self {
        let config = root.get("text_config").unwrap_or(root);
        let number = |key: &str| config.get(key).and_then(Value::as_f64);
        ConfigConstants {
            rms_norm_eps: number("rms_norm_eps"),
            hc_eps: number("hc_eps"),
            hc_sinkhorn_iterations: number("hc_sinkhorn_iters").map(|iterations| iterations as u32),
            swiglu_limit: number("swiglu_limit"),
            kda_gate_lower_bound: config.get("linear_attn_config").and_then(|linear| linear.get("gate_lower_bound")).and_then(Value::as_f64),
            routing: RoutingRule {
                scoring: ["scoring_func", "moe_router_activation_func"].iter().find_map(|key| config.get(key)?.as_str()).map(str::to_string),
                normalize_selected: ["norm_topk_prob", "moe_renormalize"].iter().find_map(|key| config.get(key)?.as_bool()),
                // noaux_tc: DeepSeek-V3's routing without auxiliary loss, where the bias only takes part in the selection.
                bias_only_selects: config.get("topk_method").and_then(Value::as_str).map(|method| method == "noaux_tc"),
            },
        }
    }
}
