//! 模型 `config.json` 里不影响计价的数学常数：手写 arch 的 config 结构只读计价要的字段，这里直接从 JSON 读其余的。

use std::path::Path;

use anyhow::{Context, Result};
use serde_json::Value;

use crate::unison::op::math::RoutingRule;

/// 只用来填 [`OpMath`](crate::unison::op::math::OpMath)。JSON 里没有的字段是 None；`default()` 是没有给 config 的模型。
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
                // noaux_tc：DeepSeek-V3 的无辅助损失路由，bias 只参与选择。
                bias_only_selects: config.get("topk_method").and_then(Value::as_str).map(|method| method == "noaux_tc"),
            },
        }
    }
}
