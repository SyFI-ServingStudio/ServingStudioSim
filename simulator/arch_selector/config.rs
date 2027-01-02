//! Arch (L4) config surface — the model-arch *selectors*, co-located with the L4
//! implementations they pick (L4 design).
//!
//! Each selector is a serde tagged enum (`#[serde(tag = "type")]`): choosing the
//! tag is the only way that variant's params appear — no global union,
//! provider-first. `model_config` + dims belong to the arch (the layer that
//! consumes them), so every arch variant flattens [`ModelSpec`]. arch and worker
//! are symmetric sibling providers (not nested).
//!
//! Each tag is one program: precision, parallel layout and the engine whose
//! launches it follows are in the tag, not behind a branch in a shared arch.
//!
//! Serde ignores `deny_unknown_fields` on internally tagged variants, so
//! [`check_params`] refuses a param the arch does not have.
//!
//! Launcher schema is *derived*: `#[derive(ParamStruct)]` on [`ModelSpec`] emits
//! its `PARAMS` (the model fields every arch tag carries), and
//! `#[derive(ProviderSchema)]` on each selector emits a `SCHEMA` of
//! `(tag, params)` rows; `schema::dump::list_params` aggregates them. Defaults /
//! cache-key flags / descriptions live once, on the fields themselves.

use common::schema::ParamDef;
use serde::de::Error;
use serde::{Deserialize, Deserializer};
use serde_json::Value;

use schema_derive::ProviderSchema;

pub use model_shared::spec::{ModelSpec, RoutingKind};
use model_shared::spec::ArchParams;

use crate::models::{
    deepseek_v4, deepseek_v41, ergo, glm52, glm53_flash, glm54, hy41_flash, inkling, kimi_k31, llama3, mimo_v2, minimax_m4, qwen35, qwen36_local, qwen3_moe,
    qwen4_exp,
};

/// Refuse an arch that has a param its schema does not, or leaves out one it requires, and say what may be written there. Serde
/// ignores the first, and alone names the field of the second and not its choices.
fn check_params(schema: &[(&str, &[ParamDef])], arch: &Value) -> Result<(), String> {
    let Some((tag, params)) = schema.iter().find(|(tag, _)| arch["type"] == *tag) else {
        return Ok(());
    };
    let known = |name: &str| name == "type" || ModelSpec::PARAMS.iter().chain(*params).any(|param| param.name == name);
    if let Some(unknown) = arch.as_object().into_iter().flat_map(|arch| arch.keys()).find(|name| !known(name)) {
        return Err(format!("arch `{tag}` has no param `{unknown}`"));
    }
    for param in params.iter().filter(|param| param.is_required() && arch[param.name].is_null()) {
        let choices = if param.choices.is_empty() { String::new() } else { format!(", one of {}", param.choices.join(", ")) };
        return Err(format!("arch `{tag}` requires `{}`{choices}. {}", param.name, param.description));
    }
    Ok(())
}

/// Parse a selector whose derive is `remote = "Self"`: [`check_params`] first.
macro_rules! deserialize_checked {
    ($($selector:ty),*) => {$(
        impl<'de> Deserialize<'de> for $selector {
            fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
                let arch = Value::deserialize(deserializer)?;
                check_params(Self::SCHEMA, &arch).map_err(D::Error::custom)?;
                Self::deserialize(arch).map_err(D::Error::custom)
            }
        }
    )*};
}

deserialize_checked!(IterArchSel, AttnArchSel, FfnArchSel);

// ── iter-wise contract (unified, pd) ────────────────────────────────────────

/// Iteration-wise arch provider. Sharding parameters live only on the variants
/// that consume them (provider-first: select the arch, then it exposes its own
/// params).
#[derive(Debug, Clone, Deserialize, ProviderSchema)]
#[serde(tag = "type", rename_all = "snake_case", remote = "Self")]
pub enum IterArchSel {
    Qwen36Local(qwen36_local::archs::Qwen36Local),
    Llama3Dense(llama3::archs::Llama3Dense),
    Llama3DenseTp(llama3::archs::Llama3DenseTp),
    Llama3DpAttnTpFfn(llama3::archs::Llama3DpAttnTpFfn),
    Llama3VllmNeuronTp(llama3::archs::Llama3VllmNeuronTp),
    Qwen3MoeDpAttnEpFfn(qwen3_moe::archs::Qwen3MoeDpAttnEpFfn),
    Qwen3MoeFp8DpAttnEpFfn(qwen3_moe::archs::Qwen3MoeFp8DpAttnEpFfn),
    Qwen3VllmMoeDpAttnEpFfn(qwen3_moe::archs::Qwen3VllmMoeDpAttnEpFfn),
    DeepseekV4Vllm(deepseek_v4::archs::DeepseekV4Vllm),
    DeepseekV4VllmSerialStreams(deepseek_v4::archs::DeepseekV4VllmSerialStreams),
    DeepseekV41Vllm(deepseek_v41::archs::DeepseekV41Vllm),
    DeepseekV41VllmDpAttnEpMoe(deepseek_v41::archs::DeepseekV41VllmDpAttnEpMoe),
    DeepseekV41VllmPp(deepseek_v41::archs::DeepseekV41VllmPp),
    DeepseekV41VllmSerialStreams(deepseek_v41::archs::DeepseekV41VllmSerialStreams),
    DeepseekV41VllmDspark(deepseek_v41::archs::DeepseekV41VllmDspark),
    DeepseekV41SglangDspark(deepseek_v41::archs::DeepseekV41SglangDspark),
    DeepseekV41VllmDpAttnEpMoeDspark(deepseek_v41::archs::DeepseekV41VllmDpAttnEpMoeDspark),
    Glm52VllmDsaMoe(glm52::archs::Glm52VllmDsaMoe),
    Glm52VllmNvfp4DsaMoe(glm52::archs::Glm52VllmNvfp4DsaMoe),
    Glm52VllmNvfp4DpAttnDsaMoe(glm52::archs::Glm52VllmNvfp4DpAttnDsaMoe),
    Glm53VllmNvfp4DpAttnEpMoeDflash2(glm52::archs::Glm53VllmNvfp4DpAttnEpMoeDflash2),
    Glm52VllmNvfp4PpDsaMoe(glm52::archs::Glm52VllmNvfp4PpDsaMoe),
    Glm52VllmNvfp4DsaMoeSpeculative(glm52::archs::Glm52VllmNvfp4DsaMoeSpeculative),
    Glm53VllmNvfp4DsaMoeDflash2(glm52::archs::Glm53VllmNvfp4DsaMoeDflash2),
    Glm54VllmNvfp4DpAttnEpMoe(glm54::archs::Glm54VllmNvfp4DpAttnEpMoe),
    Glm54VllmNvfp4DpAttnEpMoeDflash2(glm54::archs::Glm54VllmNvfp4DpAttnEpMoeDflash2),
    Glm53FlashVllmFp8KdaDsaMoe(glm53_flash::archs::Glm53FlashVllmFp8KdaDsaMoe),
    Glm53FlashVllmFp8PpKdaDsaMoe(glm53_flash::archs::Glm53FlashVllmFp8PpKdaDsaMoe),
    Glm53FlashVllmFp8DpAttnEpMoe(glm53_flash::archs::Glm53FlashVllmFp8DpAttnEpMoe),
    Glm53FlashVllmNvfp4KdaDsaMoe(glm53_flash::archs::Glm53FlashVllmNvfp4KdaDsaMoe),
    Glm53FlashVllmNvfp4PpKdaDsaMoe(glm53_flash::archs::Glm53FlashVllmNvfp4PpKdaDsaMoe),
    Glm53FlashVllmNvfp4DpAttnEpMoe(glm53_flash::archs::Glm53FlashVllmNvfp4DpAttnEpMoe),
    Glm53FlashVllmNvfp4DpAttnEpMoeDflash2(glm53_flash::archs::Glm53FlashVllmNvfp4DpAttnEpMoeDflash2),
    Glm53FlashNvfp4DpAttnKdaTpFusedEpMoeDflash2(glm53_flash::archs::Glm53FlashNvfp4DpAttnKdaTpFusedEpMoeDflash2),
    Glm52SglangNvfp4TpDsaMoe(glm52::archs::Glm52SglangNvfp4TpDsaMoe),
    Hy41FlashSglangNvfp4Dfly(hy41_flash::archs::Hy41FlashSglangNvfp4Dfly),
    InklingVllmNvfp4RelAttnMoe(inkling::archs::InklingVllmNvfp4RelAttnMoe),
    MimoV2VllmFp8SwaMoe(mimo_v2::archs::MimoV2VllmFp8SwaMoe),
    Qwen35VllmNvfp4GdnDense(qwen35::archs::Qwen35VllmNvfp4GdnDense),
    ErgoVllmMxfp4Pp(ergo::archs::ErgoVllmMxfp4Pp),
    ErgoVllmMxfp4TpAttnEpMoe(ergo::archs::ErgoVllmMxfp4TpAttnEpMoe),
    ErgoVllmMxfp4TpAttnEpMoeDspark(ergo::archs::ErgoVllmMxfp4TpAttnEpMoeDspark),
    MinimaxM4OfficialDcp8(minimax_m4::archs::MinimaxM4OfficialDcp8),
    MinimaxM4OfficialTp7Batch(minimax_m4::archs::MinimaxM4OfficialTp7Batch),
    MinimaxM4TpAttnEpMoeDspark(minimax_m4::archs::MinimaxM4TpAttnEpMoeDspark),
    MinimaxM4DpAttnEpMoeDspark(minimax_m4::archs::MinimaxM4DpAttnEpMoeDspark),
    MinimaxM4OwnerAttnEpMoeDspark(minimax_m4::archs::MinimaxM4OwnerAttnEpMoeDspark),
    MinimaxM4CpPrefillEpMoe(minimax_m4::archs::MinimaxM4CpPrefillEpMoe),
    MinimaxM4Pp(minimax_m4::archs::MinimaxM4Pp),
    KimiK31VllmNvfp4TpAttnEpMoeDspark(kimi_k31::archs::KimiK31VllmNvfp4TpAttnEpMoeDspark),
    Qwen4ExpVllmNvfp4GdnQsaMoeSpeculative(qwen4_exp::archs::Qwen4ExpVllmNvfp4GdnQsaMoeSpeculative),
}

impl IterArchSel {
    fn arch(&self) -> &dyn ArchParams {
        match self {
            Self::Qwen36Local(arch) => arch,
            Self::Llama3Dense(arch) => arch,
            Self::Llama3DenseTp(arch) => arch,
            Self::Llama3DpAttnTpFfn(arch) => arch,
            Self::Llama3VllmNeuronTp(arch) => arch,
            Self::Qwen3MoeDpAttnEpFfn(arch) => arch,
            Self::Qwen3MoeFp8DpAttnEpFfn(arch) => arch,
            Self::Qwen3VllmMoeDpAttnEpFfn(arch) => arch,
            Self::DeepseekV4Vllm(arch) => arch,
            Self::DeepseekV4VllmSerialStreams(arch) => arch,
            Self::DeepseekV41Vllm(arch) => arch,
            Self::DeepseekV41VllmDpAttnEpMoe(arch) => arch,
            Self::DeepseekV41VllmPp(arch) => arch,
            Self::DeepseekV41VllmSerialStreams(arch) => arch,
            Self::DeepseekV41VllmDspark(arch) => arch,
            Self::DeepseekV41SglangDspark(arch) => arch,
            Self::DeepseekV41VllmDpAttnEpMoeDspark(arch) => arch,
            Self::Glm52VllmDsaMoe(arch) => arch,
            Self::Glm52VllmNvfp4DsaMoe(arch) => arch,
            Self::Glm52VllmNvfp4DpAttnDsaMoe(arch) => arch,
            Self::Glm53VllmNvfp4DpAttnEpMoeDflash2(arch) => arch,
            Self::Glm52VllmNvfp4PpDsaMoe(arch) => arch,
            Self::Glm52VllmNvfp4DsaMoeSpeculative(arch) => arch,
            Self::Glm53VllmNvfp4DsaMoeDflash2(arch) => arch,
            Self::Glm54VllmNvfp4DpAttnEpMoe(arch) => arch,
            Self::Glm54VllmNvfp4DpAttnEpMoeDflash2(arch) => arch,
            Self::Glm53FlashVllmFp8KdaDsaMoe(arch) => arch,
            Self::Glm53FlashVllmFp8PpKdaDsaMoe(arch) => arch,
            Self::Glm53FlashVllmFp8DpAttnEpMoe(arch) => arch,
            Self::Glm53FlashVllmNvfp4KdaDsaMoe(arch) => arch,
            Self::Glm53FlashVllmNvfp4PpKdaDsaMoe(arch) => arch,
            Self::Glm53FlashVllmNvfp4DpAttnEpMoe(arch) => arch,
            Self::Glm53FlashVllmNvfp4DpAttnEpMoeDflash2(arch) => arch,
            Self::Glm53FlashNvfp4DpAttnKdaTpFusedEpMoeDflash2(arch) => arch,
            Self::Glm52SglangNvfp4TpDsaMoe(arch) => arch,
            Self::Hy41FlashSglangNvfp4Dfly(arch) => arch,
            Self::InklingVllmNvfp4RelAttnMoe(arch) => arch,
            Self::MimoV2VllmFp8SwaMoe(arch) => arch,
            Self::Qwen35VllmNvfp4GdnDense(arch) => arch,
            Self::ErgoVllmMxfp4Pp(arch) => arch,
            Self::ErgoVllmMxfp4TpAttnEpMoe(arch) => arch,
            Self::ErgoVllmMxfp4TpAttnEpMoeDspark(arch) => arch,
            Self::MinimaxM4OfficialDcp8(arch) => arch,
            Self::MinimaxM4OfficialTp7Batch(arch) => arch,
            Self::MinimaxM4TpAttnEpMoeDspark(arch) => arch,
            Self::MinimaxM4DpAttnEpMoeDspark(arch) => arch,
            Self::MinimaxM4OwnerAttnEpMoeDspark(arch) => arch,
            Self::MinimaxM4CpPrefillEpMoe(arch) => arch,
            Self::MinimaxM4Pp(arch) => arch,
            Self::KimiK31VllmNvfp4TpAttnEpMoeDspark(arch) => arch,
            Self::Qwen4ExpVllmNvfp4GdnQsaMoeSpeculative(arch) => arch,
        }
    }

    /// The verify width less one of an arch that runs on the `speculative` worker; `None` for any other arch.
    pub fn draft_tokens(&self) -> Option<u32> {
        self.arch().draft_tokens()
    }

    /// Whether this arch is split into pipeline stages (deployment `pp`, or the prefill pool of a `pd`).
    pub fn is_pipeline(&self) -> bool {
        self.arch().is_pipeline()
    }

    /// Whether an iteration is one whole prompt or decodes only.
    pub fn runs_prompts_alone(&self) -> bool {
        self.arch().runs_prompts_alone()
    }

    /// Whether this arch refuses a step that mixes prefills and decodes.
    pub fn separates_prefill_and_decode(&self) -> bool {
        self.arch().separates_prefill_and_decode()
    }

    /// The model identity/dims this arch operates on.
    pub fn model(&self) -> &ModelSpec {
        self.arch().model()
    }

    /// The longest request this arch serves, in tokens of context (prompt, output and any tokens a verify reads ahead).
    pub fn max_model_len(&self) -> anyhow::Result<u32> {
        self.arch().max_model_len()
    }
}

#[cfg(test)]
mod iter_tests {
    use crate::models::glm52::config::Glm52MtpMode;
    use crate::arch_selector::config::*;

    #[test]
    fn qwen36_local_selector_publishes_only_routing_beyond_the_model() {
        let parsed: IterArchSel = serde_json::from_str(
            r#"{"type":"qwen36_local","model_config":"model/config/qwen3_6_35b_a3b_fp8.json","num_layers":4,"fp8":true,"routing":"uniform"}"#,
        )
        .expect("qwen36_local selector parses");
        let IterArchSel::Qwen36Local(qwen36_local::archs::Qwen36Local {
            model,
            routing,
            routing_seed,
            expert_popularity_file,
        }) = &parsed
        else {
            panic!("expected qwen36_local")
        };
        assert_eq!(*routing, RoutingKind::Uniform);
        assert!(routing_seed.is_none() && expert_popularity_file.is_none());
        assert_eq!(model.model_config, "model/config/qwen3_6_35b_a3b_fp8.json");
        assert_eq!(model.num_layers, Some(4));
        assert!(model.fp8);
        assert!(std::ptr::eq(parsed.model(), model));

        let (tag, params) = IterArchSel::SCHEMA
            .iter()
            .find(|(tag, _)| *tag == "qwen36_local")
            .expect("qwen36_local provider schema row");
        assert_eq!(*tag, "qwen36_local");
        // Flattened ModelSpec fields are intentionally published once through
        // schema::dump::arch_common, not duplicated on every provider row. TP1
        // and EP1 are architectural invariants, so routing is the ONLY thing
        // this arch adds: it is a property of the workload's token stream, not
        // of a sharding choice, and the grouped GEMM costs it either way.
        let published = serde_json::to_value(params).unwrap();
        let published: Vec<&str> = published
            .as_array()
            .unwrap()
            .iter()
            .map(|param| param["name"].as_str().unwrap())
            .collect();
        assert_eq!(
            published,
            ["routing", "routing_seed", "expert_popularity_file"]
        );
        let popularity = serde_json::to_value(params).unwrap();
        let popularity = popularity
            .as_array()
            .unwrap()
            .iter()
            .find(|param| param["name"] == "expert_popularity_file")
            .expect("expert popularity schema parameter")
            .clone();
        assert_eq!(popularity["affects_cache"], true);
        let common = serde_json::to_value(ModelSpec::PARAMS).unwrap();
        let names = common
            .as_array()
            .unwrap()
            .iter()
            .map(|param| param["name"].as_str().unwrap())
            .collect::<Vec<_>>();
        assert_eq!(
            names,
            [
                "model_config",
                "num_layers",
                "fp8"
            ]
        );
    }

    fn parse_qwen(extra: &str) -> Result<IterArchSel, serde_json::Error> {
        serde_json::from_str(&format!(
            r#"{{"type":"qwen3_moe_dp_attn_ep_ffn","model_config":"model/config/qwen3_235b.json","fp8":false{extra}}}"#
        ))
    }

    fn parse_fp8_qwen(extra: &str) -> Result<IterArchSel, serde_json::Error> {
        serde_json::from_str(&format!(
            r#"{{"type":"qwen3_moe_fp8_dp_attn_ep_ffn","model_config":"model/config/qwen3_235b.json","fp8":true{extra}}}"#
        ))
    }

    fn parse_vllm_qwen(extra: &str) -> Result<IterArchSel, serde_json::Error> {
        serde_json::from_str(&format!(
            r#"{{"type":"qwen3_vllm_moe_dp_attn_ep_ffn","model_config":"model/config/qwen3_235b.json","fp8":true{extra}}}"#
        ))
    }

    fn parse_glm52(extra: &str) -> Result<IterArchSel, serde_json::Error> {
        serde_json::from_str(&format!(
            r#"{{"type":"glm52_vllm_dsa_moe","model_config":"model/config/glm52.json","fp8":false{extra}}}"#
        ))
    }

    #[test]
    fn qwen_selector_parses_profile_path_and_marks_it_cache_relevant() {
        let parsed = parse_qwen(
            r#","attn_tp_size":4,"ep_size":4,"hp_size":1,"nvl_num_gpu":4,"routing":"popularity","expert_popularity_file":"profile_expert_popularity/expert_popularity.json""#,
        )
        .expect("qwen selector with popularity profile parses");
        let IterArchSel::Qwen3MoeDpAttnEpFfn(qwen3_moe::archs::Qwen3MoeDpAttnEpFfn {
            attn_tp_size,
            ep_size,
            expert_popularity_file,
            ..
        }) = parsed
        else {
            panic!("expected qwen3_moe_dp_attn_ep_ffn")
        };
        assert_eq!(attn_tp_size, 4);
        assert_eq!(ep_size, 4);
        assert_eq!(
            expert_popularity_file.as_deref(),
            Some("profile_expert_popularity/expert_popularity.json")
        );

        let (_, params) = IterArchSel::SCHEMA
            .iter()
            .find(|(tag, _)| *tag == "qwen3_moe_dp_attn_ep_ffn")
            .expect("qwen selector schema row");
        let params = serde_json::to_value(params).unwrap();
        let popularity = params
            .as_array()
            .unwrap()
            .iter()
            .find(|param| param["name"] == "expert_popularity_file")
            .expect("expert popularity schema parameter");
        assert_eq!(popularity["affects_cache"], true);
    }

    #[test]
    fn vllm_qwen_selector_is_a_distinct_public_arch_with_the_same_parallel_contract() {
        assert!(matches!(
            parse_fp8_qwen(r#", "attn_tp_size":4,"ep_size":8,"hp_size":1,"nvl_num_gpu":8,"routing":"uniform""#,)
                .unwrap(),
            IterArchSel::Qwen3MoeFp8DpAttnEpFfn { .. }
        ));
        let parsed = parse_vllm_qwen(
            r#", "attn_tp_size":4,"ep_size":4,"hp_size":1,"nvl_num_gpu":4,"routing":"popularity","expert_popularity_file":"expert_popularity.json""#,
        )
        .expect("vLLM-alignment Qwen selector parses");
        assert!(matches!(
            parsed,
            IterArchSel::Qwen3VllmMoeDpAttnEpFfn(qwen3_moe::archs::Qwen3VllmMoeDpAttnEpFfn {
                attn_tp_size: 4,
                ep_size: 4,
                hp_size: 1,
                nvl_num_gpu: 4,
                expert_popularity_file: Some(ref path),
                ..
            }) if path == "expert_popularity.json"
        ));

        let tags = IterArchSel::SCHEMA
            .iter()
            .map(|(tag, _)| *tag)
            .collect::<Vec<_>>();
        assert!(tags.contains(&"qwen3_moe_dp_attn_ep_ffn"));
        assert!(tags.contains(&"qwen3_moe_fp8_dp_attn_ep_ffn"));
        assert!(tags.contains(&"qwen3_vllm_moe_dp_attn_ep_ffn"));
    }

    #[test]
    fn glm52_vllm_selector_is_registered_and_shares_the_glm_parameter_surface() {
        // `fp8: true` pairs with the FP8 checkpoint's config, not the BF16 one:
        // `model/work/floors.py` rejects the mismatched combination, and this
        // literal is what gets copied into new presets.
        let parsed: IterArchSel = serde_json::from_str(
            r#"{"type":"glm52_vllm_dsa_moe","model_config":"model/config/glm52_fp8.json","fp8":true,"routing":"uniform"}"#,
        )
        .expect("vLLM-granularity GLM selector parses");
        let IterArchSel::Glm52VllmDsaMoe(glm52::archs::Glm52VllmDsaMoe {
            model,
            ep_size,
            nvl_num_gpu,
            routing,
            routing_seed,
            mtp_mode,
            expert_popularity_file,
        }) = &parsed
        else {
            panic!("expected glm52_vllm_dsa_moe")
        };
        assert_eq!(model.model_config, "model/config/glm52_fp8.json");
        assert!(model.fp8);
        assert_eq!(*ep_size, 8);
        assert_eq!(*nvl_num_gpu, 8);
        assert_eq!(*routing, RoutingKind::Uniform);
        assert_eq!(*routing_seed, None);
        assert_eq!(*mtp_mode, Glm52MtpMode::Off);
        assert_eq!(*expert_popularity_file, None);
        assert_eq!(parsed.model().model_config, model.model_config);

        let tags = IterArchSel::SCHEMA
            .iter()
            .map(|(tag, _)| *tag)
            .collect::<Vec<_>>();
        assert!(tags.contains(&"glm52_vllm_dsa_moe"));
    }

    /// `arch: {type: tag}` with every param written: at its default, or at the first value a required one may take.
    fn stated_in_full(tag: &str, params: &[Value]) -> Value {
        let mut full = serde_json::json!({"type": tag, "model_config": "unread", "fp8": false});
        for param in params {
            if let Some(default) = param.get("default") {
                full[param["name"].as_str().unwrap()] = default.clone();
            } else if param["required"] == true {
                full[param["name"].as_str().unwrap()] = match (param["choices"].get(0), param["type"].as_str().unwrap()) {
                    (Some(choice), _) => choice.clone(),
                    (None, "int") => 1.into(),
                    (None, "int_list") => Value::Array(Vec::new()),
                    (None, _) => "unread".into(),
                };
            }
        }
        full
    }

    /// `list-params` publishes a default, which the launcher writes into every config; serde applies its own when a config leaves the
    /// param out. They are written separately on each field.
    fn check_published_defaults<Selector: serde::de::DeserializeOwned + std::fmt::Debug>(schema: &[(&str, &[ParamDef])]) -> Vec<String> {
        let mut different = Vec::new();
        for (tag, params) in schema {
            let params = serde_json::to_value(params).unwrap();
            let params = params.as_array().unwrap();
            let full = stated_in_full(tag, params);
            let parsed = |arch: &serde_json::Value| serde_json::from_value::<Selector>(arch.clone()).map(|selector| format!("{selector:?}"));
            let published = parsed(&full).unwrap_or_else(|error| panic!("{tag}: {error}"));
            for param in params.iter().filter(|param| param.get("default").is_some()) {
                let mut without = full.clone();
                without.as_object_mut().unwrap().remove(param["name"].as_str().unwrap());
                // A param that serde has no default for is refused when left out.
                if parsed(&without).is_ok_and(|selector| selector != published) {
                    different.push(format!("{tag}: {} is published as {}", param["name"], param["default"]));
                }
            }
        }
        different
    }

    #[test]
    fn published_defaults_are_the_ones_parsed() {
        let mut different = check_published_defaults::<IterArchSel>(IterArchSel::SCHEMA);
        different.extend(check_published_defaults::<AttnArchSel>(AttnArchSel::SCHEMA));
        different.extend(check_published_defaults::<FfnArchSel>(FfnArchSel::SCHEMA));
        assert!(different.is_empty(), "parsed otherwise when left out:\n{}", different.join("\n"));
    }

    /// Archs that route nothing: the dense ones, and the attention side of a split deployment.
    const ROUTE_NOTHING: [&str; 6] = ["llama3_dense", "llama3_dense_tp", "llama3_dp_attn_tp_ffn", "llama3_vllm_neuron_tp", "qwen35_vllm_nvfp4_gdn_dense", "qwen3_attn_tp"];

    fn check_routing_is_required<Selector: serde::de::DeserializeOwned + std::fmt::Debug>(schema: &[(&str, &[ParamDef])]) {
        for (tag, params) in schema {
            let routing = params.iter().find(|param| param.name == "routing");
            assert_eq!(routing.is_none(), ROUTE_NOTHING.contains(tag), "{tag}");
            let Some(routing) = routing else { continue };
            assert!(routing.choices.contains(&"uniform"), "{tag}");
            let params = serde_json::to_value(params).unwrap();
            let mut arch = stated_in_full(tag, params.as_array().unwrap());
            serde_json::from_value::<Selector>(arch.clone()).unwrap_or_else(|error| panic!("{tag}: {error}"));
            arch["routing"] = Value::Null;
            let null = serde_json::from_value::<Selector>(arch.clone()).unwrap_err().to_string();
            arch.as_object_mut().unwrap().remove("routing");
            let missing = serde_json::from_value::<Selector>(arch).unwrap_err().to_string();
            let expected = format!("arch `{tag}` requires `routing`, one of {}. ", routing.choices.join(", "));
            assert!(missing.starts_with(&expected) && missing.len() > expected.len(), "{missing}");
            assert_eq!(null, missing);
        }
    }

    #[test]
    fn a_param_the_arch_does_not_have_is_refused() {
        let error = parse_glm52(r#","routing":"uniform","ep_sizes":8"#).unwrap_err().to_string();
        assert_eq!(error, "arch `glm52_vllm_dsa_moe` has no param `ep_sizes`");
        let error = serde_json::from_str::<AttnArchSel>(r#"{"type":"qwen3_attn_tp","model_config":"unread","fp8":false,"routing":"uniform"}"#).unwrap_err().to_string();
        assert_eq!(error, "arch `qwen3_attn_tp` has no param `routing`");
    }

    #[test]
    fn every_moe_arch_requires_its_routing() {
        check_routing_is_required::<IterArchSel>(IterArchSel::SCHEMA);
        check_routing_is_required::<AttnArchSel>(AttnArchSel::SCHEMA);
        check_routing_is_required::<FfnArchSel>(FfnArchSel::SCHEMA);
    }

    /// The FFN side of a split deployment routes as the whole model does, so one capture serves both.
    #[test]
    fn every_qwen3_moe_arch_takes_the_same_routing_params() {
        let routing_params = |schema: &[(&str, &[ParamDef])], tag: &str| {
            let (_, params) = schema.iter().find(|(name, _)| *name == tag).unwrap();
            params.iter().filter(|param| ["routing", "routing_seed", "expert_popularity_file"].contains(&param.name))
                .map(|param| (param.name, param.choices.to_vec())).collect::<Vec<_>>()
        };
        let whole_model = routing_params(IterArchSel::SCHEMA, "qwen3_moe_dp_attn_ep_ffn");
        assert_eq!(whole_model.len(), 3);
        for tag in ["qwen3_ffn_moe", "qwen3_fp8_ffn_moe"] {
            assert_eq!(routing_params(FfnArchSel::SCHEMA, tag), whole_model, "{tag}");
        }
    }

    #[test]
    fn glm52_nvfp4_selector_defaults_to_tp4_ep4() {
        let parsed: IterArchSel = serde_json::from_str(
            r#"{"type":"glm52_vllm_nvfp4_dsa_moe","model_config":"model/config/glm52_nvfp4.json","fp8":false,"routing":"uniform","cudagraph_capture_sizes":[]}"#,
        )
        .expect("B200 NVFP4 GLM selector parses");
        let IterArchSel::Glm52VllmNvfp4DsaMoe(glm52::archs::Glm52VllmNvfp4DsaMoe {
            model,
            ep_size,
            nvl_num_gpu,
            max_model_len,
            routing,
            routing_seed,
            mtp_mode,
            expert_popularity_file,
            token_corpus_file,
            cudagraph_capture_sizes,
        }) = &parsed
        else {
            panic!("expected glm52_vllm_nvfp4_dsa_moe")
        };
        assert_eq!(model.model_config, "model/config/glm52_nvfp4.json");
        assert!(!model.fp8);
        assert_eq!((*ep_size, *nvl_num_gpu), (4, 4));
        assert_eq!(*max_model_len, 1_048_576);
        assert_eq!(*routing, RoutingKind::Uniform);
        assert_eq!(*routing_seed, None);
        assert_eq!(*mtp_mode, Glm52MtpMode::Off);
        assert_eq!(*expert_popularity_file, None);
        assert_eq!(*token_corpus_file, None);
        assert!(cudagraph_capture_sizes.is_empty());
        assert!(std::ptr::eq(parsed.model(), model));
        assert!(IterArchSel::SCHEMA
            .iter()
            .any(|(tag, _)| *tag == "glm52_vllm_nvfp4_dsa_moe"));
    }

    #[test]
    fn glm52_sglang_nvfp4_selector_requires_explicit_tp_and_context_without_ep_knobs() {
        let parsed: IterArchSel = serde_json::from_str(
            r#"{"type":"glm52_sglang_nvfp4_tp_dsa_moe","model_config":"model/config/glm52_nvfp4.json","fp8":false,"tp_size":4,"max_model_len":8192,"routing":"uniform"}"#,
        )
        .expect("SGLang NVFP4 pure-TP selector parses");
        let IterArchSel::Glm52SglangNvfp4TpDsaMoe(glm52::archs::Glm52SglangNvfp4TpDsaMoe {
            model,
            tp_size,
            max_model_len,
            routing,
            routing_seed,
            mtp_mode,
            expert_popularity_file,
            token_corpus_file,
        }) = &parsed
        else {
            panic!("expected glm52_sglang_nvfp4_tp_dsa_moe")
        };
        assert_eq!(model.model_config, "model/config/glm52_nvfp4.json");
        assert!(!model.fp8);
        assert_eq!(*tp_size, 4);
        assert_eq!(*max_model_len, 8_192);
        assert_eq!(*routing, RoutingKind::Uniform);
        assert_eq!(*routing_seed, None);
        assert_eq!(*mtp_mode, Glm52MtpMode::Off);
        assert_eq!(*expert_popularity_file, None);
        assert_eq!(*token_corpus_file, None);
        assert!(std::ptr::eq(parsed.model(), model));

        let params = IterArchSel::SCHEMA
            .iter()
            .find(|(tag, _)| *tag == "glm52_sglang_nvfp4_tp_dsa_moe")
            .expect("SGLang pure-TP tag is published")
            .1;
        let names = params.iter().map(|param| param.name).collect::<Vec<_>>();
        assert!(names.contains(&"tp_size"));
        assert!(!names.contains(&"ep_size"));
        assert!(!names.contains(&"nvl_num_gpu"));

        for incomplete in [
            r#"{"type":"glm52_sglang_nvfp4_tp_dsa_moe","model_config":"model/config/glm52_nvfp4.json","fp8":false,"max_model_len":8192,"routing":"uniform"}"#,
            r#"{"type":"glm52_sglang_nvfp4_tp_dsa_moe","model_config":"model/config/glm52_nvfp4.json","fp8":false,"tp_size":4,"routing":"uniform"}"#,
        ] {
            assert!(serde_json::from_str::<IterArchSel>(incomplete).is_err());
        }
    }

    #[test]
    fn glm52_selector_accepts_a_measured_expert_popularity_profile() {
        let parsed: IterArchSel = serde_json::from_str(
            r#"{"type":"glm52_vllm_dsa_moe","model_config":"model/config/glm52_fp8.json","fp8":true,
                 "routing":"popularity","expert_popularity_file":"profile_expert_popularity/expert_popularity.json"}"#,
        )
        .expect("GLM selector accepts an expert-popularity profile");
        let IterArchSel::Glm52VllmDsaMoe(glm52::archs::Glm52VllmDsaMoe {
            expert_popularity_file,
            ..
        }) = parsed
        else {
            panic!("expected glm52_vllm_dsa_moe")
        };
        assert_eq!(
            expert_popularity_file.as_deref(),
            Some("profile_expert_popularity/expert_popularity.json")
        );
    }

    #[test]
    fn glm52_selector_defaults_and_model_are_exact() {
        let parsed = parse_glm52(r#","routing":"uniform""#).expect("default GLM selector parses");
        let IterArchSel::Glm52VllmDsaMoe(glm52::archs::Glm52VllmDsaMoe {
            model,
            ep_size,
            nvl_num_gpu,
            routing,
            routing_seed,
            mtp_mode,
            expert_popularity_file,
        }) = &parsed
        else {
            panic!("expected glm52_vllm_dsa_moe")
        };
        assert_eq!(model.model_config, "model/config/glm52.json");
        assert!(!model.fp8);
        assert_eq!(*ep_size, 8);
        assert_eq!(*nvl_num_gpu, 8);
        assert_eq!(*routing, RoutingKind::Uniform);
        assert_eq!(*routing_seed, None);
        assert_eq!(*mtp_mode, Glm52MtpMode::Off);
        assert_eq!(*expert_popularity_file, None);
        assert!(std::ptr::eq(parsed.model(), model));
    }

    #[test]
    fn glm52_selector_parses_parallel_routing_and_every_mtp_mode() {
        for (wire, expected) in [
            ("off", Glm52MtpMode::Off),
            ("full_index", Glm52MtpMode::FullIndex),
            ("index_share", Glm52MtpMode::IndexShare),
        ] {
            let parsed = parse_glm52(&format!(
                r#","ep_size":16,"nvl_num_gpu":8,"routing":"random","routing_seed":73,"mtp_mode":"{wire}""#
            ))
            .unwrap();
            assert!(matches!(
                parsed,
                IterArchSel::Glm52VllmDsaMoe(glm52::archs::Glm52VllmDsaMoe {
                    ep_size: 16,
                    nvl_num_gpu: 8,
                    routing: RoutingKind::Random,
                    routing_seed: Some(73),
                    mtp_mode,
                    ..
                }) if mtp_mode == expected
            ));
        }
    }

    #[test]
    fn glm52_selector_rejects_malformed_mtp_mode() {
        let error = parse_glm52(r#","routing":"uniform","mtp_mode":"shared""#).unwrap_err();
        assert!(error.to_string().contains("unknown variant"));
    }

    #[test]
    fn glm52_schema_exposes_exact_defaults_choices_and_cache_keys() {
        let (_, params) = IterArchSel::SCHEMA
            .iter()
            .find(|(tag, _)| *tag == "glm52_vllm_dsa_moe")
            .expect("glm52 selector schema row");
        let params = serde_json::to_value(params).unwrap();
        let get = |name: &str| {
            params
                .as_array()
                .unwrap()
                .iter()
                .find(|param| param["name"] == name)
                .unwrap()
        };
        for name in ["ep_size", "nvl_num_gpu"] {
            let param = get(name);
            assert_eq!(param["default"], 8);
            assert_eq!(param["affects_cache"], true);
        }
        let routing = get("routing");
        assert_eq!(routing["required"], true);
        assert_eq!(
            routing["choices"],
            serde_json::json!(["uniform", "random", "popularity"])
        );
        let mtp = get("mtp_mode");
        assert_eq!(mtp["default"], "off");
        assert_eq!(
            mtp["choices"],
            serde_json::json!(["off", "full_index", "index_share"])
        );
        assert_eq!(mtp["affects_cache"], true);
    }

    #[test]
    fn retired_glm52_selector_is_not_published_or_accepted() {
        assert!(!IterArchSel::SCHEMA
            .iter()
            .any(|(tag, _)| *tag == "glm52_dsa_moe"));
        let raw =
            r#"{"type":"glm52_dsa_moe","model_config":"model/config/glm52.json","fp8":false}"#;
        assert!(serde_json::from_str::<IterArchSel>(raw).is_err());
    }

    fn checked_in(config: &str) -> String {
        format!("{}/model/config/{config}.json", env!("CARGO_MANIFEST_DIR"))
    }

    /// An arch's own `max_model_len` wins; without one, the checkpoint's
    /// `max_position_embeddings`, read from `text_config` for Qwen3.6.
    #[test]
    fn max_model_len_is_the_arch_param_else_the_checkpoints_positions() {
        let limit = |arch: &str, config: &str, extra: &str| {
            let raw = format!(
                r#"{{"type":"{arch}","model_config":"{}","fp8":false{extra}}}"#,
                checked_in(config)
            );
            serde_json::from_str::<IterArchSel>(&raw)
                .unwrap()
                .max_model_len()
                .unwrap()
        };
        let routed = r#","routing":"uniform""#;
        let captured = r#","routing":"uniform","cudagraph_capture_sizes":[]"#;
        assert_eq!(
            limit("llama3_dense_tp", "llama3_8b", r#","tp_size":2"#),
            131_072
        );
        assert_eq!(limit("qwen36_local", "qwen3_6_35b_a3b_fp8", routed), 262_144);
        assert_eq!(
            limit("glm52_vllm_nvfp4_dsa_moe", "glm52_nvfp4", captured),
            1_048_576
        );
        assert_eq!(
            limit(
                "glm52_vllm_nvfp4_dsa_moe",
                "glm52_nvfp4",
                r#","max_model_len":8192,"routing":"uniform","cudagraph_capture_sizes":[]"#
            ),
            8192
        );
        assert_eq!(
            limit("glm53_flash_vllm_fp8_kda_dsa_moe", "glm53_flash", captured),
            8192
        );
        // DeepSeek-V4.1 defaults to the checkpoint's 1M positions; the
        // capture presets pin their 131072.
        for arch in [
            "deepseek_v41_vllm",
            "deepseek_v41_vllm_serial_streams",
            "deepseek_v41_vllm_dp_attn_ep_moe",
        ] {
            let budget = r#","max_num_batched_tokens":2048,"max_num_seqs":64,"routing":"uniform","cudagraph_capture_sizes":[]"#;
            assert_eq!(limit(arch, "deepseek_v41_flash", budget), 1_048_576);
            assert_eq!(
                limit(arch, "deepseek_v41_flash", &format!(r#"{budget},"max_model_len":131072"#)),
                131_072
            );
        }

        let attn = format!(
            r#"{{"type":"qwen3_attn_tp","model_config":"{}","fp8":false,"attn_tp_size":4}}"#,
            checked_in("qwen3_235b")
        );
        let attn: AttnArchSel = serde_json::from_str(&attn).unwrap();
        assert_eq!(attn.max_model_len().unwrap(), 40_960);
    }

    /// DeepSeek-V4.1 takes no `max_model_len` past the trained positions.
    #[test]
    fn deepseek_v41_refuses_a_max_model_len_past_its_positions() {
        let raw = format!(
            r#"{{"type":"deepseek_v41_vllm","model_config":"{}","fp8":true,"max_num_batched_tokens":2048,"max_num_seqs":64,"max_model_len":1048577,"routing":"uniform","cudagraph_capture_sizes":[]}}"#,
            checked_in("deepseek_v41_flash")
        );
        let error = serde_json::from_str::<IterArchSel>(&raw)
            .unwrap()
            .max_model_len()
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("max_model_len must be 1..=1048576"),
            "{error}"
        );
    }

    #[test]
    fn a_checkpoint_without_positions_needs_an_explicit_max_model_len() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.json");
        std::fs::write(&path, r#"{"hidden_size": 8}"#).unwrap();
        let raw = format!(
            r#"{{"type":"llama3_dense","model_config":"{}","fp8":false}}"#,
            path.display()
        );
        let error = serde_json::from_str::<IterArchSel>(&raw)
            .unwrap()
            .max_model_len()
            .unwrap_err()
            .to_string();
        assert!(error.contains("has no max_position_embeddings"), "{error}");
    }
}
// ── layer-wise attn / ffn contract (AFD) ────────────────────────────────────

#[derive(Debug, Clone, Deserialize, ProviderSchema)]
#[serde(tag = "type", rename_all = "snake_case", remote = "Self")]
pub enum AttnArchSel {
    Qwen3AttnTp(qwen3_moe::archs::Qwen3AttnTp),
}

impl AttnArchSel {
    /// The model identity/dims this arch operates on (every variant carries it).
    pub fn model(&self) -> &ModelSpec {
        match self {
            Self::Qwen3AttnTp(arch) => arch.model(),
        }
    }

    /// The longest request this attention side serves; see
    /// [`IterArchSel::max_model_len`]. The FFN side holds no context.
    pub fn max_model_len(&self) -> anyhow::Result<u32> {
        match self {
            Self::Qwen3AttnTp(arch) => arch.max_model_len(),
        }
    }
}

#[derive(Debug, Clone, Deserialize, ProviderSchema)]
#[serde(tag = "type", rename_all = "snake_case", remote = "Self")]
pub enum FfnArchSel {
    Qwen3FfnMoe(qwen3_moe::archs::Qwen3FfnMoe),
    Qwen3Fp8FfnMoe(qwen3_moe::archs::Qwen3Fp8FfnMoe),
}

impl FfnArchSel {
    /// The model identity/dims this arch operates on (every variant carries it).
    pub fn model(&self) -> &ModelSpec {
        match self {
            Self::Qwen3FfnMoe(arch) => &arch.model,
            Self::Qwen3Fp8FfnMoe(arch) => &arch.model,
        }
    }
}

#[cfg(test)]
mod layerwise_tests {
    use crate::arch_selector::config::*;

    #[test]
    fn unimplemented_layerwise_placeholders_are_not_published_or_accepted() {
        assert!(!AttnArchSel::SCHEMA
            .iter()
            .any(|(tag, _)| *tag == "llama3_attn_tp"));
        assert!(!FfnArchSel::SCHEMA
            .iter()
            .any(|(tag, _)| *tag == "deepseek_ffn_moe"));

        let llama = r#"{"type":"llama3_attn_tp","model_config":"m.json","fp8":false,"tp_size":2,"head_parallel":1}"#;
        let deepseek = r#"{"type":"deepseek_ffn_moe","model_config":"m.json","fp8":false,"tp_size":2,"ep_size":8}"#;
        assert!(serde_json::from_str::<AttnArchSel>(llama).is_err());
        assert!(serde_json::from_str::<FfnArchSel>(deepseek).is_err());
    }
}
