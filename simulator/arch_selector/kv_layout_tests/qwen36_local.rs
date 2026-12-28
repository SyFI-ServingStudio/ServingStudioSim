use crate::models::qwen36_local::config::{kv_cache_layout, parse_model_json};
use crate::worker::kv::{KvAccounting, KvAccountingOptions};

/// The checkpoint's config, as in the model crate's tests.
fn fixture() -> String {
    let layers: Vec<&str> = (0..40)
        .map(|i| {
            if i % 4 == 3 {
                "full_attention"
            } else {
                "linear_attention"
            }
        })
        .collect();
    let mut excluded = vec!["lm_head".to_string(), "model.embed_tokens".to_string()];
    for i in 0..40 {
        excluded.push(format!(
            "model.language_model.layers.{i}.mlp.shared_expert_gate"
        ));
        if i % 4 != 3 {
            excluded.push(format!(
                "model.language_model.layers.{i}.linear_attn.in_proj_ba"
            ));
        }
    }
    serde_json::json!({
        "architectures":["Qwen3_5MoeForConditionalGeneration"], "model_type":"qwen3_5_moe", "tie_word_embeddings":false,
        "vision_config":{},
        "text_config": {"model_type":"qwen3_5_moe_text","dtype":"bfloat16","vocab_size":248320,"hidden_size":2048,
            "num_hidden_layers":40,"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,"partial_rotary_factor":0.25,
            "attn_output_gate":true,"full_attention_interval":4,"layer_types":layers,"linear_conv_kernel_dim":4,
            "linear_key_head_dim":128,"linear_value_head_dim":128,"linear_num_key_heads":16,"linear_num_value_heads":32,
            "mamba_ssm_dtype":"float32","moe_intermediate_size":512,"shared_expert_intermediate_size":512,
            "num_experts_per_tok":8,"num_experts":256,"tie_word_embeddings":false,"mtp_num_hidden_layers":1},
        "quantization_config":{"activation_scheme":"dynamic","fmt":"e4m3","quant_method":"fp8","modules_to_not_convert":excluded,"weight_block_size":[128,128]}
    }).to_string()
}

/// The engine's "Maximum concurrency for 9,216 tokens per request" at TP1.
/// Prefix caching runs the GDN state in align mode, whose estimate counts
/// one more state block per request.
#[test]
fn qwen36_local_kv_cache_layout_reproduces_vllms_logged_concurrency() {
    let layout = kv_cache_layout(&parse_model_json(&fixture(), Some(40), None).unwrap());
    for (gib, prefix_caching, logged) in [
        (88.88, false, 367.67),
        (57.34, false, 237.17),
        (88.88, true, 294.13),
    ] {
        let options = KvAccountingOptions {
            max_in_flight_tokens: Some(2 * 8192),
            prefix_caching,
            ..Default::default()
        };
        let budget = (gib * f64::from(1u32 << 30)) as u64;
        let accounting = KvAccounting::resolve(&layout, options, budget).unwrap();
        let concurrency = accounting.concurrency_at(9216);
        assert!(
            (concurrency / logged - 1.0).abs() < 0.005,
            "{gib} GiB, prefix caching {prefix_caching}: {concurrency} vs {logged}"
        );
    }
}
