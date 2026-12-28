use crate::model::{qwen35, test_support::config_file};
use crate::timing::PerfApiBridge;
use crate::worker::kv::{KvAccounting, KvAccountingOptions};

/// "Maximum concurrency for 131,072 tokens per request: 29.14x" from the
/// capture's 125.52 GiB pool at chunk 2048, prefix caching on (align mode's
/// estimate counts one more state block per request).
#[test]
fn qwen35_reproduces_vllms_logged_concurrency() {
    let config = qwen35::config::Qwen35ModelCfg::from_json(&config_file("qwen3_8_27b_nvfp4.json")).unwrap();
    let parallel = qwen35::config::Qwen35VllmParallel { max_model_len: 131_072, gpu_name: "NVIDIA B200".into(), cudagraph_capture_sizes: Vec::new() };
    let model = qwen35::build("qwen35".into(), &config, &parallel, &PerfApiBridge::structure_only()).unwrap();
    let options = KvAccountingOptions { max_in_flight_tokens: Some(2 * 2048), prefix_caching: true, ..Default::default() };
    let budget = (125.52 * f64::from(1u32 << 30)) as u64;
    let accounting = KvAccounting::resolve(&model.kv_cache_layout, options, budget).unwrap();
    let concurrency = accounting.concurrency_at(131072);
    assert!((concurrency / 29.14 - 1.0).abs() < 0.005, "{concurrency} vs 29.14");
}
