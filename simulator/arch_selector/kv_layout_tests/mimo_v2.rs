use crate::models::{mimo_v2::config::{kv_cache_layout, MimoV2ModelCfg}, test_support::config_file};
use crate::worker::kv::{KvAccounting, KvAccountingOptions};

#[test]
fn mimo_v2_kv_cache_layout_reproduces_vllms_logged_concurrency() {
    // "Maximum concurrency for 131,072 tokens per request" at TP4 with two
    // async batches of 2048 tokens in flight: the draft capture (110.52
    // GiB per rank) and the fused-all-reduce capture 6264 (110.07 GiB).
    let model = MimoV2ModelCfg::from_json(&config_file("mimo_v2_6_flash_rl.json")).unwrap();
    let layout = kv_cache_layout(&model, 4).unwrap();
    for (gib_per_rank, logged) in [(110.52, 118.76), (110.07, 118.28)] {
        let budget = (gib_per_rank * f64::from(1u32 << 30)) as u64 * 4;
        let options = KvAccountingOptions {
            max_in_flight_tokens: Some(2 * 2048),
            ..Default::default()
        };
        let accounting = KvAccounting::resolve(&layout, options, budget).unwrap();
        let concurrency = accounting.concurrency_at(131072);
        assert!(
            (concurrency / logged - 1.0).abs() < 0.005,
            "{gib_per_rank} GiB: {concurrency} vs {logged}"
        );
    }
}
