use crate::models::{inkling::config::{kv_cache_layout, InklingModelCfg}, test_support::config_file};
use crate::worker::kv::{KvAccounting, KvAccountingOptions};

#[test]
fn inkling_kv_cache_layout_reproduces_vllms_logged_concurrency() {
    // The fork's "Maximum concurrency for N tokens per request" with two
    // async batches of 2048 tokens in flight. Inkling TP8 at 73.85 GiB per
    // rank; Inkling-Small TP4 at 106.11 GiB per rank.
    let cases: [(&str, u16, f64, &[(u64, f64)]); 2] = [
        (
            "inkling_nvfp4.json",
            8,
            73.85,
            &[
                (8192, 56.00),
                (65536, 45.6),
                (131072, 37.61),
                (262144, 27.9),
                (524288, 18.3),
            ],
        ),
        (
            "inkling_small_nvfp4.json",
            4,
            106.11,
            &[(8192, 69.6), (131072, 45.25)],
        ),
    ];
    for (file, tp_size, gib_per_rank, logged) in cases {
        let layout = kv_cache_layout(&InklingModelCfg::from_json(&config_file(file)).unwrap(), tp_size);
        let budget = (gib_per_rank * f64::from(1u32 << 30)) as u64 * u64::from(tp_size);
        let options = KvAccountingOptions {
            max_in_flight_tokens: Some(2 * 2048),
            ..Default::default()
        };
        let accounting = KvAccounting::resolve(&layout, options, budget).unwrap();
        for &(max_model_len, logged) in logged {
            let concurrency = accounting.concurrency_at(max_model_len);
            assert!(
                (concurrency / logged - 1.0).abs() < 0.005,
                "{file} at {max_model_len}: {concurrency} vs {logged}"
            );
        }
    }
}
