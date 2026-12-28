use crate::models::deepseek_v4::config::{kv_cache_layout, DeepseekV4ModelCfg};
use crate::models::test_support::config_file;
use model_shared::spec::ModelSpec;
use crate::worker::kv::{KvAccounting, KvAccountingOptions};

fn model_cfg() -> DeepseekV4ModelCfg {
    let path = config_file("deepseek_v4_flash_0731.json");
    let spec = ModelSpec {
        model_config: path.display().to_string(),
        num_layers: None,
        sim_num_layers: None,
        fp8: true,
    };
    DeepseekV4ModelCfg::from_json(&path, &spec).unwrap()
}

#[test]
fn deepseek_v4_kv_cache_layout_reproduces_vllms_packed_groups() {
    let layout = kv_cache_layout(&model_cfg());
    let padded = |name: &str| {
        let part = layout.parts.iter().find(|part| part.name == name).unwrap();
        (
            part.bytes_per_entry,
            part.overhead.padded_bytes_per_entry.unwrap(),
        )
    };
    // The full group's page is the pool's block: 3,915 B per token.
    assert_eq!(layout.engine.fixed_device_bytes, 1_002_240);
    assert_eq!(
        layout.per_token_bytes(),
        (21 * 584 + 21 * 132) / 4 + 20 * 584 / 128
    );
    assert_eq!(padded("c4_kv"), (21 * 584, 21 * 585));
    assert_eq!(padded("c4_indexer"), (21 * 132, 21 * 135));
    assert_eq!(padded("c128_kv"), (20 * 584, 20 * 864));
    // Two SWA groups of 64-token blocks, one C4-state group of 4-token
    // blocks, one C128-state group of 8-token blocks.
    assert_eq!(padded("swa"), (43 * 584, 2 * 1_002_240 / 64));
    assert_eq!(
        padded("c4_compressor_state"),
        (21 * (8192 + 2048), 1_002_240 / 4)
    );
    assert_eq!(padded("c128_compressor_state"), (20 * 4096, 1_002_240 / 8));

    // The fork's "Maximum concurrency for 1,048,576 tokens per request" at
    // 82.36 GiB per rank: 8.19x with async scheduling (two batches of 8192
    // tokens in flight), 11.84x without.
    let budget = (82.36 * f64::from(1u32 << 30)) as u64;
    for (in_flight, logged) in [(2 * 8192, 8.19), (8192, 11.84)] {
        let options = KvAccountingOptions {
            max_in_flight_tokens: Some(in_flight),
            ..Default::default()
        };
        let accounting = KvAccounting::resolve(&layout, options, budget).unwrap();
        let concurrency = accounting.concurrency_at(1 << 20);
        assert!(
            (concurrency / logged - 1.0).abs() < 0.005,
            "{concurrency} vs {logged}"
        );
    }
}
