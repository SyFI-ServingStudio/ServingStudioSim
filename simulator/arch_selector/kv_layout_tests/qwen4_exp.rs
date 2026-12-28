use crate::models::qwen4_exp::config::{kv_cache_layout, PleTableResidency, Qwen4ExpCacheDtype, Qwen4ExpModelCfg, Qwen4ExpVllmParallel};
use crate::models::test_support::config_file;
use crate::worker::kv::{KvAccounting, KvAccountingOptions};

fn parallel() -> Qwen4ExpVllmParallel {
    Qwen4ExpVllmParallel {
        max_model_len: 131072,
        gpu_name: "NVIDIA B200".into(),
        cudagraph_capture_sizes: Vec::new(),
        draft_tokens: 3,
        kv_cache_dtype: Qwen4ExpCacheDtype::Fp8,
        indexer_kv_dtype: Qwen4ExpCacheDtype::Fp8,
        ple_table_residency: PleTableResidency::HostUva,
    }
}

/// vLLM's logged pools at chunk 2048, prefix caching on: 79.80 GiB gives
/// 1950 blocks and "31.45x" (4,122,425 tokens) at 131,072 tokens; the
/// smoke's 78.57 GiB gives 30.97x. The estimate charges one request 41 KV
/// blocks, 3 x 5 GDN, 5 PLE and 1 ring block (62); a running request holds
/// 3 x 4 GDN and 4 PLE, so a short one holds 18 of the 1950.
#[test]
fn qwen4_exp_kv_cache_layout_reproduces_vllms_logged_concurrency() {
    let model = Qwen4ExpModelCfg::from_json(&config_file("qwen3_8_flash_next_nvfp4.json")).unwrap();
    let (layout, _) = kv_cache_layout(&model, &parallel());
    for (gib, logged) in [(79.80, 4_122_425.0 / 131_072.0), (78.57, 30.97)] {
        let options = KvAccountingOptions {
            max_in_flight_tokens: Some(2 * 2048),
            prefix_caching: true,
            ..Default::default()
        };
        let budget = (gib * f64::from(1u32 << 30)) as u64;
        let accounting = KvAccounting::resolve(&layout, options, budget).unwrap();
        let concurrency = accounting.concurrency_at(131072);
        assert!(
            (concurrency / logged - 1.0).abs() < 0.005,
            "{gib} GiB: {concurrency} vs {logged}"
        );
    }
    // At 79.80 GiB the pool is 1950 strides, and a running request under
    // one block holds 18 of them: 108 at once, the captures' peak.
    let stride = 43_929_600;
    let budget = (79.80 * f64::from(1u32 << 30)) as u64;
    let options = KvAccountingOptions {
        max_in_flight_tokens: Some(2 * 2048),
        prefix_caching: true,
        ..Default::default()
    };
    let accounting = KvAccounting::resolve(&layout, options, budget).unwrap();
    let unit = accounting.bytes_per_unit();
    assert_eq!(accounting.capacity_units() * unit / stride, 1950);
    assert_eq!(accounting.held_while_running(256, 1) * unit, 18 * stride);
    assert_eq!(accounting.needed_to_admit(256) * unit, 18 * stride);
}
