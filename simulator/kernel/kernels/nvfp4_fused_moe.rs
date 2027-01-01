//! Whole FlashInfer SM100 block-scaled fused-MoE assembly.
//!
//! Routing, gate/up, down, and finalize are one measured L1 boundary because
//! Programmatic Dependent Launch overlaps their physical kernel intervals.
//!
//! Despite the kind name, `weight_format` selects the expert weight recipe and
//! the backend string selects the callable. The NVFP4 backends
//! (`flashinfer_trtllm_sm100`, `flashinfer_trtllm_routed_sm100`) take
//! `nvfp4_e2m1` / group 16. The FP8 block-scale
//! backend `flashinfer_trtllm_fp8_block_sm100` (`trtllm_fp8_block_scale_moe`,
//! 128x128-block FP8) takes `fp8_e4m3` / group 128 (128x128 weight blocks,
//! per-token-group-128 activations) with ungrouped `deepseek_v3` routing
//! (`n_group = topk_group = 1`) or `renormalize_naive` routing
//! (`n_group = topk_group = 0`). Its autotuner stops at 8192 tokens, so larger
//! grid points reuse the top tactic bucket.
//!
//! The monolithic NVFP4 backend routes inside the call with `minimax2`,
//! `deepseek_v3` or `renormalize_naive` (softmax top-k renormalized over BF16
//! logits, no bias, `n_group = topk_group = 0`). `routing_method` is a plain
//! profiler key, so a new method needs no Rust change.
//!
//! `flashinfer_trtllm_sm100_sglang` is SGLang's form of that monolithic call: `deepseek_v3` only, SwiGLU inputs clamped, and a default
//! tactic above the 1024 tokens that SGLang tunes before it serves.
//!
//! `flashinfer_trtllm_routed_sm100` is vLLM's modular call under data plus
//! expert parallelism (`trtllm_fp4_block_scale_routed_moe`): the top-k IDs and
//! fp32 weights arrive precomputed, so the routing fields stay in the key but do
//! not reach the kernel.
//!
//! The MXFP4 backend `flashinfer_trtllm_sm100_mxfp4`
//! (`trtllm_fp4_block_scale_routed_moe`, MXFP8 activations) takes
//! `mxfp4_e2m1` / group 32 with `precomputed_dsv4` routing: finished top-k ids
//! come in, so `n_group = topk_group = 1` and routed scaling is 1/1 (the router
//! already applied it). Its time follows the local rank's active-expert count
//! as much as the token count, which the folded histogram carries: the
//! profiler reads the first `num_local_experts` entries as the rank it times,
//! and `folded_rank_position = 0` puts the fold's critical rank there.
//!
//! `flashinfer_cutlass_sm120_mxfp4` is FlashInfer's CUTLASS call (`cutlass_fused_moe`), which SGLang takes on SM120, where TRT-LLM's does
//! not run. Same weights and routing; its row starts at the BF16 hidden states and includes their MXFP8 quantization.
//!
//! The MXFP4/BF16 backend `flashinfer_trtllm_sm100_mxfp4_bf16`
//! (`trtllm_fp4_block_scale_moe`, vLLM's `FLASHINFER_TRTLLM_MXFP4_BF16`
//! monolithic experts) takes the same `mxfp4_e2m1` / group 32 weights but never
//! quantizes the activations: its GEMMs cast the weights and run BF16 MMA. It
//! routes inside the call with ungrouped `deepseek_v3` over FP32 logits. A
//! config for it sets `activation_format = bf16`, which makes the compute dtype
//! bf16; no profiler arg changes, so its rows key exactly like the others'.

use crate::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::cache::CacheKind;
use crate::expert_demand::ExpertDemand;
use crate::kernels::engine::{KernelSpec, OffGrid, PastGrid, register_kernel};
use crate::sweep::{Axis, SweepGrid};
use crate::{Dim, KernelConfig, SweepCoords};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct Nvfp4FusedMoeKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    pub hidden_size: Dim,
    pub intermediate_size: Dim,
    pub num_experts: Dim,
    pub num_local_experts: Dim,
    pub top_k: u32,
    /// Output precision, and the activation's element type before any
    /// quantization. Not the tensor-core precision unless `activation_format`
    /// says the activations stay in it.
    pub input_dtype: DType,
    /// Packed expert weight format. It is the tensor-core precision when the
    /// activations are quantized to it (every backend but the weight-only one),
    /// so both GEMM operands reach the tensor cores in this format.
    #[compute_dtype]
    pub weight_format: DType,
    /// The precision the activations reach the tensor cores in when they are
    /// *not* quantized to `weight_format`: `bf16` (= `input_dtype`) for the
    /// weight-only MXFP4/BF16 backend, whose GEMMs run BF16 MMA over cast
    /// weights. It then is the compute dtype the launcher gates backends on and
    /// the analyzer takes its peak from. Unset (the default, and absent from
    /// the serialized config, so existing identities are unchanged): the
    /// activations are quantized to `weight_format`. Not a profiler arg: the
    /// backend string already keys rows of the two activation paths apart.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[compute_dtype_override]
    pub activation_format: Option<DType>,
    pub group_size: u32,
    pub routing_method: String,
    pub n_group: u32,
    pub topk_group: u32,
    pub routed_scaling_numerator: u32,
    pub routed_scaling_denominator: u32,
    /// Where the routed demand for a profiled shape comes from.
    pub expert_demand: ExpertDemand,
    /// Position in the active-count-ranked EP workload list. This chooses a
    /// representative local histogram without adding physical rank identity to
    /// the Python profiler key.
    pub folded_rank_position: u32,
    /// Extra `num_tokens` grid points on top of the shared sweep, chosen by the
    /// arch: the row counts the deployment actually executes between the shared
    /// grid's points (e.g. the CUDA-graph capture sizes a step is padded to), so
    /// they are measured rather than interpolated. Pricing is unchanged; only
    /// the grid grows. Empty (the default, and absent from the serialized
    /// config, so existing identities are unchanged) keeps the shared grid.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub extra_token_points: Vec<u32>,
    /// GEMM1's gated activation, as the profiler's `gated_activation` arg
    /// spells it: `situ:beta=<b>,linear_beta=<lb>` for SiTU-GLU, with
    /// the model's `activation_situ_beta` / `activation_situ_linear_beta`.
    /// Unset (the default, and absent from the serialized config and from the
    /// profiler key, so existing identities and rows are unchanged) is SwiGLU.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gated_activation: Option<String>,
}

#[derive(Clone, SweepCoords, serde::Serialize, serde::Deserialize)]
pub struct Nvfp4FusedMoeKernelInput {
    pub num_tokens: u32,
}

/// Whether these backends compute the top-k from router logits inside the call, or are given expert ids. A call that selects by itself
/// sends every row it gets to experts, a CUDA graph's padding rows too; one that is given ids skips the rows with id -1, which vLLM's
/// routers write for padding (0.36.0 `fused_moe/runner/moe_runner.py` 649-677, `experts/trtllm_nvfp4_moe.py`). None: some do, some do not.
pub fn selects_experts_itself(backends: &[&str]) -> Option<bool> {
    let given_ids = |backend: &&str| match *backend {
        "flashinfer_trtllm_routed_sm100" | "flashinfer_trtllm_routed_sm100_fork" | "flashinfer_trtllm_sm100_mxfp4" | "flashinfer_cutlass_sm120_mxfp4" | "cutedsl_routed_fused_fc1_fc2_sm100" => true,
        "flashinfer_trtllm_sm100" | "flashinfer_trtllm_sm100_sglang" | "flashinfer_trtllm_sm100_deferred_finalize" | "flashinfer_trtllm_fp8_block_sm100" | "flashinfer_trtllm_sm100_mxfp4_bf16" => false,
        other => panic!("nvfp4_fused_moe backend {other}: say here whether it selects the experts itself"),
    };
    let count = backends.iter().filter(|backend| given_ids(backend)).count();
    if count == 0 { Some(true) } else if count == backends.len() { Some(false) } else { None }
}

pub struct Nvfp4FusedMoeSpec;

impl KernelSpec for Nvfp4FusedMoeSpec {
    type Config = Nvfp4FusedMoeKernelConfig;
    type Input = Nvfp4FusedMoeKernelInput;

    const KIND: KernelKind = "nvfp4_fused_moe";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::ByInput(Self::off_grid);

    fn sweep_grid(config: &Self::Config) -> SweepGrid {
        SweepGrid::new(vec![Axis::chain([
            config.expert_demand.token_axis(Axis::chain([
                Axis::values([1, 4, 8, 16, 32, 48]),
                Axis::token_axis(),
            ])),
            Axis::values(config.extra_token_points.iter().copied()),
            tile_switches(config),
        ])])
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache1DLinear
    }

    /// The corpus arm names a payload on disk, and `enumerate` has no way to
    /// report that it moved.
    fn validate_config(config: &Self::Config) -> anyhow::Result<()> {
        if let Some(activation) = config.gated_activation.as_deref() {
            // SwiGLU is the unset default: spelling it out would key the same
            // call two ways.
            anyhow::ensure!(
                activation.starts_with("situ:beta="),
                "gated_activation {activation:?}: leave it unset for SwiGLU; only \
                 `situ:beta=<b>,linear_beta=<lb>` is set explicitly"
            );
        }
        if let Some(activation) = config.activation_format {
            anyhow::ensure!(
                activation == config.input_dtype,
                "activation_format {} must equal input_dtype {}: unquantized activations \
                 reach the tensor cores in their own precision",
                activation.as_str(),
                config.input_dtype.as_str()
            );
        }
        config.expert_demand.prepare().map(|_| ())
    }

    /// One launch of an MXFP4 backend holds at most [`mxfp4_tokens_per_call`], one
    /// of the other TRT-LLM and the SM120 backends at most [`routed_rows_per_call`].
    fn backend_runs(config: &Self::Config, backend: &'static str, spec: &ArgsPayload) -> bool {
        let num_tokens = spec.uint("num_tokens");
        if let Some(most) = rows_per_expert(backend) {
            let local = config.num_local_experts.get() as usize;
            return spec.uints("per_expert_batches").iter().take(local).all(|&rows| rows <= most);
        }
        match mxfp4_tokens_per_call(config, backend) {
            Some(most) => num_tokens <= u64::from(most),
            None => routed_rows_per_call(backend, config.weight_format)
                .is_none_or(|most| num_tokens * u64::from(config.top_k) <= most),
        }
    }

    fn backend_limit(config: &Self::Config, backend: &'static str) -> Option<String> {
        let experts = rows_per_expert(backend).map(|most| format!("{most} rows per expert"));
        let tokens = || mxfp4_tokens_per_call(config, backend).map(|most| format!("{most} tokens per call"));
        experts.or_else(tokens).or_else(|| routed_rows_per_call(backend, config.weight_format).map(|most| format!("{most} rows (tokens x top_k) per call")))
    }

    fn enumerate(
        config: &Self::Config,
        grid: &SweepGrid,
        backend: &'static str,
    ) -> Vec<ArgsPayload> {
        // Drawn for the whole axis at once: the draws run in parallel and are
        // shared with every other kernel folding the same demand source. The
        // arch builder has already proven the source readable, so a failure here
        // is a corpus that changed underneath a built config.
        let token_counts = grid.expand_1d(|num_tokens| num_tokens as u32);
        let mut batches = config
            .expert_demand
            .per_expert_batches(
                config.top_k,
                &token_counts,
                config.num_experts.get() as usize,
                config.num_local_experts.get() as usize,
                config.folded_rank_position,
            )
            .expect("validate_config proved this source readable")
            .into_iter();

        grid.expand_1d(|num_tokens| {
            let per_expert_batches = batches.next().expect("one histogram per grid point");

            let payload = ArgsPayload::new()
                .with("backend", backend)
                .with("num_tokens", num_tokens as u32)
                .with("hidden_size", config.hidden_size.get())
                .with("intermediate_size", config.intermediate_size.get())
                .with("num_experts", config.num_experts.get())
                .with("num_local_experts", config.num_local_experts.get())
                .with("top_k", config.top_k)
                .with("input_dtype", config.input_dtype.as_str())
                .with("weight_format", config.weight_format.as_str())
                .with("group_size", config.group_size)
                .with("routing_method", config.routing_method.as_str())
                .with("n_group", config.n_group)
                .with("topk_group", config.topk_group)
                .with("routed_scaling_numerator", config.routed_scaling_numerator)
                .with(
                    "routed_scaling_denominator",
                    config.routed_scaling_denominator,
                )
                .with("per_expert_batches", per_expert_batches);
            match config.gated_activation.as_deref() {
                Some(activation) => payload.with("gated_activation", activation),
                None => payload,
            }
        })
    }
}

/// The token counts at which a call SGLang did not tune takes the next wider GEMM tile. FlashInfer's default goes by the rows per
/// local expert; passing 192 of them makes the call 27% slower (B200, 512 experts, top-16: 608 us at 6144 tokens, 775 at 6145).
fn tile_switches(config: &Nvfp4FusedMoeKernelConfig) -> Vec<f64> {
    if !config.backends.contains(&"flashinfer_trtllm_sm100_sglang") {
        return Vec::new();
    }
    Axis::values([64, 128, 192, 256].map(|rows| rows * config.num_local_experts.get() / config.top_k + 1))
}

/// Most tokens vLLM passes an MXFP4 backend in one call; it runs a longer step as
/// several (`TrtLlmMxfp4ExpertsModular._max_supported_tokens`): 300,000, or fewer
/// where the tile rows of every expert, 8 routed tokens to a row at worst, would
/// pass CUDA's 65,535-row launch grid. `None` for the other backends.
fn mxfp4_tokens_per_call(config: &Nvfp4FusedMoeKernelConfig, backend: &str) -> Option<u32> {
    (backend.starts_with("flashinfer_trtllm") && backend.contains("_mxfp4")).then(|| {
        ((65_535 - config.num_experts.get()) * 8 / config.top_k).clamp(1, 300_000)
    })
}

/// Most rows one expert may get in a call of the CuTe kernel: its launch table names an expert's 128-row block
/// in 8 bits, and its router refuses more (`pfused_vendor/p_route.py`). `None` for the other backends.
fn rows_per_expert(backend: &str) -> Option<u64> {
    (backend == "cutedsl_routed_fused_fc1_fc2_sm100").then_some(256 * 128)
}

/// Most routed rows (tokens x top_k) TRT-LLM's batched GEMM runner was seen to take in one call (B200), by weight
/// format; it refuses a longer one with an error. bf16 ran 2,097,152 rows and refused 3,145,728 (524,288 tokens at
/// top-6), FP8 ran 4,194,304 and refused 5,242,880, NVFP4 ran 10,485,760 and refused 16,777,216. Where between them
/// they stop was not located. Halving with each doubling of the weight width fits the 65,535-row launch grid that
/// [`mxfp4_tokens_per_call`] keeps to, but the runner's source is not public.
///
/// The SM120 CUTLASS backend is limited by its workspace (`CutlassMoeFCRunner::getWorkspaceDeviceBufferSizes`): 60.6 GiB for
/// 3,145,728 rows of hidden size 5120. With the call's other tensors at top-3 (1,048,576 tokens) that was a peak of 87.3 GiB on a
/// B200 held to 94.1 GiB of PyTorch memory. An RTX PRO 6000 (96 GB) is expected to hold it, and not twice as many rows; the point
/// at the limit has not run there yet. `None` for the rest.
pub(super) fn routed_rows_per_call(backend: &str, weights: DType) -> Option<u64> {
    if backend == "flashinfer_cutlass_sm120_mxfp4" {
        return Some(3_145_728);
    }
    if !backend.starts_with("flashinfer_trtllm") {
        return None;
    }
    Some(match weights {
        DType::Bf16 => 2_097_152,
        DType::Fp8E4m3 => 4_194_304,
        _ => 10_485_760,
    })
}

impl Nvfp4FusedMoeSpec {
    fn off_grid(
        config: &<Self as KernelSpec>::Config,
        _grid: &SweepGrid,
        input: &<Self as KernelSpec>::Input,
        backend: &'static str,
    ) -> OffGrid<<Self as KernelSpec>::Input> {
        match mxfp4_tokens_per_call(config, backend) {
            Some(most) if input.num_tokens > most => {
                let rest = input.num_tokens % most;
                let mut launches = vec![Nvfp4FusedMoeKernelInput { num_tokens: most }; (input.num_tokens / most) as usize];
                launches.extend((rest > 0).then_some(Nvfp4FusedMoeKernelInput { num_tokens: rest }));
                OffGrid::Launches(launches)
            }
            _ => OffGrid::Trend,
        }
    }
}

register_kernel!(Nvfp4FusedMoeKernel, Nvfp4FusedMoeSpec);

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    fn config() -> Nvfp4FusedMoeKernelConfig {
        Nvfp4FusedMoeKernelConfig {
            backends: vec!["flashinfer_trtllm_sm100"],
            gpu_name: "NVIDIA B200".to_string(),
            hidden_size: 6144.into(),
            intermediate_size: 2048.into(),
            num_experts: 8.into(),
            num_local_experts: 4.into(),
            top_k: 2,
            input_dtype: DType::Bf16,
            weight_format: DType::Nvfp4E2m1,
            activation_format: None,
            group_size: 16,
            routing_method: "minimax2".to_string(),
            n_group: 1,
            topk_group: 1,
            routed_scaling_numerator: 5,
            routed_scaling_denominator: 2,
            expert_demand: ExpertDemand::Popularity {
                layerwise_global_ppm: vec![
                    vec![
                        250_000, 200_000, 150_000, 100_000, 100_000, 80_000, 70_000, 50_000,
                    ],
                    vec![
                        220_000, 200_000, 160_000, 120_000, 100_000, 80_000, 70_000, 50_000,
                    ],
                ],
            },
            folded_rank_position: 0,
            extra_token_points: Vec::new(),
            gated_activation: None,
        }
    }

    #[test]
    fn the_backend_says_who_selects_the_experts() {
        assert_eq!(selects_experts_itself(&["flashinfer_trtllm_sm100", "flashinfer_trtllm_sm100_sglang"]), Some(true));
        assert_eq!(selects_experts_itself(&["cutedsl_routed_fused_fc1_fc2_sm100", "flashinfer_trtllm_routed_sm100"]), Some(false));
        assert_eq!(selects_experts_itself(&["flashinfer_trtllm_sm100", "flashinfer_trtllm_routed_sm100"]), None);
    }

    #[test]
    fn a_launch_past_the_runners_routed_rows_is_not_profiled() {
        let runs = |backend, top_k, num_tokens: u64| {
            let weight_format = if backend == "flashinfer_trtllm_fp8_block_sm100" { DType::Fp8E4m3 } else { DType::Nvfp4E2m1 };
            let config = Nvfp4FusedMoeKernelConfig { top_k, weight_format, ..config() };
            let spec = ArgsPayload::new().with("num_tokens", num_tokens);
            Nvfp4FusedMoeSpec::backend_runs(&config, backend, &spec)
        };
        let fp8 = "flashinfer_trtllm_fp8_block_sm100";
        assert!(runs(fp8, 8, 524_288) && !runs(fp8, 8, 1_048_576) && !runs(fp8, 10, 524_288));
        let nvfp4 = "flashinfer_trtllm_routed_sm100";
        let sm120 = "flashinfer_cutlass_sm120_mxfp4";
        assert!(runs(sm120, 6, 524_288) && !runs(sm120, 6, 1_048_576) && runs(sm120, 3, 1_048_576));
        assert!(runs(nvfp4, 10, 1_048_576) && runs(nvfp4, 16, 524_288) && !runs(nvfp4, 16, 1_048_576));
        let cute = |largest: u64| {
            let spec = ArgsPayload::new().with("num_tokens", 131_072u64).with("per_expert_batches", vec![1, largest]);
            Nvfp4FusedMoeSpec::backend_runs(&config(), "cutedsl_routed_fused_fc1_fc2_sm100", &spec)
        };
        assert!(cute(32_768) && !cute(32_769));
        let limit = Nvfp4FusedMoeSpec::backend_limit(&config(), "cutedsl_routed_fused_fc1_fc2_sm100");
        assert_eq!(limit.as_deref(), Some("32768 rows per expert"));
        // On the rows the demand gives the hottest expert, not on the token count.
        let drawn = |backend, num_tokens: u32| {
            let grid = SweepGrid::new(vec![vec![f64::from(num_tokens)]]);
            let specs = Nvfp4FusedMoeSpec::enumerate(&config(), &grid, backend);
            Nvfp4FusedMoeSpec::backend_runs(&config(), backend, &specs[0])
        };
        assert!(drawn("cutedsl_routed_fused_fc1_fc2_sm100", 4_096) && !drawn("cutedsl_routed_fused_fc1_fc2_sm100", 262_144));
        assert!(drawn("flashinfer_trtllm_routed_sm100", 262_144));
    }

    #[test]
    fn the_grid_holds_both_sides_of_a_default_tile_switch() {
        let mut sglang = config();
        sglang.backends = vec!["flashinfer_trtllm_sm100_sglang"];
        (sglang.num_experts, sglang.num_local_experts, sglang.top_k) = (512.into(), 512.into(), 16);
        let grid = Nvfp4FusedMoeSpec::sweep_grid(&sglang);
        for tokens in [2048.0, 2049.0, 4096.0, 4097.0, 6144.0, 6145.0, 8192.0, 8193.0] {
            assert!(grid.axes()[0].contains(&tokens), "{tokens}");
        }
        sglang.backends = vec!["flashinfer_trtllm_sm100"];
        assert!(!Nvfp4FusedMoeSpec::sweep_grid(&sglang).axes()[0].contains(&6145.0));
    }

    #[test]
    fn extra_token_points_extend_the_grid_and_empty_keeps_the_identity() {
        let shared = Nvfp4FusedMoeSpec::sweep_grid(&config());
        let mut extended_config = config();
        extended_config.extra_token_points = vec![80, 96, 128, 4096];
        let extended = Nvfp4FusedMoeSpec::sweep_grid(&extended_config);
        let points = |grid: &SweepGrid| grid.axes()[0].clone();
        let shared_points = points(&shared);
        let extended_points = points(&extended);
        // Shared points first and untouched; only the missing ones are appended.
        assert_eq!(&extended_points[..shared_points.len()], &shared_points[..]);
        assert_eq!(&extended_points[shared_points.len()..], &[80.0, 96.0]);
        // Unset, the field leaves the serialized config (and so every existing
        // identity) exactly as before.
        let serialized = serde_json::to_value(config()).unwrap();
        assert!(serialized.get("extra_token_points").is_none());
        let with_points = serde_json::to_value(&extended_config).unwrap();
        assert_eq!(with_points["extra_token_points"], serde_json::json!([80, 96, 128, 4096]));
        let parsed: Nvfp4FusedMoeKernelConfig = serde_json::from_value(serialized).unwrap();
        assert!(parsed.extra_token_points.is_empty());
    }

    #[test]
    fn enumerate_matches_whole_operation_schema_without_rank_identity() {
        let payloads = Nvfp4FusedMoeSpec::enumerate(
            &config(),
            &SweepGrid::new(vec![Axis::values([16])]),
            "flashinfer_trtllm_sm100",
        );
        let fields = payloads[0].fields();
        let batches = fields["per_expert_batches"].as_array().unwrap();

        assert_eq!(fields.len(), 16);
        assert_eq!(fields.get("num_tokens"), Some(&Value::from(16_u32)));
        assert_eq!(batches.len(), 8);
        assert_eq!(
            batches
                .iter()
                .map(|value| value.as_u64().unwrap())
                .sum::<u64>(),
            32
        );
        assert!(!fields.contains_key("folded_rank_position"));
        assert!(!fields.contains_key("ep_rank"));
        assert!(!fields.contains_key("local_expert_offset"));
        assert!(!fields.contains_key("launch_role"));
    }

    /// Four EP ranks on the FP8 block-scale backend.
    fn glm53_flash_ep4_fp8() -> Nvfp4FusedMoeKernelConfig {
        Nvfp4FusedMoeKernelConfig {
            backends: vec!["flashinfer_trtllm_fp8_block_sm100"],
            gpu_name: "NVIDIA B200".to_string(),
            hidden_size: 4096.into(),
            intermediate_size: 2048.into(),
            num_experts: 288.into(),
            num_local_experts: 72.into(),
            top_k: 8,
            input_dtype: DType::Bf16,
            weight_format: DType::Fp8E4m3,
            activation_format: None,
            group_size: 128,
            routing_method: "deepseek_v3".to_string(),
            n_group: 1,
            topk_group: 1,
            routed_scaling_numerator: 5,
            routed_scaling_denominator: 2,
            expert_demand: ExpertDemand::popularity(
                &crate::routing::RoutingDistribution::uniform(288),
                1,
            ),
            folded_rank_position: 0,
            extra_token_points: Vec::new(),
            gated_activation: None,
        }
    }

    /// The FP8 backend reuses the NVFP4 args schema; a dropped or renamed
    /// field would key a different profile row than the Python runner reads.
    #[test]
    fn fp8_block_backend_forwards_exactly_the_python_args() {
        let config = glm53_flash_ep4_fp8();
        let grid = SweepGrid::new(vec![Axis::values([1, 100, 3000])]);
        let payloads =
            Nvfp4FusedMoeSpec::enumerate(&config, &grid, "flashinfer_trtllm_fp8_block_sm100");
        assert_eq!(payloads.len(), 3);
        for (payload, tokens) in payloads.iter().zip([1_u64, 100, 3000]) {
            let fields = payload.fields();
            let mut names: Vec<&str> = fields.keys().map(String::as_str).collect();
            names.sort_unstable();
            assert_eq!(
                names,
                [
                    "backend",
                    "group_size",
                    "hidden_size",
                    "input_dtype",
                    "intermediate_size",
                    "n_group",
                    "num_experts",
                    "num_local_experts",
                    "num_tokens",
                    "per_expert_batches",
                    "routed_scaling_denominator",
                    "routed_scaling_numerator",
                    "routing_method",
                    "top_k",
                    "topk_group",
                    "weight_format",
                ]
            );
            let expect = [
                ("backend", Value::from("flashinfer_trtllm_fp8_block_sm100")),
                ("num_tokens", Value::from(tokens)),
                ("hidden_size", Value::from(4096)),
                ("intermediate_size", Value::from(2048)),
                ("num_experts", Value::from(288)),
                ("num_local_experts", Value::from(72)),
                ("top_k", Value::from(8)),
                ("input_dtype", Value::from("bf16")),
                ("weight_format", Value::from("fp8_e4m3")),
                ("group_size", Value::from(128)),
                ("routing_method", Value::from("deepseek_v3")),
                ("n_group", Value::from(1)),
                ("topk_group", Value::from(1)),
                ("routed_scaling_numerator", Value::from(5)),
                ("routed_scaling_denominator", Value::from(2)),
            ];
            for (name, value) in expect {
                assert_eq!(fields[name], value, "{name} at T={tokens}");
            }
            let batches: Vec<u64> = fields["per_expert_batches"]
                .as_array()
                .unwrap()
                .iter()
                .map(|value| value.as_u64().unwrap())
                .collect();
            assert_eq!(batches.len(), 288, "global width at T={tokens}");
            assert_eq!(
                batches.iter().sum::<u64>(),
                tokens * 8,
                "assignments at T={tokens}"
            );
            assert!(
                batches.iter().all(|&rows| rows <= tokens),
                "top-k is distinct"
            );
        }
    }

    /// Fidelity helper, not a check: prints the exact payloads `enumerate`
    /// sends the profiler, so ground truth is measured on the histograms the
    /// cache was built from rather than on a Python re-sampling of them.
    ///
    /// `NVFP4_MOE_DUMP_CONFIG` names a `Nvfp4FusedMoeKernelConfig` JSON file,
    /// `NVFP4_MOE_DUMP_TOKENS` a comma list of token counts. Each payload is
    /// printed on one line after the `PAYLOAD ` marker. Used by
    /// `tools/cache-fidelity-analyzer/nvfp4_fused_moe_fidelity.py`.
    #[test]
    #[ignore = "fidelity payload dump; driven by nvfp4_fused_moe_fidelity.py"]
    fn dump_enumerate_payloads() {
        let (Ok(path), Ok(tokens)) = (
            std::env::var("NVFP4_MOE_DUMP_CONFIG"),
            std::env::var("NVFP4_MOE_DUMP_TOKENS"),
        ) else {
            return;
        };
        let config: Nvfp4FusedMoeKernelConfig =
            serde_json::from_slice(&std::fs::read(&path).expect("dump config readable"))
                .expect("dump config parses");
        Nvfp4FusedMoeSpec::validate_config(&config).expect("dump config valid");
        let tokens: Vec<f64> = tokens
            .split(',')
            .map(|t| t.trim().parse().expect("token count"))
            .collect();
        let grid = SweepGrid::new(vec![tokens]);
        for backend in &config.backends {
            for payload in Nvfp4FusedMoeSpec::enumerate(&config, &grid, backend) {
                println!(
                    "PAYLOAD {}",
                    serde_json::to_string(payload.fields()).unwrap()
                );
            }
        }
    }

    #[test]
    fn weight_format_is_the_compute_dtype_and_keeps_its_wire_literal() {
        // Both GEMM operands run as NVFP4; input_dtype is only the activation
        // before the in-kernel quantization. The launcher gate and the public
        // precision label both read this tag.
        let cfg = config();
        assert_eq!(cfg.compute_dtype(), Some(DType::Nvfp4E2m1));
        assert_eq!(
            Nvfp4FusedMoeKernelConfig::COMPUTE_DTYPE_FIELD,
            Some("weight_format")
        );
        // Unchanged wire form: profile.db rows and config identities hash it.
        let described = cfg.describe_config();
        assert_eq!(described["weight_format"], Value::from("nvfp4_e2m1"));
        assert_eq!(described["input_dtype"], Value::from("bf16"));
        // An unset override leaves no trace, so pre-existing kernel-config
        // records keep their identity.
        assert!(described.get("activation_format").is_none());
        assert!(cfg.identity().get("activation_format").is_none());
        let payloads = Nvfp4FusedMoeSpec::enumerate(
            &cfg,
            &SweepGrid::new(vec![Axis::values([16])]),
            "flashinfer_trtllm_sm100",
        );
        assert_eq!(
            payloads[0].fields()["weight_format"],
            Value::from("nvfp4_e2m1")
        );
    }

    #[test]
    fn a_corpus_that_moved_is_reported_rather_than_panicking_the_query() {
        // `kernel-query` deserializes a config nothing built, so the file it
        // names may be gone. `enumerate` cannot say so; this is where it is said.
        let mut moved = config();
        moved.expert_demand = crate::expert_demand::ExpertDemand::Corpus(
            crate::token_corpus::TokenCorpusConfig {
                schema_version: 1,
                data_file: "/nonexistent/routes.u16".into(),
                num_tokens: 128,
                num_layers: 4,
                num_experts: 64,
                top_k: 8,
                checksum_fnv1a64: 0,
                group_size: 8,
                layer_start: 0,
                layer_end: 4,
                seed: 0,
                sampling_candidates: 16,
            },
        );

        let error = Nvfp4FusedMoeSpec::validate_config(&moved).expect_err("a moved corpus");
        assert!(format!("{error:#}").contains("token corpus data"));
    }

    #[test]
    fn ranked_positions_select_distinct_local_histograms_without_rank_args() {
        let grid = SweepGrid::new(vec![Axis::values([16])]);
        let first = Nvfp4FusedMoeSpec::enumerate(&config(), &grid, "flashinfer_trtllm_sm100");
        let mut second_config = config();
        second_config.folded_rank_position = 1;
        let second = Nvfp4FusedMoeSpec::enumerate(&second_config, &grid, "flashinfer_trtllm_sm100");

        assert_ne!(
            first[0].fields()["per_expert_batches"],
            second[0].fields()["per_expert_batches"]
        );
    }

    /// Four EP ranks (384 experts, 96 local, top-6) on the MXFP4 backend.
    fn dsv41_flash_ep4_mxfp4(expert_demand: ExpertDemand) -> Nvfp4FusedMoeKernelConfig {
        Nvfp4FusedMoeKernelConfig {
            backends: vec!["flashinfer_trtllm_sm100_mxfp4"],
            gpu_name: "NVIDIA B200".to_string(),
            hidden_size: 5120.into(),
            intermediate_size: 2304.into(),
            num_experts: 384.into(),
            num_local_experts: 96.into(),
            top_k: 6,
            input_dtype: DType::Bf16,
            weight_format: DType::Mxfp4E2m1,
            activation_format: None,
            group_size: 32,
            routing_method: "precomputed_dsv4".to_string(),
            n_group: 1,
            topk_group: 1,
            routed_scaling_numerator: 1,
            routed_scaling_denominator: 1,
            expert_demand,
            folded_rank_position: 0,
            extra_token_points: Vec::new(),
            gated_activation: None,
        }
    }

    /// The MXFP4 runner rejects any other recipe value (group 32, 1/1 scale,
    /// no grouping) and reads `per_expert_batches[..96]` as the rank it times.
    /// A drifted field keys a row the runner refuses; a histogram whose leading
    /// slice is not the busiest rank would price EP decode on an idle rank,
    /// which at T=48 is the 164 us vs 111 us gap the Python backend measured.
    #[test]
    fn mxfp4_backend_forwards_the_dsv41_recipe_with_the_critical_rank_leading() {
        // Skewed marginal: expert e gets weight 385 - e, so the first physical
        // rank is busiest before folding and every rank stays active at T=2048.
        let ppm: Vec<u32> = {
            let weights: Vec<u64> = (0..384).map(|e| 385 - e).collect();
            let total: u64 = weights.iter().sum();
            let mut ppm: Vec<u32> = weights
                .iter()
                .map(|w| (w * 1_000_000 / total) as u32)
                .collect();
            ppm[0] += 1_000_000 - ppm.iter().sum::<u32>();
            ppm
        };
        let config = dsv41_flash_ep4_mxfp4(ExpertDemand::Popularity {
            layerwise_global_ppm: vec![ppm; 2],
        });
        let grid = SweepGrid::new(vec![Axis::values([48, 2048])]);
        let payloads =
            Nvfp4FusedMoeSpec::enumerate(&config, &grid, "flashinfer_trtllm_sm100_mxfp4");
        assert_eq!(payloads.len(), 2);
        for (payload, tokens) in payloads.iter().zip([48_u64, 2048]) {
            let fields = payload.fields();
            assert_eq!(fields.len(), 16, "Python Args fields plus backend");
            let expect = [
                ("backend", Value::from("flashinfer_trtllm_sm100_mxfp4")),
                ("num_tokens", Value::from(tokens)),
                ("hidden_size", Value::from(5120)),
                ("intermediate_size", Value::from(2304)),
                ("num_experts", Value::from(384)),
                ("num_local_experts", Value::from(96)),
                ("top_k", Value::from(6)),
                ("input_dtype", Value::from("bf16")),
                ("weight_format", Value::from("mxfp4_e2m1")),
                ("group_size", Value::from(32)),
                ("routing_method", Value::from("precomputed_dsv4")),
                ("n_group", Value::from(1)),
                ("topk_group", Value::from(1)),
                ("routed_scaling_numerator", Value::from(1)),
                ("routed_scaling_denominator", Value::from(1)),
            ];
            for (name, value) in expect {
                assert_eq!(fields[name], value, "{name} at T={tokens}");
            }
            let batches: Vec<u64> = fields["per_expert_batches"]
                .as_array()
                .unwrap()
                .iter()
                .map(|value| value.as_u64().unwrap())
                .collect();
            assert_eq!(batches.len(), 384, "global width at T={tokens}");
            assert_eq!(
                batches.iter().sum::<u64>(),
                tokens * 6,
                "assignments at T={tokens}"
            );
            assert!(
                batches.iter().all(|&rows| rows <= tokens),
                "top-k is distinct"
            );
            let rank_key = |rank: &[u64]| {
                (
                    rank.iter().filter(|&&rows| rows > 0).count(),
                    rank.iter().sum::<u64>(),
                )
            };
            let leading = rank_key(&batches[..96]);
            for rank in batches.chunks_exact(96).skip(1) {
                assert!(
                    leading >= rank_key(rank),
                    "critical rank leads at T={tokens}"
                );
            }
        }
    }

    /// A weight-only MXFP4 config: 256 experts, 64 local (EP4), top-8,
    /// ungrouped DeepSeek-V3 routing.
    fn mxfp4_bf16_ep4() -> Nvfp4FusedMoeKernelConfig {
        Nvfp4FusedMoeKernelConfig {
            backends: vec!["flashinfer_trtllm_sm100_mxfp4_bf16"],
            gpu_name: "NVIDIA B200".to_string(),
            hidden_size: 4096.into(),
            intermediate_size: 2048.into(),
            num_experts: 256.into(),
            num_local_experts: 64.into(),
            top_k: 8,
            input_dtype: DType::Bf16,
            weight_format: DType::Mxfp4E2m1,
            activation_format: Some(DType::Bf16),
            group_size: 32,
            routing_method: "deepseek_v3".to_string(),
            n_group: 1,
            topk_group: 1,
            routed_scaling_numerator: 1,
            routed_scaling_denominator: 1,
            expert_demand: ExpertDemand::popularity(
                &crate::routing::RoutingDistribution::uniform(256),
                1,
            ),
            folded_rank_position: 0,
            extra_token_points: Vec::new(),
            gated_activation: None,
        }
    }

    /// The weight-only backend runs BF16 MMA: a compute dtype read off
    /// `weight_format` would gate it out of the launcher (it declares bf16)
    /// and give the analyzer the FP4 peak, 4x the BF16 one.
    #[test]
    fn activation_format_is_the_compute_dtype_of_the_weight_only_backend() {
        let config = mxfp4_bf16_ep4();
        assert_eq!(config.compute_dtype(), Some(DType::Bf16));
        assert_eq!(
            Nvfp4FusedMoeKernelConfig::COMPUTE_DTYPE_OVERRIDE_FIELD,
            Some("activation_format")
        );
        assert_eq!(
            config.describe_config()["activation_format"],
            Value::from("bf16")
        );
        let mut quantized = config.clone();
        quantized.activation_format = None;
        assert_eq!(quantized.compute_dtype(), Some(DType::Mxfp4E2m1));
    }

    /// The override is Rust-side identity, not a profiler arg: a payload that
    /// carried it would key a row the Python schema cannot store.
    #[test]
    fn mxfp4_bf16_backend_forwards_exactly_the_python_args() {
        let config = mxfp4_bf16_ep4();
        Nvfp4FusedMoeSpec::validate_config(&config).expect("valid config");
        let grid = SweepGrid::new(vec![Axis::values([1, 512])]);
        let payloads =
            Nvfp4FusedMoeSpec::enumerate(&config, &grid, "flashinfer_trtllm_sm100_mxfp4_bf16");
        for (payload, tokens) in payloads.iter().zip([1_u64, 512]) {
            let fields = payload.fields();
            assert_eq!(fields.len(), 16, "Python Args fields plus backend");
            assert!(!fields.contains_key("activation_format"));
            assert_eq!(fields["weight_format"], Value::from("mxfp4_e2m1"));
            assert_eq!(fields["input_dtype"], Value::from("bf16"));
            assert_eq!(fields["routing_method"], Value::from("deepseek_v3"));
            let batches = fields["per_expert_batches"].as_array().unwrap();
            assert_eq!(batches.len(), 256);
            assert_eq!(
                batches.iter().map(|v| v.as_u64().unwrap()).sum::<u64>(),
                tokens * 8
            );
        }
    }

    #[test]
    fn an_activation_format_other_than_the_input_dtype_is_rejected() {
        // Unquantized activations reach the MMA in their own precision, so a
        // differing value describes no call.
        let mut config = mxfp4_bf16_ep4();
        config.activation_format = Some(DType::Fp8E4m3);
        let error = Nvfp4FusedMoeSpec::validate_config(&config).expect_err("mismatch");
        assert!(format!("{error:#}").contains("must equal input_dtype"));
    }

    #[test]
    fn gated_activation_keys_only_when_set() {
        let grid = SweepGrid::new(vec![Axis::values([16])]);
        let unset = Nvfp4FusedMoeSpec::enumerate(&config(), &grid, "flashinfer_trtllm_sm100");
        assert!(!unset[0].fields().contains_key("gated_activation"));
        assert!(serde_json::to_value(config()).unwrap().get("gated_activation").is_none());

        let mut situ = config();
        situ.gated_activation = Some("situ:beta=4,linear_beta=25".to_string());
        assert!(Nvfp4FusedMoeSpec::validate_config(&situ).is_ok());
        let set = Nvfp4FusedMoeSpec::enumerate(&situ, &grid, "flashinfer_trtllm_sm100");
        assert_eq!(
            set[0].fields()["gated_activation"],
            Value::from("situ:beta=4,linear_beta=25")
        );

        situ.gated_activation = Some("swiglu".to_string());
        assert!(Nvfp4FusedMoeSpec::validate_config(&situ).is_err());
    }

    /// vLLM runs a step past an MXFP4 backend's row limit as several calls;
    /// pricing it as one launch would read a shape the kernel refuses.
    #[test]
    fn a_step_past_the_mxfp4_row_limit_is_several_launches() {
        let mut config = config();
        config.num_experts = 256.into();
        config.top_k = 8;
        let input = Nvfp4FusedMoeKernelInput { num_tokens: 140_000 };
        let OffGrid::Launches(launches) =
            Nvfp4FusedMoeSpec::off_grid(&config, &Nvfp4FusedMoeSpec::sweep_grid(&config), &input, "flashinfer_trtllm_sm100_mxfp4_bf16")
        else {
            panic!("one launch cannot hold 140,000 tokens");
        };
        let tokens: Vec<u32> = launches.iter().map(|launch| launch.num_tokens).collect();
        assert_eq!(tokens, [65_279, 65_279, 9_442]);
        assert!(matches!(
            Nvfp4FusedMoeSpec::off_grid(&config, &Nvfp4FusedMoeSpec::sweep_grid(&config), &input, "flashinfer_trtllm_sm100"),
            OffGrid::Trend
        ));
    }
}
