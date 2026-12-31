//! One execution of a dense decoder's forward, compiled whole into one program per padded shape: embedding, layers, tensor-parallel
//! collectives, lm_head and sampling. Price nothing of that beside it (`profiling/kernels/compiled_decoder_graph.py`).
//!
//! The kind answers for the programs the deployment compiled and for nothing between or past them. Which program a step runs is the
//! engine's rule, not the kernel's: the caller passes the padded bucket.

use crate::bridge::{de_backends, ArgsPayload, KernelKind};
use crate::cache::interp::LeafMetrics;
use crate::cache::CacheKind;
use crate::kernels::engine::{register_kernel, Basis, KernelSpec, PastGrid};
use crate::sweep::{Axis, SweepGrid};
use crate::{Coords, DType, KernelConfig, SweepCoords};

/// `prefill`: one whole prompt; its bucket counts tokens. `decode`: one token per request; its bucket counts requests.
#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum GraphPhase {
    Prefill,
    Decode,
}

impl GraphPhase {
    fn as_str(self) -> &'static str {
        match self {
            GraphPhase::Prefill => "prefill",
            GraphPhase::Decode => "decode",
        }
    }
}

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct CompiledDecoderGraphKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    pub phase: GraphPhase,
    /// The compiled buckets of this phase, smallest first.
    pub buckets: Vec<u32>,
    pub max_model_len: u32,
    pub max_num_seqs: u32,
    pub kv_blocks: u32,
    pub block_size: u32,
    pub num_layers: u32,
    pub hidden_size: u32,
    pub num_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub intermediate_size: u32,
    pub vocab_size: u32,
    pub tp_size: u32,
    #[compute_dtype]
    pub dtype: DType,
}

#[derive(Clone, SweepCoords, serde::Serialize, serde::Deserialize)]
pub struct CompiledDecoderGraphKernelInput {
    pub bucket: u32,
}

pub struct CompiledDecoderGraphSpec;

impl KernelSpec for CompiledDecoderGraphSpec {
    type Config = CompiledDecoderGraphKernelConfig;
    type Input = CompiledDecoderGraphKernelInput;
    const KIND: KernelKind = "compiled_decoder_graph";
    // Never asked: `price` has no answer off the compiled buckets.
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::Untested);

    fn price(c: &Self::Config, input: &Self::Input, coords: &Coords, point: &mut impl FnMut(&Coords) -> LeafMetrics) -> LeafMetrics {
        if c.buckets.contains(&input.bucket) {
            point(coords)
        } else {
            LeafMetrics::MISS
        }
    }

    fn validate_config(c: &Self::Config) -> anyhow::Result<()> {
        anyhow::ensure!(
            !c.buckets.is_empty() && c.buckets.windows(2).all(|pair| pair[0] < pair[1]) && c.buckets[0] > 0,
            "buckets {:?} are not positive and ascending",
            c.buckets
        );
        anyhow::ensure!(
            c.tp_size > 0 && [c.num_heads, c.num_kv_heads, c.intermediate_size].iter().all(|&width| width > 0 && width % c.tp_size == 0),
            "{} query heads, {} KV heads and an MLP of {} do not split over {} ranks",
            c.num_heads,
            c.num_kv_heads,
            c.intermediate_size,
            c.tp_size
        );
        match c.phase {
            // vllm_neuron/model/llama3/model.py, LlamaForCausalLM.forward: a prefill splits its tokens over the ranks.
            GraphPhase::Prefill => anyhow::ensure!(
                c.buckets.iter().all(|&tokens| tokens > c.tp_size && tokens % c.tp_size == 0 && tokens <= c.max_model_len),
                "prefill buckets {:?} must be multiples of {} ranks, more than one, up to {} tokens",
                c.buckets,
                c.tp_size,
                c.max_model_len
            ),
            GraphPhase::Decode => anyhow::ensure!(
                c.buckets.iter().all(|&requests| requests <= c.max_num_seqs),
                "decode buckets {:?} exceed the {} request slots",
                c.buckets,
                c.max_num_seqs
            ),
        }
        Ok(())
    }

    fn sweep_grid(c: &Self::Config) -> SweepGrid {
        SweepGrid::new(vec![Axis::values(c.buckets.clone())])
    }

    fn cache_kind(_: &'static str) -> CacheKind {
        CacheKind::Cache1DLinear
    }

    fn enumerate(c: &Self::Config, grid: &SweepGrid, backend: &'static str) -> Vec<ArgsPayload> {
        grid.expand_1d(|bucket| {
            ArgsPayload::new()
                .with("backend", backend)
                .with("phase", c.phase.as_str())
                .with("bucket", bucket as u32)
                .with("max_model_len", c.max_model_len)
                .with("max_num_seqs", c.max_num_seqs)
                .with("kv_blocks", c.kv_blocks)
                .with("block_size", c.block_size)
                .with("num_layers", c.num_layers)
                .with("hidden_size", c.hidden_size)
                .with("num_heads", c.num_heads)
                .with("num_kv_heads", c.num_kv_heads)
                .with("head_dim", c.head_dim)
                .with("intermediate_size", c.intermediate_size)
                .with("vocab_size", c.vocab_size)
                .with("tp_size", c.tp_size)
                .with("dtype", c.dtype.as_str())
        })
    }
}

register_kernel!(CompiledDecoderGraphKernel, CompiledDecoderGraphSpec);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cache::interp::CoverageFlags;

    fn config(phase: GraphPhase, buckets: &[u32]) -> CompiledDecoderGraphKernelConfig {
        CompiledDecoderGraphKernelConfig {
            backends: vec!["vllm_neuron"],
            gpu_name: "AWS Trainium2 LNC2".into(),
            phase,
            buckets: buckets.to_vec(),
            max_model_len: 512,
            max_num_seqs: 128,
            kv_blocks: 6782,
            block_size: 32,
            num_layers: 32,
            hidden_size: 4096,
            num_heads: 32,
            num_kv_heads: 8,
            head_dim: 128,
            intermediate_size: 14336,
            vocab_size: 128256,
            tp_size: 4,
            dtype: DType::Bf16,
        }
    }

    /// A shape between two compiled ones, or past them, has no program: interpolating would price a graph that never runs.
    #[test]
    fn only_a_compiled_bucket_has_a_price() {
        let c = config(GraphPhase::Decode, &[8, 32]);
        let price = |bucket| {
            let input = CompiledDecoderGraphKernelInput { bucket };
            CompiledDecoderGraphSpec::price(&c, &input, &input.coords(), &mut |_| LeafMetrics::ZERO).coverage
        };
        assert_eq!([8, 32].map(price), [CoverageFlags::EMPTY; 2]);
        for bucket in [1, 7, 9, 16, 31, 33, 128] {
            assert!(price(bucket).contains(CoverageFlags::NO_COVERAGE), "{bucket}");
        }
    }

    #[test]
    fn a_grid_is_the_compiled_graphs() {
        let c = config(GraphPhase::Prefill, &[256, 512]);
        let rows = CompiledDecoderGraphSpec::enumerate(&c, &CompiledDecoderGraphSpec::sweep_grid(&c), "vllm_neuron");
        assert_eq!(rows.iter().map(|row| row.fields()["bucket"].clone()).collect::<Vec<_>>(), [256, 512]);
        assert_eq!(rows[0].fields()["phase"], "prefill");
        assert_eq!(rows[0].fields()["kv_blocks"], 6782);
    }

    #[test]
    fn graphs_the_engine_cannot_compile_are_refused() {
        let refused = |phase, buckets: &[u32]| CompiledDecoderGraphSpec::validate_config(&config(phase, buckets)).is_err();
        assert!(!refused(GraphPhase::Prefill, &[8, 512]) && !refused(GraphPhase::Decode, &[1, 128]));
        for buckets in [&[][..], &[0, 8], &[512, 256], &[256, 256], &[4], &[258], &[1024]] {
            assert!(refused(GraphPhase::Prefill, buckets), "{buckets:?}");
        }
        assert!(refused(GraphPhase::Decode, &[129]));
        let odd = CompiledDecoderGraphKernelConfig { num_kv_heads: 2, ..config(GraphPhase::Decode, &[1]) };
        assert!(CompiledDecoderGraphSpec::validate_config(&odd).is_err());
    }
}
