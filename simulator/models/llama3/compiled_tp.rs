//! Llama 3 on an engine that compiles its forward: vLLM Neuron 0.29 on Trainium2.
//!
//! One program runs per iteration, and it has everything from the token gather to the sampler inside, the tensor-parallel collectives
//! included; nothing of that is recorded beside it. Which program runs is the engine's rule ([`compiled_batch`]):
//! - prefills and decodes are never in one iteration, and a prefill iteration has one prompt (`vllm_neuron/vllm/core/scheduler.py`,
//!   `NeuronScheduler.schedule`, `max_prefills_per_batch`);
//! - a count runs in the smallest bucket that holds it (`vllm_neuron/utils/bucket_utils.py`, `get_bucket_for_count`).
//!
//! A predicted iteration is a lower bound: it leaves out the host's work around the program. The copy of the inputs to the device and the
//! read of the sampled tokens are recorded without a price, scheduling is not recorded; the first capture has to measure them.

use contract::UnifiedArchInput;
use kernel::kernels::{CompiledDecoderGraphKernelConfig, CompiledDecoderGraphSpec, GraphPhase};
use kernel::bridge::DType;
use kernel::{BackendDefaults, BuildError, PerfApiBridge};
use language::batch::{BatchPredicate, IterationBatch, RowCountSource};
use language::compile::{CompiledProgram, LayerFolding};
use language::dsl::{self, program, Extent};
use model_shared::iterwise::{gqa_kv_cache_layout, single_group, UnisonIterwiseModel};

use crate::config::ModelCfg;

/// The padded tokens or requests of the program an iteration runs.
const BUCKET: RowCountSource = RowCountSource::Named(BUCKET_NAME);
const BUCKET_NAME: &str = "graph_bucket";

fn backend_defaults() -> BackendDefaults {
    BackendDefaults::new().kind::<CompiledDecoderGraphSpec>(&["vllm_neuron"])
}

/// What the engine was started with. Its largest buckets are also its longest context and its request slots.
#[derive(Clone, Debug)]
pub struct CompiledDeployment {
    pub gpu_name: String,
    pub tp_size: u16,
    /// Smallest first; the last is `max_model_len`, or the engine would cut a prompt into segments, which are other programs.
    pub prefill_token_buckets: Vec<u32>,
    /// Smallest first; the last is `max_num_seqs`.
    pub decode_request_buckets: Vec<u32>,
    pub kv_blocks: u32,
    pub block_size: u32,
}

impl CompiledDeployment {
    fn largest(buckets: &[u32]) -> u32 {
        buckets.last().copied().unwrap_or(0)
    }
    pub fn max_model_len(&self) -> u32 {
        Self::largest(&self.prefill_token_buckets)
    }
    pub fn max_num_seqs(&self) -> u32 {
        Self::largest(&self.decode_request_buckets)
    }

    fn graph(&self, model: &ModelCfg, phase: GraphPhase) -> CompiledDecoderGraphKernelConfig {
        let buckets = match phase {
            GraphPhase::Prefill => &self.prefill_token_buckets,
            GraphPhase::Decode => &self.decode_request_buckets,
        };
        CompiledDecoderGraphKernelConfig {
            backends: Vec::new(),
            gpu_name: self.gpu_name.clone(),
            phase,
            buckets: buckets.clone(),
            max_model_len: self.max_model_len(),
            max_num_seqs: self.max_num_seqs(),
            kv_blocks: self.kv_blocks,
            block_size: self.block_size,
            num_layers: model.num_layers,
            hidden_size: model.hidden.get(),
            num_heads: model.num_qo_heads.get(),
            num_kv_heads: model.num_kv_heads.get(),
            head_dim: model.head_dim.get(),
            intermediate_size: model.intermediate.get(),
            vocab_size: model.vocab.get(),
            tp_size: u32::from(self.tp_size),
            dtype: model.dtype,
        }
    }
}

#[program("forward")]
fn forward(prefill: CompiledDecoderGraphKernelConfig, decode: CompiledDecoderGraphKernelConfig) {
    dsl::provide_row_counts(&[BUCKET]);
    // The DType has no integer: Fp32 stands for the 4 bytes of a token id.
    let token_ids = dsl::input_port("token_ids", vec![Extent::BatchRows(RowCountSource::Tokens)], DType::Fp32, false);
    dsl::omitted_launch("input_copy", &[token_ids], "the host copies the iteration's inputs to the device: not priced");
    let sampled = dsl::if_else(
        &BatchPredicate::has_prefill(),
        "sampled",
        || op::compiled_decoder_graph("prefill_graph", prefill, BUCKET, token_ids),
        || op::compiled_decoder_graph("decode_graph", decode, BUCKET, token_ids),
    );
    dsl::omitted_launch("sampled_token_read", &[sampled], "the host reads the sampled tokens: not priced");
    dsl::output_port("sampled_tokens", vec![sampled]);
}

/// The iteration as the engine runs it, with the bucket of its program. An iteration the engine never forms is refused.
fn compiled_batch(input: &UnifiedArchInput, deployment: &CompiledDeployment) -> Result<IterationBatch, String> {
    let batch = single_group(input, deployment.max_model_len())?;
    let (buckets, count, what) = match (batch.prefill_chunk_pairs.as_slice(), batch.decode_requests.len() as u32) {
        ([], decodes) => (&deployment.decode_request_buckets, decodes, "decode requests"),
        (&[(0, tokens)], 0) => (&deployment.prefill_token_buckets, tokens, "prompt tokens"),
        (prefills, decodes) => {
            return Err(format!("an iteration is one whole prompt or decodes only, got prefills (cached, new) {prefills:?} with {decodes} decodes"));
        }
    };
    let bucket = buckets.iter().copied().find(|&bucket| bucket >= count).ok_or_else(|| format!("{count} {what} are above the largest compiled bucket of {buckets:?}"))?;
    Ok(batch.with_row_count(BUCKET_NAME, bucket))
}

pub fn build(model_name: String, model: &ModelCfg, deployment: CompiledDeployment, bridge: &PerfApiBridge) -> Result<UnisonIterwiseModel, BuildError> {
    let recording = dsl::record(&deployment.gpu_name, || forward(deployment.graph(model, GraphPhase::Prefill), deployment.graph(model, GraphPhase::Decode)));
    let forward = CompiledProgram::build(&recording, "forward", &model_name, LayerFolding::AdjacentIdentical, &backend_defaults(), bridge)?;
    Ok(UnisonIterwiseModel {
        name: model_name,
        forward,
        kv_cache_layout: gqa_kv_cache_layout(model.num_layers, model.num_kv_heads.get(), model.head_dim.get(), model.kv_dtype, deployment.tp_size),
        weight_layout: None,
        gpus_per_replica: deployment.tp_size,
        attention_dp_groups: 1,
        logs_decode_kv_lens: false,
        batch_rule: Box::new(move |input| compiled_batch(input, &deployment)),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use contract::{ArchGroupInput, IterwiseUnifiedModel};
    use kernel::SlotInput;

    fn deployment() -> CompiledDeployment {
        CompiledDeployment {
            gpu_name: "AWS Trainium2 LNC2".into(),
            tp_size: 4,
            prefill_token_buckets: vec![128, 512],
            decode_request_buckets: vec![1, 2, 8, 128],
            kv_blocks: 6782,
            block_size: 32,
        }
    }

    fn model() -> UnisonIterwiseModel {
        build("llama".into(), &ModelCfg::llama3_8b(), deployment(), &PerfApiBridge::structure_only().answering_misses()).unwrap()
    }

    fn step(prefills: &[(u32, u32)], decodes: usize) -> UnifiedArchInput {
        let prefill_tokens: u32 = prefills.iter().map(|&(_, tokens)| tokens).sum();
        let decode_kv_lens = vec![100; decodes];
        let group = ArchGroupInput {
            batch_tokens: prefill_tokens + decodes as u32,
            prefill_tokens,
            decode_tokens: decodes as u32,
            total_kv_len: prefills.iter().map(|&(cached, new)| cached + new).sum::<u32>() + 100 * decodes as u32,
            prefill_chunk_pairs: prefills.to_vec(),
            decode_kv_lens,
        };
        UnifiedArchInput { groups: vec![group], redistributed_prefix_tokens: Vec::new(), back_pass: None, tokens_per_source_rank: Vec::new() }
    }

    /// The collectives, the lm_head and the sampler are in the graph's own time, so a kernel for any of them would be paid twice.
    #[test]
    fn the_graph_is_the_only_thing_priced() {
        let deployment = deployment();
        let llama = ModelCfg::llama3_8b();
        let recording = dsl::record(&deployment.gpu_name, || forward(deployment.graph(&llama, GraphPhase::Prefill), deployment.graph(&llama, GraphPhase::Decode)));
        let calls: Vec<_> = recording.calls.iter().map(|call| (call.name.as_str(), call.op_description.is_some())).collect();
        let priced: Vec<_> = calls.iter().filter(|(_, priced)| *priced).map(|(name, _)| *name).collect();
        assert_eq!(priced, ["prefill_graph", "decode_graph"]);
        for host_work in ["input_copy", "sampled_token_read"] {
            assert!(calls.contains(&(host_work, false)), "{host_work} is recorded and has no price: {calls:?}");
        }
        let manifest = model().forward.manifest();
        let slots: Vec<_> = manifest.slots.iter().map(|slot| (slot.name.as_str(), slot.kind.as_str())).collect();
        assert_eq!(slots, [("llama.prefill_graph", "compiled_decoder_graph"), ("llama.decode_graph", "compiled_decoder_graph")]);
    }

    /// The graph an iteration runs: its phase, from the slot that has a (missing) price, and its bucket.
    fn graph_of(model: &UnisonIterwiseModel, input: &UnifiedArchInput) -> (usize, u32) {
        let (mut slots, mut scratch, mut inputs) = (Vec::new(), Vec::new(), Vec::new());
        model.check_input(input).unwrap();
        model.eval_iter_with_inputs(input, &mut slots, &mut scratch, &mut inputs);
        let running: Vec<_> = (0..slots.len()).filter(|&slot| !slots[slot].coverage.is_empty()).collect();
        let [slot] = running[..] else { panic!("{running:?} slots run, not one") };
        let SlotInput::CompiledDecoderGraph(graph) = &inputs[slot] else { panic!("not a compiled graph") };
        (slot, graph.bucket)
    }

    #[test]
    fn an_iteration_runs_the_smallest_graph_that_holds_it() {
        let model = model();
        for (tokens, bucket) in [(1, 128), (127, 128), (128, 128), (129, 512), (512, 512)] {
            assert_eq!(graph_of(&model, &step(&[(0, tokens)], 0)), (0, bucket), "{tokens} tokens");
        }
        for (requests, bucket) in [(1, 1), (2, 2), (3, 8), (8, 8), (9, 128), (128, 128)] {
            assert_eq!(graph_of(&model, &step(&[], requests)), (1, bucket), "{requests} requests");
        }
    }

    #[test]
    fn iterations_the_engine_never_forms_are_refused() {
        let model = model();
        for (input, reason) in [
            (step(&[(0, 100)], 1), "one whole prompt or decodes only"),
            (step(&[(0, 100), (0, 100)], 0), "one whole prompt or decodes only"),
            (step(&[(64, 100)], 0), "one whole prompt or decodes only"),
            (step(&[], 129), "129 decode requests are above the largest compiled bucket"),
            (step(&[(0, 513)], 0), "above 512"),
        ] {
            let error = model.check_input(&input).unwrap_err();
            assert!(error.contains(reason), "{error}");
        }
    }

    #[test]
    fn the_largest_buckets_are_the_context_and_the_slots() {
        let graph = deployment().graph(&ModelCfg::llama3_8b(), GraphPhase::Decode);
        assert_eq!((graph.max_model_len, graph.max_num_seqs), (512, 128));
    }
}
