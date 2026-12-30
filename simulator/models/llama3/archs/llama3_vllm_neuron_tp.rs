//! `type: llama3_vllm_neuron_tp`

use anyhow::{ensure, Context, Result};
use model_shared::iterwise::UnisonIterwiseModel;
use model_shared::spec::{ArchParams, ModelSpec, BUILD_CONTEXT};
use kernel::PerfApiBridge;
use schema_derive::ParamStruct;
use serde::Deserialize;

use super::model_cfg;
use crate::compiled_tp::CompiledDeployment;

/// vLLM Neuron's compiled forward of dense Llama 3 on Trainium2, one program per iteration. A GPU here is one LNC2 core, which one
/// tensor-parallel rank runs on. A predicted iteration is a lower bound: it leaves out the host's work per step (scheduling, input copy,
/// token read), which is not measured yet.
#[derive(Debug, Clone, Deserialize, ParamStruct)]
pub struct Llama3VllmNeuronTp {
    #[serde(flatten)]
    pub model: ModelSpec,
    /// Tensor parallelism size, in LNC2 cores; a Trainium2 chip has four.
    #[param(default = 4, cache_key)]
    pub tp_size: u16,
    /// The engine's `num_batched_tokens_buckets`: the padded lengths of a prompt, smallest first. The last one is also `--max-model-len`.
    #[param(cache_key)]
    pub prefill_token_buckets: Vec<u32>,
    /// The engine's `num_seqs_buckets`: the padded counts of decoding requests, smallest first. The last one is also `--max-num-seqs`.
    #[param(cache_key)]
    pub decode_request_buckets: Vec<u32>,
    /// Blocks of the KV pool (`--num-gpu-blocks-override`, or what the engine's log says it allocated). The pool is an input of the
    /// compiled programs, so another size is another program.
    #[param(cache_key)]
    pub kv_blocks: u32,
    /// Tokens of one KV block (`--block-size`).
    #[param(default = 32, cache_key)]
    pub block_size: u32,
}

impl Llama3VllmNeuronTp {
    pub fn build(&self, name: String, gpu: &str, bridge: &PerfApiBridge) -> Result<UnisonIterwiseModel> {
        let deployment = CompiledDeployment {
            gpu_name: gpu.to_string(),
            tp_size: self.tp_size,
            prefill_token_buckets: self.prefill_token_buckets.clone(),
            decode_request_buckets: self.decode_request_buckets.clone(),
            kv_blocks: self.kv_blocks,
            block_size: self.block_size,
        };
        // The scheduler runs no more requests than the pool holds at full length (`NeuronScheduler.__init__`, `_max_kv_concurrent`).
        let held = self.kv_blocks / deployment.max_model_len().div_ceil(self.block_size.max(1)).max(1);
        ensure!(
            held >= deployment.max_num_seqs(),
            "{} KV blocks hold {held} requests of {} tokens, and the engine runs no more than that: the {} request slots are never full",
            self.kv_blocks,
            deployment.max_model_len(),
            deployment.max_num_seqs()
        );
        crate::compiled_tp::build(name, &model_cfg(&self.model)?, deployment, bridge).context(BUILD_CONTEXT)
    }
}

impl ArchParams for Llama3VllmNeuronTp {
    fn model(&self) -> &ModelSpec {
        &self.model
    }

    fn max_model_len(&self) -> Result<u32> {
        self.prefill_token_buckets.last().copied().context("prefill_token_buckets is empty")
    }

    fn runs_prompts_alone(&self) -> bool {
        true
    }
}
