//! RoPE for MLA, rotating the query's rope part and the rope key together:
//! - [`mla_query_rope`]: rewrites the whole query → L1 `vllm_mla_rope` (see the L1 file);
//! - [`mla_rope_quantize`]: after q_absorb, one launch assembles the query and quantizes query and KV → L1 `mla_rope_quantize_fp8`;
//! - [`dsa_index_query_rope_quant`]: the DSA indexer's query, quantized right after rotation → L1 `dsa_indexer_q_rope_quant`.

use crate::timing::bridge::DType;
use crate::timing::kernels::{
    DsaIndexerQRopeQuantKernel, DsaIndexerQRopeQuantKernelConfig, DsaIndexerQRopeQuantKernelInput, DsaIndexerQRopeQuantSpec, MlaRopeQuantizeFp8Kernel, MlaRopeQuantizeFp8KernelConfig,
    MlaRopeQuantizeFp8KernelInput, MlaRopeQuantizeFp8Spec,
};
use crate::timing::kernels::{VllmMlaRopeKernel, VllmMlaRopeKernelConfig, VllmMlaRopeKernelInput, VllmMlaRopeSpec};
use crate::timing::{BackendDefaults, BuildError, CostNode, CostTreeBuilder, Dim, Evaluator, KernelConfig, PerfApiBridge, Probe};
use crate::unison::batch::{IterationBatch, RowCountSource};
use crate::unison::dsl::{self, Extent, NewOutput, Tensor};
use crate::unison::op::{eval_atomic_op, BuiltOp, OpDescription};

/// query: [rows, heads·(nope + rope)]; rope_key: [rows, rope], rotated in place. max_position: cos/sin table rows. Returns the
/// rotated query.
pub fn mla_query_rope(name: &str, query: Tensor, rope_key: Tensor, heads: Dim, max_position: Dim) -> Tensor {
    let query_info = dsl::tensor_info(query);
    let rope_dim = dsl::tensor_info(rope_key).last_fixed_dimension().clone();
    let head_width = query_info.last_fixed_dimension().get() / heads.get();
    assert_eq!(query_info.last_fixed_dimension().get(), heads.get() * head_width, "{name}: query must be heads·(nope + rope) wide");
    let op_description = MlaQueryRopeOpDescription {
        config: VllmMlaRopeKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            num_heads: heads,
            qk_nope_head_dim: Dim::param("qk_nope", head_width - rope_dim.get()),
            rope_dim,
            max_position,
            is_neox_style: false,
            input_dtype: query_info.dtype,
        },
        row_count_source: query_info.row_count_source(),
    };
    let output = NewOutput { name: format!("{name}.query"), shape: query_info.shape.clone(), dtype: query_info.dtype };
    dsl::record_op(name, Box::new(op_description), vec![query, rope_key], vec![output], vec![rope_key])[0]
}

struct MlaQueryRopeOpDescription {
    config: VllmMlaRopeKernelConfig,
    row_count_source: RowCountSource,
}

impl OpDescription for MlaQueryRopeOpDescription {
    fn fold_key(&self) -> String {
        format!("vllm_mla_rope {:?} num_tokens={:?}", self.config, self.row_count_source)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<VllmMlaRopeSpec>(call_name, config.compute_dtype())?;
        let kernel = VllmMlaRopeKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltMlaQueryRopeOp { name, kernel, row_count_source: self.row_count_source }))
    }
}

struct BuiltMlaQueryRopeOp {
    name: String,
    kernel: VllmMlaRopeKernel,
    row_count_source: RowCountSource,
}

impl BuiltOp for BuiltMlaQueryRopeOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_atomic_op(&self.kernel, VllmMlaRopeKernelInput { num_tokens: batch.resolve_row_count(self.row_count_source) }, active, evaluator);
    }
}

/// The outputs of [`mla_rope_quantize`], all fp8.
pub struct QuantizedMla {
    /// The assembled [rows, heads·(latent + rope)].
    pub query: Tensor,
    pub latent: Tensor,
    pub rope_key: Tensor,
}

/// absorbed_query: [rows, heads·latent], query_rope: [rows, heads·rope], latent: [rows, latent], rope_key: [rows, rope].
/// max_position is the row count of the cos/sin table.
pub fn mla_rope_quantize(name: &str, absorbed_query: Tensor, query_rope: Tensor, latent: Tensor, rope_key: Tensor, heads: Dim, max_position: Dim) -> QuantizedMla {
    let (query_info, latent_info, rope_info) = (dsl::tensor_info(absorbed_query), dsl::tensor_info(latent), dsl::tensor_info(rope_key));
    let (latent_dim, rope_dim) = (latent_info.last_fixed_dimension().clone(), rope_info.last_fixed_dimension().clone());
    assert_eq!((query_info.last_fixed_dimension().get(), query_rope.last_dim().get()), (heads.get() * latent_dim.get(), heads.get() * rope_dim.get()), "{name}: query's width does not match the head count");
    let quant_dtype = DType::Fp8E4m3;
    let op_description = MlaRopeQuantizeOpDescription {
        config: MlaRopeQuantizeFp8KernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            num_heads: heads.clone(),
            kv_lora_rank: latent_dim.clone(),
            rope_dim: rope_dim.clone(),
            max_position,
            is_neox_style: false,
            input_dtype: query_info.dtype,
            quant_dtype,
        },
        row_count_source: query_info.row_count_source(),
    };
    let output = |part: &str, width: Dim| NewOutput { name: format!("{name}.{part}"), shape: vec![query_info.shape[0].clone(), Extent::Fixed(width)], dtype: quant_dtype };
    let outputs = vec![output("query", heads * (latent_dim.clone() + rope_dim.clone())), output("latent", latent_dim), output("rope_key", rope_dim)];
    let outputs = dsl::record_op(name, Box::new(op_description), vec![absorbed_query, query_rope, latent, rope_key], outputs, vec![]);
    QuantizedMla { query: outputs[0], latent: outputs[1], rope_key: outputs[2] }
}

struct MlaRopeQuantizeOpDescription {
    config: MlaRopeQuantizeFp8KernelConfig,
    row_count_source: RowCountSource,
}

impl OpDescription for MlaRopeQuantizeOpDescription {
    fn fold_key(&self) -> String {
        format!("mla_rope_quantize_fp8 {:?} num_tokens={:?}", self.config, self.row_count_source)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<MlaRopeQuantizeFp8Spec>(call_name, config.compute_dtype())?;
        let kernel = MlaRopeQuantizeFp8Kernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltMlaRopeQuantizeOp { name, kernel, row_count_source: self.row_count_source }))
    }
}

struct BuiltMlaRopeQuantizeOp {
    name: String,
    kernel: MlaRopeQuantizeFp8Kernel,
    row_count_source: RowCountSource,
}

impl BuiltOp for BuiltMlaRopeQuantizeOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_atomic_op(&self.kernel, MlaRopeQuantizeFp8KernelInput { num_tokens: batch.resolve_row_count(self.row_count_source) }, active, evaluator);
    }
}

/// query: [rows, heads·head_dim]; weights: one per head, [rows, heads]. Rotates the first rope_dim dimensions of each head, then
/// quantizes the whole head to fp8 and multiplies the scale into the weights. Returns (query fp8, weights fp32).
pub fn dsa_index_query_rope_quant(name: &str, query: Tensor, weights: Tensor, rope_dim: Dim) -> (Tensor, Tensor) {
    let (query_info, weights_info) = (dsl::tensor_info(query), dsl::tensor_info(weights));
    let heads = weights_info.last_fixed_dimension().clone();
    assert_eq!(query_info.last_fixed_dimension().get() % heads.get(), 0, "{name}: query must be heads·head_dim wide");
    let (query_dtype, weight_dtype) = (DType::Fp8E4m3, DType::Fp32);
    let op_description = DsaIndexQueryRopeQuantOpDescription {
        config: DsaIndexerQRopeQuantKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            head_dim: Dim::param("index_head_dim", query_info.last_fixed_dimension().get() / heads.get()),
            num_heads: heads,
            rope_dim,
            rope_layout: "rope_first".to_string(),
            hadamard: false,
            input_dtype: query_info.dtype,
            q_output_dtype: query_dtype,
            weight_output_dtype: weight_dtype,
        },
        row_count_source: query_info.row_count_source(),
    };
    let outputs = vec![NewOutput { name: format!("{name}.query"), shape: query_info.shape.clone(), dtype: query_dtype },
        NewOutput { name: format!("{name}.weights"), shape: weights_info.shape.clone(), dtype: weight_dtype }];
    let outputs = dsl::record_op(name, Box::new(op_description), vec![query, weights], outputs, vec![]);
    (outputs[0], outputs[1])
}

struct DsaIndexQueryRopeQuantOpDescription {
    config: DsaIndexerQRopeQuantKernelConfig,
    row_count_source: RowCountSource,
}

impl OpDescription for DsaIndexQueryRopeQuantOpDescription {
    fn fold_key(&self) -> String {
        format!("dsa_indexer_q_rope_quant {:?} num_tokens={:?}", self.config, self.row_count_source)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<DsaIndexerQRopeQuantSpec>(call_name, config.compute_dtype())?;
        let kernel = DsaIndexerQRopeQuantKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltDsaIndexQueryRopeQuantOp { name, kernel, row_count_source: self.row_count_source }))
    }
}

struct BuiltDsaIndexQueryRopeQuantOp {
    name: String,
    kernel: DsaIndexerQRopeQuantKernel,
    row_count_source: RowCountSource,
}

impl BuiltOp for BuiltDsaIndexQueryRopeQuantOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_atomic_op(&self.kernel, DsaIndexerQRopeQuantKernelInput { num_tokens: batch.resolve_row_count(self.row_count_source) }, active, evaluator);
    }
}
