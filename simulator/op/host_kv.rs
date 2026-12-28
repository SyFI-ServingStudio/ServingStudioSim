//! KV kept in host DRAM with only a buffer per request on the GPU (SGLang HiSparse): selected rows missing from the buffer are
//! copied from the host. No L1 kernel: time and bytes come from [`HisparseConfig`]'s formula or fitted kernel model.

use crate::hisparse::{HisparseConfig, HisparseRankStep, push_rank_step};
use kernel::{BackendDefaults, BuildError, CostNode, CostTreeBuilder, Evaluator, LeafMetrics, PerfApiBridge};
use language::batch::IterationBatch;
use language::dsl;
use crate::{BuiltOp, OpDescription, SlotLaunches};

/// All rows the batch's decode requests copy in this step, over all `layers`. Each request has verify_width query rows.
pub fn host_kv_miss_copy(name: &str, config: &HisparseConfig, row_bytes: u64, layers: u32, verify_width: u32) {
    let op = HostKvMissCopy { config: config.clone(), row_bytes, layers, verify_width, name: name.to_string() };
    dsl::record_op(name, Box::new(op), vec![], vec![], vec![]);
}

#[derive(Clone)]
struct HostKvMissCopy {
    name: String,
    config: HisparseConfig,
    row_bytes: u64,
    layers: u32,
    verify_width: u32,
}

impl OpDescription for HostKvMissCopy {
    fn fold_key(&self) -> String {
        format!("host_kv_miss_copy {:?} row_bytes={} layers={} verify_width={}", self.config, self.row_bytes, self.layers, self.verify_width)
    }
    fn build(&self, name: String, _call_name: &str, _backend_defaults: &BackendDefaults, _bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        Ok(Box::new(HostKvMissCopy { name, ..self.clone() }))
    }
}

impl BuiltOp for HostKvMissCopy {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        self.config.compile(&self.name, 1, builder)
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let step = self.config.rank_step(&batch.decode_kv_lens(), self.verify_width, self.row_bytes, self.layers);
        // Nothing is copied when inactive: zero time and bytes, but request count and missing rows are still recorded.
        push_rank_step(if active { step } else { HisparseRankStep { io_bytes: 0.0, exposed_ms: 0.0, ..step } }, evaluator);
    }
    fn launches_slot(&self, batch: &IterationBatch, _slot: usize) -> bool {
        self.config.rank_step(&batch.decode_kv_lens(), self.verify_width, self.row_bytes, self.layers).io_bytes > 0.0
    }
    /// The Input of the copy that runs: the one `eval` records when inactive has no bytes.
    fn slot_launches(&self, batch: &IterationBatch, _slot: usize) -> Option<SlotLaunches> {
        let (mut metrics, mut inputs) = ([LeafMetrics::ZERO], Vec::new());
        self.eval(batch, true, &mut Evaluator::with_inputs(&mut metrics, &mut inputs));
        Some(SlotLaunches { inputs, repeat: 1, restricted_backends: Vec::new() })
    }
}
