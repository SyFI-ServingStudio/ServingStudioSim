//! KV 主体放在 host DRAM、GPU 只留每请求一段缓冲的部署（SGLang HiSparse）：选中而不在缓冲里的行从 host 拷上来。
//! 没有 L1 kernel，时间和字节按 [`HisparseConfig`] 的公式或拟合的 kernel 模型算。

use crate::unison::op::hisparse::{HisparseConfig, HisparseRankStep, push_rank_step};
use crate::timing::{BackendDefaults, BuildError, CostNode, CostTreeBuilder, Evaluator, LeafMetrics, PerfApiBridge};
use crate::unison::batch::IterationBatch;
use crate::unison::dsl;
use crate::unison::op::{BuiltOp, OpDescription, SlotLaunches};

/// 当前批次的 decode 请求这一步要拷的全部行，layers 层合计；每行 row_bytes 字节，每个请求 verify_width 行 query。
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
        // 没执行时不拷：时间和字节都是 0，请求数和缺失行数照记。
        push_rank_step(if active { step } else { HisparseRankStep { io_bytes: 0.0, exposed_ms: 0.0, ..step } }, evaluator);
    }
    /// The Input of the copy that runs: the one `eval` records when inactive has no bytes.
    fn slot_launches(&self, batch: &IterationBatch, _slot: usize) -> Option<SlotLaunches> {
        let (mut metrics, mut inputs) = ([LeafMetrics::ZERO], Vec::new());
        self.eval(batch, true, &mut Evaluator::with_inputs(&mut metrics, &mut inputs));
        Some(SlotLaunches { inputs, repeat: 1, restricted_backends: Vec::new() })
    }
}
