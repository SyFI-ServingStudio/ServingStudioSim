//! One physical launch whose compiled specialization changes with request count.

use kernel::{CostNode, CostTreeBuilder, Evaluator, Probe, SlotInput};
use crate::compound::Op;
use serde_json::{json, Value};

pub struct BatchDispatch<K: Probe> {
    name: String,
    variants: Vec<(u32, u32, Op<K>)>,
}

impl<K: Probe> BatchDispatch<K> {
    /// Inclusive contiguous ranges in increasing order. The first range may
    /// start above one when a separate call owns single-request decode.
    pub fn new(name: String, variants: Vec<(u32, u32, Op<K>)>) -> Self {
        assert!(
            !variants.is_empty(),
            "batch dispatch needs a source variant"
        );
        let mut next = variants[0].0;
        assert!(next > 0, "request counts start at one");
        for (lo, hi, _) in &variants {
            assert!(
                *lo == next && lo <= hi,
                "noncontiguous batch dispatch in {name}"
            );
            next = hi.saturating_add(1);
        }
        Self { name, variants }
    }

    pub fn compile(&self, b: &mut CostTreeBuilder) -> CostNode {
        let first = &self.variants[0].2.kernel;
        let first_config = first.describe_config();
        let kind = first.kind();
        // A single slot stores one backend index regardless of which request
        // count selected it. The backend namespace must therefore match.
        let mut common = first_config
            .as_object()
            .expect("kernel config object")
            .clone();
        let variants = self
            .variants
            .iter()
            .map(|(lo, hi, op)| {
                let config = op.kernel.describe_config();
                assert_eq!(op.kernel.kind(), kind);
                assert_eq!(config.get("backends"), first_config.get("backends"));
                common.retain(|k, v| config.get(k) == Some(v));
                json!({"min_batch_size":lo, "max_batch_size":hi, "kernel_config":config})
            })
            .collect();
        common.insert("batch_dispatch".to_string(), Value::Array(variants));
        b.leaf(self.name.clone(), kind, Value::Object(common))
    }

    fn variant(&self, batch_size: u32) -> &Op<K> {
        let idx = self.variants.partition_point(|(_, hi, _)| *hi < batch_size);
        let (lo, _, op) = self
            .variants
            .get(idx)
            .expect("batch exceeds the configured dispatch");
        assert!(batch_size >= *lo, "batch is below the configured dispatch");
        op
    }

    /// The kernel config a launch of `batch_size` requests runs on.
    pub fn config(&self, batch_size: u32) -> Value {
        self.variant(batch_size).kernel.describe_config()
    }

    pub fn eval(&self, batch_size: u32, input: &K::Input, ev: &mut Evaluator)
    where
        K::Input: Clone + Into<SlotInput>,
    {
        self.variant(batch_size).eval(input, ev);
    }
}

#[cfg(test)]
mod tests {
    use kernel::kernels::SingleGemmKernelInput;
    use kernel::LeafMetrics;
    use crate::compound::batch_dispatch::*;
    use std::sync::Arc;

    struct Variant(f32);

    impl Probe for Variant {
        type Input = SingleGemmKernelInput;
        fn eval(&self, _: &Self::Input) -> LeafMetrics {
            let mut m = LeafMetrics::ZERO;
            m.m.time_ms = self.0;
            m
        }
        fn kind(&self) -> &'static str {
            "single_gemm"
        }
        fn describe_config(&self) -> Value {
            json!({"backends":["same"], "variant":self.0})
        }
    }

    #[test]
    fn segmented_launch_uses_one_slot_and_retains_all_configs() {
        let variants = [(1, 1), (2, 4), (5, 8)].map(|(lo, hi)| {
            (
                lo,
                hi,
                Op::new(format!("attention.{lo}"), Arc::new(Variant(lo as f32))),
            )
        });
        let dispatch = BatchDispatch::new("attention".into(), variants.into());
        let mut builder = CostTreeBuilder::new();
        let node = dispatch.compile(&mut builder);
        let tree = builder.finish(node);
        assert_eq!(tree.slots.len(), 1);
        let config = &tree.slots[0].kernel_config;
        assert!(config.get("variant").is_none());
        assert_eq!(config["backends"], json!(["same"]));
        assert_eq!(config["batch_dispatch"][1]["kernel_config"]["variant"], 2.);
        for (b, expected) in [(1, 1.), (2, 2.), (4, 2.), (5, 5.), (8, 5.)] {
            let mut slots = [LeafMetrics::ZERO];
            let mut ev = Evaluator::new(&mut slots);
            dispatch.eval(b, &SingleGemmKernelInput { m: b }, &mut ev);
            assert_eq!(ev.filled(), 1);
            assert_eq!(slots[0].m.time_ms, expected);
        }
    }
}
