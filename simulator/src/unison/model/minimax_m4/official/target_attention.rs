//! One rank's physical target IA or indexer launch in MiniMax's MSA v2 stack.
//! The rank graph interleaves these roles with FFN according to the source schedule.

use std::sync::Arc;

use crate::timing::kernels::{
    official_target_attention::TP7_BATCH_SEGMENTS, OfficialTargetAttentionKernel,
    OfficialTargetAttentionKernelConfig, OfficialTargetAttentionKernelInput,
};
use crate::timing::{BuildError, CostNode, CostTreeBuilder, Evaluator, PerfApiBridge};
use crate::unison::op::compound::batch_dispatch::BatchDispatch;
use crate::unison::op::compound::Op;

#[derive(Clone, Debug)]
pub struct OfficialTargetAttentionTpWorkletConfig {
    pub gpu_name: String,
    pub backends: Vec<&'static str>,
    pub stack: String,
    pub operation: String,
    pub rank: u32,
    pub max_requests: u32,
    pub max_context_len: u32,
    pub deployment_max_context_len: Option<u32>,
    pub verify_width: u32,
    pub block_size: u32,
    pub top_k_blocks: u32,
    pub page_tokens: u32,
    pub pool_pages: Option<u64>,
}

pub struct OfficialTargetAttentionTpWorkletResolved {
    pub variants: Vec<OfficialTargetAttentionKernelConfig>,
}

pub struct OfficialTargetAttentionTpWorklet {
    role: BatchDispatch<OfficialTargetAttentionKernel>,
}

impl OfficialTargetAttentionTpWorklet {
    pub fn resolve_config(
        c: &OfficialTargetAttentionTpWorkletConfig,
    ) -> OfficialTargetAttentionTpWorkletResolved {
        let ranges = match c.stack.as_str() {
            "dcp8" => {
                assert_eq!(c.max_requests, 1, "DCP8 serves one request");
                &TP7_BATCH_SEGMENTS[..1]
            }
            "tp7_batch" => {
                assert!((1..=64).contains(&c.max_requests));
                &TP7_BATCH_SEGMENTS[..]
            }
            _ => panic!("unknown official decode stack"),
        };
        let max_b = c
            .pool_pages
            .unwrap_or(u64::MAX)
            .min(u64::from(c.max_requests)) as u32;
        assert!(max_b > 0, "no request can reserve a target page");
        let variants = ranges
            .iter()
            .take_while(|(lo, _)| *lo <= max_b)
            .map(|&(lo, hi)| OfficialTargetAttentionKernelConfig {
                gpu_name: c.gpu_name.clone(),
                backends: c.backends.clone(),
                stack: c.stack.clone(),
                operation: c.operation.clone(),
                rank: c.rank,
                min_batch_size: lo,
                max_batch_size: hi.min(max_b),
                max_context_len: c.max_context_len,
                deployment_max_context_len: c.deployment_max_context_len,
                verify_width: c.verify_width,
                block_size: c.block_size,
                top_k_blocks: c.top_k_blocks,
                page_tokens: c.page_tokens,
                pool_pages: c.pool_pages,
            })
            .collect();
        OfficialTargetAttentionTpWorkletResolved { variants }
    }

    pub fn build(
        name: String,
        resolved: OfficialTargetAttentionTpWorkletResolved,
        bridge: &PerfApiBridge,
    ) -> Result<Self, BuildError> {
        let mut variants = Vec::with_capacity(resolved.variants.len());
        for config in resolved.variants {
            let (lo, hi) = (config.min_batch_size, config.max_batch_size);
            let path = format!("{name}.b{lo}_{hi}");
            let kernel = OfficialTargetAttentionKernel::build(path.clone(), config, bridge)?;
            variants.push((lo, hi, Op::new(path, Arc::new(kernel))));
        }
        Ok(Self {
            role: BatchDispatch::new(name, variants),
        })
    }

    pub fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        self.role.compile(builder)
    }

    pub fn eval(&self, input: &OfficialTargetAttentionKernelInput, ev: &mut Evaluator) {
        self.role.eval(input.histories.len() as u32, input, ev);
    }
}

/// IA launches belonging to this target layer, in source order. The TP7 two-bit
/// work mode distinguishes computing an index from receiving FFN residuals.
pub fn official_target_ia_roles(
    stack: &str,
    rank: u32,
    layer: u32,
    layers: u32,
    lookahead: u32,
) -> &'static [&'static str] {
    assert!(rank < 8 && layer < layers);
    let next = layer + 1;
    match stack {
        "dcp8" => {
            let standalone = lookahead == 0 || layer < lookahead || layer == 0;
            let look = lookahead > 0 && next >= lookahead && next < layers;
            match (standalone, layer == 0, look) {
                (true, true, true) => &["index_only_first", "attention_with_next_index"],
                (true, true, false) => &["index_only_first", "attention_only"],
                (true, false, true) => &["index_only", "attention_with_next_index"],
                (true, false, false) => &["index_only", "attention_only"],
                (false, _, true) => &["attention_with_next_index"],
                (false, _, false) => &["attention_only"],
            }
        }
        "tp7_batch" if rank != 0 => &["attention"],
        "tp7_batch" => {
            let prefetched = lookahead >= 2 && layer >= lookahead;
            let advance = lookahead >= 2 && next >= lookahead && next < layers;
            match (prefetched, advance) {
                (false, true) => &["index_compute", "index_compute_receive"],
                (true, false) => &["index_receive"],
                _ => &["index_compute_receive"],
            }
        }
        _ => panic!("unknown official decode stack"),
    }
}

#[cfg(test)]
mod tests {
    use crate::unison::model::minimax_m4::official::target_attention::*;
    use std::collections::BTreeMap;

    #[test]
    fn worklet_builds_only_reachable_segments() {
        let mut config = OfficialTargetAttentionTpWorkletConfig {
            gpu_name: "B300".into(),
            backends: vec!["minimax_msa_v2_sm103"],
            stack: "tp7_batch".into(),
            operation: "attention".into(),
            rank: 1,
            max_requests: 64,
            max_context_len: 1_048_576,
            deployment_max_context_len: None,
            verify_width: 8,
            block_size: 16,
            top_k_blocks: 128,
            page_tokens: 512,
            pool_pages: Some(7),
        };
        let bounds = |c: &OfficialTargetAttentionTpWorkletConfig| {
            OfficialTargetAttentionTpWorklet::resolve_config(c)
                .variants
                .iter()
                .map(|v| (v.min_batch_size, v.max_batch_size))
                .collect::<Vec<_>>()
        };
        assert_eq!(bounds(&config), [(1, 1), (2, 4), (5, 7)]);
        config.max_requests = 3;
        assert_eq!(bounds(&config), [(1, 1), (2, 3)]);
    }

    #[test]
    fn release_graph_has_all_attention_and_index_launches() {
        let counts = |stack, rank| {
            let mut counts = BTreeMap::new();
            for layer in 0..68 {
                for &role in official_target_ia_roles(stack, rank, layer, 68, 2) {
                    *counts.entry(role).or_insert(0) += 1;
                }
            }
            counts
        };
        assert_eq!(
            counts("dcp8", 7),
            BTreeMap::from([
                ("index_only_first", 1),
                ("index_only", 1),
                ("attention_only", 2),
                ("attention_with_next_index", 66)
            ])
        );
        assert_eq!(
            counts("tp7_batch", 0),
            BTreeMap::from([
                ("index_compute", 1),
                ("index_compute_receive", 67),
                ("index_receive", 1)
            ])
        );
        assert_eq!(counts("tp7_batch", 1), BTreeMap::from([("attention", 68)]));
        assert_eq!(
            official_target_ia_roles("tp7_batch", 0, 1, 68, 2),
            &["index_compute", "index_compute_receive"]
        );
    }
}
