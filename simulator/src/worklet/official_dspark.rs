//! The eight-rank MSA draft graph, composed for a single physical rank.
//! The calling architecture combines complete rank paths and selects the
//! single-request or segmented graph before charging this worklet.

use crate::timing::kernels::engine::KernelSpec;
use crate::timing::kernels::OfficialDsparkSpec;
use crate::timing::kernels::{
    OfficialDsparkKernel, OfficialDsparkKernelConfig, OfficialDsparkKernelInput,
};
use crate::timing::{BuildError, CostNode, CostTreeBuilder, Evaluator, LeafMetrics, PerfApiBridge};
use crate::unison::op::compound::Op;
use std::sync::Arc;

#[derive(Clone, Debug)]
pub struct OfficialDsparkWorkletConfig {
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    pub path: String,
    pub rank: u32,
    pub draft_rows: u32,
    pub draft_layers: u32,
    pub sliding_window: u32,
    pub hidden_size: u32,
    pub intermediate_size: u32,
    pub num_attention_heads: u32,
    pub num_key_value_heads: u32,
    pub head_dim: u32,
    pub markov_rank: u32,
    pub feature_layers: u32,
    pub vocab_size: u32,
}

#[derive(Clone, Copy, Default)]
pub struct OfficialDsparkWorkletInput<'a> {
    /// Committed target history entering the verify step, in scheduler order.
    pub histories: &'a [u32],
    /// Retirement of the preceding step, including zero for new TP7 requests.
    pub previous_accept: &'a [u32],
    /// Device retirement in this verify, before clipping to requested output.
    pub accepted: &'a [u32],
}

#[derive(Copy, Clone)]
enum Work {
    Commit,
    Context,
    Fixed,
}

struct Launch {
    path: String,
    config: OfficialDsparkKernelConfig,
    work: Work,
}

impl OfficialDsparkWorkletConfig {
    fn resolve_config(&self) -> Vec<Launch> {
        let kernel = |role: &str| OfficialDsparkKernelConfig {
            backends: self.backends.clone(),
            gpu_name: self.gpu_name.clone(),
            path: self.path.clone(),
            role: role.to_owned(),
            rank: self.rank,
            draft_rows: self.draft_rows,
            draft_layers: self.draft_layers,
            sliding_window: self.sliding_window,
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            num_attention_heads: self.num_attention_heads,
            num_key_value_heads: self.num_key_value_heads,
            head_dim: self.head_dim,
            markov_rank: self.markov_rank,
            feature_layers: self.feature_layers,
            vocab_size: self.vocab_size,
        };
        let mut launches = vec![Launch {
            path: "commit".into(),
            config: kernel("commit"),
            work: Work::Commit,
        }];
        for i in 0..self.draft_layers {
            if self.path == "tp7_batch" {
                launches.push(Launch {
                    path: format!("layer_{i}.fused"),
                    config: kernel(if i == 0 { "layer_first" } else { "layer" }),
                    work: Work::Context,
                });
            } else {
                launches.push(Launch {
                    path: format!("layer_{i}.attention"),
                    config: kernel(if i == 0 {
                        "attention_first"
                    } else {
                        "attention"
                    }),
                    work: Work::Context,
                });
                launches.push(Launch {
                    path: format!("layer_{i}.ffn"),
                    config: kernel("ffn"),
                    work: Work::Fixed,
                });
            }
        }
        launches.push(Launch {
            path: "markov_head".into(),
            config: kernel("markov_head"),
            work: Work::Fixed,
        });
        launches
    }
}

pub struct OfficialDsparkWorklet {
    name: String,
    dcp: bool,
    context_limit: u32,
    launches: Vec<(Work, Op<OfficialDsparkKernel>)>,
}

impl OfficialDsparkWorklet {
    pub fn build(
        name: String,
        c: &OfficialDsparkWorkletConfig,
        bridge: &PerfApiBridge,
    ) -> Result<Self, BuildError> {
        let launches = c
            .resolve_config()
            .into_iter()
            .map(|launch| {
                OfficialDsparkSpec::validate_config(&launch.config).map_err(|e| {
                    BuildError::FitFailed {
                        kind: "official_dspark",
                        reason: e.to_string(),
                    }
                })?;
                let path = format!("{name}.{}.official_dspark", launch.path);
                let op = Op::new(
                    path.clone(),
                    Arc::new(OfficialDsparkKernel::build(path, launch.config, bridge)?),
                );
                Ok((launch.work, op))
            })
            .collect::<Result<Vec<_>, BuildError>>()?;
        Ok(Self {
            name,
            dcp: c.path == "dcp8",
            context_limit: c.sliding_window - c.draft_rows,
            launches,
        })
    }

    pub fn compile(&self, b: &mut CostTreeBuilder) -> CostNode {
        CostNode::Labeled {
            label: self.name.clone(),
            child: Box::new(CostNode::Sum(
                self.launches.iter().map(|(_, op)| op.compile(b)).collect(),
            )),
        }
    }

    pub fn eval(&self, input: &OfficialDsparkWorkletInput<'_>, ev: &mut Evaluator) {
        let batch = input.histories.len() as u32;
        let (commit, context) = input.geometry(self.dcp, self.context_limit);
        for (work, op) in &self.launches {
            let shape = OfficialDsparkKernelInput {
                batch_size: batch,
                work_per_request: match work {
                    Work::Commit => commit,
                    Work::Context => context,
                    Work::Fixed => 0.,
                },
            };
            if batch == 0 {
                ev.push(LeafMetrics::ZERO, || shape.into());
            } else {
                op.eval(&shape, ev);
            }
        }
    }
}

impl OfficialDsparkWorkletInput<'_> {
    fn geometry(&self, dcp: bool, limit: u32) -> (f64, f64) {
        let n = self.histories.len();
        assert_eq!(self.previous_accept.len(), n);
        assert_eq!(self.accepted.len(), n);
        if n == 0 {
            return (0., 0.);
        }
        let mut commits = 0u64;
        let mut history = 0u64;
        for i in 0..n {
            let current = self.accepted[i];
            commits += u64::from(if dcp {
                current
            } else {
                self.previous_accept[i]
            });
            let past = if dcp {
                self.histories[i].saturating_add(current)
            } else {
                self.histories[i]
            };
            history += u64::from(past.min(limit));
        }
        (commits as f64 / n as f64, history as f64 / n as f64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn compiled_leaf_roles_and_cardinality_match_the_vendor_graphs() {
        for (path, expected) in [
            (
                "tp7_batch",
                vec![
                    "commit",
                    "layer_first",
                    "layer",
                    "layer",
                    "layer",
                    "layer",
                    "markov_head",
                ],
            ),
            (
                "tp7_paged",
                vec![
                    "commit",
                    "attention_first",
                    "ffn",
                    "attention",
                    "ffn",
                    "attention",
                    "ffn",
                    "attention",
                    "ffn",
                    "attention",
                    "ffn",
                    "markov_head",
                ],
            ),
            (
                "dcp8",
                vec![
                    "commit",
                    "attention_first",
                    "ffn",
                    "attention",
                    "ffn",
                    "attention",
                    "ffn",
                    "attention",
                    "ffn",
                    "attention",
                    "ffn",
                    "markov_head",
                ],
            ),
        ] {
            let config = OfficialDsparkWorkletConfig {
                backends: vec!["minimax_msa_v2_sm103"],
                gpu_name: "B300-SXM-288GB".into(),
                path: path.into(),
                rank: 3,
                draft_rows: 7,
                draft_layers: 5,
                sliding_window: 2048,
                hidden_size: 7168,
                intermediate_size: 20480,
                num_attention_heads: 128,
                num_key_value_heads: 1,
                head_dim: 256,
                markov_rank: 256,
                feature_layers: 5,
                vocab_size: 200064,
            };
            let worklet = OfficialDsparkWorklet::build(
                "rank_3.draft".into(),
                &config,
                &PerfApiBridge::structure_only(),
            )
            .unwrap();
            let mut builder = CostTreeBuilder::new();
            let root = worklet.compile(&mut builder);
            let tree = builder.finish(root);
            let actual: Vec<_> = tree
                .slots
                .iter()
                .map(|leaf| {
                    assert!(leaf.name.ends_with(".official_dspark"));
                    assert_eq!(leaf.kernel_config["rank"], 3);
                    leaf.kernel_config["role"].as_str().unwrap()
                })
                .collect();
            assert_eq!(actual, expected);
            let mut buf = vec![LeafMetrics::ZERO; tree.slots.len()];
            let mut inputs = Vec::new();
            worklet.eval(
                &OfficialDsparkWorkletInput::default(),
                &mut Evaluator::with_inputs(&mut buf, &mut inputs),
            );
            assert_eq!(inputs.len(), tree.slots.len());
        }
    }
    #[test]
    fn retirement_order_and_window_are_per_request() {
        let i = OfficialDsparkWorkletInput {
            histories: &[4, 10000],
            previous_accept: &[0, 3],
            accepted: &[7, 6],
        };
        assert_eq!(i.geometry(false, 2041), (1.5, 1022.5));
        assert_eq!(i.geometry(true, 2041), (6.5, 1026.));
        assert_eq!(
            OfficialDsparkWorkletInput::default().geometry(false, 2041),
            (0., 0.)
        );
    }
}
