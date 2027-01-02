//! The DFly draft (`models/hunyuan_v4_flash_dfly.py`): one forward of a block of rows per request over the target's KV, then a walk over
//! the slots that corrects each one's logits by the token chosen before it.

use kernel::bridge::DType;
use kernel::Dim;
use language::batch::RowCountSource;
use language::dsl::{self, Extent, Tensor};
use op;

use super::layers::{helpers, linear, rows_by, weight, AttentionWeights};
use super::{token_ids, Deployment, Pass};
use crate::config::AttentionKind;

/// The draft's token table is a multiple of this wide.
const TOKEN_TABLE_STEP: u32 = 128;
const REQUESTS: RowCountSource = RowCountSource::Requests;

struct Layer {
    input_norm: Tensor,
    attention: AttentionWeights,
    output_norm: Tensor,
    mlp_norm: Tensor,
    gate_up: Tensor,
    down: Tensor,
}

/// Takes the target's last hidden state into the first slots of a block.
struct Fusion {
    embedding_norm: Tensor,
    hidden_norm: Tensor,
    projection: Tensor,
    gate: Tensor,
}

struct Correction {
    hidden_norm: Tensor,
    embedding_norm: Tensor,
    gate_up: Tensor,
    down: Tensor,
    output: Tensor,
}

pub struct Draft {
    fusion: Fusion,
    layers: Vec<Layer>,
    norm: Tensor,
    correction: Correction,
}

impl Draft {
    pub fn new(deployment: &Deployment) -> Self {
        let (draft, hidden, tp) = (&deployment.model.draft, deployment.hidden(), deployment.tp());
        let (width, correction) = (Dim::param("draft_intermediate", draft.intermediate_size) / tp, Dim::param("correction_intermediate", draft.correction_intermediate_size) / tp);
        let rank = Dim::param("correction_rank", draft.correction_rank);
        Draft {
            fusion: Fusion {
                embedding_norm: deployment.norm_weight("draft.fusion.embedding_norm"),
                hidden_norm: deployment.norm_weight("draft.fusion.hidden_norm"),
                projection: weight("draft.fusion.projection", vec![hidden.clone(), 2 * hidden.clone()]),
                gate: weight("draft.fusion.gate", vec![Dim::param("fused_slots", draft.fused_slots), hidden.clone()]),
            },
            layers: (0..draft.num_layers).map(|layer| {
                let name = format!("draft.layers.{layer}");
                Layer {
                    input_norm: deployment.norm_weight(&format!("{name}.input_norm")),
                    attention: AttentionWeights::new(deployment, &format!("{name}.attention"), AttentionKind::Index),
                    output_norm: deployment.norm_weight(&format!("{name}.output_norm")),
                    mlp_norm: deployment.norm_weight(&format!("{name}.mlp_norm")),
                    gate_up: weight(&format!("{name}.mlp.gate_up"), vec![2 * width.clone(), hidden.clone()]),
                    down: weight(&format!("{name}.mlp.down"), vec![hidden.clone(), width.clone()]),
                }
            }).collect(),
            norm: deployment.norm_weight("draft.norm"),
            correction: Correction {
                hidden_norm: deployment.norm_weight("draft.correction.hidden_norm"),
                embedding_norm: deployment.norm_weight("draft.correction.embedding_norm"),
                gate_up: weight("draft.correction.gate_up", vec![2 * correction.clone(), 2 * hidden]),
                down: weight("draft.correction.down", vec![rank.clone(), correction]),
                output: weight("draft.correction.output", vec![deployment.vocab_shard(), rank]),
            },
        }
    }
}

impl Deployment {
    fn norm(&self, name: &str, input: Tensor, weight: Tensor) -> Tensor {
        op::rms_norm(name, input, weight, self.constants.rms_norm_eps)
    }

    /// One block of drafts per request. Returns the last slot's tokens.
    pub fn propose(&self, draft: &Draft, embedding: Tensor, lm_head: Tensor) -> Tensor {
        helpers("draft.inputs", "token ids, positions, cache slots and attention lengths of the draft's and the target's rows", 13);
        let tables = self.draft_token_tables();
        helpers("draft.block", "fills each request's block with its last token and the mask token", 5);
        let ids = token_ids(Pass::Draft);
        let block = self.embed("draft.embedding", ids, embedding);
        let mut hidden = self.fuse_target_hidden(&draft.fusion, block);
        let first_target_layer = self.model.num_layers() as usize;
        for (index, layer) in draft.layers.iter().enumerate() {
            hidden = dsl::in_layer(first_target_layer + index, || self.draft_layer(layer, hidden, tables[index]));
        }
        let output = self.norm("draft.head.norm", hidden, draft.norm);
        let output = op::elementwise("draft.head.slots_first", &[output], vec![self.hidden()], DType::Bf16);
        let logits = linear("draft.head.lm_head", output, lm_head);
        helpers("draft.correction.first_token", "which of the committed tokens are in this GPU's part of the vocabulary", 1);
        let mut token = dsl::view_with_rows(ids, REQUESTS, "draft.committed_token");
        for slot in 0..self.engine.draft_tokens {
            token = self.correct_slot(slot, &draft.correction, output, logits, token, embedding);
        }
        helpers("draft.outputs", "writes the drafts into the target's token ids", 5);
        token
    }

    /// Each draft layer's cache slots per row: those the target selected for the last committed token, and the block's own rows.
    fn draft_token_tables(&self) -> Vec<Tensor> {
        let draft = &self.model.draft;
        let layers = Dim::param("draft_layers", draft.num_layers);
        let selected = dsl::input_port("draft.target_selection", vec![Extent::BatchRows(REQUESTS), Extent::Fixed(layers.clone() * draft.selected_tokens)], DType::Fp32, false);
        let width = (draft.selected_tokens + self.engine.draft_tokens).next_multiple_of(TOKEN_TABLE_STEP);
        let tables = op::elementwise("draft.token_tables", &[selected], vec![self.engine.draft_tokens * layers.clone() * width], DType::Fp32);
        let tables = op::reshape("draft.tables_by_row", tables, rows_by(layers * width));
        let parts: Vec<String> = (0..draft.num_layers).map(|layer| format!("layer{layer}")).collect();
        dsl::define_parts(tables, &parts.iter().map(|part| (part.as_str(), Dim::lit(width))).collect::<Vec<_>>());
        parts.iter().map(|part| dsl::part(tables, part)).collect()
    }

    /// `HYV4DFlyFusion`: one projection of the anchor's embedding and the target's hidden state, added to each slot through its own gate.
    fn fuse_target_hidden(&self, fusion: &Fusion, block: Tensor) -> Tensor {
        let slots: Vec<Tensor> = (0..self.model.draft.fused_slots).map(|slot| dsl::view_with_rows(block, REQUESTS, &format!("draft.fusion.slot{slot}"))).collect();
        let target_hidden = dsl::input_port("draft.target_hidden", vec![Extent::BatchRows(REQUESTS), Extent::Fixed(self.hidden())], DType::Bf16, false);
        let anchor = self.norm("draft.fusion.embedding_norm", slots[0], fusion.embedding_norm);
        let target = self.norm("draft.fusion.hidden_norm", target_hidden, fusion.hidden_norm);
        let fused = linear("draft.fusion.projection", self.concat("draft.fusion.concat", anchor, target), fusion.projection);
        for (fused_slot, slot) in slots.into_iter().enumerate() {
            let name = |call: &str| format!("draft.fusion.slot{fused_slot}.{call}");
            let bytes = self.hidden() * DType::Bf16.size_bytes();
            let gated = op::elementwise_with_bytes(&name("gate"), &[fused, fusion.gate], REQUESTS, bytes.clone(), bytes, self.hidden(), DType::Bf16);
            let sum = op::add(&name("add"), slot, gated);
            op::store_rows(&name("store"), sum, slot);
        }
        block
    }

    fn concat(&self, name: &str, left: Tensor, right: Tensor) -> Tensor {
        op::elementwise(name, &[left, right], vec![2 * self.hidden()], DType::Bf16)
    }

    fn draft_layer(&self, layer: &Layer, hidden: Tensor, tokens: Tensor) -> Tensor {
        let name = |call: &str| format!("draft.attn.{call}");
        let kind = AttentionKind::Index;
        let input = self.norm(&name("input_norm"), hidden, layer.input_norm);
        let projected = self.project(&name, &layer.attention, kind, input);
        let query = self.store_and_absorb(Pass::Draft, &name, &layer.attention, kind, &projected);
        let attended = op::sparse_mla_request_groups(&name("sparse_mla"), query, tokens, self.local_heads(kind), &self.latent_attention(tokens.last_dim().get()),
            self.engine.draft_tokens, self.model.draft.selected_tokens);
        let output = self.finish_attention(&name, &layer.attention, attended, projected.gate());
        let hidden = op::add(&name("residual_add"), hidden, self.norm(&name("output_norm"), output, layer.output_norm));
        let input = self.norm("draft.ffn.mlp_norm", hidden, layer.mlp_norm);
        let output = self.gated_mlp(&|call| format!("draft.ffn.{call}"), input, layer.gate_up, layer.down);
        op::add("draft.ffn.residual_add", hidden, op::all_reduce("draft.ffn.all_reduce", output, self.group()))
    }

    /// `HYV4DFlyLogitCorrection` and the choice of one slot's token after `previous`. Logits stay split by vocabulary: each GPU offers its
    /// best token. Returns [requests, 1].
    fn correct_slot(&self, slot: u32, weights: &Correction, output: Tensor, logits: Tensor, previous: Tensor, embedding: Tensor) -> Tensor {
        let name = |call: &str| format!("draft.correction.step{slot}.{call}");
        let of_slot = |tensor: Tensor, local: &str| dsl::view_with_rows(tensor, REQUESTS, &name(local));
        let previous = self.embed(&name("embedding"), previous, embedding);
        let hidden = self.norm(&name("hidden_norm"), of_slot(output, "slot_hidden"), weights.hidden_norm);
        let previous = self.norm(&name("embedding_norm"), previous, weights.embedding_norm);
        let low = self.gated_mlp(&name, self.concat(&name("concat"), hidden, previous), weights.gate_up, weights.down);
        let low = op::all_reduce(&name("all_reduce"), low, self.group());
        let low = op::elementwise(&name("slot_scale"), &[low], vec![low.last_dim()], low.dtype());
        let corrected = op::add(&name("add"), of_slot(logits, "slot_logits"), linear(&name("output"), low, weights.output));
        self.best_token(&name, corrected, false)
    }
}
