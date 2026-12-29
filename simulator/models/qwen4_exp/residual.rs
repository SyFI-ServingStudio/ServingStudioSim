//! The residual streams: the low-rank hyper-connection between sublayers, and the per-layer n-gram embedding (PLE) added to them.

use crate::config::{PleTableResidency, Qwen4ExpModelCfg};
use kernel::Dim;
use language::batch::RowCountSource;
use language::dsl::{self, Extent, Tensor};
use op::{self, GemmOutput, PendingCombine, PleShortConvRequests, RowGatherTable};

use super::batch::{EAGER_ROWS, NGRAM_REQUESTS, SHORT_CONV_CLASSES};
use super::{linear_weight, ACTIVATION};

/// The down projection's output width is padded to a multiple of this (vLLM's `pad_size`).
const DOWN_WIDTH_ALIGN: u32 = 16;

/// The residual streams [PaddedTokens, stream_count·hidden], and the last sublayer's output not yet written back.
#[derive(Clone, Copy)]
pub struct ResidualStreams {
    pub streams: Tensor,
    pub pending: Option<PendingCombine>,
}

/// The HC module before a sublayer: writes the previous sublayer's output back and normalizes the streams, computes a gate per stream
/// with a low-rank projection, and averages the streams by those weights into the sublayer's input.
pub struct HyperConnection {
    name: String,
    norm: Tensor,
    down: Tensor,
    up: Tensor,
    low_rank: Dim,
    stream_count: u32,
    /// Also computes the logits that write the next sublayer's output back to the streams. The last module has no sublayer after it.
    injects: bool,
}

impl HyperConnection {
    /// `weights` prefixes the weight names, `name` the call names.
    pub fn new(weights: &str, name: &str, model: &Qwen4ExpModelCfg, injects: bool) -> Self {
        let (hidden, low_rank) = (Dim::param("hidden", model.hidden), Dim::param("hc_low_rank", model.hc_lowrank));
        let streams = hidden.clone() * model.hc_count;
        let down_width = if injects { (model.hc_lowrank + model.hc_count).next_multiple_of(DOWN_WIDTH_ALIGN).into() } else { low_rank.clone() };
        HyperConnection {
            name: name.to_string(),
            norm: dsl::parameter(&format!("{weights}.{name}.norm.weight"), vec![model.hc_count.into(), hidden], ACTIVATION),
            down: linear_weight(&format!("{weights}.{name}.down"), down_width, streams.clone()),
            up: linear_weight(&format!("{weights}.{name}.up"), streams, low_rank.clone()),
            low_rank,
            stream_count: model.hc_count,
            injects,
        }
    }

    /// Returns the sublayer's input [PaddedTokens, hidden] and the logits for writing its output back.
    fn mix(&self, residual: ResidualStreams) -> (Tensor, Option<Tensor>) {
        let call = |step: &str| format!("{}.{step}", self.name);
        let normed = match residual.pending {
            Some(pending) => op::hc_combine_norm(&call("combine_norm"), pending, residual.streams, self.norm),
            None => op::grouped_rms_norm(&call("grouped_norm"), residual.streams, self.norm),
        };
        let projected = op::gemm(&call("down"), normed, self.down.transposed(), GemmOutput::New);
        // The last module writes nothing back, so its projection has no injection columns.
        let injection = self.injects.then(|| ("injection", self.stream_count.into()));
        dsl::define_parts(projected, &[("low_rank", self.low_rank.clone())].into_iter().chain(injection).collect::<Vec<_>>());
        let activated = op::scaled_silu(&call("silu"), dsl::part(projected, "low_rank"));
        let gate = op::gemm(&call("up"), activated, self.up.transposed(), GemmOutput::New);
        (op::hc_gate_mix(&call("gate_mix"), normed, gate, self.stream_count), self.injects.then(|| dsl::part(projected, "injection")))
    }

    /// Mixes the input and runs the sublayer; its output is left for the next HC module to write back.
    pub fn around(&self, residual: ResidualStreams, sublayer: impl FnOnce(Tensor) -> Tensor) -> ResidualStreams {
        let (input, injection) = self.mix(residual);
        ResidualStreams { streams: residual.streams, pending: Some(PendingCombine { sublayer_output: sublayer(input), injection }) }
    }

    /// The last module: mixes the streams into one hidden.
    pub fn merge(&self, residual: ResidualStreams) -> Tensor {
        assert!(!self.injects, "{}: no sublayer follows this module", self.name);
        self.mix(residual).0
    }
}

/// The n-gram embedding: looks up each token's embedding in a large table, adds it to the streams through a gate and a short convolution.
pub struct NgramEmbedding {
    table: RowGatherTable,
    residency: PleTableResidency,
    key_value_proj: Tensor,
    conv_state: Tensor,
    model: Qwen4ExpModelCfg,
}

impl NgramEmbedding {
    pub fn new(layer: usize, model: &Qwen4ExpModelCfg, residency: PleTableResidency) -> Self {
        let hidden = Dim::param("hidden", model.hidden);
        let streams = hidden.clone() * model.hc_count;
        let heads = (model.ngram_size - 1) * model.heads_per_ngram;
        assert_eq!(model.ple_embed_dim % heads, 0, "ple_embed_dim {} should be divisible by {heads} heads", model.ple_embed_dim);
        let table_rows = u32::try_from(model.ple_table_rows).expect("the n-gram table's row count overflows u32");
        let state_shape = vec![Extent::BatchRows(RowCountSource::Requests), Extent::Fixed(streams.clone()), Extent::Fixed(model.ple_conv_state_len().into())];
        NgramEmbedding {
            table: RowGatherTable {
                table: dsl::parameter(&format!("layers.{layer}.ple.table"), vec![table_rows.into(), (model.ple_embed_dim / heads).into()], model.ple_table_dtype),
                heads,
                residency: residency.as_str().to_string(),
            },
            residency,
            key_value_proj: linear_weight(&format!("layers.{layer}.ple.kv_proj"), streams + hidden, model.ple_embed_dim.into()),
            conv_state: dsl::request_state(&format!("layers.{layer}.ple.conv_state"), state_shape, ACTIVATION),
            model: model.clone(),
        }
    }

    /// The streams must be up to date first: a pending sublayer output is written back here, so the next HC module has none to write.
    pub fn add_to(&self, residual: ResidualStreams, token_ids: Tensor) -> ResidualStreams {
        let (streams, stream_count) = (residual.streams, self.model.hc_count);
        let embed_dim = Dim::param("ple_embed_dim", self.model.ple_embed_dim);
        let eager_ids = dsl::view_with_rows(token_ids, EAGER_ROWS, "ple.token_ids");
        let row_ids = op::ple_ngram_ids("ple.ngram_ids", eager_ids, NGRAM_REQUESTS, self.model.ngram_size - 1, self.model.heads_per_ngram);
        let mut looked_up = op::embedding_row_gather("ple.lookup", row_ids, &self.table);
        if let Some(pending) = residual.pending {
            op::hc_combine("ple.combine", pending, streams, stream_count);
        }
        if self.residency == PleTableResidency::HostUva {
            // The prefetch buffer is copied into the graph's own storage.
            looked_up = op::elementwise("ple.finalize_copy", &[looked_up], vec![embed_dim.clone()], looked_up.dtype());
        }
        let mut embedding = dsl::view_with_rows(looked_up, RowCountSource::PaddedTokens, "ple.graph_embedding");
        if embedding.dtype() != ACTIVATION {
            for step in ["ple.dequant_cast", "ple.dequant_scale"] {
                embedding = op::elementwise(step, &[embedding], vec![embed_dim.clone()], ACTIVATION);
            }
        }
        let key_value = op::gemm("ple.kv_proj", embedding, self.key_value_proj.transposed(), GemmOutput::New);
        dsl::define_parts(key_value, &[("key", streams.last_dim()), ("value", Dim::param("hidden", self.model.hidden))]);
        let gated = op::ple_gate("ple.gate", dsl::part(key_value, "key"), dsl::part(key_value, "value"), streams, stream_count);
        for class in &SHORT_CONV_CLASSES {
            let launch = PleShortConvRequests { mode: class.mode, requests: class.requests(), tokens_per_request: class.tokens_per_request() };
            dsl::when(&class.is_present(), || {
                op::ple_short_conv(&format!("ple.conv_{}", class.mode), gated, streams, self.conv_state, self.model.ple_conv_dilation(), launch)
            });
        }
        ResidualStreams { streams, pending: None }
    }
}
