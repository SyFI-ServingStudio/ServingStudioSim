//! Engram: after the prologue, look up two n-gram hash tables; the entries enter the residual stream before two fixed layers.

use common::Fabric;
use kernel::bridge::DType;
use kernel::Dim;
use language::dsl::{self, Extent, Tensor};
use op::{self, EngramTable, GemmOutput};

use crate::layers::attention::{Geometry, ResidualStream, SublayerInput, ROWS};

/// Output width of wkv: a key per residual stream plus one value (the tensor's shape in the checkpoint; not in the config).
const KEY_VALUE_WIDTH: u32 = 25_600;
const QUANT_BLOCK_SIZE: u32 = 32;

/// Looks up one layer's table: each rank looks up its own heads.
pub fn lookup(layer: u32, geometry: &Geometry, hash_ids: Tensor, table_rows: u64) -> Tensor {
    let model = &geometry.model;
    let table = EngramTable {
        local_heads: model.engram_hash_heads / geometry.tensor_parallel.rank_count,
        head_dim: model.engram_head_dim,
        quant_block_size: QUANT_BLOCK_SIZE,
        table_rows,
        residency: "host_uva",
        hash_heads: None,
        max_rows: None,
        weight_dtype: DType::Fp8E4m3,
    };
    op::engram_lookup(&format!("engram.lookup.layer{layer}"), hash_ids, &table)
}

/// For deployments that do not price the lookup: an unrecorded launch writes the entries. consumed: whether anything reads them later.
pub fn fetch_not_priced(layer: u32, geometry: &Geometry, hash_ids: Tensor, consumed: bool) -> Tensor {
    let model = &geometry.model;
    let heads = model.engram_hash_heads / geometry.tensor_parallel.rank_count;
    let what = if consumed {
        "looks the entries up in the host's table and copies them to the GPU; this deployment does not price the lookup"
    } else {
        "this deployment runs without Engram: nothing looks the entries up, and the projection that would read them is not recorded either"
    };
    dsl::omitted_writer(&format!("engram.fetch.layer{layer}"), &[hash_ids],
        vec![Extent::BatchRows(ROWS), Extent::Fixed(heads.into()), Extent::Fixed(model.engram_head_dim.into())], DType::Bf16, what)
}

/// The block before attention in an Engram layer.
pub struct EngramBlock {
    key_value: Tensor,
    norm: Tensor,
    /// Whether the projection and write-back are priced.
    consumed: bool,
}

impl EngramBlock {
    pub fn new(name: &str, geometry: &Geometry, consumed: bool) -> Self {
        let entry_width = Dim::param("engram_heads", geometry.model.engram_hash_heads) * Dim::param("engram_head_dim", geometry.model.engram_head_dim);
        EngramBlock {
            key_value: dsl::parameter(&format!("{name}.wkv.weight"), vec![Dim::lit(KEY_VALUE_WIDTH), entry_width], DType::Mxfp8E4m3),
            norm: dsl::parameter(&format!("{name}.attn_norm.weight"), vec![geometry.hidden.clone()], DType::Bf16),
            consumed,
        }
    }

    /// Writes the previous sublayer back, adds Engram, and mixes the attention input.
    pub fn forward(&self, geometry: &Geometry, stream: &mut ResidualStream, entries: Tensor) -> SublayerInput {
        stream.streams = geometry.standalone_post("engram.mhc_post", ROWS, stream);
        let width = self.key_value.last_dim();
        let ranks = geometry.tensor_parallel.rank_count;
        let local = op::reshape("engram.local_entries", entries, geometry.row(width.clone() / ranks));
        let entries = if ranks == 1 {
            local
        } else {
            debug_assert_eq!(geometry.tensor_parallel.fabric, Fabric::Nvlink);
            // The gathered entries are ordered by rank; copy them into head order.
            let gathered = op::all_gather_as_all_reduce("engram.all_gather", local, geometry.tensor_parallel);
            op::row_stream("engram.gather_copy", ROWS, &[gathered], &[("entries", vec![width], gathered.dtype())])[0]
        };
        if self.consumed {
            let quantized = geometry.gemm_input("engram.entries.mxfp8", entries);
            let key_value = op::gemm("engram.wkv", quantized, self.key_value.transposed(), GemmOutput::New);
            if geometry.vllm().is_some() {
                stream.streams = op::row_stream("engram.post_wkv", ROWS, &[key_value, stream.streams], &[("streams", geometry.stream_row(), stream.streams.dtype())])[0];
            } else {
                op::engram_gate("engram.gate", key_value, stream.streams, geometry.max_num_batched_tokens.max(geometry.max_rank_rows));
            }
        }
        geometry.standalone_pre("engram", stream, Some(self.norm), geometry.max_rank_rows)
    }
}
