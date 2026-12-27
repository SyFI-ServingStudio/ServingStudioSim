//! Engram：prologue 之后查两张 n-gram 哈希表，查到的条目在两个固定的层前面写进残差流。

use crate::common::Fabric;
use crate::timing::bridge::DType;
use crate::timing::Dim;
use crate::unison::dsl::{self, Extent, Tensor};
use crate::unison::op::{self, EngramTable, GemmOutput};

use super::attention::{Geometry, ResidualStream, SublayerInput, ROWS};

/// wkv 的输出宽度：每路残差流的 key 加一份 value（checkpoint 里张量的 shape，config 没写）。
const KEY_VALUE_WIDTH: u32 = 25_600;
const QUANT_BLOCK_SIZE: u32 = 32;

/// 查一层的表：每个 rank 查自己的那几个头。
pub fn lookup(layer: u32, geometry: &Geometry, hash_ids: Tensor, table_rows: u64) -> Tensor {
    let model = &geometry.model;
    let table = EngramTable {
        local_heads: model.engram_hash_heads / geometry.tensor_parallel.rank_count,
        head_dim: model.engram_head_dim,
        quant_block_size: QUANT_BLOCK_SIZE,
        table_rows,
        residency: "host_uva",
        weight_dtype: DType::Fp8E4m3,
    };
    op::engram_lookup(&format!("engram.lookup.layer{layer}"), hash_ids, &table)
}

/// 没有建模查表的部署（DeepInfer 从 host 走 RDMA 取）里，查到的条目当作已经在显存里。
pub fn fetched_elsewhere(layer: u32, geometry: &Geometry) -> Tensor {
    let model = &geometry.model;
    let heads = model.engram_hash_heads / geometry.tensor_parallel.rank_count;
    dsl::uninitialized_activation(&format!("engram.entries.layer{layer}"),
        vec![Extent::BatchRows(ROWS), Extent::Fixed(heads.into()), Extent::Fixed(model.engram_head_dim.into())], DType::Bf16, false)
}

/// 一个 Engram 层里 attention 前面的一块。
pub struct EngramBlock {
    key_value: Tensor,
    norm: Tensor,
    /// 投影和写回算不算。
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

    /// 写回上一个子层、加上 Engram、再混出 attention 的输入。
    pub fn forward(&self, geometry: &Geometry, stream: &mut ResidualStream, entries: Tensor) -> SublayerInput {
        stream.streams = geometry.standalone_post("engram.mhc_post", ROWS, stream);
        let width = self.key_value.last_dim();
        let ranks = geometry.tensor_parallel.rank_count;
        let local = op::viewed_as("engram.local_entries", entries, geometry.row(width.clone() / ranks), entries.dtype());
        let entries = if ranks == 1 {
            local
        } else {
            debug_assert_eq!(geometry.tensor_parallel.fabric, Fabric::Nvlink);
            // 收齐后是按 rank 排的，再拷成按头排。
            let gathered = op::all_gather_as_all_reduce("engram.all_gather", local, geometry.tensor_parallel);
            op::row_stream("engram.gather_copy", ROWS, &[gathered], &[("entries", vec![width], gathered.dtype())])[0]
        };
        if self.consumed {
            let quantized = op::quantized_by_producer("engram.entries.mxfp8", entries, DType::Mxfp8E4m3);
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
