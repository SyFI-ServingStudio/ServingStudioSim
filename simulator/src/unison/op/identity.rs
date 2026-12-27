//! 不发射 kernel 的张量换看法。

use crate::timing::bridge::DType;
use crate::unison::dsl::{self, CallKind, Extent, Tensor};

/// 同一块数据换个 shape / dtype 看，不发射 kernel、不分配。用在 kernel 之间的约定上：量化并进了产生 input 的那次发射
/// （norm 或 attention 的 epilogue 直接写出下游要的格式，L1 没有单独计价）、收到的各 rank 的列拼成完整的一行。
pub fn viewed_as(name: &str, input: Tensor, shape: Vec<Extent>, dtype: DType) -> Tensor {
    let output = dsl::uninitialized_activation(&format!("{name}.output"), shape, dtype, false);
    dsl::record_call(CallKind::Identity, name, vec![input], vec![output], None);
    output
}

/// [`viewed_as`] 只换 dtype。
pub fn quantized_by_producer(name: &str, input: Tensor, dtype: DType) -> Tensor {
    viewed_as(name, input, input.shape(), dtype)
}
