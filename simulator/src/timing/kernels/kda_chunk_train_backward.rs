//! `kda_chunk_train_backward`：KDA（Kimi Delta Attention）chunk 形式的训练反向，一次调用。
//!
//! 读 forward 的 query / key / value / beta / 每通道 gate、输出梯度，以及每段末状态的梯度（CP 下由后面各 rank 交换来的
//! dht）；写 query / key / value / beta / gate 的梯度和每段初始状态的梯度（dh0，交给前面的 rank）。对应 FLA 的
//! `chunk_kda_bwd`（重算 chunk 内的 w/u/A，再做逆向的段间状态扫描）。
//!
//! 训练 kernel，Rust 侧先定契约：Python 的 `KdaChunkTrainBackwardArgs` 以后照这里的 payload 字段
//! （backend, num_sequences, sequence_length, num_heads, head_dim, dtype）实现 runner。
//!
//! 训练批次没有 decode 行，每段等长（CP zigzag 下每个 rank 持有两段等长的序列块），所以 Input 是
//! (段数, 每段长度)：段内的逆向状态扫描是关键路径（约 sequence_length / 64 个 chunk），段数是并行度。

use crate::timing::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::timing::cache::{CacheKind, Extrapolation};
use crate::timing::kernels::engine::{register_kernel, KernelSpec};
use crate::timing::sweep::{Axis, SweepGrid};
use crate::timing::{Dim, KernelConfig, SweepCoords};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct KdaChunkTrainBackwardKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    /// 这个 rank 上的 KDA 头数（CP 不切头，GLM-5.3-Flash 是 64）。
    pub num_heads: Dim,
    /// K = V 的 head dim（128）。
    pub head_dim: Dim,
    #[compute_dtype]
    pub dtype: DType,
}

#[derive(Clone, SweepCoords, serde::Serialize, serde::Deserialize)]
pub struct KdaChunkTrainBackwardKernelInput {
    /// 这次调用的等长段数（varlen 打包在一次调用里）。
    pub num_sequences: u32,
    /// 每段 token 数。
    pub sequence_length: u32,
}

pub struct KdaChunkTrainBackwardSpec;

impl KernelSpec for KdaChunkTrainBackwardSpec {
    type Config = KdaChunkTrainBackwardKernelConfig;
    type Input = KdaChunkTrainBackwardKernelInput;

    const KIND: KernelKind = "kda_chunk_train_backward";

    fn sweep_grid(_config: &Self::Config) -> SweepGrid {
        // 段数 1 .. 8；每段 64（一个 chunk）.. 65536 token。
        // 段数上界 8：总 token 数（段数 × 每段长度）到 2^20 时，cuDNN KDA 的 autograd backward 在 B200（180 GB）上 OOM
        // ——q/k/v/gate 及其梯度、输出和输出梯度是 10 份 2^20 × 64 头 × 128 × 2 B = 16 GiB，再加 forward 存的每 chunk
        // fp32 状态（2^14 chunk × 64 头 × 128 × 128 × 4 B = 64 GiB），这些都是 backward 必需的，runner 没有多分配。
        // 8 × 65536 = 2^19 能放下。训练里每 rank 一次调用远到不了 2^20：GLM-5.3-Flash 128k / 256k、CP8 时每 rank
        // 是 2 段（zigzag）× 8192 / 16384 token，不开 CP 的 256k 也只是 1 段 × 2^18。超出网格按两轴乘积外推。
        SweepGrid::new(vec![Axis::pow2(0, 3), Axis::pow2(6, 16)])
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        // 总 chunk 数 = 段数 × 每段长度 / 64：两个轴相乘就是工作量。
        CacheKind::Cache2DLinear(Extrapolation::Product)
    }

    fn enumerate(config: &Self::Config, grid: &SweepGrid, backend: &'static str) -> Vec<ArgsPayload> {
        grid.expand_2d(|num_sequences, sequence_length| {
            ArgsPayload::new()
                .with("backend", backend)
                .with("num_sequences", num_sequences as u32)
                .with("sequence_length", sequence_length as u32)
                .with("num_heads", config.num_heads.get())
                .with("head_dim", config.head_dim.get())
                .with("dtype", config.dtype.as_str())
        })
    }
}

register_kernel!(KdaChunkTrainBackwardKernel, KdaChunkTrainBackwardSpec);

#[cfg(test)]
mod tests {
    use super::{KdaChunkTrainBackwardKernelConfig, KdaChunkTrainBackwardKernelInput, KdaChunkTrainBackwardSpec};
    use crate::timing::bridge::DType;
    use crate::timing::kernels::engine::KernelSpec;
    use crate::timing::{Dim, SlotInput, SweepCoords};

    fn config() -> KdaChunkTrainBackwardKernelConfig {
        KdaChunkTrainBackwardKernelConfig { backends: vec!["placeholder"], gpu_name: "B200".to_string(), num_heads: Dim::lit(64), head_dim: Dim::lit(128), dtype: DType::Bf16 }
    }

    #[test]
    fn sweep_grid_has_expected_points() {
        let grid = KdaChunkTrainBackwardSpec::sweep_grid(&config());
        assert_eq!(grid.axes().len(), 2);
        assert_eq!(grid.axes()[0].len(), 4);
        assert_eq!(grid.axes()[1].len(), 11);
    }

    #[test]
    fn input_projects_to_both_axes_and_converts_to_slot_input() {
        let input = KdaChunkTrainBackwardKernelInput { num_sequences: 2, sequence_length: 8192 };
        assert_eq!(&*input.coords(), &[2.0, 8192.0]);
        assert!(matches!(SlotInput::from(input), SlotInput::KdaChunkTrainBackward(_)));
    }

    /// 线上字段是给 Python `KdaChunkTrainBackwardArgs` 的契约。
    #[test]
    fn enumerate_emits_contract_fields() {
        let config = config();
        let payloads = KdaChunkTrainBackwardSpec::enumerate(&config, &KdaChunkTrainBackwardSpec::sweep_grid(&config), "placeholder");
        let mut fields: Vec<&str> = payloads[0].fields().keys().map(String::as_str).collect();
        fields.sort_unstable();
        let mut expected = vec!["backend", "num_sequences", "sequence_length", "num_heads", "head_dim", "dtype"];
        expected.sort_unstable();
        assert_eq!(fields, expected);
        assert_eq!(payloads[0].backend(), Some("placeholder"));
    }
}
