//! When an engine launches FlashInfer's fused all-reduce. The kernel takes any message its workspace holds; the engine sizes that workspace and
//! launches something else above it, so the rule is stated here and L1 `all_reduce_fusion` / `all_reduce_residual_rms_norm` get the token count.

use common::gpu::compute_capability;
use kernel::bridge::DType;
use kernel::kernels::all_reduce_fusion::unmeasured_tp;

/// The most rows an engine puts through one fused all-reduce.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FusedAllReduceLimit {
    /// vLLM: as many as fit a message size set per GPU and TP ([`vllm_max_message_bytes`]).
    VllmMessageSize,
    /// This many, whatever their size (SGLang).
    Rows(u32),
}

impl FusedAllReduceLimit {
    pub(crate) fn rows(self, gpu_name: &str, rank_count: u32, hidden: u32, dtype: DType) -> u32 {
        match self {
            FusedAllReduceLimit::Rows(rows) => rows,
            FusedAllReduceLimit::VllmMessageSize => {
                let bytes = vllm_max_message_bytes(gpu_name, rank_count)
                    .unwrap_or_else(|| panic!("vLLM has no FlashInfer all-reduce budget for {gpu_name} at TP {rank_count} (or gpu/spec.json has no compute capability for it)"));
                (bytes / (u64::from(hidden) * u64::from(dtype.size_bytes()))) as u32
            }
        }
    }
}

/// `FI_ALLREDUCE_FUSION_MAX_SIZE_MB` (vLLM c5db9bd, `compilation/passes/fusion/allreduce_rms_fusion.py:104-128`), in bytes. vLLM keys it by the
/// exact compute capability, so SM103 (B300) is not SM100 (B200, GB200). None where vLLM does not fuse: a TP or GPU without an entry, or a GPU
/// without a compute capability in gpu/spec.json. TP16 is multi-node MNNVL.
fn vllm_max_message_bytes(gpu_name: &str, rank_count: u32) -> Option<u64> {
    let kib: u64 = match (compute_capability(gpu_name)?, rank_count) {
        ((9, 0), 2) => 64 * 1024,
        ((9, 0), 4) => 2 * 1024,
        ((9, 0), 8) => 512,
        ((10, 0), 2) => 64 * 1024,
        ((10, 0), 4) => 32 * 1024,
        ((10, 0), 8) => 1024,
        ((10, 0), 16) => 64 * 1024,
        ((10, 3), 2 | 4 | 16) => 64 * 1024,
        ((10, 3), 8) => 4 * 1024,
        ((10, 7), 2 | 4) => 64 * 1024,
        ((10, 7), 8) => 2 * 1024,
        _ => return None,
    };
    Some(kib * 1024)
}

/// Why a fused all-reduce with these backends cannot be modeled for this TP, if it cannot: a backend's runner does not measure it, or vLLM has
/// no message limit for it on this GPU. An arch that takes its TP from a parameter checks this first.
pub fn fused_all_reduce_refusal(backends: &[&str], gpu_name: &str, rank_count: u32) -> Option<String> {
    unmeasured_tp(backends, gpu_name, rank_count).or_else(|| {
        vllm_max_message_bytes(gpu_name, rank_count).is_none().then(|| format!("vLLM has no FlashInfer all-reduce budget for {gpu_name} at TP {rank_count}"))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: u64 = 1024 * 1024;

    #[test]
    fn vllm_limits_the_message_by_exact_compute_capability() {
        for (gpu, tp, bytes) in [("NVIDIA B200", 4, 32 * MIB), ("NVIDIA GB200", 8, MIB), ("NVIDIA B300", 4, 64 * MIB), ("NVIDIA B300", 8, 4 * MIB), ("NVIDIA H200", 8, MIB / 2)] {
            assert_eq!(vllm_max_message_bytes(gpu, tp), Some(bytes), "{gpu} TP{tp}");
        }
        assert_eq!(vllm_max_message_bytes("NVIDIA A100", 4), None);
    }

    /// 2 MiB, 0.5 MiB and 64 MiB over 6144 bf16 values, and 32 MiB over 5120 (not a whole number of rows).
    #[test]
    fn the_message_limit_becomes_whole_rows() {
        let rows = |gpu, tp, hidden| FusedAllReduceLimit::VllmMessageSize.rows(gpu, tp, hidden, DType::Bf16);
        assert_eq!([4, 8, 2].map(|tp| rows("NVIDIA H200", tp, 6144)), [170, 42, 5461]);
        assert_eq!([4, 8].map(|tp| rows("NVIDIA B200", tp, 6144)), [2730, 85]);
        assert_eq!(rows("NVIDIA B200", 4, 5120), 3276);
        assert_eq!(FusedAllReduceLimit::Rows(2048).rows("NVIDIA B200", 8, 6144, DType::Bf16), 2048);
    }

    /// The runner refuses messages over vLLM's limit, so its table and this one must agree.
    #[test]
    fn the_mnnvl_runner_has_the_same_limits() {
        let runner = include_str!("../../profiling/runners/comm/flashinfer_mnnvl.py");
        for (table, gpu) in [("SM100_MAX_SIZE_MB", "NVIDIA B200"), ("SM103_MAX_SIZE_MB", "NVIDIA B300")] {
            let start = format!("\n{table}: dict[int, float] = {{");
            let entries = runner.split_once(&start).and_then(|(_, rest)| rest.split_once('}')).unwrap_or_else(|| panic!("{table} is not in the runner")).0;
            for entry in entries.split(',') {
                let (tp, mib) = entry.split_once(':').unwrap();
                let bytes = (mib.trim().parse::<f64>().unwrap() * MIB as f64) as u64;
                assert_eq!(vllm_max_message_bytes(gpu, tp.trim().parse().unwrap()), Some(bytes), "{table} TP{tp}");
            }
        }
    }

    #[test]
    fn a_tp_that_cannot_be_modeled_is_refused_with_its_reason() {
        let refusal = |backend, gpu, tp| fused_all_reduce_refusal(&[backend], gpu, tp);
        assert_eq!(refusal("flashinfer_trtllm", "NVIDIA B200", 8), None);
        assert_eq!(refusal("flashinfer_mnnvl", "NVIDIA GB200", 16), None);
        assert!(refusal("flashinfer_trtllm", "NVIDIA B200", 16).unwrap().contains("measured at TP [2, 4, 8]"));
        assert!(refusal("flashinfer_trtllm", "NVIDIA A100", 4).unwrap().contains("no FlashInfer all-reduce budget"));
    }
}
