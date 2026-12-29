//! FP8 block-sparse MQA over one shared K/V vector. The row key distinguishes
//! independent decode requests, verify groups sharing pages, and a prefill
//! chunk (B200, 72 rows/32K/H128: 172.3 us independent vs 161.4 us grouped
//! by nine). A prefill chunk's second cache axis is its prefix before the
//! chunk, not the final length: every grid point is a physically legal chunk.
use crate::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::cache::{CacheKind, Extrapolation};
use crate::kernels::engine::{KernelSpec, OffGrid, PastGrid, register_kernel};
use crate::sweep::{Axis, Coords, SweepGrid};
use crate::{Dim, KernelConfig, SweepCoords};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct SparseSharedKvMqaAttentionKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    pub num_q_heads: Dim,
    pub qk_dim: Dim,
    pub rope_dim: Dim,
    pub v_dim: Dim,
    pub block_size: u32,
    pub top_k_blocks: u32,
    /// 1 for decode, verifier width for verify, 0 for one prefill chunk.
    pub rows_per_request: u32,
    #[compute_dtype]
    pub q_dtype: DType,
    #[kv_dtype]
    pub kv_dtype: DType,
}

#[derive(Clone, Debug, SweepCoords, serde::Serialize, serde::Deserialize)]
pub struct SparseSharedKvMqaAttentionKernelInput {
    pub num_rows: u32,
    /// End context, including the query rows of the group.
    pub context_len: u32,
}

const MAX_ROWS: u32 = 16384;
const MAX_CONTEXT: u32 = 1048576;
const ROWS: [u32; 18] = [
    1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256, 512, 1024, 2048, 4096, MAX_ROWS,
];

/// The official MSA v2 Q8KV8 attention (`msa2_env` profiler image). Its
/// plan picks the decode or paged prefill kernel itself, so it serves decode,
/// verify and prefill row keys alike.
pub const MSA2_OFFICIAL: &str = "msa2_official_q8kv8";
/// Rows up to which the official SM100 plan runs its decode kernel whatever
/// the query lengths (`_dispatch.Q8KV8_DECODE_ANY_QUERY_ROWS`, MSA nv_dev 8d4b5a10).
const MSA2_DECODE_ANY_QUERY_ROWS: u32 = 128;

pub struct SparseSharedKvMqaAttentionSpec;
impl KernelSpec for SparseSharedKvMqaAttentionSpec {
    type Config = SparseSharedKvMqaAttentionKernelConfig;
    type Input = SparseSharedKvMqaAttentionKernelInput;
    const KIND: KernelKind = "sparse_shared_kv_mqa_attention";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::ByInput(Self::off_grid);

    fn sweep_grid(c: &Self::Config) -> SweepGrid {
        let mut rows = ROWS.to_vec();
        if c.rows_per_request > 1 && c.rows_per_request <= MAX_ROWS {
            rows.push(c.rows_per_request);
        }
        // Bracket just the *prefill* split-count switches and first vendor CTA
        // waves; don't smooth a discontinuity into its neighbouring intervals.
        // At H128, R149 and R300 interpolated 24% and 17% too fast on B200.
        if c.rows_per_request == 0 {
            if let Some(sms) = common::gpu::sm_count(&c.gpu_name) {
                let head_groups = c.num_q_heads.get().div_ceil(32).max(1);
                for split in [1, 2, 4, 8, 16, 32] {
                    let last = sms / (head_groups * split);
                    if last > 0 {
                        rows.extend([last, last + 1]);
                    }
                }
                for wave in [1, 2, 3, 4] {
                    rows.extend([sms * wave, sms * wave + 1]);
                }
            }
            // The official MSA v2 plan switches a chunk from its decode to its
            // paged prefill kernel past 128 rows on SM100
            // (`_dispatch.Q8KV8_DECODE_ANY_QUERY_ROWS`); on SM103 at the SM
            // count, which the wave points above already bracket.
            if c.backends.contains(&MSA2_OFFICIAL)
                && common::gpu::compute_capability(&c.gpu_name) == Some((10, 0))
            {
                rows.extend([MSA2_DECODE_ANY_QUERY_ROWS, MSA2_DECODE_ANY_QUERY_ROWS + 1]);
            }
        }
        rows.sort_unstable();
        rows.dedup();
        let mut context = vec![
            if c.rows_per_request == 0 { 0 } else { 1 },
            64,
            256,
            1024,
            c.top_k_blocks
                .saturating_mul(c.block_size)
                .clamp(1, MAX_CONTEXT),
            8192,
            32768,
            262144,
            MAX_CONTEXT,
        ];
        context.sort_unstable();
        context.dedup();
        SweepGrid::new(vec![Axis::values(rows), Axis::values(context)])
    }

    fn cache_kind(_: &'static str) -> CacheKind {
        CacheKind::Cache2DLinear(Extrapolation::Product)
    }

    fn cache_coords(c: &Self::Config, input: &Self::Input) -> Coords {
        if c.rows_per_request == 0 {
            Coords::new([
                f64::from(input.num_rows),
                f64::from(input.context_len.saturating_sub(input.num_rows)),
            ])
        } else {
            input.coords()
        }
    }

    /// The geometry the runner profiles (`profiling/runners/attention/sparse_shared_kv_mqa_attention.py`); no row can exist for another.
    fn validate_config(c: &Self::Config) -> anyhow::Result<()> {
        let (heads, head) = (c.num_q_heads.get(), (c.qk_dim.get(), c.rope_dim.get(), c.v_dim.get()));
        anyhow::ensure!(
            head == (256, 64, 192) && matches!(heads, 16 | 128) && c.block_size == 16 && c.top_k_blocks > 0,
            "profiled geometry is 16 or 128 heads, QK256/rope64/V192 and 16-token blocks; got {heads} heads, {head:?}, {}-token blocks, top {}",
            c.block_size, c.top_k_blocks
        );
        anyhow::ensure!((c.q_dtype, c.kv_dtype) == (DType::Fp8E4m3, DType::Fp8E4m3), "queries and cache must be FP8 E4M3");
        Ok(())
    }

    /// The official MSA v2 wrapper is built for 128 heads, QK256/rope64/V192,
    /// 16-token blocks and at most 128 selected blocks
    /// (`profiling/runners/attention/sparse_shared_kv_mqa_attention.py`); any other
    /// configuration leaves it without coverage, so best-of takes the others.
    fn backend_runs(c: &Self::Config, backend: &'static str, _spec: &ArgsPayload) -> bool {
        backend != MSA2_OFFICIAL
            || ((
                c.num_q_heads.get(),
                c.qk_dim.get(),
                c.rope_dim.get(),
                c.v_dim.get(),
                c.block_size,
            ) == (128, 256, 64, 192, 16)
                && c.top_k_blocks <= 128)
    }

    fn enumerate(c: &Self::Config, grid: &SweepGrid, backend: &'static str) -> Vec<ArgsPayload> {
        grid.expand_2d(|r, k| {
            let r = r as u32;
            ArgsPayload::new()
                .with("backend", backend)
                .with("num_rows", r)
                .with(
                    "context_len",
                    k as u32 + if c.rows_per_request == 0 { r } else { 0 },
                )
                .with("num_q_heads", c.num_q_heads.get())
                .with("qk_dim", c.qk_dim.get())
                .with("rope_dim", c.rope_dim.get())
                .with("v_dim", c.v_dim.get())
                .with("block_size", c.block_size)
                .with("top_k_blocks", c.top_k_blocks)
                .with("rows_per_request", c.rows_per_request)
                .with("q_dtype", c.q_dtype.as_str())
                .with("kv_dtype", c.kv_dtype.as_str())
        })
    }
}

impl SparseSharedKvMqaAttentionSpec {
    fn off_grid(c: &<Self as KernelSpec>::Config, _grid: &SweepGrid, i: &<Self as KernelSpec>::Input, _: &'static str) -> OffGrid<<Self as KernelSpec>::Input> {
        let prefill = c.rows_per_request == 0;
        let prefix = if prefill {
            i.context_len.saturating_sub(i.num_rows)
        } else {
            i.context_len
        };
        if i.num_rows <= MAX_ROWS {
            // A row reads its `top_k_blocks` blocks whatever the context: B200
            // rows at 262144 and 1048576 tokens are within 6%.
            return if prefix > MAX_CONTEXT { OffGrid::Edge } else { OffGrid::Trend };
        }
        let mut pieces = Vec::new();
        let mut done = 0;
        while done < i.num_rows {
            let n = (i.num_rows - done).min(MAX_ROWS);
            let end = if prefill {
                prefix.saturating_add(done + n)
            } else {
                prefix
            };
            pieces.push(SparseSharedKvMqaAttentionKernelInput {
                num_rows: n,
                context_len: end,
            });
            done += n;
        }
        OffGrid::Launches(pieces)
    }
}
register_kernel!(
    SparseSharedKvMqaAttentionKernel,
    SparseSharedKvMqaAttentionSpec
);

#[cfg(test)]
mod tests {
    use super::*;
    fn cfg(group: u32) -> SparseSharedKvMqaAttentionKernelConfig {
        SparseSharedKvMqaAttentionKernelConfig {
            backends: vec!["triton"],
            gpu_name: "NVIDIA B200".into(),
            num_q_heads: 16.into(),
            qk_dim: 256.into(),
            rope_dim: 64.into(),
            v_dim: 192.into(),
            block_size: 16,
            top_k_blocks: 128,
            rows_per_request: group,
            q_dtype: DType::Fp8E4m3,
            kv_dtype: DType::Fp8E4m3,
        }
    }
    #[test]
    fn grid_covers_modes_and_matches_python_fields() {
        for group in [0, 1, 9] {
            let cfg = cfg(group);
            let specs = SparseSharedKvMqaAttentionSpec::enumerate(
                &cfg,
                &SparseSharedKvMqaAttentionSpec::sweep_grid(&cfg),
                "triton",
            );
            assert!(specs.len() <= 500);
            assert_eq!(
                specs[0]
                    .fields()
                    .keys()
                    .map(String::as_str)
                    .collect::<Vec<_>>(),
                [
                    "backend",
                    "block_size",
                    "context_len",
                    "kv_dtype",
                    "num_q_heads",
                    "num_rows",
                    "q_dtype",
                    "qk_dim",
                    "rope_dim",
                    "rows_per_request",
                    "top_k_blocks",
                    "v_dim"
                ]
            );
        }
    }
    #[test]
    fn official_msa2_runs_only_its_geometry() {
        let spec = ArgsPayload::new();
        let mut c = cfg(9);
        assert!(!SparseSharedKvMqaAttentionSpec::backend_runs(&c, MSA2_OFFICIAL, &spec));
        assert!(SparseSharedKvMqaAttentionSpec::backend_runs(&c, "triton", &spec));
        c.num_q_heads = 128.into();
        assert!(SparseSharedKvMqaAttentionSpec::backend_runs(&c, MSA2_OFFICIAL, &spec));
        c.top_k_blocks = 256;
        assert!(!SparseSharedKvMqaAttentionSpec::backend_runs(&c, MSA2_OFFICIAL, &spec));
    }

    #[test]
    fn official_msa2_prefill_grid_brackets_its_family_switch() {
        let rows = |c: &SparseSharedKvMqaAttentionKernelConfig| {
            SparseSharedKvMqaAttentionSpec::sweep_grid(c).axes()[0]
                .iter()
                .map(|&r| r as u32)
                .collect::<Vec<_>>()
        };
        let mut c = cfg(0);
        assert!(!rows(&c).contains(&129));
        c.backends = vec!["triton", MSA2_OFFICIAL];
        assert!(rows(&c).contains(&128) && rows(&c).contains(&129));
        // Verify keys keep their grid; SM103 brackets the switch at its SM count.
        c.rows_per_request = 9;
        assert!(!rows(&c).contains(&129));
    }
    #[test]
    fn off_grid_prefill_preserves_prefix_of_later_piece() {
        let x = SparseSharedKvMqaAttentionKernelInput {
            num_rows: MAX_ROWS + 5,
            context_len: MAX_ROWS + 42,
        };
        let OffGrid::Launches(pieces) =
            SparseSharedKvMqaAttentionSpec::off_grid(&cfg(0), &SparseSharedKvMqaAttentionSpec::sweep_grid(&cfg(0)), &x, "triton")
        else {
            panic!("expected split")
        };
        assert_eq!(
            (pieces[0].num_rows, pieces[0].context_len),
            (MAX_ROWS, MAX_ROWS + 37)
        );
        assert_eq!(
            (pieces[1].num_rows, pieces[1].context_len),
            (5, MAX_ROWS + 42)
        );
    }

    /// A context past the grid holds the edge, which flags it; also when the rows are split.
    #[test]
    fn a_context_past_the_grid_is_not_taken_for_a_measured_one() {
        type Spec = SparseSharedKvMqaAttentionSpec;
        for group in [0, 1] {
            let answer = |num_rows, context_len| Spec::off_grid(&cfg(group), &Spec::sweep_grid(&cfg(group)), &SparseSharedKvMqaAttentionKernelInput { num_rows, context_len }, "triton");
            assert!(matches!(answer(8, MAX_CONTEXT + 9), OffGrid::Edge));
            let OffGrid::Launches(pieces) = answer(MAX_ROWS + 8, MAX_CONTEXT + MAX_ROWS + 9) else { panic!("the rows must split") };
            assert_eq!(pieces.iter().map(|piece| piece.num_rows).sum::<u32>(), MAX_ROWS + 8);
            assert!(pieces.iter().all(|piece| matches!(answer(piece.num_rows, piece.context_len), OffGrid::Edge)));
        }
    }

    #[test]
    fn a_geometry_without_a_runner_is_refused() {
        assert!(SparseSharedKvMqaAttentionSpec::validate_config(&cfg(1)).is_ok());
        for change in [(|c| c.num_q_heads = 64.into()) as fn(&mut SparseSharedKvMqaAttentionKernelConfig), |c| c.block_size = 32, |c| c.v_dim = 128.into(), |c| c.top_k_blocks = 0, |c| c.kv_dtype = DType::Bf16] {
            let mut config = cfg(1);
            change(&mut config);
            assert!(SparseSharedKvMqaAttentionSpec::validate_config(&config).is_err());
        }
    }
}
