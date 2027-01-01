"""DeepGEMM's fused expert-parallel MoE layer (``deep_gemm.fp8_fp4_mega_moe``).

Wire string: ``"mega_moe"`` -- matches Rust ``KernelSpec::KIND`` in
``simulator/kernel/kernels/mega_moe.rs``.

One launch of ``sm100_fp8_fp4_mega_moe_impl`` does the whole routed MoE of one
expert-parallel rank: it pulls the rows routed to its local expert slots from
every peer's symmetric buffer (dispatch), runs the gate/up GEMM, the clamped
SwiGLU and the down GEMM, writes the results back to the source ranks and sums
the top-k rows (combine). DeepInfer fuses the shared expert into the same launch
(``shared_l1_weights``/``shared_l2_weights``). Nothing of it can be priced as
separate kernels: dispatch, both GEMMs and combine overlap inside one persistent
kernel, and the ranks synchronize through the symmetric buffer.

Why a new kind: the nearest kind, ``nvfp4_fused_moe``, is one GPU's routed MoE
over pre-gathered rows. This callable also moves the rows between the ranks and
adds the shared expert, so its logical boundary is the whole EP MoE layer.

Key: model geometry and dtypes only, plus ``ep_size`` and the per-rank token
count. The symmetric-buffer capacity (``num_max_tokens_per_rank``, a template
argument of the kernel) is not a key: on 4 B200s, at 140, 560, 4096 and 16384
tokens per rank, capacities from 1920 to 67200 moved the time by at most 0.5%,
less than the 0.9% between two runs at one capacity. The tile size
(``get_block_m_for_mega_moe``) is a function of ``ep_size``, ``num_experts``,
``top_k`` and ``num_tokens`` only, all of which are in the key.

Routing is an input: ``per_slot_rows`` gives the rows every physical slot of
the group receives (rank ``r`` owns slots ``[r * L, (r + 1) * L)``, ``L =
num_experts / ep_size``). DeepGEMM's scheduler (``scheduler/mega_moe.cuh``)
gives each rank ``sum(ceil(rows / block_m))`` M blocks over its slots plus the
shared expert's blocks on its own tokens, the dispatch pulls exactly those rows
over NVLink, and the combine waits for every peer, so the slot histogram -- not
the token count alone -- sets the time. The simulator draws it from the
deployment's routing and expert placement (EPLB replicas included); the runner
builds top-k ids that realize it exactly.
"""

from __future__ import annotations

from dataclasses import dataclass

from profiling.db.args import DType, KernelArgs
from profiling.db.doc import BackendDoc, KernelDoc, arg, optional_arg
from profiling.db.outlier import BatchOutlierPolicy
from profiling.db.registry import (
    BackendSupport,
    KernelProfilerSpec,
    MetricFamily,
    RunnerRef,
    register,
)
from profiling.db.work import KernelWork, ep_exchange_bytes, mxfp8_row_bytes
from profiling.kernels._collective import WEIGHTS_METHOD

KIND = "mega_moe"


@dataclass(frozen=True)
class MegaMoeArgs(KernelArgs):
    ep_size: int = arg(
        unit="GPUs",
        doc=(
            "GPUs in the expert-parallel group; 1 runs every expert on one GPU (no NVLink traffic)."
        ),
    )
    num_tokens: int = arg(
        unit="tokens",
        doc=(
            "Tokens entering the MoE layer on GPU 0, the busiest GPU; every GPU has "
            "this count unless per_rank_tokens says otherwise."
        ),
    )
    hidden_size: int = arg(unit="elements", doc="Width of each token's hidden state.")
    intermediate_size: int = arg(
        unit="elements", doc="Width of each routed expert's intermediate state."
    )
    num_experts: int = arg(
        unit="experts",
        doc=(
            "Physical routed expert slots across all GPUs, redundant (EPLB) slots "
            "included; each GPU holds num_experts / ep_size of them."
        ),
    )
    num_shared_experts: int = arg(
        unit="experts", doc="Shared experts fused into the same launch, run on every token."
    )
    top_k: int = arg(unit="experts", doc="Distinct expert slots selected for each token.")
    activation_dtype: DType = arg(
        doc=(
            "Dispatched activation format: mxfp8_e4m3 (one UE8M0 scale per 32) or "
            "nvfp4_e2m1 (one E4M3 scale per 16 and one FP32 scale per token)."
        )
    )
    weight_dtype: DType = arg(
        doc=(
            "Routed expert weight format: mxfp4_e2m1 (one UE8M0 scale per 32) or "
            "nvfp4_e2m1 (one E4M3 scale per 16 and one FP32 scale per expert)."
        )
    )
    per_slot_rows: tuple[int, ...] = arg(
        unit="rows",
        doc=(
            "Rows each physical slot receives over the whole group, rank-major "
            "(num_experts entries summing to the group's tokens times top_k)."
        ),
    )
    shared_dtype: DType | None = optional_arg(
        absent=DType.MXFP8_E4M3,
        doc="Shared expert weight format, mxfp8_e4m3 or bf16. Absent means mxfp8_e4m3.",
    )
    per_rank_tokens: tuple[int, ...] | None = optional_arg(
        absent=(),
        unit="tokens",
        doc=(
            "Tokens entering the layer on each GPU, GPU 0 first with num_tokens, the "
            "most of any GPU. Absent means every GPU has num_tokens."
        ),
    )
    token_layout: str | None = optional_arg(
        absent="ragged",
        doc=(
            "How GPUs with fewer than num_tokens tokens enter the kernel: ragged (their "
            "own count) or padded (num_tokens rows, the extra ones routed nowhere). "
            "Absent means ragged."
        ),
    )


DOC = KernelDoc(
    title="Fused expert-parallel MoE layer",
    summary=(
        "One kernel per GPU that dispatches tokens to expert GPUs, runs both expert "
        "GEMMs and the shared expert, and combines the results."
    ),
    description=(
        "DeepGEMM's mega MoE runs a whole expert-parallel MoE layer as one persistent "
        "kernel on each GPU. Every GPU writes its tokens and their top-k expert slots "
        "into a symmetric buffer; the kernel pulls the rows routed to its local slots "
        "from every GPU over NVLink, runs the gate/up GEMM, a clamped SwiGLU and the "
        "down GEMM, sends each result row back to its source GPU and sums the top-k "
        "rows there. The shared expert runs on the GPU's own tokens inside the same "
        "launch. Activations are MXFP8 with MXFP4 routed weights and an MXFP8 shared "
        "expert, or NVFP4 with NVFP4 routed weights and a bf16 shared expert; the "
        "output is bf16. GPUs may enter with different token counts, as a "
        "data-parallel step with one prefilling GPU does; the kernel waits for all. "
        "The rows each slot receives are an input, drawn from the deployment's "
        "routing and expert placement, so a skewed router or an unbalanced "
        "placement loads the busiest GPU as it does in serving."
    ),
    category="MoE",
    subcategory="Expert compute",
    formula=(
        "routed rows of GPU r = sum(per_slot_rows[r·L:(r+1)·L]), L = num_experts / ep_size",
        "FLOPs per GPU = 6 · hidden_size · intermediate_size · "
        "(routed rows + own tokens · num_shared_experts)",
        "bytes per GPU = touched local expert weights + shared weights + routed "
        "activations (fp8 in, fp8 intermediate, bf16 out) + bf16 output",
    ),
    default_metric="time_ms",
    method=WEIGHTS_METHOD,
    caveats=(
        "Which source GPU a routed row comes from is not an input: the runner "
        "spreads each slot's rows over the source GPUs round-robin.",
        "With unequal per-GPU counts each source GPU's share of a slot's rows "
        "follows its token count.",
        "DeepGEMM sizes a GPU's expert blocks by that GPU's own token count, not by the rows "
        "routed to it. A GPU that enters nearly empty takes 16-row blocks, and the call can take "
        "several times as long. Zero own tokens is slower still than a few; why is open.",
        "CUPTI's readings on B200 are close to the time without CUPTI, not equal to it. In 544 "
        "readings (24 of them of cute_gemm_rs and mega_moe_relu2_postnorm) the median "
        "difference was +1.0% below 100 us, +0.5% at 100-200 us, -1.0% at 0.5-1 ms and within "
        "0.4% elsewhere, and at 0.5-1 ms the middle eight in ten lay between -3.2 and +1.6%. "
        "The 267 rows of deepgemm_nvfp4_sm100 measured by d10ac778f come from a check with a "
        "median of -1.5% at 0.5-2 ms. The cause is not known.",
        "Six B200 rows at the board's power limit were measured five times each and hold the first "
        "reading that passed the check that CUPTI changes a call by at most 2%. All are on 4 GPUs; "
        "tokens are those of the fullest GPU. deepgemm_nvfp4_sm100, 256 experts, 2,048 tokens: "
        "571.8 us, readings 560-576, none refused. deepgemm_sm100, 416 experts: 1,024 tokens, 133 "
        "on the emptiest GPU: 706.8 us, readings 692-714, one refused; 2,048 tokens: 596.6 us, "
        "572-599, two refused; 1,024 tokens, 25 on the emptiest: 690.0 us, 668-718, three refused; "
        "3,072 tokens, token_layout padded: 720.3 us, 634-892, three refused; 3,072 tokens, no "
        "token_layout: 637.2 us, 620-659, four refused.",
        "By the span of their readings the last three of those rows are uncertain by about 4%, by "
        "-12 to +24%, and by 3%. The last passed once in five: it is not a stable time, so do not "
        "set a performance regression threshold by it. The refusals agree with the clock seen at "
        "the power limit, which moved between 0.5 and 1.7 GHz on the slowest GPU at 3,072 tokens; "
        "that this is the only cause is not shown.",
        "Energy is the mean per-GPU energy of back-to-back launches.",
    ),
    reference="profiling.runners.moe.mega_moe_reference",
    fuses_communication=True,
    routed_experts=True,
)


def work(args: MegaMoeArgs) -> KernelWork:
    """The bytes the busiest GPU sends over NVLink: MXFP8 rows dispatched to
    the expert GPUs and bf16 results combined back. The row's own FLOP/s and
    HBM GB/s already give the local work."""

    return KernelWork(
        network_bytes=ep_exchange_bytes(
            args.per_slot_rows,
            args.ep_size,
            args.num_tokens,
            args.top_k,
            dispatch_bytes_per_row=mxfp8_row_bytes(args.hidden_size),
            combine_bytes_per_row=2.0 * args.hidden_size,
        )
    )


register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="deepgemm_sm100",
        # deep_gemm/csrc/apis/mega_moe.hpp dispatches only `arch_major == 10`
        # (sm100_fp8_fp4_mega_moe), else DG_HOST_UNREACHABLE.
        supports=BackendSupport(
            compute=frozenset({DType.MXFP4_E2M1}),
            sm_targets=frozenset({"sm_100f"}),
        ),
        runner_ref=RunnerRef(
            module_name="profiling.runners.moe.mega_moe_deepgemm",
            function_name="profile_mega_moe_batch",
        ),
        table_name=KIND,
        args_schema=MegaMoeArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="deepinfer_env",
        gpu_count_fn=lambda spec: int(spec["ep_size"]),
        # One rank-group spawn, NCCL init and symmetric-memory rendezvous serve
        # the whole chunk.
        list_native=True,
        doc=BackendDoc(
            summary=(
                "DeepGEMM fp8_fp4_mega_moe as DeepInfer calls it: shared expert fused, "
                "SwiGLU clamp 10, fast math, MXFP8 x MXFP4 MMA."
            ),
            url="https://github.com/deepseek-ai/DeepGEMM/blob/main/deep_gemm/mega/__init__.py",
        ),
    )
)


register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="deepgemm_nvfp4_sm100",
        # deep_gemm/csrc/apis/mega_moe.hpp `nvfp4_mega_moe` dispatches only
        # `arch_major == 10` (sm100_nvfp4_mega_moe.cuh), else DG_HOST_UNREACHABLE.
        supports=BackendSupport(
            compute=frozenset({DType.NVFP4_E2M1}),
            sm_targets=frozenset({"sm_100f"}),
        ),
        runner_ref=RunnerRef(
            module_name="profiling.runners.moe.mega_moe_nvfp4_deepgemm",
            function_name="profile_mega_moe_nvfp4_batch",
        ),
        table_name=KIND,
        args_schema=MegaMoeArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="vllm_env",
        gpu_count_fn=lambda spec: int(spec["ep_size"]),
        list_native=True,
        doc=BackendDoc(
            summary=(
                "vLLM's DeepGEMM nvfp4_mega_moe (vllm.third_party.deep_gemm, vLLM 5629b26) "
                "as vLLM's MEGA_MOE_NVFP4 experts call it: NVFP4 routed weights with "
                "per-expert global scales, per-token NVFP4 dispatch, bf16 shared expert "
                "fused, SwiGLU clamp 10."
            ),
            url="https://github.com/deepseek-ai/DeepGEMM/blob/main/deep_gemm/mega/__init__.py",
        ),
    )
)


register(
    KernelProfilerSpec(
        kernel_kind=KIND,
        backend="deepgemm_nvfp4_mxfp8_shared_sm100",
        supports=BackendSupport(
            compute=frozenset({DType.NVFP4_E2M1}),
            sm_targets=frozenset({"sm_100f"}),
        ),
        runner_ref=RunnerRef(
            module_name="profiling.runners.moe.mega_moe_nvfp4_deepgemm",
            function_name="profile_mega_moe_nvfp4_mxfp8_shared_batch",
        ),
        table_name=KIND,
        args_schema=MegaMoeArgs,
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
        subprocess_env="vllm_nightly_env",
        gpu_count_fn=lambda spec: int(spec["ep_size"]),
        list_native=True,
        doc=BackendDoc(
            summary=(
                "DeepGEMM 2.9.4's nvfp4_mega_moe as vLLM's nightly (c314ea5e) calls it: NVFP4 "
                "routed experts, an MXFP8 shared expert fused, no SwiGLU clamp. Every GPU takes "
                "its block size from the group's mean token count, not from its own."
            ),
            url="https://github.com/deepseek-ai/DeepGEMM/blob/main/deep_gemm/mega/__init__.py",
        ),
    )
)


# The NVFP4 Mega MoE backends. Each runs in the SGLang image or in an
# image derived from the deepinfer image: the base env registers, every chunk
# selects the derived env (batch_env), which resolves through
# profiling/container/derived_images.json.
_NVFP4_SUPPORT = BackendSupport(
    compute=frozenset({DType.NVFP4_E2M1}),
    sm_targets=frozenset({"sm_100f"}),
)


def _nvfp4_backend(
    backend: str,
    function_name: str,
    module: str,
    env: str,
    doc: BackendDoc,
    derived_env: str | None = None,
) -> None:
    register(
        KernelProfilerSpec(
            kernel_kind=KIND,
            backend=backend,
            supports=_NVFP4_SUPPORT,
            runner_ref=RunnerRef(module_name=module, function_name=function_name),
            table_name=KIND,
            args_schema=MegaMoeArgs,
            metric_family=MetricFamily.COMPUTE,
            batch_outlier_policy=BatchOutlierPolicy(),
            subprocess_env=env,
            batch_env=None if derived_env is None else (lambda _specs: derived_env),
            gpu_count_fn=lambda spec: int(spec["ep_size"]),
            list_native=True,
            doc=doc,
        )
    )


# sgl-deep-gemm 0.2.6 (SGLang profiler image): nvfp4_mega_moe is fp8_fp4_mega_moe with mma_type
# nvfp4xnvfp4 (sm100_fp8_fp4_mega_moe.cuh, arch_major == 10). Wider intermediates fall back to a
# completion counter (scheduler/mega_moe.cuh), so a hidden size of 5120 runs unpatched.
_nvfp4_backend(
    "sgl_deepgemm_nvfp4",
    "profile_mega_moe_batch_sgl_nvfp4",
    "profiling.runners.moe.mega_moe_nvfp4",
    "sglang_env",
    BackendDoc(
        summary=(
            "SGLang's NVFP4 W4A4 MegaMoE (sgl-deep-gemm 0.2.6 nvfp4_mega_moe) as SGLang calls "
            "it: mega_moe_pre_dispatch quantizes tokens to NVFP4 with a per-token scale, "
            "per-expert weight alphas and static SwiGLU-output scale, fast math; no fused "
            "shared expert (its fused shared expert takes only the routed format)."
        ),
        url="https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/layers/muse_spark/muse_spark_megamoe.py",
    ),
)

# Upstream DeepGEMM 09e7d8e + M4 port + nvfp4_port.py + version m_gate_sft's headers
# (profiling/container/dg_upstream_nvfp4_moe): sm100_nvfp4_mega_moe_inference, tcgen05
# kind::mxf4nvf4 block16, arch_major == 10 only; a shared expert is fused in MXFP8 (upstream's
# FP8 path in the same launch), as the released checkpoint holds it.
_nvfp4_backend(
    "deepgemm_sm100_upstream_nvfp4_gs",
    "profile_mega_moe_batch_upstream_nvfp4_gs",
    "profiling.runners.moe.mega_moe_nvfp4_upstream",
    "deepinfer_env",
    BackendDoc(
        summary=(
            "Upstream DeepGEMM 09e7d8e Mega MoE inference ported to NVFP4 W4A4: "
            "upstream dispatch/ring/scheduler/combine with sgl-deep-gemm 0.2.6's "
            "mxf4nvf4 MMA, E4M3-per-16 scales, per-token input factor, static per-expert "
            "SwiGLU-output factor after the top-k weight; SwiGLU clamp 10, fast math; shared "
            "expert fused in MXFP8 (upstream's FP8 path). At EP8 with one pull token, dispatch "
            "pulls each token's E4M3 scales by TMA with its data; early shared L2 tasks are "
            "claimed from the routed loop once their M block's shared L1 output is complete. "
            "Own BLOCK_M rule: the smallest tile holding min(4 x mean rows per local expert, "
            "tokens x ranks) in one M block, else 240 (gs/block_m_rule.py). Reference check on "
            "every point."
        ),
        url="https://github.com/deepseek-ai/DeepGEMM/tree/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/mega_moe",
    ),
    derived_env="deepinfer_dg_upstream_nvfp4_gs_moe_env",
)
