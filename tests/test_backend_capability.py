"""Unit tests for per-(kernel, backend) BackendSupport capability.

CPU tier (unmarked): pure registry introspection, no GPU / no profile.db. This
is the single source of truth the backend-selection validator and the dry-run
`options` column read from, so the declarations are asserted here directly.
"""

from __future__ import annotations

import pytest

from profiling.db.args import DType
from profiling.db.outlier import BatchOutlierPolicy
from profiling.db.registry import (
    BackendSupport,
    KernelProfilerSpec,
    MetricFamily,
    RunnerRef,
    _validate_registry,
    backend_supports,
    known_backends,
    supported_backends,
)
from profiling.gpu_catalog import resolve_gpu_spec


def test_gemm_backend_is_locked_to_dtype():
    # Torch layouts ⟺ bf16/fp16, deepgemm ⟺ fp8.
    for kind in ("single_gemm", "grouped_gemm"):
        assert backend_supports(kind, "torch", DType.BF16)
        assert backend_supports(kind, "torch", DType.FP16)
        assert not backend_supports(kind, "torch", DType.FP8_E4M3)
        assert backend_supports(kind, "deepgemm", DType.FP8_E4M3)
        assert not backend_supports(kind, "deepgemm", DType.BF16)
    assert backend_supports("single_gemm", "torch_linear", DType.BF16)
    assert backend_supports("single_gemm", "torch_linear", DType.FP16)
    assert not backend_supports("single_gemm", "torch_linear", DType.FP8_E4M3)
    # MXFP8 block-scaled compute is its own dtype: only the MXFP8 linear runs it,
    # and that backend never serves per-tensor FP8 or BF16 rows.
    assert supported_backends("single_gemm", DType.MXFP8_E4M3) == [
        "flashinfer_mxfp8",
        "flashinfer_mxfp8_prequantized",
        "deepgemm_mxfp8",
    ]
    assert not backend_supports("single_gemm", "flashinfer_mxfp8", DType.FP8_E4M3)
    assert not backend_supports("single_gemm", "flashinfer_mxfp8", DType.BF16)
    assert not backend_supports(
        "single_gemm", "flashinfer_mxfp8", DType.MXFP8_E4M3, gpu="NVIDIA H200"
    )


def test_attention_backend_dtype_matrix():
    # Two axes — compute (q) and kv-cache. fp8 *compute* needs fa3; fp8 *KV*
    # alone is fine on fa2 (a current production config), but not on cudnn.
    for kind in (
        "flashinfer_attn_prefill",
        "flashinfer_attn_decode",
        "flashinfer_attn_rect",
    ):
        # full bf16
        assert backend_supports(kind, "fa2", DType.BF16, DType.BF16)
        # bf16 query + fp8 KV cache — the current prod config, MUST validate on fa2.
        assert backend_supports(kind, "fa2", DType.BF16, DType.FP8_E4M3)
        # fp8 compute (query) is NOT supported by fa2.
        assert not backend_supports(kind, "fa2", DType.FP8_E4M3, DType.FP8_E4M3)
        # fp8 compute needs fa3.
        assert backend_supports(kind, "fa3", DType.FP8_E4M3, DType.FP8_E4M3)
        # cudnn is bf16-only on BOTH axes — fp8 KV is not allowed even with bf16 q.
        assert backend_supports(kind, "cudnn", DType.BF16, DType.BF16)
        assert not backend_supports(kind, "cudnn", DType.BF16, DType.FP8_E4M3)


def test_comm_and_elementwise_are_dtype_agnostic():
    # Size-keyed / byte-keyed: any dtype allowed (dtypes=None).
    for kind in ("all_reduce", "p2p_intra", "p2p_inter"):
        for backend in known_backends(kind):
            assert backend_supports(kind, backend, DType.BF16)
            assert backend_supports(kind, backend, DType.FP8_E4M3)
    assert backend_supports("elementwise", "triton", DType.FP8_E4M3)


def test_supported_backends_filters_options_by_dtype():
    # The dry-run `options` column: filter registered backends to a dtype.
    assert supported_backends("single_gemm", DType.FP8_E4M3) == [
        "sglang_triton_block32_fp8",
        "deepgemm",
        "flashinfer_fp8_tensor",
        "vllm_cutlass_fp8_tensor",
    ]
    # bmm_fp8's SM10x runners: per-tensor FP8 is not offered on Hopper.
    assert "flashinfer_fp8_tensor" not in supported_backends(
        "single_gemm", DType.FP8_E4M3, gpu="NVIDIA H200"
    )
    assert "flashinfer_fp8_tensor" in supported_backends(
        "single_gemm", DType.FP8_E4M3, gpu="NVIDIA B200"
    )
    # vLLM's quantized linears on SM90: one backend per format, neither on SM10x.
    for dtype, backend in (
        (DType.FP8_E4M3, "vllm_cutlass_fp8_tensor"),
        (DType.NVFP4_E2M1, "vllm_marlin_nvfp4"),
    ):
        for gpu in ("NVIDIA H100", "NVIDIA H200"):
            assert backend_supports("single_gemm", backend, dtype, gpu=gpu)
        assert not backend_supports("single_gemm", backend, dtype, gpu="NVIDIA B200")
    assert supported_backends("single_gemm", DType.NVFP4_E2M1, gpu="NVIDIA H200") == [
        "vllm_marlin_nvfp4"
    ]
    assert supported_backends("single_gemm", DType.BF16) == [
        "torch",
        "torch_linear_vllm",
        "torch_linear",
        "torch_linear_sglang",
        "sglang_tiny_or_linear",
        "sglang_bf16_auto",
        "sglang_fused_a_auto",
        "sglang_bf16_dispatch",
        "sglang_fused_a_dispatch",
        "flashinfer_cutedsl_bf16",
    ]
    assert supported_backends("flashinfer_attn_prefill", DType.FP8_E4M3) == ["fa3"]
    assert set(supported_backends("flashinfer_attn_prefill", DType.BF16)) == {
        "fa2",
        "fa3",
        "cudnn",
    }


def test_trtllm_gen_paged_attention_is_blackwell_gated():
    # trtllm-gen cubins ship for the SM10x family (sm_100f), so fp8 is legal on
    # B200/B300 but NOT on H200. No GPU (None) skips the axis.
    fp8 = DType.FP8_E4M3
    for kind, sglang_backends in (
        ("paged_attn_batch_prefill", ["sglang_trtllm_gen"]),
        (
            "paged_attn_batch_decode",
            ["sglang_trtllm_gen_kv_splits32", "sglang_trtllm_gen_kv_splits_auto"],
        ),
    ):
        expected = ["flashinfer_trtllm_gen", *sglang_backends]
        for gpu in ("NVIDIA B200", "NVIDIA B300", None):
            assert supported_backends(kind, fp8, fp8, gpu=gpu) == expected
        assert supported_backends(kind, fp8, fp8, gpu="NVIDIA H200") == []
        for sglang in sglang_backends:
            assert not backend_supports(kind, sglang, DType.BF16, fp8, gpu="NVIDIA B200")
            assert not backend_supports(kind, sglang, fp8, DType.BF16, gpu="NVIDIA B200")


def test_vllm_mla_rope_is_bf16_on_sm80_and_newer():
    assert not backend_supports("vllm_mla_rope", "vllm_inductor", DType.BF16, gpu="NVIDIA V100")
    assert backend_supports("vllm_mla_rope", "vllm_inductor", DType.BF16, gpu="NVIDIA A100")
    assert backend_supports(
        "vllm_mla_rope",
        "vllm_inductor",
        DType.BF16,
        gpu="NVIDIA B200",
    )
    assert not backend_supports(
        "vllm_mla_rope",
        "vllm_inductor",
        DType.FP16,
        gpu="NVIDIA B200",
    )


def test_sm_targets_match_arch_specific_and_family_builds():
    hopper_or_sm10x = BackendSupport(compute=None, sm_targets=frozenset({"sm_90a", "sm_100f"}))
    # sm_90a is exactly SM90; sm_100f is every SM10x part.
    for gpu in ("NVIDIA H100", "NVIDIA H200", "NVIDIA B200", "NVIDIA B300", "NVIDIA GB200"):
        assert hopper_or_sm10x.allows(DType.BF16, gpu=gpu), gpu
    for gpu in ("NVIDIA A100", "NVIDIA L40S"):
        assert not hopper_or_sm10x.allows(DType.BF16, gpu=gpu), gpu

    only_sm100 = BackendSupport(compute=None, sm_targets=frozenset({"sm_100a"}))
    assert only_sm100.allows(DType.BF16, gpu="NVIDIA B200")
    assert not only_sm100.allows(DType.BF16, gpu="NVIDIA B300")


def test_min_compute_capability_admits_every_newer_gpu():
    fp8 = BackendSupport(compute=None, min_compute_capability=(8, 9))
    for gpu in ("NVIDIA L40S", "NVIDIA H200", "NVIDIA B300"):
        assert fp8.allows(DType.FP8_E4M3, gpu=gpu), gpu
    assert not fp8.allows(DType.FP8_E4M3, gpu="NVIDIA A100")
    assert not fp8.allows(DType.FP8_E4M3, gpu="NVIDIA A40")


def test_only_an_absent_gpu_skips_the_device_check():
    support = BackendSupport(compute=None, sm_targets=frozenset({"sm_100f"}))
    assert support.allows(DType.BF16, gpu=None)
    # A name outside gpu/spec.json, or another vendor's GPU, runs nothing.
    assert support.gpu_error("Some Future GPU") == "GPU 'Some Future GPU' is not in gpu/spec.json"
    assert support.gpu_error("AMD MI300X") == "needs sm_100f, not AMD MI300X"
    assert not support.allows(DType.BF16, gpu="Some Future GPU")
    assert not support.allows(DType.BF16, gpu="AMD MI300X")


def test_catalog_aliases_resolve_to_vendor_and_compute_capability():
    for name, vendor, capability in (
        ("NVIDIA H200", "NVIDIA", (9, 0)),
        ("H100", "NVIDIA", (9, 0)),
        ("NVIDIA B300", "NVIDIA", (10, 3)),
        ("NVIDIA L40S", "NVIDIA", (8, 9)),
        ("AMD MI300X", "AMD", None),
    ):
        spec = resolve_gpu_spec(name)
        assert (spec.vendor, spec.compute_capability) == (vendor, capability), name
    assert resolve_gpu_spec("Some Future GPU") is None


def test_validate_registry_rejects_unknown_sm_target():
    bad = KernelProfilerSpec(
        kernel_kind="single_gemm",
        backend="torch",
        supports=BackendSupport(compute=None, sm_targets=frozenset({"hopper"})),
        runner_ref=RunnerRef(module_name="x", function_name="y"),
        table_name="single_gemm",
        args_schema=type("A", (), {}),
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
    )
    with pytest.raises(ValueError, match="unknown sm target"):
        _validate_registry([bad])


def test_validate_registry_rejects_empty_dtype_set():
    bad = KernelProfilerSpec(
        kernel_kind="single_gemm",
        backend="torch",
        supports=BackendSupport(compute=frozenset()),  # empty ≠ None
        runner_ref=RunnerRef(module_name="x", function_name="y"),
        table_name="single_gemm",
        args_schema=type("A", (), {}),
        metric_family=MetricFamily.COMPUTE,
        batch_outlier_policy=BatchOutlierPolicy(),
    )
    with pytest.raises(ValueError, match="empty compute dtype set"):
        _validate_registry([bad])


def test_backends_compute_rejects_a_backend_of_another_format():
    # The simulator's build-time guard (Kernel::build -> perf_api.backends_compute): a
    # config of one numeric format may only list backends registered for it.
    from profiling.perf_api import backends_compute

    assert backends_compute(
        "mega_moe", ["deepgemm_nvfp4_sm100", "deepgemm_sm100"], "nvfp4_e2m1", None
    ) == [True, False]
    assert backends_compute(
        "nvfp4_fused_moe",
        ["flashinfer_trtllm_routed_sm100", "flashinfer_trtllm_sm100_mxfp4"],
        "nvfp4_e2m1",
        None,
    ) == [True, False]
    # A kernel without a compute dtype is not checked.
    assert backends_compute("mega_moe", ["deepgemm_sm100"], None, None) == [True]
