from __future__ import annotations

import sys
from dataclasses import fields

import pytest

from profiling.db.args import DType
from profiling.db.registry import find_kernel_profiler_spec
from profiling.kernels.gemm_fp32_output import GemmFp32OutputArgs
from profiling.kernels.moe_finalize_fuse_shared import MoeFinalizeFuseSharedArgs
from profiling.kernels.nvfp4_fused_moe import Nvfp4FusedMoeArgs
from profiling.kernels.nvfp4_quant import Nvfp4QuantArgs
from profiling.kernels.single_gemm import SingleGemmArgs
from profiling.runners.gemm import sglang as sglang_gemm
from profiling.runners.moe import moe_finalize_fuse_shared, nvfp4_fused_moe


def test_sglang_registry_rows_reuse_existing_schemas_and_env() -> None:
    expected = {
        ("nvfp4_quant", "flashinfer_cutedsl"): Nvfp4QuantArgs,
        (
            "nvfp4_fused_moe",
            "flashinfer_trtllm_sm100_deferred_finalize",
        ): Nvfp4FusedMoeArgs,
        ("single_gemm", "sglang_bf16_auto"): SingleGemmArgs,
        ("single_gemm", "sglang_fused_a_auto"): SingleGemmArgs,
        ("gemm_fp32_output", "sglang_router_auto"): GemmFp32OutputArgs,
        ("gemm_fp32_output", "sglang_linear_bf16_fp32"): GemmFp32OutputArgs,
        ("moe_finalize_fuse_shared", "sglang_cuda"): MoeFinalizeFuseSharedArgs,
    }
    for (kind, backend), schema in expected.items():
        spec = find_kernel_profiler_spec(kind, backend)
        assert spec.table_name == kind
        assert spec.args_schema is schema
        assert spec.subprocess_env == "sglang_env"
        # The fused MoE computes on NVFP4 tensor cores; the rest are bf16.
        compute = DType.NVFP4_E2M1 if kind == "nvfp4_fused_moe" else DType.BF16
        assert spec.supports.compute == frozenset({compute})
        # The TRT-LLM-gen MoE and SGLang's cutedsl bf16 GEMM exist for the SM10x
        # family only; the fp32-output GEMMs and the finalize run on any CUDA GPU.
        sm10x_only = kind in ("nvfp4_fused_moe", "single_gemm")
        assert spec.supports.sm_targets == (frozenset({"sm_100f"}) if sm10x_only else None)


def test_moe_finalize_schema_keeps_physical_key_order() -> None:
    assert [field.name for field in fields(MoeFinalizeFuseSharedArgs)] == [
        "num_tokens",
        "top_k",
        "hidden_dim",
        "dtype",
        "fuse_shared_output",
    ]


def test_deferred_moe_wrapper_forwards_stack_and_finalize(monkeypatch) -> None:
    received = {}

    def fake_profile(**kwargs):
        received.update(kwargs)
        return object()

    monkeypatch.setattr(nvfp4_fused_moe, "_profile_nvfp4_fused_moe_sm100", fake_profile)
    marker = nvfp4_fused_moe.profile_nvfp4_fused_moe_deferred_finalize_sm100(num_tokens=8)
    assert marker is not None
    assert received == {"stack": "sglang", "do_finalize": False, "num_tokens": 8}


def test_finalize_launch_forwards_public_callable_arguments() -> None:
    calls = []

    def fake_fn(*args):
        calls.append(args)

    launch = moe_finalize_fuse_shared._Launch(
        fn=fake_fn,
        gemm2_out="rows",
        permuted_idx="perm",
        expert_weights="weights",
        shared_output="shared",
        top_k=8,
        enable_pdl=True,
    )
    launch.run()
    assert calls == [("rows", "perm", "weights", "shared", 8, True)]


class _FakeTensor:
    def __init__(self, shape, dtype):
        self.shape = shape
        self.dtype = dtype

    def reshape(self, *shape):
        return _FakeTensor(shape, self.dtype)

    def view(self, dtype):
        return _FakeTensor(self.shape, dtype)


def test_sglang_compressed_tensors_quantization_uses_non_per_token_path() -> None:
    torch = type("Torch", (), {"float8_e4m3fn": "float8_e4m3fn"})
    source = _FakeTensor((2, 32), "bf16")
    global_scale = _FakeTensor((1,), "float32")
    quant_calls = []

    def fake_quantize(*args, **kwargs):
        quant_calls.append((args, kwargs))
        return (
            _FakeTensor((2, 16), "uint8"),
            _FakeTensor((2, 2), "uint8"),
        )

    hidden, hidden_scale, forwarded_scale = nvfp4_fused_moe._quantize_sglang_hidden(
        torch,
        fake_quantize,
        source,
        global_scale,
    )
    assert quant_calls == [((source, global_scale, 16, False, False), {})]
    assert hidden.shape == (2, 16)
    assert hidden_scale.shape == (2, 2)
    assert hidden_scale.dtype == "float8_e4m3fn"
    assert forwarded_scale is None

    moe_calls = []
    nvfp4_fused_moe._call_trtllm_fp4_moe(
        lambda **kwargs: moe_calls.append(kwargs),
        stack="sglang",
        per_token_scale=forwarded_scale,
        kwargs={"hidden_states": hidden},
    )
    nvfp4_fused_moe._call_trtllm_fp4_moe(
        lambda **kwargs: moe_calls.append(kwargs),
        stack="vllm",
        per_token_scale=None,
        kwargs={"hidden_states": hidden},
    )
    assert moe_calls[0]["per_token_scale"] is None
    assert "per_token_scale" not in moe_calls[1]


@pytest.mark.parametrize(
    "entry",
    [
        sglang_gemm.profile_single_gemm_sglang_bf16,
        sglang_gemm.profile_single_gemm_sglang_fused_a,
    ],
)
@pytest.mark.parametrize(
    "shape",
    [(0, 32, 32), (1, 0, 32), (1, 32, -1), (True, 32, 32)],
)
def test_sglang_gemm_rejects_invalid_shapes_before_framework_import(entry, shape) -> None:
    with pytest.raises(ValueError, match="must be a positive integer"):
        entry(*shape, dtype="bf16")


@pytest.fixture
def fp32_gemms(monkeypatch):
    """The FP32-output runners on the CPU, with SGLang's functions recorded."""
    import types

    import torch

    from profiling.runners.gemm import gemm_fp32_output_sglang_router as runners

    seen = types.SimpleNamespace(runners=runners, asked=[], launched=set(), threshold=4)

    def tiny_router_gemm_max_tokens(**kwargs):
        seen.asked.append(kwargs)
        return seen.threshold

    def gemm(name):
        def call(hidden, weight, out_dtype=torch.float32):
            seen.launched.add(name)
            return (hidden.float() @ weight.float().T).to(out_dtype)

        return call

    modules = {
        "sglang.kernels.ops.gemm.bf16_fp32": {"linear_bf16_fp32": gemm("linear")},
        "sglang.kernels.ops.gemm.tiny_gemm": {"tiny_gemm_bf16": gemm("tiny")},
        "sglang.srt.models.deepseek_common.utils": {
            "tiny_router_gemm_max_tokens": tiny_router_gemm_max_tokens
        },
    }
    for name, attrs in modules.items():
        monkeypatch.setitem(sys.modules, name, types.SimpleNamespace(**attrs))
    # No device, timer or energy counter needed.
    cpu = torch.device("cpu")
    monkeypatch.setattr(torch, "device", lambda *_args: cpu)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(runners.Timer, "cupti", lambda launch, **_: (launch(), 1.0)[1])
    monkeypatch.setattr(runners.Energy, "perf", lambda *_args, **_kwargs: 0.0)
    return seen


@pytest.mark.parametrize(
    ("m", "threshold", "kernel"),
    [
        (4, 4, "tiny"),  # up to SGLang's threshold: tiny_gemm_bf16
        (5, 4, "linear"),
        (1, -1, "linear"),  # SGLang's "never tiny" on a GPU without the kernel
    ],
)
def test_sglang_router_follows_sglangs_own_threshold(fp32_gemms, m, threshold, kernel) -> None:
    import torch

    fp32_gemms.threshold = threshold
    fp32_gemms.runners.profile_gemm_fp32_output_sglang_router(m, 8, 16, "bf16")

    assert fp32_gemms.asked == [
        {"num_experts": 8, "hidden_size": 16, "weight_dtype": torch.bfloat16}
    ]
    assert fp32_gemms.launched == {kernel}


@pytest.mark.parametrize("m", [1, 4, 16, 300])
def test_sglang_linear_bf16_fp32_never_takes_the_routers_kernel(fp32_gemms, m) -> None:
    fp32_gemms.runners.profile_gemm_fp32_output_sglang_linear(m, 8, 16, "bf16")

    assert fp32_gemms.launched == {"linear"}
    assert fp32_gemms.asked == []


def test_sglang_fp32_output_refuses_a_wrong_product(fp32_gemms, monkeypatch) -> None:
    import torch

    from profiling.runners.exceptions import KernelLaunchFailed

    wrong = type(sys)("bf16_fp32")
    wrong.linear_bf16_fp32 = lambda hidden, weight: torch.zeros(len(hidden), len(weight))
    monkeypatch.setitem(sys.modules, "sglang.kernels.ops.gemm.bf16_fp32", wrong)
    with pytest.raises(KernelLaunchFailed, match="Tensor-likes are not close"):
        fp32_gemms.runners.profile_gemm_fp32_output_sglang_linear(8, 8, 16, "bf16")


@pytest.mark.parametrize(
    ("ratio", "backend"),
    [
        (1, ("single_gemm", "torch_linear_sglang")),
        (2, ("gemm_fp32_output", "sglang_linear_bf16_fp32")),
    ],
)
def test_the_engines_compressor_makes_the_call_its_backend_measures(
    monkeypatch, ratio, backend
) -> None:
    """Runs in the SGLang environment: DeepSeek V4.1's own compressor, one per compress ratio."""
    pytest.importorskip("sglang")
    import torch
    from sglang.srt.layers.attention.dsv4 import dsv41_sparse

    calls = []
    linear, fp32 = torch.nn.functional.linear, dsv41_sparse.linear_bf16_fp32
    monkeypatch.setattr(
        torch.nn.functional,
        "linear",
        lambda *a: (calls.append(("single_gemm", "torch_linear_sglang")), linear(*a))[1],
    )
    monkeypatch.setattr(
        dsv41_sparse,
        "linear_bf16_fp32",
        lambda *a: (calls.append(("gemm_fp32_output", "sglang_linear_bf16_fp32")), fp32(*a))[1],
    )
    compressor = dsv41_sparse.DeepseekV41Compressor(64, 32, ratio, 1e-6, fused_compress=True)
    compressor.project(torch.ones(4, 64, dtype=torch.bfloat16))

    assert calls == [backend]
