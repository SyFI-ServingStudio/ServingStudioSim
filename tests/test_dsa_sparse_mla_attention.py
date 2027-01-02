"""Registration and Torch-runner tests for selected sparse MLA attention."""

from __future__ import annotations

import subprocess
import sys
from dataclasses import fields
from re import escape
from types import SimpleNamespace

import pytest
import torch
from fixtures.fake_torch import fake_cuda_torch

from profiling import perf_api
from profiling.db.args import DType
from profiling.db.batch import coerce_args
from profiling.db.outlier import BatchOutlierPolicy
from profiling.db.registry import MetricFamily, find_kernel_profiler_spec, known_backends
from profiling.kernels.dsa_sparse_mla_attention import (
    KIND,
    DsaSparseMlaAttentionArgs,
)
from profiling.runners.attention.dsa_sparse_mla_attention_reference import (
    dsa_sparse_mla_attention_reference,
)
from profiling.runners.exceptions import KernelLaunchFailed, OOMError, ProfilerNotImplemented

_BASE_SPEC = {
    "num_queries": 1,
    "num_cache_tokens": 2048,
    "num_heads": 64,
    "num_kv_heads": 1,
    "selected_k": 2048,
    "latent_dim": 512,
    "rope_dim": 64,
    "value_dim": 512,
    "softmax_scale": 0.0625,
    "q_dtype": "bf16",
    "cache_dtype": "bf16",
    "index_dtype": "int32",
    "output_dtype": "bf16",
    "valid_counts": "u:2048x1",
    "index_distribution": "recent_contiguous",
    "cache_layout": "token_major_mqa_bf16_latent_rope",
}


def test_args_field_order_and_coercion() -> None:
    assert [field.name for field in fields(DsaSparseMlaAttentionArgs)] == [
        "num_queries",
        "num_cache_tokens",
        "num_heads",
        "num_kv_heads",
        "selected_k",
        "latent_dim",
        "rope_dim",
        "value_dim",
        "softmax_scale",
        "q_dtype",
        "cache_dtype",
        "index_dtype",
        "output_dtype",
        "valid_counts",
        "index_distribution",
        "cache_layout",
    ]
    args = coerce_args(DsaSparseMlaAttentionArgs, _BASE_SPEC)
    assert args == DsaSparseMlaAttentionArgs(
        num_queries=1,
        num_cache_tokens=2048,
        num_heads=64,
        num_kv_heads=1,
        selected_k=2048,
        latent_dim=512,
        rope_dim=64,
        value_dim=512,
        softmax_scale=0.0625,
        q_dtype=DType.BF16,
        cache_dtype=DType.BF16,
        index_dtype="int32",
        output_dtype=DType.BF16,
        valid_counts="u:2048x1",
        index_distribution="recent_contiguous",
        cache_layout="token_major_mqa_bf16_latent_rope",
    )


def test_registration_support_family_environment_and_facades() -> None:
    torch_spec = find_kernel_profiler_spec(KIND, "torch")
    trtllm_spec = find_kernel_profiler_spec(KIND, "flashinfer_trtllm_fp8")
    flashmla_spec = find_kernel_profiler_spec(KIND, "vllm_flashmla_bf16")

    assert KIND == "dsa_sparse_mla_attention"
    assert known_backends(KIND) == [
        "torch",
        "flashinfer_trtllm_fp8",
        "vllm_flashmla_bf16",
        "sglang_flashmla_bf16",
        "flashinfer_prims_ts_nvfp4",
        "vllm_sparse_decode_nvfp4",
    ]
    for spec in (torch_spec, flashmla_spec):
        assert spec.kernel_kind == spec.table_name == KIND
        assert spec.args_schema is DsaSparseMlaAttentionArgs
        assert spec.metric_family is MetricFamily.COMPUTE
        assert spec.batch_outlier_policy == BatchOutlierPolicy()
        assert spec.supports.allows(DType.BF16, DType.BF16, gpu="NVIDIA H200")
        assert not spec.supports.allows(DType.FP32, DType.BF16, gpu="NVIDIA H200")
        assert not spec.supports.allows(DType.BF16, DType.FP32, gpu="NVIDIA H200")
        assert spec.supports.allows(DType.BF16, DType.BF16, gpu="NVIDIA H100")
        assert spec.runner_ref.module_name == (
            "profiling.runners.attention.dsa_sparse_mla_attention"
        )
        assert spec.supports.allows(DType.BF16, DType.BF16, gpu="NVIDIA B200")
    assert trtllm_spec.supports.allows(DType.FP8_E4M3, DType.FP8_E4M3, gpu="NVIDIA B200")
    assert not trtllm_spec.supports.allows(DType.FP8_E4M3, DType.FP8_E4M3, gpu="NVIDIA H200")
    assert trtllm_spec.subprocess_env == "vllm_env"
    assert trtllm_spec.runner_ref.function_name == (
        "profile_dsa_sparse_mla_attention_flashinfer_trtllm_fp8"
    )
    assert torch_spec.subprocess_env is None
    assert torch_spec.runner_ref.function_name == "profile_dsa_sparse_mla_attention_torch"
    # FlashMLA builds sm90a and sm100f kernels; the torch composite runs anywhere.
    assert flashmla_spec.supports.sm_targets == frozenset({"sm_90a", "sm_100f"})
    assert not flashmla_spec.supports.allows(DType.BF16, DType.BF16, gpu="NVIDIA A100")
    assert torch_spec.supports.allows(DType.BF16, DType.BF16, gpu="NVIDIA A100")
    assert flashmla_spec.subprocess_env == "vllm_env"
    assert flashmla_spec.runner_ref.function_name == (
        "profile_dsa_sparse_mla_attention_vllm_flashmla_bf16"
    )
    assert hasattr(perf_api, "get_dsa_sparse_mla_attention_times")
    assert hasattr(perf_api, "count_missing_dsa_sparse_mla_attention")


def test_registry_and_runner_ref_imports_are_lazy() -> None:
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; import profiling.kernels; "
                "from profiling.db.registry import find_kernel_profiler_spec; "
                "torch_runner = find_kernel_profiler_spec("
                "'dsa_sparse_mla_attention', 'torch').runner_ref.load(); "
                "flash_runner = find_kernel_profiler_spec("
                "'dsa_sparse_mla_attention', 'vllm_flashmla_bf16').runner_ref.load(); "
                "print(torch_runner.__module__); print(torch_runner.__name__); "
                "print(flash_runner.__module__); print(flash_runner.__name__); "
                "print('torch' in sys.modules); print('vllm' in sys.modules)"
            ),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert completed.stdout.splitlines() == [
        "profiling.runners.attention.dsa_sparse_mla_attention",
        "profile_dsa_sparse_mla_attention_torch",
        "profiling.runners.attention.dsa_sparse_mla_attention",
        "profile_dsa_sparse_mla_attention_vllm_flashmla_bf16",
        "False",
        "False",
    ]


@pytest.mark.parametrize(
    ("encoded", "num_queries", "num_cache_tokens", "expected"),
    [
        ("u:2048x1", 1, 2048, (2048,)),
        ("g:(2047,2048)x16", 32, 2048, (2047, 2048) * 16),
        (
            "c:1922..2049@2048",
            128,
            2049,
            tuple(min(value, 2048) for value in range(1922, 2050)),
        ),
        ("r:1..128", 128, 2048, tuple(range(1, 129))),
        ("u:0x3", 3, 2048, (0, 0, 0)),
        ("g:(0,2,1)x1", 3, 2048, (0, 2, 1)),
    ],
)
def test_valid_counts_accepted_canonical_examples(
    encoded, num_queries, num_cache_tokens, expected
) -> None:
    from profiling.runners.attention.dsa_sparse_mla_attention import (
        _decode_valid_counts,
        _encode_valid_counts,
    )

    decoded = _decode_valid_counts(
        encoded,
        num_queries=num_queries,
        selected_k=2048,
        num_cache_tokens=num_cache_tokens,
    )
    assert decoded == expected
    assert (
        _encode_valid_counts(decoded, selected_k=2048, num_cache_tokens=num_cache_tokens) == encoded
    )


@pytest.mark.parametrize(
    "encoded",
    [
        "",
        "u:1x1 ",
        " u:1x1",
        "u:+1x1",
        "u:-1x1",
        "u:01x1",
        "u:1x01",
        "u:1;1",
        "r:1-2",
        "r:1..",
        "c:1..3@",
        "g:()x1",
        "g:(1,)x1",
        "g:(1;2)x1",
        "g:(１)x1",
    ],
)
def test_valid_counts_rejects_malformed_compact_syntax(encoded) -> None:
    from profiling.runners.attention.dsa_sparse_mla_attention import (
        _decode_valid_counts,
    )

    with pytest.raises(ValueError, match="valid_counts"):
        _decode_valid_counts(encoded, num_queries=1, selected_k=2048, num_cache_tokens=2048)


@pytest.mark.parametrize(
    ("encoded", "num_queries", "num_cache_tokens", "match"),
    [
        ("u:1x0", 1, 2048, "positive"),
        ("g:(1)x0", 1, 2048, "positive"),
        ("u:1x2", 1, 2048, "expands to 2"),
        ("u:1x999999999999", 1, 2048, "expands to 999999999999"),
        ("r:0..999999999999", 1, 2048, "expands to 1000000000000"),
        ("g:(1,2)x999999999999", 1, 2048, "expands to 1999999999998"),
        ("u:2049x1", 1, 2048, "0..2048"),
        ("r:2..2", 1, 2048, "strict"),
        ("r:3..2", 1, 2048, "strict"),
        ("c:2048..2049@2048", 2, 2049, "first <"),
        ("c:1..2049@1024", 2049, 2049, "cap must equal"),
        ("c:1..2050@2048", 2050, 2049, "last <="),
    ],
)
def test_valid_counts_rejects_rows_ranges_and_clipping(
    encoded, num_queries, num_cache_tokens, match
) -> None:
    from profiling.runners.attention.dsa_sparse_mla_attention import (
        _decode_valid_counts,
    )

    with pytest.raises(ValueError, match=match):
        _decode_valid_counts(
            encoded,
            num_queries=num_queries,
            selected_k=2048,
            num_cache_tokens=num_cache_tokens,
        )


@pytest.mark.parametrize(
    ("encoded", "num_queries", "canonical"),
    [
        ("g:(7)x3", 3, "u:7x3"),
        ("g:(1,2,3)x1", 3, "r:1..3"),
        ("g:(1,2,1,2)x1", 4, "g:(1,2)x2"),
        ("g:(1,2)x1", 2, "r:1..2"),
    ],
)
def test_valid_counts_rejects_ambiguous_or_nonminimal_encodings(
    encoded, num_queries, canonical
) -> None:
    from profiling.runners.attention.dsa_sparse_mla_attention import (
        _decode_valid_counts,
    )

    with pytest.raises(ValueError, match=escape(canonical)):
        _decode_valid_counts(
            encoded,
            num_queries=num_queries,
            selected_k=2048,
            num_cache_tokens=4096,
        )


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"num_queries": 0}, "num_queries must be >= 1"),
        ({"num_queries": -1}, "num_queries must be >= 1"),
        ({"num_cache_tokens": 0}, "num_cache_tokens must be >= 1"),
        ({"num_cache_tokens": -1}, "num_cache_tokens must be >= 1"),
        ({"num_heads": 0}, "num_heads must be >= 1"),
        ({"num_kv_heads": 2}, "num_kv_heads must be 1"),
        ({"selected_k": 0}, "selected_k must be >= 1"),
        ({"latent_dim": 256}, "latent_dim must be 512"),
        ({"rope_dim": 32}, "rope_dim must be 64"),
        ({"value_dim": 256}, "value_dim must be 512"),
        ({"softmax_scale": 0.0}, "softmax_scale must be positive and finite"),
        ({"softmax_scale": float("inf")}, "softmax_scale must be positive and finite"),
        ({"q_dtype": "fp32"}, "q_dtype must be bf16"),
        ({"cache_dtype": "fp32"}, "cache_dtype must be bf16"),
        ({"index_dtype": "int64"}, "index_dtype must be int32"),
        ({"output_dtype": "fp32"}, "output_dtype must be bf16"),
        ({"index_distribution": "random"}, "index_distribution"),
        ({"cache_layout": "page_major"}, "cache_layout"),
    ],
)
def test_validation_rejects_unsupported_domain_before_allocation(
    monkeypatch, overrides, match
) -> None:
    from profiling.runners.attention import dsa_sparse_mla_attention as runner

    allocated = False

    def fail_if_allocated(*_args, **_kwargs):
        nonlocal allocated
        allocated = True
        raise AssertionError("unsupported inputs must fail before allocation")

    monkeypatch.setattr(runner, "_build_operands", fail_if_allocated)
    spec = dict(_BASE_SPEC)
    spec.update(overrides)
    with pytest.raises((TypeError, ValueError, ProfilerNotImplemented), match=match):
        runner.profile_dsa_sparse_mla_attention_torch(**spec)
    assert not allocated


def test_validation_rejects_boolean_integer_and_scale() -> None:
    from profiling.runners.attention.dsa_sparse_mla_attention import _validate_args

    with pytest.raises(TypeError, match="num_queries must be an integer"):
        _validate_args(**(_BASE_SPEC | {"num_queries": True}))
    with pytest.raises(TypeError, match="softmax_scale must be a real number"):
        _validate_args(**(_BASE_SPEC | {"softmax_scale": True}))


def test_trtllm_fp8_validation_accepts_tp4_local_heads_and_fp8_storage() -> None:
    from profiling.runners.attention.dsa_sparse_mla_attention import _validate_args

    validated = _validate_args(
        **(
            _BASE_SPEC
            | {
                "num_heads": 16,
                "q_dtype": "fp8_e4m3",
                "cache_dtype": "fp8_e4m3",
                "cache_layout": "hnd_paged_mqa_fp8_latent_rope",
            }
        ),
        expected_q_dtype=DType.FP8_E4M3,
        expected_cache_dtype=DType.FP8_E4M3,
        expected_cache_layout="hnd_paged_mqa_fp8_latent_rope",
    )
    assert validated.num_queries == 1
    assert validated.valid_counts == (2048,)


def test_flashmla_selected_k_tile_follows_compute_capability_and_heads() -> None:
    from profiling.runners.attention.dsa_sparse_mla_attention import _require_flashmla_tile

    # FlashMLA tiles selected_k by 128 on SM90 and by 64 only for 64 heads on SM10x.
    _require_flashmla_tile(fake_cuda_torch((9, 0), "NVIDIA H100"), num_heads=64, selected_k=2048)
    _require_flashmla_tile(fake_cuda_torch((10, 0), "NVIDIA B200"), num_heads=128, selected_k=1024)
    _require_flashmla_tile(fake_cuda_torch((10, 3)), num_heads=64, selected_k=576)
    with pytest.raises(ProfilerNotImplemented, match="selected_k % 128"):
        _require_flashmla_tile(fake_cuda_torch((9, 0)), num_heads=64, selected_k=576)
    with pytest.raises(ProfilerNotImplemented, match="selected_k % 128"):
        _require_flashmla_tile(fake_cuda_torch((10, 0)), num_heads=128, selected_k=576)


@pytest.mark.parametrize(
    "overrides",
    [
        {"num_heads": 32},
        {"num_heads": 128},
        {"selected_k": 1024, "valid_counts": "u:1024x1"},
        {"selected_k": 2176, "num_cache_tokens": 4096, "valid_counts": "u:2176x1"},
        {"softmax_scale": 512**-0.5},
    ],
)
def test_torch_validation_accepts_unmeasured_shapes(overrides) -> None:
    from profiling.runners.attention.dsa_sparse_mla_attention import _validate_args

    assert _validate_args(**(_BASE_SPEC | overrides)).num_queries == 1


def test_flashmla_validation_keeps_the_kernel_head_set_and_topk_tile() -> None:
    from profiling.runners.attention import dsa_sparse_mla_attention as runner

    flashmla = {
        "allowed_num_heads": runner._FLASHMLA_NUM_HEADS,
        "selected_k_multiple": runner._FLASHMLA_MIN_TOPK_BLOCK,
    }
    runner._validate_args(**(_BASE_SPEC | {"num_heads": 128}), **flashmla)
    runner._validate_args(
        **(_BASE_SPEC | {"selected_k": 1024, "valid_counts": "u:1024x1"}), **flashmla
    )
    with pytest.raises(ProfilerNotImplemented, match=r"num_heads must be one of \[64, 128\]"):
        runner._validate_args(**(_BASE_SPEC | {"num_heads": 32}), **flashmla)
    with pytest.raises(ProfilerNotImplemented, match="multiple of 64"):
        runner._validate_args(
            **(_BASE_SPEC | {"selected_k": 2000, "valid_counts": "u:2000x1"}), **flashmla
        )


def test_flashmla_loader_is_lazy_and_typed(monkeypatch) -> None:
    from profiling.runners.attention import dsa_sparse_mla_attention as runner

    def sentinel():
        return None

    monkeypatch.setattr(
        runner.importlib,
        "import_module",
        lambda name: (
            SimpleNamespace(flash_mla_sparse_fwd=sentinel)
            if name == "vllm.v1.attention.ops.flashmla"
            else None
        ),
    )
    assert runner._load_flashmla_sparse_fwd() is sentinel

    def unavailable(_name):
        raise ModuleNotFoundError("vllm")

    monkeypatch.setattr(runner.importlib, "import_module", unavailable)
    with pytest.raises(ProfilerNotImplemented, match="vllm_env with packaged FlashMLA"):
        runner._load_flashmla_sparse_fwd()

    monkeypatch.setattr(runner.importlib, "import_module", lambda _name: SimpleNamespace())
    with pytest.raises(ProfilerNotImplemented, match="flash_mla_sparse_fwd"):
        runner._load_flashmla_sparse_fwd()


def test_flashmla_layout_validator_accepts_production_aligned_views() -> None:
    from profiling.runners.attention import dsa_sparse_mla_attention as runner

    q_backing = torch.empty((2, 64, 600), dtype=torch.bfloat16)
    cache_backing = torch.empty((2049, 1, 600), dtype=torch.bfloat16)
    indices_backing = torch.empty((2, 1, 2051), dtype=torch.int32)
    operands = runner._Operands(
        q=q_backing[..., 8:584],
        cache=cache_backing[..., 8:584],
        selected_indices=indices_backing[..., 3:2051],
        cache_rows=2048,
    )
    assert operands.q.data_ptr() % 16 == operands.cache.data_ptr() % 16 == 0
    assert operands.selected_indices.data_ptr() % 16 == 12
    assert all(stride * operands.q.element_size() % 16 == 0 for stride in operands.q.stride()[:-1])
    assert all(
        stride * operands.cache.element_size() % 16 == 0 for stride in operands.cache.stride()[:-1]
    )
    assert operands.selected_indices.stride(0) * operands.selected_indices.element_size() % 16
    runner._validate_flashmla_layouts(operands)

    contiguous = runner._Operands(
        q=torch.empty((2, 64, 576), dtype=torch.bfloat16),
        cache=torch.empty((2049, 1, 576), dtype=torch.bfloat16),
        selected_indices=torch.empty((2, 1, 2048), dtype=torch.int32),
        cache_rows=2048,
    )
    runner._validate_flashmla_layouts(contiguous)


@pytest.mark.parametrize("operand_name", ["q", "cache"])
def test_flashmla_layout_validator_rejects_misaligned_base(operand_name) -> None:
    from profiling.runners.attention import dsa_sparse_mla_attention as runner

    q = torch.empty((2, 64, 584), dtype=torch.bfloat16)[..., 1:577]
    cache = torch.empty((2049, 1, 584), dtype=torch.bfloat16)[..., 1:577]
    operands = runner._Operands(
        q=q if operand_name == "q" else torch.empty((2, 64, 576), dtype=torch.bfloat16),
        cache=(
            cache if operand_name == "cache" else torch.empty((2049, 1, 576), dtype=torch.bfloat16)
        ),
        selected_indices=torch.empty((2, 1, 2048), dtype=torch.int32),
        cache_rows=2048,
    )
    with pytest.raises(KernelLaunchFailed, match=rf"{operand_name} base address"):
        runner._validate_flashmla_layouts(operands)


@pytest.mark.parametrize("operand_name", ["q", "cache"])
def test_flashmla_layout_validator_rejects_non_tma_outer_stride(operand_name) -> None:
    from profiling.runners.attention import dsa_sparse_mla_attention as runner

    operands = runner._Operands(
        q=(
            torch.empty((2, 64, 577), dtype=torch.bfloat16)[..., :576]
            if operand_name == "q"
            else torch.empty((2, 64, 576), dtype=torch.bfloat16)
        ),
        cache=(
            torch.empty((2049, 1, 577), dtype=torch.bfloat16)[..., :576]
            if operand_name == "cache"
            else torch.empty((2049, 1, 576), dtype=torch.bfloat16)
        ),
        selected_indices=torch.empty((2, 1, 2048), dtype=torch.int32),
        cache_rows=2048,
    )
    with pytest.raises(KernelLaunchFailed, match=rf"{operand_name} outer byte stride"):
        runner._validate_flashmla_layouts(operands)


def test_flashmla_layout_validator_rejects_noncontiguous_indices_inner_stride() -> None:
    from profiling.runners.attention import dsa_sparse_mla_attention as runner

    operands = runner._Operands(
        q=torch.empty((2, 64, 576), dtype=torch.bfloat16),
        cache=torch.empty((2049, 1, 576), dtype=torch.bfloat16),
        selected_indices=torch.empty((2, 1, 4096), dtype=torch.int32)[..., ::2],
        cache_rows=2048,
    )
    with pytest.raises(KernelLaunchFailed, match="selected_indices final stride"):
        runner._validate_flashmla_layouts(operands)


def test_flashmla_correctness_checks_tuple_diagnostics_and_exact_forwarding(
    monkeypatch,
) -> None:
    from profiling.runners.attention import dsa_sparse_mla_attention as runner

    q = torch.linspace(-0.5, 0.5, 3 * 2 * 576).reshape(3, 2, 576).to(torch.bfloat16)
    cache = torch.linspace(-0.6, 0.7, 5 * 576).reshape(5, 1, 576).to(torch.bfloat16)
    indices = torch.tensor(
        [[[-1, -2, 5, 99]], [[0, -1, -1, -1]], [[0, 1, 2, 3]]],
        dtype=torch.int32,
    )
    operands = runner._Operands(q=q, cache=cache, selected_indices=indices, cache_rows=2048)
    calls: list[tuple] = []

    def fake_flash(*args):
        calls.append(args)
        output = dsa_sparse_mla_attention_reference(q, cache, indices, softmax_scale=0.0625)
        max_logits = torch.zeros((3, 2), dtype=torch.float32)
        lse = torch.zeros((3, 2), dtype=torch.float32)
        max_logits[0] = float("-inf")
        lse[0] = float("inf")
        return output, max_logits, lse

    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    runner._check_flashmla_correctness(torch, fake_flash, operands, softmax_scale=0.0625)
    assert len(calls) == 2
    for call in calls:
        assert call == (q, cache, indices, 0.0625, 512, None, None)


def test_flashmla_correctness_rejects_bad_all_invalid_diagnostics(monkeypatch) -> None:
    from profiling.runners.attention import dsa_sparse_mla_attention as runner

    q = torch.zeros((1, 1, 576), dtype=torch.bfloat16)
    cache = torch.zeros((1, 1, 576), dtype=torch.bfloat16)
    indices = torch.full((1, 1, 4), -1, dtype=torch.int32)
    operands = runner._Operands(q=q, cache=cache, selected_indices=indices, cache_rows=2048)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)

    def bad_diagnostics(*_args):
        return (
            torch.zeros((1, 1, 512), dtype=torch.bfloat16),
            torch.zeros((1, 1), dtype=torch.float32),
            torch.zeros((1, 1), dtype=torch.float32),
        )

    with pytest.raises(AssertionError, match="max_logits=-inf"):
        runner._check_flashmla_correctness(torch, bad_diagnostics, operands, softmax_scale=0.0625)


def test_flashmla_correctness_rejects_output_input_alias(monkeypatch) -> None:
    from profiling.runners.attention import dsa_sparse_mla_attention as runner
    from profiling.runners.attention import dsa_sparse_mla_attention_reference as reference

    q = torch.zeros((1, 1, 576), dtype=torch.bfloat16)
    cache = torch.zeros((1, 1, 576), dtype=torch.bfloat16)
    indices = torch.zeros((1, 1, 4), dtype=torch.int32)
    operands = runner._Operands(q=q, cache=cache, selected_indices=indices, cache_rows=2048)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(
        reference,
        "dsa_sparse_mla_attention_reference",
        lambda *_args, **_kwargs: q[..., :512],
    )

    def aliasing_native(*_args):
        return (
            q[..., :512],
            torch.zeros((1, 1), dtype=torch.float32),
            torch.zeros((1, 1), dtype=torch.float32),
        )

    with pytest.raises(AssertionError, match="aliases an input"):
        runner._check_flashmla_correctness(torch, aliasing_native, operands, softmax_scale=0.0625)


@pytest.mark.parametrize(
    "distribution",
    [
        "recent_contiguous",
        "unique_scattered_pages",
        "clustered_pages",
        "uniform_stride",
    ],
)
def test_index_distributions_are_deterministic_unique_and_in_range(distribution) -> None:
    from profiling.runners.attention.dsa_sparse_mla_attention import _row_indices

    first = _row_indices(
        torch,
        row=3,
        count=31,
        num_cache_tokens=67,
        distribution=distribution,
        device=torch.device("cpu"),
    )
    second = _row_indices(
        torch,
        row=3,
        count=31,
        num_cache_tokens=67,
        distribution=distribution,
        device=torch.device("cpu"),
    )
    assert torch.equal(first, second)
    assert first.dtype is torch.int64
    assert first.numel() == torch.unique(first).numel() == 31
    assert int(first.min()) >= 0
    assert int(first.max()) < 67
    if distribution == "recent_contiguous":
        assert first.tolist() == list(range(36, 67))


def test_operands_have_exact_layout_and_valid_then_sentinel_slots(monkeypatch) -> None:
    from profiling.runners.attention import dsa_sparse_mla_attention as runner

    validated = runner._ValidatedArgs(
        num_queries=3,
        num_cache_tokens=17,
        valid_counts=(0, 3, 8),
        index_distribution="unique_scattered_pages",
    )
    operands = runner._build_operands(
        torch, validated, num_heads=3, selected_k=8, device=torch.device("cpu")
    )

    assert operands.q.shape == (3, 3, 576)
    assert operands.cache.shape == (17, 1, 576)
    assert operands.selected_indices.shape == (3, 1, 8)
    assert operands.q.dtype is operands.cache.dtype is torch.bfloat16
    assert operands.selected_indices.dtype is torch.int32
    assert operands.q.stride(-1) == operands.cache.stride(-1) == 1
    assert torch.isfinite(operands.q).all() and torch.isfinite(operands.cache).all()
    assert (operands.q < 0).any() and (operands.q > 0).any()
    assert operands.selected_indices[0, 0].tolist() == [-1] * 8
    for row, count in ((1, 3), (2, 8)):
        valid = operands.selected_indices[row, 0, :count]
        assert valid.numel() == torch.unique(valid).numel()
        assert ((valid >= 0) & (valid < 17)).all()
        assert operands.selected_indices[row, 0, count:].tolist() == [-1] * (8 - count)


def test_operand_sources_do_not_scale_an_arange_with_cache_size(monkeypatch) -> None:
    from profiling.runners.attention import dsa_sparse_mla_attention as runner

    seen: list[int] = []
    original_arange = torch.arange

    def recording_arange(*args, **kwargs):
        stop = args[0] if len(args) == 1 else args[1]
        seen.append(int(stop))
        return original_arange(*args, **kwargs)

    monkeypatch.setattr(torch, "arange", recording_arange)
    validated = runner._ValidatedArgs(
        num_queries=2,
        num_cache_tokens=10000,
        valid_counts=(8, 8),
        index_distribution="uniform_stride",
    )
    runner._build_operands(torch, validated, num_heads=2, selected_k=8, device=torch.device("cpu"))
    assert max(seen) <= 64


def test_trtllm_fp8_operands_use_production_hnd_page_layout(monkeypatch) -> None:
    from profiling.runners.attention import dsa_sparse_mla_attention as runner

    monkeypatch.setattr(runner, "_TRTLLM_WORKSPACE_BYTES", 16)
    validated = runner._ValidatedArgs(
        num_queries=2,
        num_cache_tokens=65,
        valid_counts=(2, 4),
        index_distribution="recent_contiguous",
    )
    operands = runner._build_trtllm_fp8_operands(
        torch,
        validated,
        num_heads=16,
        rope_dim=64,
        selected_k=4,
        device=torch.device("cpu"),
    )

    assert operands.query.shape == (2, 1, 16, 576)
    assert operands.query.dtype is torch.float8_e4m3fn
    assert operands.cache.shape == (2, 1, 64, 576)
    assert operands.cache.dtype is torch.float8_e4m3fn
    assert operands.block_tables.shape == (2, 1, 4)
    assert operands.seq_lens.tolist() == [2, 4]
    assert operands.workspace.numel() == 16
    assert operands.top_k_lens is None


def test_trtllm_fp8_launch_matches_vllm_flashinfer_call() -> None:
    from profiling.runners.attention import dsa_sparse_mla_attention as runner

    operands = runner._TrtllmFp8Operands(
        query=object(),
        cache=object(),
        block_tables=object(),
        seq_lens=object(),
        workspace=object(),
        cache_rows=2048,
    )
    calls = []

    def callable_(**kwargs):
        calls.append(kwargs)
        return "output"

    assert (
        runner._launch_trtllm_fp8(callable_, operands, softmax_scale=0.0625, selected_k=2048)
        == "output"
    )
    assert calls == [
        {
            "query": operands.query,
            "kv_cache": operands.cache,
            "workspace_buffer": operands.workspace,
            "qk_nope_head_dim": 512,
            "kv_lora_rank": 512,
            "qk_rope_head_dim": 64,
            "block_tables": operands.block_tables,
            "seq_lens": operands.seq_lens,
            "max_seq_len": 2048,
            "bmm1_scale": 0.0625,
            "bmm2_scale": 1.0,
            "sparse_mla_top_k": 2048,
        }
    ]


def test_vectorized_composite_matches_reference_for_empty_short_and_full_rows(
    monkeypatch,
) -> None:
    from profiling.runners.attention import dsa_sparse_mla_attention as runner

    q = torch.linspace(-0.8, 0.9, 3 * 2 * 576).reshape(3, 2, 576).to(torch.bfloat16)
    cache = torch.linspace(-1.0, 0.7, 7 * 576).reshape(7, 1, 576).to(torch.bfloat16)
    indices = torch.tensor(
        [[[-1, -2, 7, 8, -1]], [[0, 3, -1, 9, -4]], [[6, 1, 4, 0, 2]]],
        dtype=torch.int32,
    )
    snapshots = (q.clone(), cache.clone(), indices.clone())

    actual = runner._torch_composite(
        torch, q, cache, indices, softmax_scale=0.0625, query_chunk_size=2
    )
    expected = dsa_sparse_mla_attention_reference(q, cache, indices, softmax_scale=0.0625)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert torch.count_nonzero(actual[0]) == 0
    assert actual.shape == (3, 2, 512)
    assert actual.dtype is torch.bfloat16
    assert torch.equal(q, snapshots[0])
    assert torch.equal(cache, snapshots[1])
    assert torch.equal(indices, snapshots[2])
    for source in (q, cache, indices):
        assert actual.untyped_storage().data_ptr() != source.untyped_storage().data_ptr()


def test_composite_is_independent_of_query_chunking(monkeypatch) -> None:
    from profiling.runners.attention import dsa_sparse_mla_attention as runner

    q = torch.linspace(-0.4, 0.6, 5 * 3 * 576).reshape(5, 3, 576).to(torch.bfloat16)
    cache = torch.linspace(-0.7, 0.5, 9 * 576).reshape(9, 1, 576).to(torch.bfloat16)
    indices = torch.tensor(
        [
            [[-1, -1, -1, -1]],
            [[0, -1, -1, -1]],
            [[2, 4, -1, -1]],
            [[7, 1, 5, -1]],
            [[8, 3, 6, 0]],
        ],
        dtype=torch.int32,
    )
    chunked = runner._torch_composite(
        torch, q, cache, indices, softmax_scale=0.0625, query_chunk_size=2
    )
    rowwise = runner._torch_composite(
        torch, q, cache, indices, softmax_scale=0.0625, query_chunk_size=1
    )
    assert torch.equal(chunked, rowwise)


def test_logical_accounting_matches_contract() -> None:
    from profiling.runners.attention.dsa_sparse_mla_attention import (
        _logical_bytes,
        _logical_flops,
    )

    # Only valid slots do attention work: (0, 2) is two of 2 x 2048 selected slots.
    assert _logical_flops(num_heads=64, valid_counts=(0, 2)) == (2 * 64 * 2 * (576 + 512))
    assert _logical_flops(num_heads=64, valid_counts=(2048, 2048)) == (
        2 * 2 * 64 * 2048 * (576 + 512)
    )
    # The query that selects nothing reads no q.
    assert _logical_bytes(
        valid_counts=(0, 2),
        num_heads=64,
        selected_k=2048,
        cache_rows=2,
    ) == (2 * 64 * 576 + 4 * 2 * 2048 + 2 * 2 * 576 + 2 * 2 * 64 * 512 + 8 * 2 * 64)


def test_profile_times_complete_composite_and_returns_compute_metrics(monkeypatch) -> None:
    from profiling.runners.attention import dsa_sparse_mla_attention as runner

    operands = runner._Operands(
        q=object(), cache=object(), selected_indices=object(), cache_rows=2048
    )
    calls: list[str] = []
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(runner, "_build_operands", lambda *_args, **_kwargs: operands)
    monkeypatch.setattr(
        runner,
        "_check_correctness",
        lambda *_args, **_kwargs: calls.append("correctness"),
    )

    def composite(*_args, **_kwargs):
        calls.append("composite")
        return None

    def fake_timer(callable_):
        calls.append("timer")
        callable_()
        return 2.0

    def fake_energy(callable_, *, warmup, per_iter_time_ms):
        calls.extend([f"energy:{warmup}:{per_iter_time_ms}", "energy_call"])
        callable_()
        return 0.25

    monkeypatch.setattr(runner, "_torch_composite", composite)
    monkeypatch.setattr(runner.Timer, "cupti", fake_timer)
    monkeypatch.setattr(runner.Energy, "perf", fake_energy)
    metrics = runner.profile_dsa_sparse_mla_attention_torch(**_BASE_SPEC)

    assert metrics.time_ms == 2.0
    assert metrics.energy_j == 0.25
    assert metrics.tflops > 0
    assert metrics.memory_bandwidth_gbps > 0
    assert calls == [
        "correctness",
        "timer",
        "composite",
        "energy:5:2.0",
        "energy_call",
        "composite",
    ]


def test_profile_translates_runtime_failures(monkeypatch) -> None:
    from profiling.runners.attention import dsa_sparse_mla_attention as runner

    def fail(*_args, **_kwargs):
        raise RuntimeError("allocation failed")

    monkeypatch.setattr(runner, "_build_operands", fail)
    with pytest.raises(KernelLaunchFailed, match="composite failed") as exc_info:
        runner.profile_dsa_sparse_mla_attention_torch(**_BASE_SPEC)
    assert isinstance(exc_info.value.__cause__, RuntimeError)


def test_flashmla_profile_times_only_native_callable_and_reuses_accounting(
    monkeypatch,
) -> None:
    from profiling.runners.attention import dsa_sparse_mla_attention as runner

    operands = runner._Operands(
        q=object(), cache=object(), selected_indices=object(), cache_rows=2048
    )
    returned = (object(), object(), object())
    calls: list[object] = []

    def fake_flash(*args):
        calls.append(("flash", args))
        return returned

    monkeypatch.setattr(
        runner, "_require_flashmla_tile", lambda *_args, **_kwargs: calls.append("gpu")
    )
    monkeypatch.setattr(
        runner, "_load_flashmla_sparse_fwd", lambda: calls.append("load") or fake_flash
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        runner, "_build_operands", lambda *_args, **_kwargs: calls.append("build") or operands
    )
    monkeypatch.setattr(
        runner, "_validate_flashmla_layouts", lambda value: calls.append(("layout", value))
    )
    monkeypatch.setattr(
        runner,
        "_check_flashmla_correctness",
        lambda *_args, **_kwargs: calls.append("correctness"),
    )

    def fake_timer(callable_, *, kernel_name):
        calls.append(("timer", kernel_name))
        assert callable_() is returned
        return 2.0

    def fake_energy(callable_, *, warmup, per_iter_time_ms):
        calls.append(("energy", warmup, per_iter_time_ms))
        assert callable_() is returned
        return 0.25

    monkeypatch.setattr(runner.Timer, "cupti", fake_timer)
    monkeypatch.setattr(runner.Energy, "perf", fake_energy)
    metrics = runner.profile_dsa_sparse_mla_attention_vllm_flashmla_bf16(**_BASE_SPEC)

    assert metrics.time_ms == 2.0
    assert metrics.energy_j == 0.25
    assert (
        metrics.tflops == runner._logical_flops(num_heads=64, valid_counts=(2048,)) / 0.002 / 1e12
    )
    assert (
        metrics.memory_bandwidth_gbps
        == runner._logical_bytes(
            valid_counts=(2048,),
            num_heads=64,
            selected_k=2048,
            cache_rows=2048,
        )
        / 0.002
        / 1e9
    )
    assert calls[:6] == [
        "gpu",
        "load",
        "build",
        ("layout", operands),
        "correctness",
        (
            "timer",
            "sparse_attn_fwd",
        ),
    ]
    flash_calls = [entry for entry in calls if isinstance(entry, tuple) and entry[0] == "flash"]
    assert len(flash_calls) == 2
    for _, args in flash_calls:
        assert args == (
            operands.q,
            operands.cache,
            operands.selected_indices,
            0.0625,
            512,
            None,
            None,
        )
    assert ("energy", 5, 2.0) in calls


def test_flashmla_profile_typed_failures(monkeypatch) -> None:
    from profiling.runners.attention import dsa_sparse_mla_attention as runner

    monkeypatch.setattr(runner, "_require_flashmla_tile", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    def unavailable():
        raise ProfilerNotImplemented("requires vllm_env")

    monkeypatch.setattr(runner, "_load_flashmla_sparse_fwd", unavailable)
    with pytest.raises(ProfilerNotImplemented, match="vllm_env"):
        runner.profile_dsa_sparse_mla_attention_vllm_flashmla_bf16(**_BASE_SPEC)

    monkeypatch.setattr(runner, "_load_flashmla_sparse_fwd", lambda: object())
    monkeypatch.setattr(
        runner,
        "_build_operands",
        lambda *_args, **_kwargs: runner._Operands(
            q=object(), cache=object(), selected_indices=object(), cache_rows=2048
        ),
    )

    def bad_layout(_operands):
        raise KernelLaunchFailed("q base address divisible by 16")

    monkeypatch.setattr(runner, "_validate_flashmla_layouts", bad_layout)
    with pytest.raises(KernelLaunchFailed, match="q base address"):
        runner.profile_dsa_sparse_mla_attention_vllm_flashmla_bf16(**_BASE_SPEC)

    monkeypatch.setattr(runner, "_validate_flashmla_layouts", lambda _operands: None)

    def native_failure(*_args, **_kwargs):
        raise RuntimeError("native synchronization failed")

    monkeypatch.setattr(runner, "_check_flashmla_correctness", native_failure)
    with pytest.raises(KernelLaunchFailed, match="native callable failed") as exc_info:
        runner.profile_dsa_sparse_mla_attention_vllm_flashmla_bf16(**_BASE_SPEC)
    assert isinstance(exc_info.value.__cause__, RuntimeError)


def test_flashmla_profile_preserves_typed_oom(monkeypatch) -> None:
    from profiling.runners.attention import dsa_sparse_mla_attention as runner

    monkeypatch.setattr(runner, "_require_flashmla_tile", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(runner, "_load_flashmla_sparse_fwd", lambda: object())
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    def out_of_memory(*_args, **_kwargs):
        raise torch.OutOfMemoryError("capacity")

    monkeypatch.setattr(runner, "_build_operands", out_of_memory)
    with pytest.raises(OOMError, match="ran out of GPU memory") as exc_info:
        runner.profile_dsa_sparse_mla_attention_vllm_flashmla_bf16(**_BASE_SPEC)
    assert isinstance(exc_info.value.__cause__, torch.OutOfMemoryError)


_NOPE_SPEC = _BASE_SPEC | {
    "num_queries": 2,
    "num_cache_tokens": 8192,
    "num_heads": 16,
    "selected_k": 2176,
    "rope_dim": 0,
    "q_dtype": "fp8_e4m3",
    "cache_dtype": "fp8_e4m3",
    "valid_counts": "u:2051x2",
    "cache_layout": "hnd_paged_mqa_fp8_latent",
}


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({}, "reached the launch"),
        ({"selected_k": 2048, "valid_counts": "u:2048x2"}, "reached the launch"),
        ({"selected_k": 2304}, "reached the launch"),
        ({"selected_k": 0}, "selected_k must be >= 1"),
        ({"cache_layout": "hnd_paged_mqa_fp8_latent_rope"}, "cache_layout must be"),
        ({"rope_dim": 64}, "cache_layout must be"),
        ({"rope_dim": 64, "cache_layout": "hnd_paged_mqa_fp8_latent_rope"}, "reached the launch"),
        ({"softmax_scale": 512**-0.5}, "reached the launch"),
        ({"num_heads": 32}, "reached the launch"),
        ({"num_heads": 128}, "reached the launch"),
        ({"num_heads": 0}, "num_heads must be >= 1"),
    ],
)
def test_trtllm_fp8_rope_dim_selects_the_accepted_layout(monkeypatch, overrides, match) -> None:
    from profiling.runners.attention import dsa_sparse_mla_attention as runner

    def reached(*_args, **_kwargs):
        raise ProfilerNotImplemented("reached the launch")

    monkeypatch.setattr(runner, "_build_trtllm_fp8_operands", reached)
    monkeypatch.setattr("torch.cuda.current_device", lambda: 0)
    with pytest.raises(ProfilerNotImplemented, match=match):
        runner.profile_dsa_sparse_mla_attention_flashinfer_trtllm_fp8(**(_NOPE_SPEC | overrides))


def test_trtllm_fp8_rope_free_operands_and_launch_match_vllm() -> None:
    from profiling.runners.attention import dsa_sparse_mla_attention as runner

    validated = runner._ValidatedArgs(
        num_queries=2,
        num_cache_tokens=65,
        valid_counts=(0, 4),
        index_distribution="recent_contiguous",
    )
    operands = runner._build_trtllm_fp8_operands(
        torch, validated, num_heads=16, rope_dim=0, selected_k=8, device=torch.device("cpu")
    )
    assert operands.query.shape == (2, 1, 16, 512)
    assert operands.cache.shape == (2, 1, 64, 512)
    assert operands.block_tables.shape == (2, 1, 8)
    assert operands.top_k_lens.tolist() == [1, 4]

    calls = []
    runner._launch_trtllm_fp8(
        lambda **kwargs: calls.append(kwargs),
        operands,
        softmax_scale=0.0625,
        rope_dim=0,
        selected_k=8,
    )
    assert calls[0]["qk_rope_head_dim"] == 0
    assert calls[0]["max_seq_len"] == calls[0]["sparse_mla_top_k"] == 8
    assert calls[0]["sparse_mla_top_k_lens"] is operands.top_k_lens


def test_trtllm_fp8_operands_are_seeded_standard_normal_per_token_and_head() -> None:
    from profiling.runners.attention import dsa_sparse_mla_attention as runner

    validated = runner._ValidatedArgs(
        num_queries=3,
        num_cache_tokens=130,
        valid_counts=(1, 2, 3),
        index_distribution="recent_contiguous",
    )

    def build():
        return runner._build_trtllm_fp8_operands(
            torch, validated, num_heads=4, rope_dim=0, selected_k=8, device=torch.device("cpu")
        )

    first, second = build(), build()
    assert torch.equal(first.query.view(torch.uint8), second.query.view(torch.uint8))
    assert torch.equal(first.cache.view(torch.uint8), second.cache.view(torch.uint8))
    query = first.query.float()
    cache = first.cache.float()
    # Every token and head holds its own values, not one broadcast row.
    assert not torch.equal(query[0, 0, 0], query[1, 0, 1])
    assert not torch.equal(cache[0, 0, 0], cache[1, 0, 5])
    assert abs(float(cache.std()) - 1.0) < 0.05
    assert abs(float(query.mean())) < 0.05


# GLM-5.3-Flash's rope-free BF16 latent (the training forward): d_qk 512.
_BF16_NOPE_SPEC = _BASE_SPEC | {"rope_dim": 0, "cache_layout": "token_major_mqa_bf16_latent"}


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        # Catches a rope-free shape accepted with the paged FP8 layout tag.
        ({"cache_layout": "hnd_paged_mqa_fp8_latent"}, "cache_layout must be"),
        # Catches the rope layout tag accepted for a rope-free shape.
        ({"cache_layout": "token_major_mqa_bf16_latent_rope"}, "cache_layout must be"),
        ({}, "reached allocation with score_dim 512"),
    ],
)
def test_bf16_rope_free_layout_builds_512_wide_operands(monkeypatch, overrides, match) -> None:
    from profiling.runners.attention import dsa_sparse_mla_attention as runner

    def reached(*_args, score_dim, **_kwargs):
        raise ProfilerNotImplemented(f"reached allocation with score_dim {score_dim}")

    monkeypatch.setattr(runner, "_build_operands", reached)
    monkeypatch.setattr("torch.cuda.current_device", lambda: 0)
    with pytest.raises(ProfilerNotImplemented, match=match):
        runner.profile_dsa_sparse_mla_attention_torch(**(_BF16_NOPE_SPEC | overrides))


def test_rope_free_composite_matches_reference() -> None:
    """Catches the composite or reference still assuming the 576-wide latent+rope score."""
    from profiling.runners.attention import dsa_sparse_mla_attention as runner

    q = torch.linspace(-0.8, 0.9, 3 * 2 * 512).reshape(3, 2, 512).to(torch.bfloat16)
    cache = torch.linspace(-1.0, 0.7, 7 * 512).reshape(7, 1, 512).to(torch.bfloat16)
    indices = torch.tensor([[[-1, 6, 2]], [[0, 3, -1]], [[6, 1, 4]]], dtype=torch.int32)
    actual = runner._torch_composite(torch, q, cache, indices, softmax_scale=0.0625)
    expected = dsa_sparse_mla_attention_reference(q, cache, indices, softmax_scale=0.0625)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert actual.shape == (3, 2, 512)


def test_nvfp4_backends_count_the_stored_row_once():
    from profiling.runners.attention.dsa_sparse_mla_attention import moved_bytes

    args = {
        "backend": "flashinfer_prims_ts_nvfp4",
        "num_queries": 2,
        "num_cache_tokens": 4096,
        "num_heads": 64,
        "selected_k": 2048,
        "latent_dim": 512,
        "rope_dim": 64,
        "q_dtype": "fp8_e4m3",
        "cache_dtype": "nvfp4_e2m1",
        "valid_counts": "u:2048x2",
        "index_distribution": "recent_contiguous",
    }
    # Both queries select the same 2,048 rows of 352 bytes.
    assert moved_bytes(**args) == 2 * 64 * (576 + 1024) + 4 * 2 * 2048 + 2048 * 352


def test_prims_ts_plans_for_the_next_cuda_graph_size():
    """Catches 24 rows measured on the plan for 32: vLLM plans every CUDA graph size."""
    from profiling.runners.attention.dsa_sparse_mla_attention_nvfp4 import plan_capacity

    rows = [1, 2, 3, 5, 8, 9, 16, 17, 24, 25, 33, 72, 256, 257, 1056]
    assert [plan_capacity(n) for n in rows] == [
        1,
        2,
        4,
        8,
        8,
        16,
        16,
        24,
        24,
        32,
        40,
        72,
        256,
        272,
        1056,
    ]


def test_each_bank_fills_to_its_own_width():
    """Catches a short context that leaves the window bank empty: the engine reads the
    latest tokens from both caches."""
    from profiling.runners.attention import dsa_sparse_mla_attention_nvfp4 as runner

    counts = (64, 512, 2100, 2176)
    assert runner.bank_shapes(runner.SPARSE_DECODE, 2176, counts) == [
        (2048, (64, 512, 2048, 2048)),
        (128, (64, 128, 128, 128)),
    ]
    assert runner.bank_shapes(runner.PRIMS_TS, 2048, (64, 2048)) == [(2048, (64, 2048))]
    rows = runner._cache_rows(runner.SPARSE_DECODE, 8, "u:512x8", 512, 2176, "recent_contiguous")
    assert rows == 512 + 128
