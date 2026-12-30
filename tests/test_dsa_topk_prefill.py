"""Registration and Torch-runner tests for DSA prefill top-k selection."""

from __future__ import annotations

import subprocess
import sys
from dataclasses import fields
from types import SimpleNamespace

import pytest
import torch

from profiling import perf_api
from profiling.db.args import DType
from profiling.db.batch import coerce_args
from profiling.db.outlier import BatchOutlierPolicy
from profiling.db.registry import MetricFamily, find_kernel_profiler_spec, known_backends
from profiling.kernels.dsa_topk_prefill import KIND, DsaTopkPrefillArgs
from profiling.runners.attention.dsa_topk_prefill_reference import (
    dsa_topk_prefill_reference,
)
from profiling.runners.exceptions import KernelLaunchFailed, ProfilerNotImplemented

_BACKEND = "torch"
_VLLM_BACKEND = "vllm_cuda"
_SGLANG_BACKEND = "sglang_cuda"
_DEEP_SELECT_BACKEND = "deep_select"
_BASE_SPEC = {
    "num_queries": 128,
    "num_keys": 8192,
    "num_sequences": 1,
    "top_k": 2048,
    "logits_row_stride": 8448,
    "logits_dtype": "fp32",
    "index_dtype": "int32",
    "span_mode": "single_causal_tail",
}


def test_sglang_public_wrapper_receives_the_serving_arguments() -> None:
    from profiling.runners.attention.dsa_topk_prefill import _launch_sglang_topk

    recorded = {}

    def callable_(**kwargs):
        recorded.update(kwargs)
        return "output"

    operands = SimpleNamespace(logits="logits", row_starts="row_starts")
    extras = SimpleNamespace(
        lengths="lengths",
        src_page_table="page_table",
        cu_seqlens_q="cu_seqlens_q",
    )

    assert _launch_sglang_topk(callable_, operands, extras, top_k=2048) == "output"
    assert recorded == {
        "score": "logits",
        "lengths": "lengths",
        "page_table_size_1": "page_table",
        "cu_seqlens_q": "cu_seqlens_q",
        "topk": 2048,
        "row_starts": "row_starts",
    }


def test_args_field_order_and_dtype_coercion() -> None:
    assert [field.name for field in fields(DsaTopkPrefillArgs)] == [
        "num_queries",
        "num_keys",
        "num_sequences",
        "top_k",
        "logits_row_stride",
        "logits_dtype",
        "index_dtype",
        "span_mode",
        "queries_per_key",
    ]
    args = coerce_args(DsaTopkPrefillArgs, _BASE_SPEC)
    assert args == DsaTopkPrefillArgs(
        num_queries=128,
        num_keys=8192,
        num_sequences=1,
        top_k=2048,
        logits_row_stride=8448,
        logits_dtype=DType.FP32,
        index_dtype="int32",
        span_mode="single_causal_tail",
    )


def test_registration_support_and_facades() -> None:
    spec = find_kernel_profiler_spec(KIND, _BACKEND)

    assert KIND == "dsa_topk_prefill"
    assert known_backends(KIND) == [
        _BACKEND,
        _VLLM_BACKEND,
        _DEEP_SELECT_BACKEND,
        "flashinfer_gvr2",
        _SGLANG_BACKEND,
    ]
    assert spec.kernel_kind == spec.table_name == KIND
    assert spec.args_schema is DsaTopkPrefillArgs
    assert spec.metric_family is MetricFamily.COMPUTE
    assert spec.batch_outlier_policy == BatchOutlierPolicy()
    assert spec.subprocess_env is None
    assert spec.supports.kv is None
    assert spec.supports.allows(DType.FP32, gpu="NVIDIA H200")
    assert not spec.supports.allows(DType.BF16, gpu="NVIDIA H200")
    assert spec.supports.allows(DType.FP32, gpu="NVIDIA H100")
    assert spec.supports.allows(DType.FP32, gpu="NVIDIA B200")
    assert spec.runner_ref.module_name == ("profiling.runners.attention.dsa_topk_prefill")
    assert spec.runner_ref.function_name == "profile_dsa_topk_prefill_torch"
    assert hasattr(perf_api, "get_dsa_topk_prefill_times")
    assert hasattr(perf_api, "count_missing_dsa_topk_prefill")


def test_vllm_registration_reuses_schema_table_family_support_and_facades() -> None:
    torch_spec = find_kernel_profiler_spec(KIND, _BACKEND)
    vllm_spec = find_kernel_profiler_spec(KIND, _VLLM_BACKEND)

    assert vllm_spec.kernel_kind == torch_spec.kernel_kind == KIND
    assert vllm_spec.table_name == torch_spec.table_name == KIND
    assert vllm_spec.args_schema is torch_spec.args_schema is DsaTopkPrefillArgs
    assert vllm_spec.metric_family is torch_spec.metric_family is MetricFamily.COMPUTE
    assert vllm_spec.batch_outlier_policy == torch_spec.batch_outlier_policy
    assert vllm_spec.batch_outlier_policy == BatchOutlierPolicy()
    assert torch_spec.subprocess_env is None
    assert vllm_spec.subprocess_env == "vllm_env"
    assert vllm_spec.supports.kv is None
    assert vllm_spec.supports.allows(DType.FP32, gpu="NVIDIA H200")
    assert vllm_spec.supports.allows(DType.FP32, gpu="NVIDIA B200")
    assert not vllm_spec.supports.allows(DType.BF16, gpu="NVIDIA H200")
    assert vllm_spec.supports.allows(DType.FP32, gpu="NVIDIA H100")
    assert vllm_spec.runner_ref.module_name == ("profiling.runners.attention.dsa_topk_prefill")
    assert vllm_spec.runner_ref.function_name == ("profile_dsa_topk_prefill_vllm_cuda")
    assert hasattr(perf_api, "get_dsa_topk_prefill_times")
    assert hasattr(perf_api, "count_missing_dsa_topk_prefill")


@pytest.mark.parametrize("backend", [_DEEP_SELECT_BACKEND, "flashinfer_gvr2"])
def test_sm10x_backends_run_in_the_vllm_env(backend) -> None:
    spec = find_kernel_profiler_spec(KIND, backend)

    assert spec.args_schema is DsaTopkPrefillArgs
    assert spec.subprocess_env == "vllm_env"
    assert spec.supports.allows(DType.FP32, gpu="NVIDIA B200")
    assert not spec.supports.allows(DType.FP32, gpu="NVIDIA H200")
    assert not spec.supports.allows(DType.BF16, gpu="NVIDIA B200")
    assert spec.runner_ref.function_name == f"profile_dsa_topk_prefill_{backend}"


def test_deep_select_rejects_out_of_contract_shapes_before_loading(monkeypatch) -> None:
    from profiling.runners.attention import dsa_topk_prefill as runner

    def fail_if_loaded():
        raise AssertionError("DeepSelect must not load for an invalid spec")

    monkeypatch.setattr(runner, "_load_deep_select_backend", fail_if_loaded)
    with pytest.raises(ValueError, match="top_k <= 4096"):
        runner.profile_dsa_topk_prefill_deep_select(**(_BASE_SPEC | {"top_k": 4097}))


def test_deep_select_forwards_vllm_wrapper_arguments(monkeypatch) -> None:
    """Catches a positional slip in the 13-argument op (vLLM's deep_select_topk)."""
    from profiling.runners.attention import dsa_topk_prefill as runner

    operands = runner._build_operands(
        torch, num_queries=4, num_keys=16, top_k=3, logits_row_stride=256, device="cpu"
    )
    calls = []
    runner._launch_deep_select(lambda *args: calls.append(args), operands, top_k=3)

    (args,) = calls
    assert args[0] is operands.logits
    assert args[1] == 3
    assert args[2] is None  # no row starts
    assert args[3] is operands.row_ends
    assert args[7] is operands.out
    assert args[8] is None
    assert args[9] == -1
    assert len(args) == 13


def test_deep_select_output_rows_meet_the_store_alignment() -> None:
    from profiling.runners.attention.dsa_topk_prefill import _deep_select_output

    out = _deep_select_output(torch, num_queries=5, top_k=13, output_align=32, device="cpu")
    assert out.shape == (5, 13)
    assert out.stride(0) * 4 % 32 == 0


def test_selection_check_accepts_exact_and_rejects_wrong_top_k() -> None:
    from profiling.runners.attention.dsa_topk_prefill import (
        _build_operands,
        _check_selection,
        _torch_composite,
    )

    operands = _build_operands(
        torch, num_queries=8, num_keys=40, top_k=4, logits_row_stride=48, device="cpu"
    )
    _torch_composite(operands)
    _check_selection(torch, operands, top_k=4)

    last = operands.out.shape[0] - 1
    weakest = torch.argsort(operands.logits[last, :40])[:4].to(torch.int32)
    operands.out[last].copy_(weakest)
    with pytest.raises(KernelLaunchFailed, match="exact top-4"):
        _check_selection(torch, operands, top_k=4)


def test_registry_barrel_import_is_lazy() -> None:
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; import profiling.kernels; "
                "print('torch' in sys.modules); "
                "print('vllm' in sys.modules); "
                "print('profiling.runners.attention.dsa_topk_prefill' in sys.modules)"
            ),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert completed.stdout.splitlines() == ["False", "False", "False"]


def test_runner_ref_resolves_without_importing_torch() -> None:
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; from profiling.db.registry import "
                "find_kernel_profiler_spec; runner = find_kernel_profiler_spec("
                "'dsa_topk_prefill', 'torch').runner_ref.load(); "
                "vllm_runner = find_kernel_profiler_spec("
                "'dsa_topk_prefill', 'vllm_cuda').runner_ref.load(); "
                "print(runner.__module__); print(runner.__name__); "
                "print(vllm_runner.__module__); print(vllm_runner.__name__); "
                "print('torch' in sys.modules); print('vllm' in sys.modules)"
            ),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert completed.stdout.splitlines() == [
        "profiling.runners.attention.dsa_topk_prefill",
        "profile_dsa_topk_prefill_torch",
        "profiling.runners.attention.dsa_topk_prefill",
        "profile_dsa_topk_prefill_vllm_cuda",
        "False",
        "False",
    ]


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"num_queries": 0}, "must be > 0"),
        ({"num_keys": 0}, "must be > 0"),
        ({"num_queries": 129, "num_keys": 128}, "must be <= num_keys"),
        ({"num_sequences": 2}, "num_sequences=1"),
        ({"top_k": 0}, "top_k > 0"),
        ({"logits_row_stride": 0}, "positive and >= num_keys"),
        ({"logits_row_stride": 4095}, "positive and >= num_keys"),
        ({"logits_dtype": DType.BF16}, "logits_dtype=fp32"),
        ({"index_dtype": "int64"}, "index_dtype='int32'"),
        ({"span_mode": "ragged"}, "single_causal_tail"),
    ],
)
def test_rejects_unsupported_args_before_framework_import(overrides, match) -> None:
    from profiling.runners.attention import dsa_topk_prefill as runner

    kwargs = dict(_BASE_SPEC)
    kwargs.update(overrides)
    with pytest.raises(ValueError, match=match):
        runner.profile_dsa_topk_prefill_torch(**kwargs)


def test_explicit_unpadded_and_padded_strides_are_valid() -> None:
    from profiling.runners.attention.dsa_topk_prefill import _validate_args

    for stride in (8192, 8448, 16384):
        validated = _validate_args(**(_BASE_SPEC | {"logits_row_stride": stride}))
        assert validated[4] == stride


@pytest.mark.parametrize("top_k", [256, 512, 1024, 2048, 4096])
def test_runtime_top_k_backends_accept_any_positive_width(top_k) -> None:
    from profiling.runners.attention.dsa_topk_prefill import _validate_args, _validate_vllm_args

    assert _validate_args(**(_BASE_SPEC | {"top_k": top_k}))[3] == top_k
    assert _validate_vllm_args(**(_BASE_SPEC | {"top_k": top_k}))[3] == top_k


def test_sglang_keeps_its_compiled_2048_width(monkeypatch) -> None:
    from profiling.runners.attention import dsa_topk_prefill as runner

    def fail_if_loaded():
        raise AssertionError("SGLang loader must not run")

    monkeypatch.setattr(runner, "_load_sglang_cuda_backend", fail_if_loaded)
    with pytest.raises(ValueError, match=r"top_k in \[2048\]"):
        runner.profile_dsa_topk_prefill_sglang_cuda(**(_BASE_SPEC | {"top_k": 1024}))


def test_vllm_rejects_common_and_backend_specific_args_before_loading(
    monkeypatch,
) -> None:
    from profiling.runners.attention import dsa_topk_prefill as runner

    loaded = False

    def fail_if_loaded():
        nonlocal loaded
        loaded = True
        raise AssertionError("vLLM loader must not run")

    monkeypatch.setattr(runner, "_load_vllm_cuda_backend", fail_if_loaded)
    invalid_cases = [
        ({"num_queries": 0}, "must be > 0"),
        ({"num_keys": 0}, "must be > 0"),
        ({"num_queries": 129, "num_keys": 128}, "must be <= num_keys"),
        ({"num_sequences": 2}, "num_sequences=1"),
        ({"top_k": 0}, "top_k > 0"),
        ({"logits_row_stride": 0}, "positive and >= num_keys"),
        ({"logits_row_stride": 4095}, "positive and >= num_keys"),
        ({"logits_dtype": DType.BF16}, "logits_dtype=fp32"),
        ({"index_dtype": "int64"}, "index_dtype='int32'"),
        ({"span_mode": "ragged"}, "single_causal_tail"),
    ]
    for overrides, match in invalid_cases:
        kwargs = dict(_BASE_SPEC)
        kwargs.update(overrides)
        with pytest.raises(ValueError, match=match):
            runner.profile_dsa_topk_prefill_vllm_cuda(**kwargs)
    assert not loaded


def test_vllm_op_resolution_requires_registered_callable() -> None:
    from profiling.runners.attention.dsa_topk_prefill import (
        _resolve_vllm_prefill_op,
    )

    missing_namespace = SimpleNamespace(ops=SimpleNamespace())
    with pytest.raises(ProfilerNotImplemented, match="torch.ops._C is unavailable"):
        _resolve_vllm_prefill_op(missing_namespace)

    missing_op = SimpleNamespace(ops=SimpleNamespace(_C=SimpleNamespace()))
    with pytest.raises(
        ProfilerNotImplemented,
        match="top_k_per_row_prefill is unavailable",
    ):
        _resolve_vllm_prefill_op(missing_op)

    noncallable = SimpleNamespace(
        ops=SimpleNamespace(_C=SimpleNamespace(top_k_per_row_prefill=object()))
    )
    with pytest.raises(ProfilerNotImplemented, match="is not callable"):
        _resolve_vllm_prefill_op(noncallable)


def test_operand_layout_and_causal_tail_spans() -> None:
    from profiling.runners.attention.dsa_topk_prefill import _build_operands

    operands = _build_operands(
        torch,
        num_queries=8,
        num_keys=8,
        top_k=4,
        logits_row_stride=13,
        device="cpu",
    )

    assert operands.logits_backing.shape == (8, 13)
    assert operands.logits_backing.stride() == (13, 1)
    assert operands.logits.shape == (8, 8)
    assert operands.logits.stride() == (13, 1)
    assert not operands.logits.is_contiguous()
    assert operands.logits.untyped_storage().data_ptr() == (
        operands.logits_backing.untyped_storage().data_ptr()
    )
    assert operands.logits.storage_offset() == 0
    assert operands.row_starts.tolist() == [0] * 8
    assert operands.row_ends.tolist() == list(range(1, 9))
    assert operands.row_starts.dtype is torch.int32
    assert operands.row_ends.dtype is torch.int32
    assert operands.row_starts.is_contiguous()
    assert operands.row_ends.is_contiguous()
    assert operands.out.shape == (8, 4)
    assert operands.out.stride() == (4, 1)
    assert operands.out.dtype is torch.int32
    assert operands.valid_mask.shape == (8, 8)
    assert operands.long_row_indices.tolist() == [4, 5, 6, 7]
    assert bool(torch.isfinite(operands.logits).all())
    assert bool(torch.any(operands.logits < 0))
    assert bool(torch.any(operands.logits > 0))


def test_operand_scores_are_unsorted_distinct_and_seeded() -> None:
    """A sorted or row-repeated score template is the radix select's slow case
    (1.7x on vLLM's top_k_per_row_prefill at 16384 x 245760), so the rows must
    differ from each other and not ascend, and stay identical across builds."""
    from profiling.runners.attention.dsa_topk_prefill import _build_operands

    def build():
        return _build_operands(
            torch, num_queries=8, num_keys=64, top_k=4, logits_row_stride=80, device="cpu"
        )

    logits = build().logits
    assert logits.unique().numel() == logits.numel()
    assert not torch.equal(logits[0], logits[1])
    assert not bool((logits[:, 1:] >= logits[:, :-1]).all())
    assert torch.equal(build().logits_backing, build().logits_backing)


def _selected_value_map(logits, starts, ends, indices):
    selected = []
    for row in range(logits.shape[0]):
        length = int(ends[row] - starts[row])
        if length <= indices.shape[1]:
            selected.append(None)
            continue
        row_indices = indices[row].to(torch.int64)
        selected.append(
            sorted(logits[row, int(starts[row]) : int(ends[row])][row_indices].tolist())
        )
    return selected


def test_score_scale_keeps_sglang_below_its_rescan_at_every_length() -> None:
    from statistics import NormalDist

    from profiling.runners.attention.dsa_topk_prefill import _LOGITS_STD

    # SGLang's first pass bins FP16 scores four to an octave and rescans the row
    # when the bin holding the 2,048th score has 4,096 keys or more.
    rescan, top_k = 4096, 2048
    above = [(1 + step / 4) * 2.0**octave for octave in range(-14, 4) for step in range(4)]
    edges = [-edge for edge in reversed(above)] + [0.0] + above
    normal = NormalDist(0.0, _LOGITS_STD)
    share = [1 - normal.cdf(edge) for edge in edges]
    for num_keys in [round(4096 * 2 ** (i / 32)) for i in range(8 * 32 + 1)]:
        cutoff = max(i for i, tail in enumerate(share) if num_keys * tail >= top_k)
        in_bin = num_keys * (share[cutoff] - share[cutoff + 1])
        assert in_bin + 6 * in_bin**0.5 < rescan, num_keys


def test_vectorized_composite_matches_reference_and_preserves_inputs() -> None:
    from profiling.runners.attention.dsa_topk_prefill import (
        _build_operands,
        _torch_composite,
    )

    operands = _build_operands(
        torch,
        num_queries=8,
        num_keys=8,
        top_k=4,
        logits_row_stride=11,
        device="cpu",
    )
    logits_before = operands.logits_backing.clone()
    starts_before = operands.row_starts.clone()
    ends_before = operands.row_ends.clone()
    expected = torch.full_like(operands.out, -99)
    dsa_topk_prefill_reference(
        operands.logits,
        operands.row_starts,
        operands.row_ends,
        expected,
        top_k=4,
    )
    out_ptr = operands.out.untyped_storage().data_ptr()

    actual = _torch_composite(operands)

    assert actual is operands.out
    assert actual.untyped_storage().data_ptr() == out_ptr
    assert torch.equal(actual[:4], expected[:4])
    assert _selected_value_map(
        operands.logits,
        operands.row_starts,
        operands.row_ends,
        actual,
    ) == _selected_value_map(
        operands.logits,
        operands.row_starts,
        operands.row_ends,
        expected,
    )
    assert actual[0].tolist() == [0, -1, -1, -1]
    assert actual[3].tolist() == [0, 1, 2, 3]
    assert all(0 <= index < 5 for index in actual[4].tolist())
    assert torch.equal(operands.logits_backing, logits_before)
    assert torch.equal(operands.row_starts, starts_before)
    assert torch.equal(operands.row_ends, ends_before)


def test_composite_long_rows_uses_local_indices_with_ties() -> None:
    from profiling.runners.attention.dsa_topk_prefill import (
        _build_operands,
        _torch_composite,
    )

    operands = _build_operands(
        torch,
        num_queries=1,
        num_keys=7,
        top_k=3,
        logits_row_stride=9,
        device="cpu",
    )
    operands.logits[0].copy_(torch.tensor([-2, 5, 5, 1, 5, 3, -4], dtype=torch.float32))
    actual = _torch_composite(operands)

    assert sorted(actual[0].tolist()) == [1, 2, 4]
    assert sorted(operands.logits[0, actual[0].long()].tolist()) == [5.0, 5.0, 5.0]


def test_logical_bytes_accounts_only_valid_logits_metadata_and_output() -> None:
    from profiling.runners.attention.dsa_topk_prefill import _logical_bytes

    # Causal lengths are 5, 6, 7, 8: 26 valid FP32 logits.
    assert _logical_bytes(num_queries=4, num_keys=8, top_k=3) == (4 * 26 + 8 * 4 + 4 * 4 * 3)
    with pytest.raises(ValueError, match="must be > 0"):
        _logical_bytes(num_queries=0, num_keys=8, top_k=3)
    with pytest.raises(ValueError, match="must be <= num_keys"):
        _logical_bytes(num_queries=9, num_keys=8, top_k=3)


def test_profile_translates_runtime_failure(monkeypatch) -> None:
    from profiling.runners.attention import dsa_topk_prefill as runner

    monkeypatch.setattr(
        runner,
        "_build_operands",
        lambda *args, **kwargs: SimpleNamespace(),
    )
    monkeypatch.setattr(
        runner.Timer,
        "cupti",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("synthetic failure")),
    )
    with pytest.raises(KernelLaunchFailed, match="synthetic failure"):
        runner.profile_dsa_topk_prefill_torch(**_BASE_SPEC)


def test_vllm_profile_forwards_exact_operands_and_arguments(monkeypatch) -> None:
    from profiling.runners.attention import dsa_topk_prefill as runner

    operands = runner._build_operands(
        torch,
        num_queries=1,
        num_keys=2048,
        top_k=2048,
        logits_row_stride=2304,
        device="cpu",
    )
    calls = []

    def fake_op(*args):
        calls.append(args)
        return None

    fake_torch = SimpleNamespace(cuda=SimpleNamespace(synchronize=lambda: None))
    monkeypatch.setattr(
        runner,
        "_load_vllm_cuda_backend",
        lambda: (fake_torch, fake_op),
    )
    monkeypatch.setattr(runner, "_build_operands", lambda *args, **kwargs: operands)

    def fake_cupti(kernel, *, kernel_name):
        assert kernel_name == "topKPerRowPrefill"
        assert kernel() is None
        return 0.5

    monkeypatch.setattr(runner.Timer, "cupti", fake_cupti)
    monkeypatch.setattr(runner.Energy, "perf", lambda *args, **kwargs: 0.25)

    metrics = runner.profile_dsa_topk_prefill_vllm_cuda(
        **(_BASE_SPEC | {"num_queries": 1, "num_keys": 2048, "logits_row_stride": 2304})
    )

    assert len(calls) == 2  # exact-shape warmup, then the timed callable
    for call in calls:
        assert call == (
            operands.logits,
            operands.row_starts,
            operands.row_ends,
            operands.out,
            1,
            2304,
            1,
            2048,
        )
    assert metrics.time_ms == 0.5
    assert metrics.energy_j == 0.25
    assert metrics.tflops == 0.0
    assert metrics.memory_bandwidth_gbps > 0


def test_vllm_profile_translates_runtime_failure(monkeypatch) -> None:
    from profiling.runners.attention import dsa_topk_prefill as runner

    fake_torch = SimpleNamespace(cuda=SimpleNamespace(synchronize=lambda: None))

    def fail_launch(*args):
        raise RuntimeError("synthetic vLLM launch failure")

    monkeypatch.setattr(
        runner,
        "_load_vllm_cuda_backend",
        lambda: (fake_torch, fail_launch),
    )
    monkeypatch.setattr(
        runner,
        "_build_operands",
        lambda *args, **kwargs: SimpleNamespace(
            logits=SimpleNamespace(stride=lambda dim: (8448, 1)[dim]),
            row_starts=object(),
            row_ends=object(),
            out=object(),
        ),
    )
    with pytest.raises(KernelLaunchFailed, match="synthetic vLLM launch failure"):
        runner.profile_dsa_topk_prefill_vllm_cuda(**_BASE_SPEC)
