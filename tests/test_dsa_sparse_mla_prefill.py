"""Contracts for GLM-5.2's B200 varlen sparse-MLA prefill L1."""

from dataclasses import fields

import pytest
import torch

from profiling.db.args import DType
from profiling.db.batch import coerce_args
from profiling.db.registry import find_kernel_profiler_spec, known_backends
from profiling.kernels.dsa_sparse_mla_prefill import (
    KIND,
    DsaSparseMlaPrefillArgs,
)
from profiling.runners.exceptions import ProfilerNotImplemented

_BASE_SPEC = {
    "query_context_pairs": ((2, 3), (1, 65)),
    "num_heads": 16,
    "num_kv_heads": 1,
    "selected_k": 2048,
    "latent_dim": 512,
    "rope_dim": 64,
    "value_dim": 512,
    "softmax_scale": 0.0625,
    "q_dtype": "fp8_e4m3",
    "cache_dtype": "fp8_e4m3",
    "index_dtype": "int32",
    "output_dtype": "bf16",
    "index_distribution": "recent_contiguous",
    "cache_layout": "hnd_paged_mqa_fp8_latent_rope",
}


def test_args_and_registration_preserve_varlen_request_boundaries():
    assert [field.name for field in fields(DsaSparseMlaPrefillArgs)] == list(_BASE_SPEC)
    args = coerce_args(DsaSparseMlaPrefillArgs, _BASE_SPEC)
    assert args.query_context_pairs == ((2, 3), (1, 65))
    assert args.q_dtype is args.cache_dtype is DType.FP8_E4M3
    assert args.output_dtype is DType.BF16

    assert known_backends(KIND) == [
        "flashinfer_trtllm_fp8",
        "vllm_flashmla_upconvert_bf16",
        "vllm_nvfp4_gather_flash_attention",
    ]
    spec = find_kernel_profiler_spec(KIND, "flashinfer_trtllm_fp8")
    assert spec.args_schema is DsaSparseMlaPrefillArgs
    assert spec.subprocess_env == "vllm_env"
    assert spec.supports.allows(
        DType.FP8_E4M3,
        kv_dtype=DType.FP8_E4M3,
        gpu="NVIDIA B200",
    )
    assert not spec.supports.allows(
        DType.FP8_E4M3,
        kv_dtype=DType.FP8_E4M3,
        gpu="NVIDIA H200",
    )
    assert spec.runner_ref.function_name == ("profile_dsa_sparse_mla_prefill_flashinfer_trtllm_fp8")


def test_validation_retains_boundaries_valid_counts_and_page_offsets():
    from profiling.runners.attention.dsa_sparse_mla_prefill import _validate_args

    shape = _validate_args(**_BASE_SPEC)
    assert shape.pairs == ((2, 3), (1, 65))
    assert shape.valid_counts == (2, 3, 65)
    assert shape.request_page_offsets == (0, 1)
    assert shape.num_pages == 3
    assert shape.num_queries == 3


@pytest.mark.parametrize("num_heads", [1, 8, 16, 32, 64, 128])
def test_validation_accepts_any_positive_head_count(num_heads):
    from profiling.runners.attention.dsa_sparse_mla_prefill import _validate_args

    assert _validate_args(**(_BASE_SPEC | {"num_heads": num_heads})).num_heads == num_heads


@pytest.mark.parametrize(
    ("overrides", "error", "match"),
    [
        ({"query_context_pairs": ()}, ValueError, "nonempty tuple"),
        ({"query_context_pairs": ((0, 1),)}, ValueError, "0 < query <= context"),
        ({"query_context_pairs": ((2, 1),)}, ValueError, "0 < query <= context"),
        ({"query_context_pairs": ([1, 1],)}, TypeError, "integer.*pairs"),
        ({"num_heads": 0}, ValueError, "num_heads must be >= 1"),
        ({"num_heads": 16.0}, TypeError, "num_heads must be an integer"),
        ({"selected_k": 0}, ValueError, "selected_k must be >= 1"),
        ({"softmax_scale": 0.0}, ValueError, "softmax_scale must be positive"),
        ({"latent_dim": 256}, ProfilerNotImplemented, "model identity"),
        ({"q_dtype": "bf16"}, ProfilerNotImplemented, "storage identity"),
        ({"cache_layout": "token_major"}, ProfilerNotImplemented, "storage identity"),
        ({"index_distribution": "random"}, ProfilerNotImplemented, "index_distribution"),
    ],
)
def test_validation_fails_closed(overrides, error, match):
    from profiling.runners.attention.dsa_sparse_mla_prefill import _validate_args

    with pytest.raises(error, match=match):
        _validate_args(**(_BASE_SPEC | overrides))


def test_unmeasured_widths_and_scales_are_accepted():
    from profiling.runners.attention.dsa_sparse_mla_prefill import _validate_args

    shape = _validate_args(**(_BASE_SPEC | {"selected_k": 1024, "softmax_scale": 576**-0.5}))
    assert shape.selected_k == 1024
    assert max(shape.valid_counts) <= 1024
    assert _validate_args(**(_BASE_SPEC | {"selected_k": 2176})).selected_k == 2176


def test_operand_builder_keeps_requests_in_disjoint_physical_page_ranges(
    monkeypatch,
):
    from profiling.runners.attention import dsa_sparse_mla_prefill as runner

    monkeypatch.setattr(runner, "_TRTLLM_WORKSPACE_BYTES", 16)
    shape = runner._Shape(
        num_heads=16,
        selected_k=4,
        pairs=((2, 3), (1, 65)),
        valid_counts=(2, 3, 4),
        request_page_offsets=(0, 1),
        num_pages=3,
        index_distribution="recent_contiguous",
    )
    operands = runner._build_operands(torch, shape, device=torch.device("cpu"))

    assert operands.query.shape == (3, 1, 16, 576)
    assert operands.query.dtype is torch.float8_e4m3fn
    assert operands.cache.shape == (3, 1, 64, 576)
    assert operands.cache.dtype is torch.float8_e4m3fn
    assert operands.seq_lens.tolist() == [2, 3, 4]
    assert operands.block_tables[0, 0].tolist() == [0, 1, 0, 0]
    assert operands.block_tables[1, 0].tolist() == [0, 1, 2, 0]
    assert operands.block_tables[2, 0].tolist() == [125, 126, 127, 128]
    assert int(operands.block_tables[:2].max()) < 64
    assert int(operands.block_tables[2].min()) >= 64
    assert operands.workspace.numel() == 16


def test_runner_ref_loads_without_importing_frameworks():
    runner = find_kernel_profiler_spec(KIND, "flashinfer_trtllm_fp8").runner_ref.load()
    assert runner.__name__ == ("profile_dsa_sparse_mla_prefill_flashinfer_trtllm_fp8")


_FLASHMLA = "vllm_flashmla_upconvert_bf16"


def test_flashmla_backend_serves_the_fp8_config_on_sm10x_only():
    # The arch's prefill config is FP8 q/cache; a BF16-only registration would
    # never be eligible for best-of beside flashinfer_trtllm_fp8.
    spec = find_kernel_profiler_spec(KIND, _FLASHMLA)
    assert spec.args_schema is DsaSparseMlaPrefillArgs
    assert spec.subprocess_env == "vllm_env"
    assert spec.supports.allows(DType.FP8_E4M3, kv_dtype=DType.FP8_E4M3, gpu="NVIDIA B200")
    assert not spec.supports.allows(DType.FP8_E4M3, kv_dtype=DType.FP8_E4M3, gpu="NVIDIA H200")
    assert spec.runner_ref.load().__name__ == (
        "profile_dsa_sparse_mla_prefill_vllm_flashmla_upconvert_bf16"
    )


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"num_heads": 16}, "num_heads in"),
        ({"num_heads": 32}, "num_heads in"),
        ({"num_heads": 64, "selected_k": 2080}, "selected_k % 64"),
        ({"num_heads": 128, "selected_k": 2112}, "selected_k % 128"),
        ({"num_heads": 64, "q_dtype": "bf16"}, "vllm_flashmla_upconvert_bf16 requires storage"),
    ],
)
def test_flashmla_validation_fails_closed_on_unsupported_tiles(overrides, match):
    from profiling.runners.attention.dsa_sparse_mla_prefill_flashmla import _validate

    spec = _BASE_SPEC | overrides
    with pytest.raises(ProfilerNotImplemented, match=match):
        _validate(
            spec.pop("query_context_pairs"), spec.pop("num_heads"), spec.pop("selected_k"), **spec
        )


def _flashmla_shape(pairs, selected_k=4, distribution="recent_contiguous", num_heads=64):
    # The builder is K-generic, so a narrow top-k keeps the CPU operands small
    # (the FlashMLA tile check is covered above).
    from profiling.runners.attention.dsa_sparse_mla_prefill import _validate_args

    return _validate_args(
        **(
            _BASE_SPEC
            | {
                "query_context_pairs": pairs,
                "num_heads": num_heads,
                "selected_k": selected_k,
                "index_distribution": distribution,
            }
        )
    )


@pytest.mark.parametrize("distribution", ["recent_contiguous", "uniform_stride"])
def test_flashmla_indices_address_each_requests_own_workspace_rows(distribution):
    # vLLM remaps prefill top-k into the gathered workspace; a row indexing
    # another request's rows, or past its own causal position, would time a
    # different gather/attention pattern than production.
    from profiling.runners.attention import dsa_sparse_mla_prefill_flashmla as runner

    shape = _flashmla_shape(((2, 3), (3, 70)), distribution=distribution)
    operands = runner._build_operands(
        torch, shape, softmax_scale=0.0625, device=torch.device("cpu")
    )

    assert operands.workspace.shape == (73, 576)
    assert operands.workspace_starts.tolist() == [0, 3]
    assert operands.cache.shape == (1 + 2, 64, 656)
    assert operands.block_table.tolist() == [[0, 0], [1, 2]]
    assert operands.topk_length.tolist() == [2, 3, 4, 4, 4]
    rows = [(0, 1), (0, 2), (1, 67), (1, 68), (1, 69)]
    for row, (request, position) in enumerate(rows):
        count = operands.topk_length[row].item()
        selected = operands.indices[row, 0, :count]
        start = operands.workspace_starts[request].item()
        assert int(selected.min()) >= start
        assert int(selected.max()) <= start + position
        assert (operands.indices[row, 0, count:] == -1).all()
    if distribution == "recent_contiguous":
        assert operands.indices[4, 0].tolist() == [3 + 66, 3 + 67, 3 + 68, 3 + 69]


def test_flashmla_template_rows_pack_the_fp8_ds_mla_layout():
    # The gather kernel reads 512 e4m3 values, 4 fp32 scales (one per 128), and
    # 64 bf16 RoPE values per 656-byte row; a misplaced plane would still time
    # but the output check would compare against the wrong reference.
    from profiling.runners.attention import dsa_sparse_mla_prefill_flashmla as runner

    packed, upconverted = runner._template(torch, torch.device("cpu"))
    row = 5
    nope = packed[row, :512].view(torch.float8_e4m3fn).float()
    scales = packed[row, 512:528].view(torch.float32)
    rope = packed[row, 528:656].view(torch.bfloat16)
    expected = torch.cat(((nope.view(4, 128) * scales[:, None]).view(512).to(torch.bfloat16), rope))
    assert torch.equal(upconverted[row], expected)
    reference = torch.linspace(-0.5, 0.5, 512) + row / 512.0
    torch.testing.assert_close(upconverted[row, :512].float(), reference, atol=0.0, rtol=1 / 16)


def test_flashmla_workspace_rows_map_to_their_physical_cache_rows():
    from profiling.runners.attention import dsa_sparse_mla_prefill_flashmla as runner

    shape = _flashmla_shape(((2, 3), (3, 70)))
    rows = torch.tensor([0, 2, 3, 3 + 64, 72])
    # Request 1 starts at physical block 1 (row 64).
    assert runner._workspace_source_rows(torch, shape, rows).tolist() == [0, 2, 64, 128, 133]


def test_flashmla_logical_bytes_count_the_gather_of_every_context_token():
    from profiling.runners.attention import dsa_sparse_mla_prefill_flashmla as runner

    shape = _flashmla_shape(((2, 3),), selected_k=2048, num_heads=16)
    # Mirrors simulator dsa_sparse_mla_prefill.rs flashmla_logical_bytes_match_the_profiler.
    expected = (
        2 * 2 * 16 * 576
        + 4 * 2 * 2048
        + 4 * 2
        + 2 * 3 * 576  # the rows read 2 + 3 tokens, 3 different ones
        + 2 * 2 * 16 * 512
        + 8 * 2 * 16
        + 4 * 2 * 16 * 512
        + 3 * (656 + 2 * 576)
    )
    assert runner._logical_bytes(shape, workspace_rows=3) == expected


def test_flashmla_chunks_follow_vllms_prefill_workspace():
    # vLLM gathers at most factor x max_model_len context rows per launch; one
    # 64M-row gather (64 requests at 1M) hit a device-side assert on B200.
    from profiling.runners.attention import dsa_sparse_mla_prefill_flashmla as runner

    shape = _flashmla_shape(((2, 1_048_576), (2, 1_048_576), (3, 1_048_576), (1, 5)))
    chunks = runner._chunks(shape)
    assert [chunk.pairs for chunk in chunks] == [
        ((2, 1_048_576), (2, 1_048_576)),
        ((3, 1_048_576), (1, 5)),
    ]
    assert [chunk.valid_counts for chunk in chunks] == [
        shape.valid_counts[:4],
        shape.valid_counts[4:],
    ]
    assert runner._chunks(_flashmla_shape(((2, 3), (3, 70))))[0].pairs == ((2, 3), (3, 70))


_NVFP4_SPEC = {
    **_BASE_SPEC,
    "num_heads": 64,
    "cache_dtype": "nvfp4_e2m1",
    "cache_layout": "paged_mqa_nvfp4_latent_fp8_rope",
}


def test_nvfp4_backend_takes_only_its_cache_and_widths():
    from profiling.runners.attention import dsa_sparse_mla_prefill_nvfp4 as nvfp4

    assert nvfp4._validate(**_NVFP4_SPEC).num_queries == 3
    for bad in ({"cache_dtype": "fp8_e4m3"}, {"num_heads": 128}, {"selected_k": 2000}):
        with pytest.raises(ProfilerNotImplemented):
            nvfp4._validate(**{**_NVFP4_SPEC, **bad})
    with pytest.raises(ProfilerNotImplemented, match="one workspace"):
        nvfp4._validate(**{**_NVFP4_SPEC, "query_context_pairs": ((1, 300_000), (1, 300_000))})


def test_nvfp4_rows_decode_to_the_fp8_rows_the_gather_writes():
    from profiling.runners.attention.dsa_sparse_mla_prefill_nvfp4 import template

    stored, fp8 = template(torch, "cpu")
    values = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    byte = stored[:, 100].long()  # latent values 200 (low nibble) and 201 (high)
    for dim, code in ((200, byte & 15), (201, byte >> 4)):
        s = dim // 16
        scale = stored[:, 320 + 8 * (s & 3) + (s >> 2)].contiguous().view(torch.float8_e4m3fn)
        want = values[code & 7] * (1 - 2.0 * (code >> 3)) * scale.float()
        assert torch.equal(want.to(torch.float8_e4m3fn).float(), fp8[:, dim].float())
