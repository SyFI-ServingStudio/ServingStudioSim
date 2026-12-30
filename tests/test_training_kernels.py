"""Behavioral tests for the training-kernel profilers (profiling/runners/training)."""

from dataclasses import fields

import pytest
import torch

from profiling.runners.exceptions import ProfilerNotImplemented


def test_args_match_the_rust_payload_fields() -> None:
    """Catches a Python schema drifting from the Rust enumerate() payload (names, order)."""
    from profiling.kernels.dsa_sparse_mla_train_backward import DsaSparseMlaTrainBackwardArgs
    from profiling.kernels.flash_attention_train_backward import FlashAttentionTrainBackwardArgs
    from profiling.kernels.gemm_dgrad import GemmDgradArgs
    from profiling.kernels.gemm_wgrad import GemmWgradArgs
    from profiling.kernels.grouped_gemm_wgrad import GroupedGemmWgradArgs
    from profiling.kernels.kda_chunk_train_backward import KdaChunkTrainBackwardArgs
    from profiling.kernels.multi_tensor_adam import MultiTensorAdamArgs
    from profiling.kernels.rms_norm_backward import RmsNormBackwardArgs

    expected = {
        GemmDgradArgs: ["m", "n", "k", "dtype"],
        GemmWgradArgs: ["m", "n", "k", "dtype"],
        GroupedGemmWgradArgs: ["n", "k", "dtype", "num_local_experts", "per_group_batches"],
        MultiTensorAdamArgs: ["num_elements"],
        RmsNormBackwardArgs: ["m", "hidden", "dtype"],
        KdaChunkTrainBackwardArgs: [
            "num_sequences",
            "sequence_length",
            "num_heads",
            "head_dim",
            "dtype",
        ],
        DsaSparseMlaTrainBackwardArgs: [
            "num_queries",
            "num_cache_tokens",
            "num_heads",
            "latent_dim",
            "rope_dim",
            "value_dim",
            "selected_k",
            "dtype",
        ],
        FlashAttentionTrainBackwardArgs: [
            "num_sequences",
            "sequence_length",
            "num_qo_heads",
            "num_kv_heads",
            "head_dim",
            "causal",
            "dtype",
        ],
    }
    for args_class, names in expected.items():
        assert [field.name for field in fields(args_class)] == names


def test_wgrad_accumulates_in_place_into_fp32() -> None:
    """Catches the measured call writing a new tensor instead of accumulating (beta = 1)."""
    from profiling.runners.training.gemm_wgrad import accumulate

    main_grad = torch.ones((3, 5), dtype=torch.float32)
    output_grad = torch.randn((7, 3), dtype=torch.bfloat16)
    layer_input = torch.randn((7, 5), dtype=torch.bfloat16)
    expected = main_grad + output_grad.float().t() @ layer_input.float()
    try:
        result = accumulate(torch, main_grad, output_grad, layer_input)
    except (RuntimeError, NotImplementedError):
        pytest.skip("this Torch build has no CPU addmm with out_dtype")
    assert result.data_ptr() == main_grad.data_ptr()
    torch.testing.assert_close(main_grad, expected, atol=1e-2, rtol=1e-2)


def test_wgrad_bytes_count_the_fp32_gradient_twice() -> None:
    from profiling.db.args import DType
    from profiling.runners.training.gemm_wgrad import logical_bytes

    assert logical_bytes(8, 16, 32, DType.BF16) == 2 * (8 * 16 + 8 * 32) + 8 * 16 * 32


@pytest.mark.parametrize(
    ("module", "function", "arguments"),
    [
        ("gemm_dgrad", "validate_args", (8, 16, 32, "fp32")),
        ("gemm_wgrad", "validate_args", (8, 16, 32, "fp8_e4m3")),
        ("grouped_gemm_wgrad", "validate_args", (16, 32, "fp16", 2, (1, 1))),
        ("rms_norm_backward", "validate_args", (8, 16, "fp8_e4m3")),
        ("kda_chunk_train_backward", "validate_args", (1, 64, 4, 96, "bf16")),
        (
            "dsa_sparse_mla_train_backward",
            "validate_args",
            (8, 4096, 128, 512, 64, 512, 2048, "bf16"),
        ),
        (
            "dsa_sparse_mla_train_backward",
            "validate_args",
            (8, 4096, 64, 512, 32, 512, 2048, "bf16"),
        ),
    ],
)
def test_unsupported_shapes_fail_before_allocation(module, function, arguments) -> None:
    """Catches a backend accepting a dtype or shape its library does not run."""
    import importlib

    validate = getattr(importlib.import_module(f"profiling.runners.training.{module}"), function)
    with pytest.raises(ProfilerNotImplemented):
        validate(*arguments)


def test_grouped_wgrad_rejects_mismatched_groups() -> None:
    from profiling.runners.training.grouped_gemm_wgrad import validate_args

    with pytest.raises(ValueError):
        validate_args(16, 32, "bf16", 3, (1, 1))
    with pytest.raises(ValueError):
        validate_args(16, 32, "bf16", 2, (0, 0))


def test_dsa_indices_are_distinct_per_row_and_padded_like_cudnn() -> None:
    """Catches duplicate keys in a row (which double-count softmax mass) or missing -1 padding."""
    from profiling.runners.training.dsa_sparse_mla_train_backward import scattered_indices

    indices = scattered_indices(torch, 5, 4096, 2051, "cpu")
    assert indices.shape == (5, 2176)
    assert indices.dtype is torch.int32
    assert (indices[:, 2051:] == -1).all()
    for row in indices[:, :2051]:
        assert row.unique().numel() == 2051
        assert int(row.min()) >= 0 and int(row.max()) < 4096


def test_dsa_reference_query_grad_matches_dense_autograd() -> None:
    """Catches a wrong hand-derived backward in the oracle the GPU result is checked against."""
    from profiling.runners.training.dsa_sparse_mla_train_backward import reference_query_grad

    generator = torch.Generator().manual_seed(0)
    latent = torch.randn((16, 512), generator=generator)
    query = torch.randn((2, 3, 512), generator=generator).requires_grad_(True)
    indices = torch.tensor([[1, 4, 9], [0, 15, 7]], dtype=torch.int32)
    output_grad = torch.randn((2, 3, 512), generator=generator)
    scale = 512**-0.5
    keys = latent[indices.long()]
    probabilities = (torch.einsum("rhd,rkd->rhk", query, keys) * scale).softmax(-1)
    torch.einsum("rhk,rkv->rhv", probabilities, keys).backward(output_grad)
    expected = query.grad
    actual = reference_query_grad(torch, query.detach(), latent, indices, output_grad, scale)
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)


def test_adam_oracle_is_adamw_step_one() -> None:
    """Catches the CPU oracle drifting from torch.optim.AdamW's first step."""
    from profiling.runners.training import multi_tensor_adam as runner

    parameter = torch.randn(64)
    gradient = torch.randn(64)
    expected = runner.expected_first_step(parameter, gradient, torch.zeros(64), torch.zeros(64))
    reference = parameter.clone().requires_grad_(True)
    optimizer = torch.optim.AdamW(
        [reference],
        lr=runner._LEARNING_RATE,
        betas=(runner._BETA1, runner._BETA2),
        eps=runner._EPSILON,
        weight_decay=runner._WEIGHT_DECAY,
    )
    reference.grad = gradient.clone()
    optimizer.step()
    torch.testing.assert_close(expected, reference.detach(), atol=1e-6, rtol=1e-5)


def test_flash_attention_flops_halve_when_causal() -> None:
    from profiling.runners.training.flash_attention_train import forward_flops

    assert forward_flops(2, 1024, 8, 128, False) == 4.0 * 2 * 8 * 1024 * 1024 * 128
    assert forward_flops(2, 1024, 8, 128, True) == forward_flops(2, 1024, 8, 128, False) / 2


def test_mqa_logits_cudnn_rejects_fp8_and_wrong_head_dim() -> None:
    from profiling.runners.attention.dsa_mqa_logits_prefill_cudnn import validate_args

    base = (4, 16, 1, 32, 128, "bf16", "bf16", "fp32", "fp32", "fp32", "single_causal_tail", False)
    validate_args(*base)
    with pytest.raises(ProfilerNotImplemented):
        validate_args(*base[:5], "fp8_e4m3", "fp8_e4m3", *base[7:])
    with pytest.raises(ProfilerNotImplemented):
        validate_args(*base[:4], 64, *base[5:])
