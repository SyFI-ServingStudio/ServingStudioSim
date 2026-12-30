"""Focused CPU tests for the ``kda_chunk_prefill`` ``flashkda`` backend.

Each test names the defect it guards against. FlashKDA itself only runs on
SM90+ GPUs, so its comparison against the per-token oracle runs inside the
runner, and its evidence comes from the Slurm smoke.
"""

from __future__ import annotations

import inspect
from dataclasses import fields, replace

import pytest
import torch

from profiling.db.args import DType, canonical_args
from profiling.db.registry import find_kernel_profiler_spec
from profiling.kernels.kda_chunk_prefill import KdaChunkPrefillArgs
from profiling.runners.attention import kda_chunk_prefill_flashinfer as flashinfer
from profiling.runners.attention import kda_chunk_prefill_flashkda as runner
from profiling.runners.attention import kda_chunk_prefill_vllm_triton as vllm_triton

_CAPTURE = dict(
    num_tokens=2048,
    max_sequence_length=2019,
    num_decode_sequences=29,
    num_heads=16,
    head_dim=128,
    dtype="bf16",
)


def test_runner_kwargs_are_the_args_fields() -> None:
    # Defect: the worker passing schema fields the flashkda entry does not take.
    names = [f.name for f in fields(KdaChunkPrefillArgs)]
    assert list(inspect.signature(runner.profile_kda_chunk_prefill_flashkda).parameters) == names


@pytest.mark.parametrize(
    ("override", "match"),
    [
        ({"head_dim": 64}, "head_dim=128"),  # flash_kda.cpp: D == 128 only
        ({"head_dim": 256}, "head_dim=128"),
        ({"dtype": "fp16"}, "flashkda requires dtype=bf16"),
        ({"max_sequence_length": 1, "num_tokens": 30}, "unreachable"),
        ({"num_decode_sequences": 2048}, "at least one full-length prefill"),
    ],
)
def test_rejects_shapes_flashkda_or_the_prefill_path_cannot_take(
    override: dict, match: str
) -> None:
    # Defect: profiling a head dim FlashKDA refuses at launch, or a topology the
    # prefill branch never sees, instead of failing before the GPU work.
    with pytest.raises(ValueError, match=match):
        runner.validate_args(**{**_CAPTURE, **override})


def test_capability_gate_matches_vllms_flashkda_dispatch() -> None:
    # Defect: offering FlashKDA on a GPU vLLM would run the Triton path on
    # (SM80, SM89), or refusing an SM10x/SM12x part vLLM sends to FlashKDA.
    support = find_kernel_profiler_spec("kda_chunk_prefill", "flashkda").supports
    for capability in [(9, 0), (10, 0), (10, 3), (12, 0), (12, 1)]:
        assert support.allows_compute_capability(capability), capability
    for capability in [(8, 0), (8, 9), (11, 0)]:
        assert not support.allows_compute_capability(capability), capability


def test_invoke_reproduces_vllms_flashkda_prefill_call() -> None:
    # Defect: timing pre-contiguous q/k/v (skips the three copy launches vLLM
    # pays), passing sigmoided or fp32 beta (FlashKDA sigmoids raw bf16 logits
    # in-kernel), or handing a state or offset tensor to another argument.
    shape = runner.validate_args(
        num_tokens=70,
        max_sequence_length=66,
        num_decode_sequences=4,
        num_heads=2,
        head_dim=128,
        dtype="bf16",
    )
    sizes: list = []

    def workspace_size(tokens: int, heads: int, sequences: int) -> int:
        sizes.append((tokens, heads, sequences))
        return 64

    operands = runner.build_operands(torch, shape, workspace_size, device=torch.device("cpu"))
    assert sizes == [(70, 2, 5)]
    seen: list = []
    states: dict = {}

    def fwd(*args, **kwargs) -> None:
        seen.extend(args)
        states.update(kwargs)

    runner.invoke(fwd, operands, shape.head_dim)
    q, k, v, g, beta, scale, out, workspace, a_log, dt_bias, lower_bound = seen
    h0, ht, cu = states["initial_state"], states["final_state"], states["cu_seqlens"]

    for copy, view in ((q, operands.q), (k, operands.k), (v, operands.v)):
        assert not view.is_contiguous() and view.stride(1) == 3 * 2 * 128
        assert copy.is_contiguous() and copy.data_ptr() != view.data_ptr()
        assert torch.equal(copy, view)
    assert g is operands.g and g.is_contiguous()
    assert beta.shape == (1, 70, 2) and beta.dtype is torch.bfloat16
    assert not beta.is_contiguous() and beta.data_ptr() != 0
    assert beta.stride(1) == 3 * 2 * 128 + 2 + 2 * 128  # merged in_proj row stride
    assert bool((beta < 0).any())  # raw logits, not post-sigmoid
    assert scale == pytest.approx(128**-0.5) and lower_bound == -5.0
    assert out is operands.out and out.shape == (1, 70, 2, 128) and out.dtype is torch.bfloat16
    assert workspace is operands.workspace and workspace.dtype is torch.uint8
    assert a_log.shape == (2,) and a_log.dtype is torch.float32
    assert dt_bias.shape == (2, 128) and dt_bias.dtype is torch.float32
    assert h0 is operands.initial_state and h0.shape == (5, 2, 128, 128)
    assert h0.dtype is torch.float32 and ht is operands.final_state
    assert bool(h0[:4].abs().sum(dim=(1, 2, 3)).gt(0).all()) and bool(h0[4:].eq(0).all())
    assert cu.dtype is torch.int32 and cu.tolist() == [0, 1, 2, 3, 4, 70]
    assert states["checkpoint_state"] is None and states["checkpoint_offsets"] is None


def test_strided_qkv_hands_over_the_views_without_a_copy() -> None:
    # Defect: a row keyed strided_qkv that still pays the three copy launches,
    # or that changes any other argument of the call.
    shape = runner.validate_args(**{**_CAPTURE, "num_heads": 2})
    operands = runner.build_operands(torch, shape, lambda *_: 64, device=torch.device("cpu"))
    copied: list = []
    strided: list = []
    runner.invoke(
        lambda *args, **kwargs: copied.extend([*args, *kwargs.values()]), operands, shape.head_dim
    )
    runner.invoke(
        lambda *args, **kwargs: strided.extend([*args, *kwargs.values()]),
        operands,
        shape.head_dim,
        strided_qkv=True,
    )
    assert all(
        passed is view
        for passed, view in zip(strided[:3], (operands.q, operands.k, operands.v), strict=True)
    )
    assert all(torch.equal(a, b) for a, b in zip(copied[:3], strided[:3], strict=True))
    assert all(a is b or a == b for a, b in zip(copied[3:], strided[3:], strict=True))


def test_strided_qkv_rekeys_nothing_and_other_backends_refuse_it() -> None:
    # Defect: spelling out the copying form missing the rows measured before the
    # field existed, or filing an identical Triton/FlashInfer row a second time.
    copying = KdaChunkPrefillArgs(**{**_CAPTURE, "dtype": DType.BF16})
    assert canonical_args(replace(copying, strided_qkv=False)) == copying
    for profile in (
        vllm_triton.profile_kda_chunk_prefill_vllm_triton,
        flashinfer.profile_kda_chunk_prefill_flashinfer_cute_persistent,
    ):
        with pytest.raises(ValueError, match="only flashkda takes it"):
            profile(**_CAPTURE, strided_qkv=True)


def test_runs_vllms_own_flashkda_build() -> None:
    # Defect: measuring a standalone FlashKDA build instead of the commit vLLM
    # vendors (_flashkda_C, pinned by the fork's CMake).
    spec = find_kernel_profiler_spec("kda_chunk_prefill", "flashkda")
    assert spec.subprocess_env == "vllm_env"
    assert runner._MODULE == "vllm._flashkda_C"
