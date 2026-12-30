import sys
import types

import pytest
import torch

from profiling.db.args import DType
from profiling.db.registry import backend_supports
from profiling.runners.attention import fa3_varlen_attention as runner
from profiling.runners.attention.fa4_varlen_attention_reference import (
    gather_request_kv,
    varlen_attention_reference,
)


def _shape(**overrides):
    args = dict(
        num_qo_heads=6,
        num_kv_heads=2,
        head_dim=16,
        page_size=24,
        q_dtype="fp8_e4m3",
        kv_dtype="fp8_e4m3",
        num_splits=32,
        query_context_pairs=((1, 9), (1, 60), (5, 30)),
    )
    args.update(overrides)
    return runner._validate_args(**args)


def _fake_flash_attn(monkeypatch, calls):
    """vllm_flash_attn whose attention is the reference, recording its arguments."""

    def metadata(**kwargs):
        calls["schedule"] = kwargs
        return "schedule"

    def attention(**kwargs):
        calls["call"] = kwargs
        starts = kwargs["cu_seqlens_q"].tolist()
        for request, context in enumerate(kwargs["seqused_k"].tolist()):
            rows = slice(starts[request], starts[request + 1])
            query = rows.stop - rows.start
            keys, values = gather_request_kv(
                kwargs["k"], kwargs["v"], kwargs["block_table"][request], context
            )
            kwargs["out"][rows] = varlen_attention_reference(
                kwargs["q"][rows].float(),
                torch.arange(context - query, context),
                keys,
                values,
                softmax_scale=kwargs["softmax_scale"],
                window=0,
            ).to(torch.bfloat16)
        return kwargs["out"]

    module = types.ModuleType("vllm.vllm_flash_attn")
    module.flash_attn_varlen_func = attention
    module.get_scheduler_metadata = metadata
    monkeypatch.setitem(sys.modules, "vllm", types.ModuleType("vllm"))
    monkeypatch.setitem(sys.modules, "vllm.vllm_flash_attn", module)


def test_one_call_holds_the_whole_batch_and_passes_the_split_count_twice(monkeypatch):
    # Defect caught: decode and prefill measured apart, or a split count that the
    # schedule and the kernel do not share (the rows this kind replaced passed 0).
    calls = {}
    _fake_flash_attn(monkeypatch, calls)
    shape = _shape()
    work, run = runner.build_vllm_fa3(torch, shape, torch.device("cpu"))
    run()
    assert calls["call"]["fa_version"] == 3
    assert calls["call"]["scheduler_metadata"] == "schedule"
    assert calls["call"]["num_splits"] == calls["schedule"]["num_splits"] == 32
    assert calls["call"]["cu_seqlens_q"].tolist() == [0, 1, 2, 7]
    assert (calls["call"]["max_seqlen_q"], calls["call"]["max_seqlen_k"]) == (5, 60)
    assert calls["schedule"]["page_size"] == 24
    assert work.key_cache.shape == (1 + 1 + 3 + 2, 24, 2, 16)
    # K and V of one head are neighbours in the page, as in the engine's cache.
    assert work.key_cache.stride() == work.value_cache.stride() == (24 * 2 * 32, 2 * 32, 32, 1)
    assert work.value_cache.storage_offset() == 16
    assert runner.check_against_reference(torch, shape, work) < 0.02


def test_a_wrong_output_row_is_rejected(monkeypatch):
    calls = {}
    _fake_flash_attn(monkeypatch, calls)
    shape = _shape()
    work, run = runner.build_vllm_fa3(torch, shape, torch.device("cpu"))
    run()
    work.out[-1] *= 1.2
    with pytest.raises(runner.KernelLaunchFailed, match="request 2, row 4"):
        runner.check_against_reference(torch, shape, work)


def test_work_counts_the_causal_prefix_and_the_element_sizes():
    # Defect caught: bf16 K/V bytes for an fp8 cache, or a chunk's own keys counted
    # as if every query saw the whole chunk.
    shape = _shape(query_context_pairs=((3, 10), (1, 4)))
    assert runner.visible_keys(shape) == (8 + 9 + 10) + 4
    assert runner.logical_bytes(shape) == 4 * 6 * 16 * 3 + 14 * 2 * 16 * 2


@pytest.mark.parametrize(
    "overrides",
    [
        dict(query_context_pairs=((2, 1),)),
        dict(query_context_pairs=()),
        dict(num_kv_heads=4),
        dict(num_splits=-1),
        dict(kv_dtype="bf16"),
    ],
)
def test_invalid_shapes_are_rejected(overrides):
    with pytest.raises((ValueError, runner.ProfilerNotImplemented)):
        _shape(**overrides)


def test_fa3_runs_on_sm90_with_an_fp8_cache_only():
    fp8 = DType.FP8_E4M3
    for gpu, runs in (("NVIDIA H100", True), ("NVIDIA H200", True), ("NVIDIA B200", False)):
        assert backend_supports(runner.KIND, runner.BACKEND, fp8, fp8, gpu=gpu) is runs
    assert not backend_supports(runner.KIND, runner.BACKEND, fp8, DType.BF16, gpu="NVIDIA H200")
