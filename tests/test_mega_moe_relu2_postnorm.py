"""CPU unit tests for mega_moe_relu2_postnorm schema, validation, routing, and reference math."""

from __future__ import annotations

import sys
from dataclasses import fields
from types import ModuleType, SimpleNamespace

import pytest

from profiling.db.args import DType
from profiling.db.batch import coerce_args
from profiling.db.registry import find_kernel_profiler_spec
from profiling.kernels.mega_moe_relu2_postnorm import KIND, MegaMoeRelu2PostnormArgs
from profiling.runners.moe import mega_moe_relu2_postnorm as runner
from profiling.runners.moe import mega_moe_relu2_postnorm_gathered as gathered
from profiling.runners.moe import mega_moe_relu2_postnorm_reference as reference


def _base_spec(**overrides) -> dict:
    ep_size = overrides.get("ep_size", 8)
    num_tokens = overrides.get("num_tokens", 16)
    num_experts = overrides.get("num_experts", 256)
    top_k = overrides.get("top_k", 8)
    total_rows = ep_size * num_tokens * top_k
    q, rem = divmod(total_rows, num_experts)
    default_rows = [q + (1 if i < rem else 0) for i in range(num_experts)]
    spec = dict(
        ep_size=ep_size,
        num_tokens=num_tokens,
        hidden_size=8192,
        intermediate_size=4096,
        shared_intermediate_size=8192,
        num_experts=num_experts,
        num_shared_experts=1,
        top_k=top_k,
        activation_dtype="mxfp8_e4m3",
        weight_dtype="mxfp4_e2m1",
        shared_weight_dtype="bf16",
        per_slot_rows=default_rows,
    )
    spec.update(overrides)
    return spec


def test_registry_and_schema_contract() -> None:
    """Catches accidental KIND/backend/env/field-order drift between Python and Rust."""
    spec = find_kernel_profiler_spec(KIND, "deepgemm_sm100")
    assert spec is not None
    assert spec.kernel_kind == "mega_moe_relu2_postnorm"
    assert spec.table_name == "mega_moe_relu2_postnorm"
    assert spec.subprocess_env == "vllm_env"
    assert spec.list_native is True
    assert spec.gpu_count_fn({"ep_size": 8}) == 8
    assert [f.name for f in fields(MegaMoeRelu2PostnormArgs)] == [
        "ep_size",
        "num_tokens",
        "hidden_size",
        "intermediate_size",
        "shared_intermediate_size",
        "num_experts",
        "num_shared_experts",
        "top_k",
        "activation_dtype",
        "weight_dtype",
        "shared_weight_dtype",
        "per_slot_rows",
    ]
    parsed = coerce_args(MegaMoeRelu2PostnormArgs, _base_spec())
    assert isinstance(parsed, MegaMoeRelu2PostnormArgs)
    assert parsed.activation_dtype is DType.MXFP8_E4M3
    assert parsed.weight_dtype is DType.MXFP4_E2M1
    assert parsed.shared_weight_dtype is DType.BF16


def test_validate_rejects_bad_dtypes_and_shared_shapes() -> None:
    """Catches unsupported dtypes or shared_intermediate_size values that DeepGEMM cannot launch."""
    runner._validate(**_base_spec())

    with pytest.raises(Exception, match="mxfp8_e4m3"):
        runner._validate(**_base_spec(activation_dtype="bf16"))
    with pytest.raises(Exception, match="mxfp4_e2m1"):
        runner._validate(**_base_spec(weight_dtype="fp8_e4m3"))
    with pytest.raises(Exception, match="bf16"):
        runner._validate(**_base_spec(shared_weight_dtype="mxfp8_e4m3"))
    with pytest.raises(ValueError, match="multiple of intermediate_size"):
        runner._validate(**_base_spec(shared_intermediate_size=6144))
    with pytest.raises(ValueError, match="must be 0"):
        runner._validate(**_base_spec(num_shared_experts=0, shared_intermediate_size=8192))
    # Valid when both num_shared_experts and shared_intermediate_size are 0.
    runner._validate(**_base_spec(num_shared_experts=0, shared_intermediate_size=0))


@pytest.mark.parametrize("ep_size", [1, 8])
def test_slot_topk_realizes_histogram_with_distinct_slots(ep_size: int) -> None:
    """Catches routing histogram mismatch or duplicate slots within a token."""
    import numpy as np

    num_tokens, top_k, slots = 64, 8, 32
    rng = np.random.default_rng(7)
    group = ep_size * num_tokens
    weights = np.r_[[6.0] * 4, [1.0] * (slots - 4)]
    rows = rng.multinomial(group * top_k, weights / weights.sum())
    while rows.max() > group:
        hot = rows.argmax()
        rows[(hot + 1) % slots] += rows[hot] - group
        rows[hot] = group

    ids = runner.slot_topk(rows.tolist(), ep_size, num_tokens, top_k)
    assert ids.shape == (ep_size, num_tokens, top_k)
    assert np.array_equal(np.bincount(ids.ravel(), minlength=slots), rows)
    flat = ids.reshape(-1, top_k)
    assert all(len(set(t)) == top_k for t in flat.tolist())

    runner._validate(
        **_base_spec(
            ep_size=ep_size,
            num_tokens=num_tokens,
            num_experts=slots,
            top_k=top_k,
            per_slot_rows=rows.tolist(),
        )
    )
    with pytest.raises(ValueError, match="sum"):
        runner._validate(
            **_base_spec(
                ep_size=ep_size,
                num_tokens=num_tokens,
                num_experts=slots,
                top_k=top_k,
                per_slot_rows=[0] * slots,
            )
        )


def test_reference_nongated_relu2_and_post_expert_rmsnorm() -> None:
    """Catches gated L1 shape assumptions, wrong ReLU² activation, or applying
    routing weights before (instead of after) per-expert FP32 RMSNorm."""
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)

    tokens, hidden, inter, shared_inter, experts, top_k = 8, 64, 32, 64, 4, 2
    eps = 1e-12
    x = torch.randn(tokens, hidden)
    idx = torch.stack([torch.randperm(experts)[:top_k] for _ in range(tokens)])
    w = 0.2 + torch.rand(tokens, top_k)
    # Non-gated L1 has shape [experts, inter, hidden] (not 2 * inter).
    l1 = torch.randn(experts, inter, hidden) / 8
    l2 = torch.randn(experts, hidden, inter) / 8
    scales = 0.5 + torch.rand(experts, hidden)

    # 1. Multi-rank partials sum to dense MoE.
    partials = sum(
        reference.expert_partial(
            torch,
            x,
            idx,
            w,
            l1[r * 2 : r * 2 + 2],
            l2[r * 2 : r * 2 + 2],
            scales[r * 2 : r * 2 + 2],
            r * 2,
            eps,
        )
        for r in range(2)
    )
    dense = reference.expert_partial(torch, x, idx, w, l1, l2, scales, 0, eps)
    torch.testing.assert_close(partials, dense)

    # 2. Per-expert RMSNorm is applied BEFORE top-k weighting:
    #    scaling L2 by 3.0 leaves the post-norm output invariant (up to eps),
    #    whereas scaling routing weights w by 2.0 doubles the output.
    scaled_l2 = reference.expert_partial(torch, x, idx, w, l1, l2 * 3.0, scales, 0, eps)
    torch.testing.assert_close(scaled_l2, dense, rtol=1e-5, atol=1e-5)

    doubled_w = reference.expert_partial(torch, x, idx, w * 2.0, l1, l2, scales, 0, eps)
    torch.testing.assert_close(doubled_w, dense * 2.0, rtol=1e-5, atol=1e-5)

    # 3. Shared expert non-gated ReLU² + FP32 output RMSNorm.
    s1 = torch.randn(shared_inter, hidden) / 8
    s2 = torch.randn(hidden, shared_inter) / 8
    s_scale = 0.5 + torch.rand(hidden)
    shared_out = reference.shared_experts(torch, x.to(torch.bfloat16), s1, s2, s_scale, eps)
    assert shared_out.shape == (tokens, hidden)
    # Scaling s2 by 4.0 leaves shared_out invariant (RMSNorm applied to shared output).
    shared_scaled = reference.shared_experts(
        torch, x.to(torch.bfloat16), s1, s2 * 4.0, s_scale, eps
    )
    torch.testing.assert_close(shared_scaled, shared_out, rtol=1e-5, atol=1e-5)


def _sglang(monkeypatch, capacity: int) -> None:
    envs = SimpleNamespace(
        SGLANG_OPT_ERGO_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK=SimpleNamespace(get=lambda: capacity)
    )
    for name in ("sglang", "sglang.srt"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    environ = ModuleType("sglang.srt.environ")
    environ.envs = envs
    monkeypatch.setitem(sys.modules, "sglang.srt.environ", environ)


def test_the_gathered_output_runs_at_the_engines_buffer_capacity(monkeypatch) -> None:
    """The capacity picks the kernel's M block, so the largest spec of a chunk must not set it."""
    _sglang(monkeypatch, 1920)
    seen = []
    monkeypatch.setattr(runner, "run_batch", lambda *args: seen.append(args) or ["rows"])
    specs = [
        _base_spec(num_tokens=n, num_shared_experts=0, shared_intermediate_size=0) for n in (8, 64)
    ]
    assert gathered.profile_mega_moe_relu2_postnorm_gathered_batch(specs) == ["rows"]
    assert seen == [(specs, [1920, 1920], gathered._GatheredLayer)]


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({}, "shared expert"),
        (
            {"num_tokens": 1921, "num_shared_experts": 0, "shared_intermediate_size": 0},
            "at most 1920",
        ),
    ],
)
def test_the_gathered_output_refuses_what_no_launch_has(monkeypatch, overrides, reason) -> None:
    _sglang(monkeypatch, 1920)
    (result,) = gathered.profile_mega_moe_relu2_postnorm_gathered_batch([_base_spec(**overrides)])
    assert reason in result.error


def test_the_gathered_output_holds_every_ranks_rows() -> None:
    layer = object.__new__(gathered._GatheredLayer)
    layer.world_size, layer.rank = 4, 1
    layer.buffer = SimpleNamespace(gathered_y=list(range(100)))
    rows = list(range(12))
    assert layer._output(3) == rows
    assert rows[layer._output_rows(3)] == rows
    own = object.__new__(runner._Layer)
    own.rank = 1
    assert rows[own._output_rows(3)] == [3, 4, 5]
