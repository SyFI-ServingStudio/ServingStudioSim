"""MiniMax-M4's NVFP4 mega_moe backends: the pieces that can break without a GPU."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

import profiling.kernels.mega_moe  # noqa: E402,F401
from profiling.db.registry import find_kernel_profiler_spec  # noqa: E402
from profiling.runners.moe import mega_moe_nvfp4 as nvfp4  # noqa: E402
from profiling.runners.moe import mega_moe_nvfp4_reference as nv  # noqa: E402
from profiling.runners.moe import mega_moe_nvfp4_upstream as gs  # noqa: E402

_SPEC = dict(
    ep_size=8,
    num_tokens=16,
    hidden_size=7168,
    intermediate_size=5120,
    num_experts=448,
    num_shared_experts=0,
    top_k=4,
    activation_dtype="nvfp4_e2m1",
    weight_dtype="nvfp4_e2m1",
    per_slot_rows=[2] * 64 + [1] * 384,  # 512 rows = 16 tokens x 8 GPUs x top 4
)


def test_sgl_runs_no_shared_expert_and_only_nvfp4() -> None:
    nvfp4._validate_sgl(**_SPEC)
    with pytest.raises(Exception, match="num_shared_experts=0"):
        nvfp4._validate_sgl(**{**_SPEC, "num_shared_experts": 1})
    with pytest.raises(Exception, match="nvfp4_e2m1"):
        nvfp4._validate_sgl(**{**_SPEC, "weight_dtype": "mxfp4_e2m1"})


def test_gs_fuses_only_an_mxfp8_shared_expert() -> None:
    gs._validate(**{**_SPEC, "num_shared_experts": 1})
    gs._validate(**{**_SPEC, "num_shared_experts": 1, "shared_dtype": "mxfp8_e4m3"})
    with pytest.raises(Exception, match="mxfp8_e4m3"):
        gs._validate(**{**_SPEC, "num_shared_experts": 1, "shared_dtype": "bf16"})


def test_ragged_specs_reach_the_shared_geometry_checks() -> None:
    """The NVFP4 validators end in the base geometry checks (per_rank_tokens rules)."""
    ragged = {**_SPEC, "per_rank_tokens": [16, 8, 8, 8, 8, 8, 8, 0]}
    ragged["per_slot_rows"] = [1] * 256 + [0] * 192  # (16 + 6 x 8) x 4 = 256 rows
    for validate in (nvfp4._validate_sgl, gs._validate):
        validate(**ragged)
        with pytest.raises(ValueError, match="sum"):
            validate(**{**ragged, "per_slot_rows": [1] * 448})


def test_nvfp4_quant_round_trips_representable_values() -> None:
    """E2M1 values times an E4M3 block scale come back exactly; the codes pack two per byte."""
    grid = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    x = torch.cat([grid, -grid]).repeat(4, 2)  # [4, 32]
    scale = torch.tensor(0.25)
    q, sf = nv.nvfp4_quant(x * 0.25, scale)
    assert q.shape == (4, 16) and sf.shape == (4, 2)
    assert torch.equal(nv.nvfp4_dequant(q, sf, scale), x * 0.25)


def test_the_reference_takes_a_rank_without_tokens() -> None:
    # A ragged split may leave a rank with no rows; its reference still joins the collectives.
    from profiling.runners.moe.mxfp4_fused_moe_reference import quantize_dequantize_mxfp8

    codes, sf = nv.nvfp4_quant(torch.empty((0, 64)), torch.empty((0,)))
    assert nv.nvfp4_dequant(codes, sf, torch.empty((0,))).shape == (0, 64)
    assert quantize_dequantize_mxfp8(torch, torch.empty((0, 64))).shape == (0, 64)


def test_derived_images_resolve_through_their_base_env() -> None:
    from profiling.container.images import (
        DERIVED_IMAGES,
        image_for_env,
        manifest_identity,
        python_for_env,
    )
    from profiling.exec.env import resolve_profile_env

    for env, variant in DERIVED_IMAGES.items():
        assert image_for_env(env) == variant["image"]
        assert python_for_env(env) == python_for_env(variant["base_env"])
        # Its manifest is the base image's: the base env and inputs.
        assert manifest_identity(env, variant["image"]) == (
            variant["base_env"],
            variant["base_inputs"],
        )
        assert resolve_profile_env(env) is not None
    assert manifest_identity("deepinfer_env", "x:abc") == ("deepinfer_env", "abc")


def test_gs_image_pins_the_checked_in_headers() -> None:
    """The gs image's JIT headers are the checked-in ones (a drift would key new rows to
    a kernel this tree cannot rebuild)."""
    files = json.loads(Path("profiling/container/derived_images.json").read_text())[
        "deepinfer_dg_upstream_nvfp4_gs_moe_env"
    ]["files"]
    here = Path("profiling/container/dg_upstream_nvfp4_moe/gs")
    for name, installed in (
        ("sm100_nvfp4_mega_moe_inference.cuh", "include/deep_gemm/impls/"),
        ("inference.cuh", "include/deep_gemm/scheduler/mega_moe/"),
    ):
        digest = next(d for path, d in files.items() if path.endswith(installed + name))
        assert hashlib.sha256((here / name).read_bytes()).hexdigest() == digest


def test_successful_worker_passes_on_only_its_diagnostic_lines(capsys) -> None:
    # A successful chunk's stderr is otherwise dropped, with the gs runner's per-point check.
    from profiling.exec.local import _forward_diagnostics

    _forward_diagnostics(
        'banner\nVIBESIM_DIAG mega_moe_point_check {"calc_diff": 1e-6}\nnoise VIBESIM_DIAG x\n'
    )
    assert capsys.readouterr().err == 'VIBESIM_DIAG mega_moe_point_check {"calc_diff": 1e-6}\n'


def test_gs_runs_every_chunk_in_its_derived_image() -> None:
    """gs registers the base deepinfer env (the one images serve) and runs every chunk in
    the derived gs image."""
    spec = find_kernel_profiler_spec("mega_moe", "deepgemm_sm100_upstream_nvfp4_gs")
    assert spec.subprocess_env == "deepinfer_env"
    assert spec.env_for_specs([{"ep_size": 4}]) == "deepinfer_dg_upstream_nvfp4_gs_moe_env"
    sgl = find_kernel_profiler_spec("mega_moe", "sgl_deepgemm_nvfp4")
    assert sgl.env_for_specs([{"ep_size": 4}]) == "sglang_env"


def test_mxfp8_shared_backend_takes_only_its_formats() -> None:
    from profiling.runners.moe import mega_moe_nvfp4_deepgemm as dg

    shared = {**_SPEC, "num_shared_experts": 1}
    dg._validate_mxfp8_shared(**shared)
    dg._validate_mxfp8_shared(**{**shared, "shared_dtype": "mxfp8_e4m3"})
    with pytest.raises(Exception, match="mxfp8_e4m3"):
        dg._validate_mxfp8_shared(**{**shared, "shared_dtype": "bf16"})
    with pytest.raises(Exception, match="bf16"):
        dg._validate(**{**shared, "shared_dtype": "mxfp8_e4m3"})


def test_block_size_follows_the_groups_mean_token_count() -> None:
    from profiling.runners.moe.mega_moe_nvfp4_deepgemm import _mean_tokens

    assert _mean_tokens([2048, 1, 1, 1, 1, 1, 1, 1]) == 257
    assert _mean_tokens([4] * 8) == 4
