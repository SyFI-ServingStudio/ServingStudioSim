"""rms_norm_mxfp8 keys: the optional ``residual`` arg must not move rows measured before it existed."""

import sqlite3
from contextlib import closing
from pathlib import Path

from profiling.db.args import DType, canonical_args
from profiling.db.batch import args_to_spec
from profiling.db.registry import find_kernel_profiler_spec
from profiling.db.table import Table
from profiling.kernels.rms_norm_mxfp8 import RmsNormMxfp8Args

_DB = Path("profiling/profile_db")


def _args(**extra):
    return RmsNormMxfp8Args(num_tokens=64, hidden=5120, return_bf16=False, dtype=DType.BF16, **extra)


def test_absent_and_false_residual_keep_the_pre_existing_key():
    # Catches: a residual field that enters args_hash when unset, which would orphan
    # every DeepSeek-V4.1 rms_norm_mxfp8 row written before the field existed.
    table = Table(find_kernel_profiler_spec("rms_norm_mxfp8", "tilelang"), _DB)
    plain, explicit = _args(), _args(residual=False)
    assert canonical_args(explicit).residual is None
    assert table.db_key(plain) == table.db_key(explicit)
    assert "residual" not in args_to_spec(canonical_args(plain))
    with closing(sqlite3.connect(f"file:{_DB / 'rms_norm_mxfp8.db'}?mode=ro", uri=True)) as db:
        stored = {
            bytes(h)
            for (h,) in db.execute(
                "SELECT args_hash FROM rms_norm_mxfp8 WHERE num_tokens=64 AND hidden=5120 "
                "AND return_bf16=0 AND dtype='bf16'"
            )
        }
    assert bytes(table.args_hash(table.db_key(plain))) in stored


def test_residual_true_is_a_distinct_key():
    # Catches: a residual launch priced from the plain-norm row (it moves 2.5x the bytes).
    table = Table(find_kernel_profiler_spec("rms_norm_mxfp8", "tilelang"), _DB)
    assert args_to_spec(canonical_args(_args(residual=True)))["residual"] is True
    assert table.args_hash(table.db_key(_args(residual=True))) != table.args_hash(table.db_key(_args()))


def test_absent_and_none_extra_sf_layout_keep_the_pre_existing_key():
    # Catches: extra_sf_layout entering args_hash when unset, which would orphan the
    # plain and residual rows written before the field existed.
    table = Table(find_kernel_profiler_spec("rms_norm_mxfp8", "tilelang"), _DB)
    for base in ({}, {"residual": True}):
        plain, explicit = _args(**base), _args(extra_sf_layout="none", **base)
        assert canonical_args(explicit).extra_sf_layout is None
        assert table.db_key(plain) == table.db_key(explicit)
        assert "extra_sf_layout" not in args_to_spec(canonical_args(plain))


def test_mega_moe_extra_scales_are_a_distinct_key():
    # Catches: the launch that also writes MegaMoE's shared-expert scales priced
    # from the row without that second write.
    table = Table(find_kernel_profiler_spec("rms_norm_mxfp8", "tilelang"), _DB)
    mega = _args(residual=True, extra_sf_layout="mega_moe")
    assert args_to_spec(canonical_args(mega))["extra_sf_layout"] == "mega_moe"
    assert table.args_hash(table.db_key(mega)) != table.args_hash(table.db_key(_args(residual=True)))


def test_absent_and_false_nvfp4_out_keep_the_pre_existing_key():
    # Catches: nvfp4_out entering args_hash when unset, which would orphan the M4
    # residual rows written before the field existed.
    table = Table(find_kernel_profiler_spec("rms_norm_mxfp8", "tilelang"), _DB)
    for base in ({}, {"residual": True, "return_bf16": True, "extra_sf_layout": "mega_moe"}):
        kw = {"return_bf16": False, **base}
        plain = RmsNormMxfp8Args(num_tokens=64, hidden=7168, dtype=DType.BF16, **kw)
        explicit = RmsNormMxfp8Args(num_tokens=64, hidden=7168, dtype=DType.BF16, nvfp4_out=False, **kw)
        assert canonical_args(explicit).nvfp4_out is None
        assert table.db_key(plain) == table.db_key(explicit)
        assert "nvfp4_out" not in args_to_spec(canonical_args(plain))


def test_nvfp4_out_is_a_distinct_key():
    # Catches: the launch that also writes the routed NVFP4 copy priced from the row
    # without it.
    table = Table(find_kernel_profiler_spec("rms_norm_mxfp8", "tilelang"), _DB)
    kw = {"num_tokens": 64, "hidden": 7168, "dtype": DType.BF16, "return_bf16": True, "residual": True}
    fused = RmsNormMxfp8Args(nvfp4_out=True, **kw)
    assert args_to_spec(canonical_args(fused))["nvfp4_out"] is True
    assert table.args_hash(table.db_key(fused)) != table.args_hash(table.db_key(RmsNormMxfp8Args(**kw)))


def test_residual_forms_profile_on_the_patched_norm_image():
    # Catches: M4's residual / nvfp4_out rows timed on the base image (no nvfp4_out,
    # no launch_bounds), DeepSeek-V4.1's plain rows moved onto the patched one, or one
    # chunk silently timing both kinds on a single image.
    import pytest

    from profiling.exec.env import container_image

    spec = find_kernel_profiler_spec("rms_norm_mxfp8", "tilelang")
    plain = {"num_tokens": 8, "hidden": 1536, "return_bf16": False, "dtype": "bf16"}
    in_norm = {**plain, "hidden": 7168, "residual": True}
    post_norm = {**in_norm, "return_bf16": True, "nvfp4_out": True}
    assert spec.env_for_specs([plain]) == "deepinfer_env"
    env = spec.env_for_specs([in_norm, post_norm])
    assert env == "deepinfer_norm_nvfp4_env"
    assert container_image(env).endswith("2c7a71d2b5a109a7-norm-nvfp4-v7")
    with pytest.raises(ValueError, match="mixes"):
        spec.env_for_specs([plain, in_norm])


def test_a_fill_mixing_plain_and_residual_forms_splits_into_one_unit_per_image():
    # Catches: a work list that hands one worker both forms, which batch_env refuses
    # (one chunk runs one image), so a mixed fill would fail instead of profiling.
    from profiling.plan import WorkCollector

    plain = {"num_tokens": 8, "hidden": 1536, "return_bf16": False, "dtype": "bf16"}
    residual = {**plain, "hidden": 7168, "residual": True}
    collector = WorkCollector()
    collector.record("rms_norm_mxfp8", "tilelang", [plain, residual, {**residual, "num_tokens": 16}])
    sizes = sorted(len(unit.specs) for unit in collector.units())
    assert sizes == [1, 2]
