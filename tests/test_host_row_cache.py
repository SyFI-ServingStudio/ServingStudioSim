"""Unit tests for ``host_row_cache_admit`` and ``host_row_cache_copy`` (no GPU, no DB)."""

from __future__ import annotations

import hashlib
from dataclasses import fields

import pytest

from profiling.kernels.host_row_cache_admit import HostRowCacheAdmitArgs
from profiling.kernels.host_row_cache_copy import HostRowCacheCopyArgs
from profiling.runners.attention import host_row_cache as runner
from profiling.runners.exceptions import ProfilerNotImplemented


def test_args_match_the_rust_enumerate_fields():
    # A renamed or reordered field keys rows Rust never reads.
    admit = ["requests", "missing_rows", "query_rows", "top_k", "row_bytes"]
    assert [f.name for f in fields(HostRowCacheAdmitArgs)] == admit
    assert [f.name for f in fields(HostRowCacheCopyArgs)] == [
        "requests",
        "missing_rows",
        "row_bytes",
    ]


def test_vendored_sources_are_the_frozen_ones():
    # An edited source would time another kernel under the same backend name.
    listed = [line.split() for line in (runner._VENDOR / "SHA256SUMS").read_text().splitlines()]
    assert {name for _, name in listed} == {path.name for path in runner._VENDOR.glob("*.cu*")}
    for digest, name in listed:
        assert hashlib.sha256((runner._VENDOR / name).read_bytes()).hexdigest() == digest, name


@pytest.mark.parametrize(
    "shape",
    [
        (16, 2400, 8, 2048, 4096),  # a row width no kernel is compiled for
        (16, 2400, 8, 256, 576),
        (16, 2400, 4, 2048, 576),
        (33, 2400, 8, 2048, 576),
        (1, 2049, 1, 2048, 576),  # more missing rows than selections
    ],
)
def test_shapes_the_kernels_do_not_run_are_refused(shape):
    # They must not be timed on another path of the source, or rounded to a shape that runs.
    with pytest.raises(ProfilerNotImplemented):
        runner.validate(*shape)


def test_supported_shapes_pass():
    runner.validate(16, 2400, 8, 2048, 576)
    runner.validate(32, 32 * 8 * 2048, 8, 2048, 656)
    runner.validate(1, 0, 1, 2048, 576)
