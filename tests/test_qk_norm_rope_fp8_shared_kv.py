"""CPU checks of the shared-K/V form of ``qk_norm_rope_fp8_kv_write``.

Catches: the optional args giving the rows filled before they existed a new key
(absent values must canonicalize away), the vendored full-rope backend silently
timing the shared-K/V form, and shapes the Triton kernel cannot tile.
"""

from __future__ import annotations

import pytest

from profiling.db.args import DType, canonical_args
from profiling.kernels.qk_norm_rope_fp8_kv_write import QkNormRopeFp8KvWriteArgs
from profiling.runners.attention import qk_norm_rope_fp8_shared_kv as shared
from profiling.runners.dflash2 import draft_chain
from profiling.runners.exceptions import ProfilerNotImplemented

BASE = dict(
    num_tokens=64,
    num_qo_heads=32,
    num_kv_heads=8,
    head_dim=128,
    page_size=16,
    input_dtype=DType.BF16,
    kv_dtype=DType.FP8_E4M3,
)


def test_absent_values_keep_the_old_key():
    spelled = canonical_args(QkNormRopeFp8KvWriteArgs(**BASE, rope_dim=128, shared_kv=False))
    assert spelled == QkNormRopeFp8KvWriteArgs(**BASE)
    m4 = canonical_args(
        QkNormRopeFp8KvWriteArgs(**{**BASE, "head_dim": 256}, rope_dim=64, shared_kv=True)
    )
    assert (m4.rope_dim, m4.shared_kv) == (64, True)


def test_full_rope_backend_refuses_the_shared_kv_form():
    with pytest.raises(ProfilerNotImplemented):
        draft_chain.profile_qk_norm_rope_fp8_kv_write_triton(
            **{**BASE, "input_dtype": "bf16", "kv_dtype": "fp8_e4m3"}, rope_dim=64, shared_kv=True
        )


def test_shared_kv_backend_needs_shared_kv():
    with pytest.raises(ProfilerNotImplemented):
        shared.profile_qk_norm_rope_fp8_kv_write_triton_shared_kv(
            **{**BASE, "input_dtype": "bf16", "kv_dtype": "fp8_e4m3"}, rope_dim=64
        )


@pytest.mark.parametrize(
    "args",
    [(16, 1, 192, 16, 64), (16, 1, 256, 16, 48), (16, 1, 256, 16, 512), (0, 1, 256, 16, 64)],
)
def test_validate_rejects_untileable_shapes(args):
    with pytest.raises(ValueError):
        shared.validate(*args)


def test_bytes_count_one_cache_vector_per_kv_head():
    shared.validate(128, 1, 256, 16, 64)
    # bf16 in (2 B) + fp8 out (1 B) per element of every q head and the shared vector.
    assert shared.nbytes(10, 128, 1, 256) == 10 * 129 * 256 * 3
