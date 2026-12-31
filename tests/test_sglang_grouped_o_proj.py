"""Registration and shape rules of SGLang's grouped output projection; it needs a GPU."""

import pytest

from profiling.db.args import DType
from profiling.db.registry import find_kernel_profiler_spec
from profiling.runners.gemm.sglang_grouped_o_proj import validate


@pytest.mark.parametrize("mode", ["verify", "prefill"])
def test_registered_in_the_sglang_image(mode):
    spec = find_kernel_profiler_spec("batched_gemm", f"sglang_grouped_o_proj_{mode}")
    assert spec.subprocess_env == "sglang_env"
    assert spec.supports.compute == frozenset({DType.BF16})


@pytest.mark.parametrize(
    ("spec", "message"),
    [((2, 7, 1024, 4096, "mxfp8_e4m3"), "is bf16"), ((2, 0, 1024, 4096, "bf16"), "positive")],
)
def test_validate_rejects(spec, message):
    with pytest.raises(ValueError, match=message):
        validate(*spec)
