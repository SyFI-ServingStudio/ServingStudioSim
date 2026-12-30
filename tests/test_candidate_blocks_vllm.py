"""Shape rules of the vLLM candidate-block runner; the kernels need a GPU."""

import pytest

from profiling.runners.attention.candidate_blocks_vllm import row_key_counts, validate


def test_decode_rows_are_even_and_prefill_rows_grow_by_one_key():
    assert row_key_counts(3, 1000, "uniform") == [1000, 1000, 1000]
    assert row_key_counts(3, 1000, "single_causal_tail") == [998, 999, 1000]
    # A grid cell with more rows than keys keeps one key per early row.
    assert row_key_counts(4, 2, "single_causal_tail") == [1, 1, 1, 2]


@pytest.mark.parametrize(
    "spec",
    [
        (48, 131072, 131073, 8, 2048, "fp32", "uniform"),
        (128, 8192, 4096, 8, 2048, "fp32", "single_causal_tail"),
        (48, 131072, 4096, 8, 2048, "bf16", "uniform"),
        (48, 131072, 4096, 8, 2048, "fp32", "ragged"),
    ],
)
def test_validate_rejects_what_the_runner_cannot_time(spec):
    with pytest.raises(ValueError):
        validate(*spec)
