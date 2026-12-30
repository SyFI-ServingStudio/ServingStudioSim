"""Comparing listed kernels with an engine's capture."""

from __future__ import annotations

from alignment.kernel_order import Launched, compare, count_differences, order_errors, report

NAMES = {
    "shared": {"any elementwise": "elementwise_kernel", "gemm": "nvjet"},
    "single_gemm": {"torch": ["gemm", "? splitK"]},
    "elementwise": {"triton": ["any elementwise"]},
    "attention": {"flash": ["^fmha"]},
}


def _call(name: str, kind: str, backend: str, layer: int = 0) -> dict:
    launch = {"candidate_backends": [backend]}
    return {
        "name": name,
        "layer": layer,
        "kernels": [{"kind": kind, "repeat": 1, "launches": [launch]}],
    }


CALLS = [
    _call("q_proj", "single_gemm", "torch"),
    _call("scale", "elementwise", "triton"),
    _call("attn", "attention", "flash"),
]


def _launched(*names: str, stream: int = 7) -> list[Launched]:
    return [Launched(name, 10 * i, 10 * i + 5, stream) for i, name in enumerate(names)]


def test_an_engine_that_runs_the_listing() -> None:
    result = compare(CALLS, _launched("nvjet_a", "splitK", "elementwise_kernel", "fmhaX"), NAMES)
    assert len(result.pairs) == 4
    assert not count_differences(result) and not order_errors(result)


def test_an_optional_kernel_may_be_left_out() -> None:
    result = compare(CALLS, _launched("nvjet_a", "elementwise_kernel", "fmhaX"), NAMES)
    assert not count_differences(result)
    assert "listed, not in the engine: 0" in report(result)


def test_another_count_is_reported() -> None:
    result = compare(CALLS, _launched("nvjet_a", "elementwise_kernel", "fmhaX", "fmhaX"), NAMES)
    assert count_differences(result) == ["^fmha: listed 1, launched 2 (attn)"]


def test_a_kernel_may_run_once_per_request() -> None:
    names = {**NAMES, "select": {"torch": ["^fmha", "* topk"]}}
    calls = [_call("select", "select", "torch")]
    for requests in (0, 1, 5):
        assert not count_differences(
            compare(calls, _launched("fmhaX", *["topk"] * requests), names)
        )


def test_ops_that_launch_the_same_kernel_are_counted_together() -> None:
    names = {**NAMES, "norm": {"fused": ["fused_norm|nvjet"]}}
    calls = [*CALLS, _call("norm", "norm", "fused")]
    rest = ("elementwise_kernel", "fmhaX")
    assert not count_differences(compare(calls, _launched("nvjet_a", "nvjet_b", *rest), names))
    assert count_differences(compare(calls, _launched("nvjet_a", *rest), names)) == [
        "fused_norm|nvjet + nvjet: listed 2, launched 1 (norm, q_proj)"
    ]
    # Two names that one launch each stay apart.
    assert not count_differences(compare(calls, _launched("nvjet_a", "fused_norm", *rest), names))


def test_another_order_is_reported() -> None:
    result = compare(CALLS, _launched("fmhaX", "nvjet_a", "elementwise_kernel"), NAMES)
    assert not count_differences(result)
    assert order_errors(result) == ["L0.attn starts before L0.q_proj"]


def test_several_streams_are_only_counted() -> None:
    launched = _launched("fmhaX") + _launched("nvjet_a", "elementwise_kernel", stream=8)
    assert "order: not compared" in report(compare(CALLS, launched, NAMES))


def test_a_kind_without_names_is_said() -> None:
    result = compare([_call("moe", "fused_moe", "trt")], [], NAMES)
    assert "not in kernel_names.yaml: fused_moe/trt ×1" in report(result)
