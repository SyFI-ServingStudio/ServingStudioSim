"""Comparing listed kernels with an engine's capture."""

from __future__ import annotations

import itertools
import random

import yaml

from alignment.kernel_order import NAMES as NAMES_FILE
from alignment.kernel_order import (
    Launched,
    compare,
    count,
    count_differences,
    order_errors,
    report,
)
from profiling.db.registry import known_backends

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
    assert count_differences(result) == ["launched beyond the listing ×1: fmhaX (attn)"]


SELECT = {**NAMES, "select": {"torch": ["rope", "* gemm", "* topk"]}}
FUSED = {**NAMES, "norm": {"fused": ["fused_norm|nvjet"]}}


def _numbers(calls: list[dict], launched: list[Launched], names: dict) -> tuple[int, ...]:
    """matched, optional, undecided, not matched"""
    counts = count(compare(calls, launched, names))
    numbers = (counts.matched, counts.optional, counts.undecided.total(), counts.differences)
    taken = sum(numbers) - len(counts.missing)
    assert taken == len(launched)
    return numbers


def test_a_kernel_may_run_once_per_request() -> None:
    calls = [
        _call("q", "single_gemm", "torch"),
        _call("select", "select", "torch"),
        _call("o", "single_gemm", "torch"),
    ]
    for requests in (0, 1, 5):
        launched = _launched("nvjet_a", "rope", *["nvjet_b", "topk"] * requests, "nvjet_a")
        assert _numbers(calls, launched, SELECT) == (3, 2 * requests, 0, 0)
        assert not order_errors(compare(calls, launched, SELECT))


def test_a_repeated_kernel_only_takes_launches_in_the_place_of_its_op() -> None:
    calls = [_call("q1", "single_gemm", "torch"), _call("select", "select", "torch")]
    launched = _launched("nvjet_a", "nvjet_extra", "rope")
    assert _numbers(calls, launched, SELECT) == (2, 0, 0, 1)
    assert "beyond the listing" in count_differences(compare(calls, launched, SELECT))[0]


def test_a_repeated_kernel_whose_place_is_unknown_is_undecided() -> None:
    calls = [_call("q1", "single_gemm", "torch"), _call("select", "select", "torch")]
    launched = _launched("nvjet_a", "nvjet_b") + _launched("rope", "topk", stream=8)
    assert _numbers(calls, launched, SELECT) == (2, 0, 2, 0)
    text = report(compare(calls, launched, SELECT))
    assert "matched 2, optional 0, undecided 2, not matched 0" in text
    # Neither is it known where an op ran whose own kernel is missing.
    assert _numbers(calls, _launched("nvjet_a", "topk"), SELECT) == (1, 0, 1, 1)


def test_overlapping_names_do_not_stand_in_for_each_other() -> None:
    calls = [
        _call("q1", "single_gemm", "torch"),
        _call("q2", "single_gemm", "torch"),
        _call("norm", "norm", "fused"),
    ]
    assert _numbers(calls, _launched("nvjet_a", "nvjet_b", "fused_norm"), FUSED) == (3, 0, 0, 0)
    assert _numbers(calls, _launched("nvjet_a", "nvjet_b", "nvjet_c"), FUSED) == (3, 0, 0, 0)
    one_gemm_short = compare(calls, _launched("nvjet_a", "fused_norm", "fused_norm"), FUSED)
    assert count_differences(one_gemm_short) == [
        "listed, not launched ×1: nvjet (q1, q2)",
        "launched beyond the listing ×1: fused_norm (norm)",
    ]


def test_a_launch_without_a_listed_kernel_is_a_difference() -> None:
    launched = _launched("nvjet_a", "elementwise_kernel", "elementwise_kernel", "fmhaX", "copy")
    assert count_differences(compare(CALLS, launched, NAMES)) == [
        "launched, not listed ×1: elementwise_kernel",
        "launched, not listed ×1: copy",
    ]


def test_a_name_that_says_little_hides_no_other() -> None:
    names = {**NAMES, "attention": {"flash": ["^fmha_elementwise_kernel"]}}
    launched = _launched("nvjet_a", "fmha_elementwise_kernel", "fmha_elementwise_kernel")
    assert count_differences(compare(CALLS, launched, names)) == [
        "listed, not launched ×1: elementwise_kernel (scale)",
        "launched beyond the listing ×1: fmha_elementwise_kernel (attn)",
    ]


def test_the_assignment_is_the_largest_one() -> None:
    """Against every way to give the launches of small steps to the listed kernels."""
    kernels = ("a", "b", "c")
    patterns = ("a", "b", "a|b", "b|c", "a|c")
    draw = random.Random(0)
    for _ in range(300):
        needed = [draw.choice(patterns) for _ in range(draw.randint(1, 4))]
        optional = [draw.choice(patterns) for _ in range(draw.randint(0, 2))]
        launched = [draw.choice(kernels) for _ in range(draw.randint(0, 5))]
        names = {"shared": {}, "op": {"x": [*needed, *(f"? {pattern}" for pattern in optional)]}}
        counts = count(compare([_call("op", "op", "x")], _launched(*launched), names))

        entries = [*needed, *optional, *[None] * len(launched)]
        best = (0, 0)
        for order in set(itertools.permutations(range(len(entries)), len(launched))):
            taken = [
                entry
                for entry, name in zip(order, launched, strict=True)
                if entries[entry] and name in entries[entry]
            ]
            best = max(best, (sum(entry < len(needed) for entry in taken), len(taken)))
        assert (counts.matched, counts.matched + counts.optional) == best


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


def test_every_named_backend_is_one_its_kind_has() -> None:
    named = yaml.safe_load(NAMES_FILE.read_text())
    # A kind priced from another kind's rows has no backends of its own here.
    unknown = [
        (kind, backend)
        for kind, backends in named.items()
        if kind != "shared" and known_backends(kind)
        for backend in backends
        if backend not in known_backends(kind)
    ]
    assert unknown == []
