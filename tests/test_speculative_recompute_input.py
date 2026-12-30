"""Preempted decode context must remain work in offline prediction."""

from copy import deepcopy

import pytest

from alignment.nsys.parse import fold_rank_metrics
from alignment.timing_predict_input.engine_text import TruncatedDraft, _validated_shape, build_cases


def recompute_metric():
    return {
        "input_adapter": "vllm_text", "schema_version": 4,
        "prefill_chunk_pairs": [[10, 20]], "prefill_tokens": 20,
        "decode_requests": 3, "decode_tokens_scheduled": 2451,
        "decode_kv_lens": [100, 0, 65600],
        "decode_query_lens": [6, 2195, 250],
        "decode_request_progress": [
            {"kv_len": 100, "query_len": 6, "drafted_tokens": 5,
             "accepted_draft_tokens": 2},
            {"kv_len": 0, "query_len": 2195, "drafted_tokens": 0,
             "accepted_draft_tokens": 0},
            {"kv_len": 65600, "query_len": 250, "drafted_tokens": 0,
             "accepted_draft_tokens": 0},
        ],
    }


@pytest.mark.parametrize("schema_version", [4, 5])
def test_recompute_preserves_rows_and_does_not_mutate_measurement(schema_version):
    metric = recompute_metric()
    metric["schema_version"] = schema_version
    original = deepcopy(metric)
    pairs, decode, tokens = _validated_shape(metric, "test", 5)
    assert pairs == [[10, 20], [0, 2195], [65600, 250]]
    assert decode == [[106, 6]]
    assert tokens == 2471 == sum(p[1] for p in pairs + decode)
    assert metric == original


@pytest.mark.parametrize("defect", ["missing", "drafted", "mismatch", "legacy", "negative"])
def test_recompute_requires_matching_observed_evidence(defect):
    metric = recompute_metric()
    if defect == "missing":
        del metric["decode_request_progress"]
    elif defect == "drafted":
        metric["decode_request_progress"][1]["drafted_tokens"] = 5
    elif defect == "mismatch":
        metric["decode_request_progress"][1]["kv_len"] = 1
    elif defect == "legacy":
        metric["schema_version"] = 3
    else:
        metric["decode_kv_lens"][1] = -1
    with pytest.raises(ValueError):
        _validated_shape(metric, "test", 5)


def test_an_sglang_verify_lowers_like_a_vllm_one():
    metric = {
        "input_adapter": "sglang_text", "schema_version": 3,
        "prefill_chunk_pairs": [], "prefill_tokens": 0,
        "decode_requests": 2, "decode_tokens_scheduled": 12,
        "decode_kv_lens": [367, 95], "decode_query_lens": [6, 6],
    }
    assert _validated_shape(metric, "test", 5) == ([], [[373, 6], [101, 6]], 12)


def test_a_verify_of_another_width_is_refused():
    """The record may hold it (SGLang's compact mode sizes verifies by confidence);
    the archs price one width, so the conversion says so and stops."""
    metric = {
        "input_adapter": "sglang_text", "schema_version": 3,
        "prefill_chunk_pairs": [], "prefill_tokens": 0,
        "decode_requests": 2, "decode_tokens_scheduled": 9,
        "decode_kv_lens": [367, 95], "decode_query_lens": [6, 3],
    }
    with pytest.raises(ValueError, match=r"verify widths \[6, 3\] must all equal") as error:
        _validated_shape(metric, "test", 5)
    assert not isinstance(error.value, TruncatedDraft)


def sglang_step(iteration, chunks=(), kv_lens=()):
    """One captured SGLang step: (prefix, append, ends its prompt) chunks, or verifies."""
    return {
        "iteration": iteration,
        "ranges": [{"phase": "forward", "kernel_count": 10}],
        "metrics": {
            "input_adapter": "sglang_text", "schema_version": 3,
            "prefill_chunk_pairs": [[prefix, append] for prefix, append, _ in chunks],
            "prefill_chunk_is_last": [is_last for *_, is_last in chunks],
            "prefill_tokens": sum(append for _, append, _ in chunks),
            "decode_requests": len(kv_lens), "decode_tokens_scheduled": 4 * len(kv_lens),
            "decode_kv_lens": list(kv_lens), "decode_query_lens": [4] * len(kv_lens),
        },
    }


def test_sglang_says_which_chunks_end_a_prompt():
    """Its verify rows name no request, and a running request can sit at a chunk's end."""
    assert drafts_unused([
        sglang_step(1, [(0, 2048, False)]),
        sglang_step(2, [(2048, 1152, True), (0, 896, False)]),
        sglang_step(3, kv_lens=[3200]),
        sglang_step(4, [(896, 2304, False)]),
        sglang_step(5, kv_lens=[3204]),
        sglang_step(6, [(3200, 100, True)]),
    ]) == [True, False, False, True, False, False]


@pytest.mark.parametrize("recorded", [None, ["false"], [0], [], False])
def test_an_sglang_prefill_that_does_not_say_is_refused(recorded):
    """Also when a later step does say."""
    steps = [sglang_step(1, [(0, 30, False)]), sglang_step(2, [(30, 40, True)])]
    assert drafts_unused(steps) == [True, False]
    if recorded is None:
        del steps[0]["metrics"]["prefill_chunk_is_last"]
    else:
        steps[0]["metrics"]["prefill_chunk_is_last"] = recorded
    with pytest.raises(ValueError, match="iteration 1: .*requires recorded prefill_chunk_is_last"):
        drafts_unused(steps)


def test_an_sglang_step_without_prefill_need_not_say():
    step = sglang_step(1, kv_lens=[3200])
    del step["metrics"]["prefill_chunk_is_last"]
    assert drafts_unused([step]) == [False]


@pytest.mark.parametrize("defect", ["schema 2", "no widths"])
def test_an_sglang_verify_without_recorded_widths_is_refused(defect):
    metric = {
        "input_adapter": "sglang_text", "schema_version": 3,
        "prefill_chunk_pairs": [], "prefill_tokens": 0,
        "decode_requests": 2, "decode_tokens_scheduled": 2, "decode_kv_lens": [367, 95],
    }
    if defect == "schema 2":
        metric["schema_version"] = 2
    with pytest.raises(ValueError, match="requires recorded decode_query_lens"):
        _validated_shape(metric, "test", 5)


def truncated_draft_detail():
    return {
        "iteration": 7,
        "ranges": [{"phase": "forward", "kernel_count": 10}],
        "metrics": {
            "input_adapter": "vllm_text", "schema_version": 4,
            "prefill_chunk_pairs": [], "prefill_tokens": 0,
            "decode_requests": 1, "decode_tokens_scheduled": 5,
            "decode_kv_lens": [131066], "decode_query_lens": [5],
            "decode_request_progress": [
                {"kv_len": 131066, "query_len": 5, "drafted_tokens": 4,
                 "accepted_draft_tokens": 4},
            ],
        },
    }


def test_truncated_draft_step_is_excluded_by_name():
    """At max_model_len the engine drafts fewer positions; that step has no
    uniform-width prediction and is excluded with its reason, not repaired."""
    detail = truncated_draft_detail()
    with pytest.raises(TruncatedDraft):
        _validated_shape(detail["metrics"], "test", 5)
    full = deepcopy(detail)
    full["iteration"] = 8
    full["metrics"].update(decode_tokens_scheduled=6, decode_kv_lens=[100],
                           decode_query_lens=[6], decode_request_progress=None)
    cases, case_map, excluded = build_cases(
        {"iteration_details": [detail, full]}, "forward", draft_tokens=5
    )
    assert [item["measured_iteration"] for item in case_map] == [8]
    assert excluded == [{"iteration": 7, "reason": "iteration 7: draft truncated to 4 of 5 tokens"}]


def test_short_query_without_truncation_evidence_still_fails():
    metric = truncated_draft_detail()["metrics"]
    metric["decode_request_progress"][0]["drafted_tokens"] = 5
    with pytest.raises(ValueError) as error:
        _validated_shape(metric, "test", 5)
    assert not isinstance(error.value, TruncatedDraft)


def step(iteration, chunks, decodes=()):
    """One captured step: prompt chunks, and decodes as (request, kv_len)."""
    return {
        "iteration": iteration,
        "ranges": [{"phase": "forward", "kernel_count": 10}],
        "metrics": {
            "input_adapter": "vllm_text", "schema_version": 5,
            "prefill_chunk_pairs": [list(chunk) for chunk in chunks],
            "prefill_tokens": sum(append for _, append in chunks),
            "decode_requests": len(decodes), "decode_tokens_scheduled": 4 * len(decodes),
            "decode_kv_lens": [kv for _, kv in decodes],
            "decode_query_lens": [4] * len(decodes),
            "decode_request_progress": [
                {"engine_request_id": request, "kv_len": kv, "query_len": 4,
                 "drafted_tokens": 3, "accepted_draft_tokens": 0}
                for request, kv in decodes
            ],
        },
    }


def drafts_unused(steps):
    cases, _, _ = build_cases({"iteration_details": steps}, "forward", draft_tokens=3)
    return [case["drafts_unused"] for case in cases]


def test_drafts_go_unused_until_a_prompt_ends():
    assert drafts_unused([
        step(1, [(0, 2048)]),
        step(2, [(2048, 1152), (0, 896)]),
        step(3, [(3200, 896)]),  # a's prompt ends at 4096
        step(4, [(896, 2000)], [("a", 4096)]),  # beside a decode
        step(5, [(2896, 1200)]),  # b's prompt ends at 4096 too
        step(6, [], [("b", 4096)]),
        step(7, [(0, 2048)]),  # the window ends before the next chunk
    ]) == [True, True, False, False, False, False, False]


def test_drafts_count_as_used_without_request_names():
    """Decode rows that do not name their request cannot show which chunk ended a prompt."""
    steps = [step(1, [(0, 2048)]), step(2, [(2048, 100)]), step(3, [], [("a", 2148)])]
    assert drafts_unused(steps) == [True, False, False]
    steps[2]["metrics"]["decode_request_progress"] = None
    assert drafts_unused(steps) == [False, False, False]


def test_only_speculative_cases_carry_the_field():
    cases, _, _ = build_cases({"iteration_details": [step(1, [(0, 64)])]}, "forward")
    assert cases == [{"groups": [{"prefill_chunk_pairs": [[0, 64]], "decode_kv_lens": []}]}]


def test_folding_the_ranks_keeps_each_chunks_flag():
    rows = [sglang_step(1, [(0, 64, False)])["metrics"], sglang_step(1, [(64, 9, True)])["metrics"]]
    folded = fold_rank_metrics([row | {"dp_rank": rank} for rank, row in enumerate(rows)], 1)
    assert folded["prefill_chunk_pairs"] == [[0, 64], [64, 9]]
    assert folded["prefill_chunk_is_last"] == [False, True]
