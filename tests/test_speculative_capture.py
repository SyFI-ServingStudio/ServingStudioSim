"""Replay evidence must preserve measured counters and distinct model roles."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from alignment import runner
from alignment.profiler import record_extraction, sglang_server, vllm_server
from alignment.profiler.config import ProfileConfig
from alignment.profiler.spec_decode import from_progress, replay_delta


class Config(SimpleNamespace):
    """A profile config with only the fields one finalize path reads.

    It borrows the real derived property rather than restating it, so a change
    to what decides an expert-load capture reaches this test instead of quietly
    passing a stale answer.
    """

    captures_expert_load = ProfileConfig.captures_expert_load


def exposition(drafts, tokens, accepted, positions):
    values = {
        "num_drafts": drafts,
        "num_draft_tokens": tokens,
        "num_accepted_tokens": accepted,
    }
    lines = [
        f'vllm:spec_decode_{name}_total{{model_name="model with spaces",engine="0"}} {value}'
        for name, value in values.items()
    ]
    lines.extend(
        f'vllm:spec_decode_num_accepted_tokens_per_pos_total{{position="{pos}"}} {count}'
        for pos, count in enumerate(positions)
    )
    return "\n".join(lines)


def test_replay_counters_exclude_warmup_and_survive_json():
    before = vllm_server._parse_spec_decode_metrics(exposition(10, 50, 20, [10, 5, 3, 2, 0]))
    after = vllm_server._parse_spec_decode_metrics(exposition(14, 70, 28, [14, 7, 4, 3, 0]))
    result = replay_delta(json.loads(json.dumps(before)), after)
    assert result["num_drafts"] == 4
    assert result["draft_tokens"] == 20
    assert result["accepted_tokens"] == 8
    assert result["mean_acceptance_length"] == 3
    assert result["per_position_acceptance_rates"] == {
        "0": 1,
        "1": 0.5,
        "2": 0.25,
        "3": 0.25,
        "4": 0,
    }


@pytest.mark.parametrize("value", ["NaN", "+Inf", "-1", "1.5"])
def test_invalid_prometheus_counter_is_rejected(value):
    with pytest.raises(ValueError, match="invalid spec-decode counter"):
        vllm_server._parse_spec_decode_metrics(exposition(value, 5, 0, [0] * 5))


def test_positions_a_frontend_exports_only_once_counted_start_at_zero():
    before = vllm_server._parse_spec_decode_metrics(exposition(0, 0, 0, []))
    after = vllm_server._parse_spec_decode_metrics(exposition(4, 8, 3, [2, 1]))
    assert replay_delta(before, after)["accepted_tokens_per_position"] == {"0": 2, "1": 1}
    with pytest.raises(ValueError, match="missing required"):
        vllm_server._parse_spec_decode_metrics(exposition(4, 8, 3, []))


def test_missing_or_reset_counters_fail_closed():
    with pytest.raises(ValueError, match="missing required"):
        vllm_server._parse_spec_decode_metrics("unrelated_total 42")
    before = vllm_server._parse_spec_decode_metrics(exposition(10, 50, 20, [10, 5, 3, 2, 0]))
    after = vllm_server._parse_spec_decode_metrics(exposition(0, 0, 0, [0] * 5))
    with pytest.raises(ValueError, match="decreased"):
        replay_delta(before, after)


def write_progress(path, steps):
    """One metrics row per step; a request is (accepted, finished before the step)."""
    path.write_text(
        "".join(
            json.dumps(
                {
                    "decode_request_progress": [
                        {
                            "drafted_tokens": 3,
                            "accepted_draft_tokens": accepted,
                            "request_finished_before": finished,
                        }
                        for accepted, finished in step
                    ]
                }
            )
            + "\n"
            for step in steps
        )
    )
    return path


def test_step_records_give_the_same_counts_as_the_counters(tmp_path):
    # A prefill step, then verifies accepting 3, 0, 1 and 1; the finished request's is not counted.
    path = write_progress(
        tmp_path / "metrics.jsonl",
        [[], [(3, False), (0, False)], [(1, False), (1, False), (0, True)]],
    )
    result = from_progress(path)
    zero = {"num_drafts": 0, "num_draft_tokens": 0, "num_accepted_tokens": 0}
    counters = replay_delta(
        {**zero, "accepted_per_position": {"0": 0, "1": 0, "2": 0}},
        {
            "num_drafts": 4,
            "num_draft_tokens": 12,
            "num_accepted_tokens": 5,
            "accepted_per_position": {"0": 3, "1": 1, "2": 1},
        },
    )
    own = {"counter_scope", "before", "after"}
    assert {k: v for k, v in result.items() if k not in own} == {
        k: v for k, v in counters.items() if k not in own
    }


@pytest.mark.parametrize("steps", [[[], []], [[], [(0, True)]]])
def test_a_replay_that_ends_at_the_first_token_has_no_acceptance(tmp_path, steps):
    """Only prefill steps, or a verify launched before its request was known to be done."""
    assert from_progress(write_progress(tmp_path / "metrics.jsonl", steps)) is None


def test_an_engine_that_records_only_verify_widths_has_no_acceptance(tmp_path):
    path = tmp_path / "metrics.jsonl"
    row = {"schema_version": 3, "decode_kv_lens": [100], "decode_query_lens": [8]}
    path.write_text(json.dumps(row) + "\n")
    assert from_progress(path) is None


@pytest.mark.parametrize(
    ("extra_args", "enabled"),
    [
        (["--speculative-algorithm", "DFLY"], True),
        (["--speculative-algorithm=DFLY"], True),
        (["--mem-fraction-static", "0.9"], False),
    ],
)
def test_sglang_speculation_is_read_from_its_launch_flag(extra_args, enabled):
    cfg = SimpleNamespace(extra_args=extra_args)
    assert sglang_server.speculative_decode_enabled(cfg) is enabled


def expert_rows():
    for step, timestamp in enumerate([99, 100, 150, 201]):
        for role in ("target", "draft"):
            yield {
                "schema_version": 3,
                "model": "moe/model",
                "eplb_step": step,
                "expert_parallel_size": 2,
                "experts_per_token": 2,
                "logical_expert_counts": [[2, 1, 1, 0], [0, 1, 1, 2]]
                if role == "target"
                else [[8, 4, 5, 3]],
                "model_role": role,
                "max_forwards_per_step": 1 if role == "target" else 5,
                "observed_monotonic_ns": timestamp,
            }


def test_popularity_separates_roles_and_preserves_reduction_group(tmp_path):
    source = tmp_path / "server.log"
    source.write_text(
        "\n".join("VibeSimAlignmentExpertLoad " + json.dumps(row) for row in expert_rows())
    )
    for role, expected in [("target", [[4, 2, 2, 0], [0, 2, 2, 4]]), ("draft", [[16, 8, 10, 6]])]:
        destination = tmp_path / f"{role}.json"
        assert (
            record_extraction.extract_expert_popularity(
                source,
                tmp_path / f"{role}.jsonl",
                destination,
                expert_parallel_size=2,
                reduction_group_size=1,
                max_tokens_per_step=2,
                model_role=role,
                replay_start_monotonic_ns=100,
                replay_end_monotonic_ns=200,
            )
            == 2
        )
        result = json.loads(destination.read_text())
        assert result["schema_version"] == 4
        assert result["model_role"] == role
        assert result["counts_by_layer"] == expected
        assert result["aggregation"]["discarded_outside_replay_window_record_count"] == 2


@pytest.mark.parametrize("drafter_has_experts", [True, False], ids=["mtp", "ngram"])
def test_finalize_speculative_popularity_produces_both_routing_artifacts(
    tmp_path, monkeypatch, drafter_has_experts
):
    engine_dir = tmp_path / "vllm"
    engine_dir.mkdir()
    source = engine_dir / "spec5_server.log"
    # An n-gram drafter runs no MoE, so only the target logs expert load.
    rows = [row for row in expert_rows() if drafter_has_experts or row["model_role"] == "target"]
    source.write_text("\n".join("VibeSimAlignmentExpertLoad " + json.dumps(row) for row in rows))
    cfg = Config(
        name="spec5",
        log_dir=str(tmp_path),
        workload=SimpleNamespace(warmup=False),
        engine="vllm",
        profile_kind="expert_popularity",
        gpu="B200",
        cuda_visible_devices="0,1",
        server=SimpleNamespace(
            extra_args=['--speculative-config={"num_speculative_tokens":5}'],
            expert_parallel_size=2,
            expert_count_reduction_group_size=1,
            chunk_size=2,
            max_cudagraph_capture_size=None,
            tp_size=2,
            dp_size=1,
        ),
    )
    counters = vllm_server._parse_spec_decode_metrics(exposition(0, 0, 0, [0] * 5))
    summary = {
        "replay_start_monotonic_ns": 100,
        "replay_end_monotonic_ns": 200,
        "spec_decode_metrics_before": counters,
        "spec_decode_metrics_after": counters,
    }
    (engine_dir / "spec5_drive_summary.json").write_text(json.dumps(summary))
    monkeypatch.setattr(
        runner.load_generator,
        "prepare_replay",
        lambda *_: SimpleNamespace(log_path=tmp_path / "replay"),
    )
    result = runner.finalize_profile(cfg)
    target = json.loads(Path(result["expert_popularity_json"]).read_text())
    assert target["model_role"] == "target"
    assert Path(result["spec_decode_metrics_json"]).is_file()
    if not drafter_has_experts:
        assert "draft_expert_popularity_json" not in result
        assert not (engine_dir / "spec5_draft_expert_load.jsonl").exists()
        return
    draft = json.loads(Path(result["draft_expert_popularity_json"]).read_text())
    assert draft["model_role"] == "draft"
    assert target["counts_by_layer"] != draft["counts_by_layer"]
