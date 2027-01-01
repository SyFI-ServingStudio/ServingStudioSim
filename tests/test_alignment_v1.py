"""CPU contract tests for the v1 alignment preparation and analyzer stack."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from alignment.profiler import engine_records, nsys_capture, record_extraction, vllm_server
from alignment.profiler.config import NsysConfig
from alignment.timing_predict_input.engine_text import build_cases
from launcher.alignment_config import load_labeled_kernel_sequences

REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_fake_nsys(path: Path, *, supports_cuda_event_trace: bool) -> None:
    event_option = "  --cuda-event-trace=<true|false>" if supports_cuda_event_trace else ""
    path.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = "--version" ]; then\n'
        "  printf 'Nsight Systems 2025.1\\n'\n"
        'elif [ "$1" = "profile" ] && [ "$2" = "--help" ]; then\n'
        f"  printf '%s\\n' 'Usage: nsys profile' '{event_option}'\n"
        "else\n"
        "  exit 2\n"
        "fi\n"
    )
    path.chmod(0o755)


def test_cuda_profiler_api_nsys_prefix_targets_spawned_worker(tmp_path):
    executable = nsys_capture.ResolvedNsysExecutable(
        path=tmp_path / "nsys",
        version="NVIDIA Nsight Systems version 2025.1",
        supports_cuda_event_trace=True,
    )
    prefix = nsys_capture.build_nsys_prefix(
        executable,
        NsysConfig(
            capture_mode="cuda_profiler_api",
            cuda_flush_interval_ms=10_000,
        ),
        tmp_path / "profile",
    )

    assert prefix[: prefix.index("profile")] == [str(executable.path)]
    assert "--trace-fork-before-exec=true" in prefix
    assert "--cuda-event-trace=false" in prefix
    assert "--cuda-flush-interval=10000" in prefix
    assert "--capture-range=cudaProfilerApi" in prefix
    assert "--capture-range-end=stop" in prefix
    # One window more than it gets, so nsys never converts a raw report itself.
    several = nsys_capture.build_nsys_prefix(executable, NsysConfig(), tmp_path, windows=3)
    assert "--capture-range-end=repeat:4" in several


@pytest.mark.parametrize(
    ("supports_cuda_event_trace", "requested", "expected_option"),
    [
        (True, False, "--cuda-event-trace=false"),
        (False, False, None),
        (True, True, "--cuda-event-trace=true"),
    ],
)
def test_nsys_prefix_matches_cuda_event_trace_capability(
    tmp_path, supports_cuda_event_trace, requested, expected_option
):
    executable_path = tmp_path / "nsys"
    _write_fake_nsys(executable_path, supports_cuda_event_trace=supports_cuda_event_trace)
    executable = nsys_capture.resolve_nsys_executable(str(executable_path))

    prefix = nsys_capture.build_nsys_prefix(
        executable,
        NsysConfig(cuda_event_trace=requested),
        tmp_path / "profile",
    )

    event_options = [arg for arg in prefix if arg.startswith("--cuda-event-trace=")]
    assert event_options == ([] if expected_option is None else [expected_option])
    assert "--cuda-graph-trace=node" in prefix
    assert "--capture-range=cudaProfilerApi" in prefix


def test_nsys_prefix_rejects_unsupported_cuda_event_trace_request(tmp_path):
    executable_path = tmp_path / "nsys"
    _write_fake_nsys(executable_path, supports_cuda_event_trace=False)
    executable = nsys_capture.resolve_nsys_executable(str(executable_path))

    with pytest.raises(ValueError, match="does not support --cuda-event-trace"):
        nsys_capture.build_nsys_prefix(
            executable,
            NsysConfig(cuda_event_trace=True),
            tmp_path / "profile",
        )


def test_nsys_executable_requires_explicit_absolute_path(monkeypatch):
    monkeypatch.delenv("NSYS_BIN", raising=False)
    with pytest.raises(ValueError, match="NSYS executable is not configured"):
        nsys_capture.resolve_nsys_executable(None)
    with pytest.raises(ValueError, match="must be an absolute path"):
        nsys_capture.resolve_nsys_executable("nsys")


def test_nsys_executable_records_resolved_path_and_version(tmp_path, monkeypatch):
    executable_path = tmp_path / "nsys"
    _write_fake_nsys(executable_path, supports_cuda_event_trace=False)
    monkeypatch.setenv("NSYS_BIN", str(executable_path))

    executable = nsys_capture.resolve_nsys_executable(None)

    assert executable.provenance() == {
        "executable": str(executable_path.resolve()),
        "version": "Nsight Systems 2025.1",
    }
    assert executable.supports_cuda_event_trace is False


def test_bounded_nsys_capture_requires_positive_cuda_profiler_window():
    NsysConfig(capture_duration_seconds=30.0).validate()

    with pytest.raises(ValueError, match="must be positive"):
        NsysConfig(capture_duration_seconds=0.0).validate()
    with pytest.raises(ValueError, match="requires capture_mode=cuda_profiler_api"):
        NsysConfig(capture_mode="full", capture_duration_seconds=30.0).validate()


def test_nsys_cuda_flush_interval_must_be_positive():
    NsysConfig(cuda_flush_interval_ms=10_000).validate()

    with pytest.raises(ValueError, match="cuda_flush_interval_ms must be positive"):
        NsysConfig(cuda_flush_interval_ms=0).validate()


def test_nsys_analysis_defaults_to_the_whole_capture_and_validates_excerpts():
    config = NsysConfig()
    assert config.analyze_iteration_start is None
    assert config.analyze_iteration_end is None
    config.validate()
    NsysConfig(analyze_iteration_start=24).validate()
    NsysConfig(analyze_iteration_end=48).validate()

    with pytest.raises(ValueError, match="must not exceed"):
        NsysConfig(analyze_iteration_start=49, analyze_iteration_end=48).validate()


def test_structured_vllm_iteration_record_is_the_only_metrics_contract(tmp_path):
    record = {
        "schema_version": 1,
        "input_adapter": "vllm_text",
        "iteration_index": 7,
        "prefill_tokens": 8,
        "decode_requests": 2,
        "decode_tokens_scheduled": 2,
        "prefill_chunk_pairs": [[4, 8]],
        "decode_kv_lens": [100, 120],
    }
    server_log = tmp_path / "server.log"
    server_log.write_text(
        "Iteration(6): 1 context requests, 8 context tokens, "
        "2 generation requests, 2 generation tokens\n"
        f"INFO VibeSimAlignmentIteration {json.dumps(record)}\n"
    )
    output = tmp_path / "metrics.jsonl"

    assert record_extraction.extract_metrics_jsonl(server_log, output) == 1
    # A single-EngineCore capture needs no rank prefix and lands on rank 0.
    assert json.loads(output.read_text()) == {**record, "dp_rank": 0}


def test_iteration_record_split_by_another_process_line_is_rejoined(tmp_path):
    record = {
        "schema_version": 1,
        "input_adapter": "vllm_text",
        "iteration_index": 6,
        "prefill_tokens": 8,
        "decode_requests": 2,
        "decode_tokens_scheduled": 2,
        "prefill_chunk_pairs": [[4, 8]],
        "decode_kv_lens": [100, 120],
    }
    text = f"(EngineCore pid=11) INFO [core.py:632] VibeSimAlignmentIteration {json.dumps(record)}"
    api_line = '(APIServer pid=10) INFO [serving.py:633] VibeSimAlignmentApiRequestTiming {"schema_version":3}'
    first, second = text.index("[[4"), text.index("120")
    # A record longer than one flush reaches the shared log in pieces, and other processes' whole
    # lines can land between the pieces; here it is split twice.
    server_log = tmp_path / "server.log"
    server_log.write_text(
        f"{text[:first]}{api_line}\n{text[first:second]}(APIServer pid=10) INFO GET /health\n"
        f"{text[second:]}\n(EngineCore pid=11) INFO plain line (APIServer pid=10) quoted\nunprefixed\n"
    )

    lines = list(record_extraction.iter_log_lines(server_log))
    assert text in lines and api_line in lines and "(APIServer pid=10) INFO GET /health" in lines
    # A line without a structured record is never joined, even when an unprefixed line follows.
    assert lines[-2:] == ["(EngineCore pid=11) INFO plain line (APIServer pid=10) quoted", "unprefixed"]
    output = tmp_path / "metrics.jsonl"
    assert record_extraction.extract_metrics_jsonl(server_log, output) == 1
    assert json.loads(output.read_text()) == {**record, "dp_rank": 0}


def test_structured_vllm_iteration_v2_requires_observed_timing(tmp_path):
    record = {
        "schema_version": 2,
        "input_adapter": "vllm_text",
        "iteration_index": 7,
        "observed_start_monotonic_ns": 1_000_000,
        "observed_end_monotonic_ns": 2_500_000,
        "observed_elapsed_ms": 1.5,
        "prefill_tokens": 0,
        "decode_requests": 2,
        "decode_tokens_scheduled": 2,
        "prefill_chunk_pairs": [],
        "decode_kv_lens": [100, 120],
    }
    server_log = tmp_path / "server.log"
    server_log.write_text(f"INFO VibeSimAlignmentIteration {json.dumps(record)}\n")
    output = tmp_path / "metrics.jsonl"

    assert record_extraction.extract_metrics_jsonl(server_log, output) == 1
    # A single-EngineCore capture needs no rank prefix and lands on rank 0.
    assert json.loads(output.read_text()) == {**record, "dp_rank": 0}


def _dp_iteration_record(iteration: int, prefill_tokens: int) -> dict:
    return {
        "schema_version": 1,
        "input_adapter": "vllm_text",
        "iteration_index": iteration,
        "prefill_tokens": prefill_tokens,
        "decode_requests": 1,
        "decode_tokens_scheduled": 1,
        "prefill_chunk_pairs": [[0, prefill_tokens]] if prefill_tokens else [],
        "decode_kv_lens": [64],
    }


def _dp_iteration_record_v2(iteration: int, elapsed_ms: float) -> dict:
    record = _dp_iteration_record(iteration, prefill_tokens=4096)
    return {
        **record,
        "schema_version": 2,
        "observed_start_monotonic_ns": 1_000_000,
        "observed_end_monotonic_ns": 1_000_000 + round(elapsed_ms * 1_000_000),
        "observed_elapsed_ms": elapsed_ms,
    }


def _sglang_iteration_record(iteration: int, prefill_tokens: int = 0) -> dict:
    return {
        **_dp_iteration_record(iteration, prefill_tokens),
        "input_adapter": "sglang_text",
    }


def _sglang_prefixed(record_kind: str, record: dict, *, dp_rank=None, tp_rank=None) -> str:
    rank_tags = "".join(
        tag
        for tag in (
            f" DP{dp_rank}" if dp_rank is not None else "",
            f" TP{tp_rank}" if tp_rank is not None else "",
        )
    )
    return f"[2026-08-11 16:18:16{rank_tags}] INFO {record_kind} {json.dumps(record)}"


def test_sglang_tensor_parallel_iteration_copies_keep_only_tp0(tmp_path):
    record = _sglang_iteration_record(7, prefill_tokens=8)
    server_log = tmp_path / "server.log"
    server_log.write_text(
        "\n".join(
            _sglang_prefixed("VibeSimAlignmentIteration", record, tp_rank=tp_rank)
            for tp_rank in range(4)
        )
    )
    output = tmp_path / "metrics.jsonl"

    assert (
        record_extraction.extract_metrics_jsonl(
            server_log, output, records=engine_records.SGLANG_RECORDS
        )
        == 1
    )
    assert json.loads(output.read_text()) == {**record, "dp_rank": 0}


def test_sglang_dp_tp_iteration_copies_keep_one_record_per_dp_rank(tmp_path):
    records = [
        _sglang_iteration_record(4, prefill_tokens=8),
        _sglang_iteration_record(4, prefill_tokens=0),
    ]
    server_log = tmp_path / "server.log"
    server_log.write_text(
        "\n".join(
            _sglang_prefixed(
                "VibeSimAlignmentIteration",
                records[dp_rank],
                dp_rank=dp_rank,
                tp_rank=tp_rank,
            )
            for dp_rank in range(2)
            for tp_rank in range(2)
        )
    )
    output = tmp_path / "metrics.jsonl"

    assert (
        record_extraction.extract_metrics_jsonl(
            server_log,
            output,
            dp_size=2,
            records=engine_records.SGLANG_RECORDS,
        )
        == 2
    )
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert rows == [
        {**records[0], "dp_rank": 0},
        {**records[1], "dp_rank": 1},
    ]


def test_sglang_duplicate_iteration_from_the_owner_is_rejected(tmp_path):
    record = _sglang_iteration_record(7)
    line = _sglang_prefixed("VibeSimAlignmentIteration", record, tp_rank=0)
    server_log = tmp_path / "server.log"
    server_log.write_text(f"{line}\n{line}\n")

    with pytest.raises(ValueError, match="duplicate alignment iteration record"):
        record_extraction.extract_metrics_jsonl(
            server_log,
            tmp_path / "metrics.jsonl",
            records=engine_records.SGLANG_RECORDS,
        )


def test_sglang_single_scheduler_without_a_tp_tag_is_retained(tmp_path):
    record = _sglang_iteration_record(7)
    server_log = tmp_path / "server.log"
    server_log.write_text(_sglang_prefixed("VibeSimAlignmentIteration", record) + "\n")
    output = tmp_path / "metrics.jsonl"

    assert (
        record_extraction.extract_metrics_jsonl(
            server_log, output, records=engine_records.SGLANG_RECORDS
        )
        == 1
    )


def test_data_parallel_iteration_records_are_stamped_with_their_engine_rank(tmp_path):
    """Two ranks reuse one iteration index; only the rank tag keeps them apart."""
    rank0 = _dp_iteration_record(4, prefill_tokens=8)
    rank1 = _dp_iteration_record(4, prefill_tokens=0)
    server_log = tmp_path / "server.log"
    server_log.write_text(
        f"(EngineCore_DP0 pid=11) INFO VibeSimAlignmentIteration {json.dumps(rank0)}\n"
        f"(EngineCore_DP1 pid=12) INFO VibeSimAlignmentIteration {json.dumps(rank1)}\n"
    )
    output = tmp_path / "metrics.jsonl"

    assert record_extraction.extract_metrics_jsonl(server_log, output, dp_size=2) == 2
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert rows == [{**rank0, "dp_rank": 0}, {**rank1, "dp_rank": 1}]


def test_data_parallel_iteration_records_recover_coalesced_prefix_framing(tmp_path):
    """A trailing prefix owns only the immediately following unprefixed record."""
    rank2 = _dp_iteration_record_v2(26, 493.569473)
    rank3 = _dp_iteration_record_v2(25, 493.815327)
    rank1 = _dp_iteration_record_v2(26, 493.591074)
    server_log = tmp_path / "server.log"
    server_log.write_text(
        "(EngineCore_DP2 pid=22) (EngineCore_DP3 pid=23) "
        "INFO 08-11 07:18:41 [core.py:434] Iteration(26): iteration elapsed time: 493.57 ms\n"
        "INFO 08-11 07:18:41 [core.py:434] Iteration(25): iteration elapsed time: 493.82 ms\n"
        "(EngineCore_DP1 pid=21) "
        "INFO 08-11 07:18:41 [core.py:434] Iteration(26): iteration elapsed time: 493.59 ms\n"
        "(EngineCore_DP2 pid=22) (EngineCore_DP3 pid=23) "
        f"INFO 08-11 07:18:41 [core.py:496] VibeSimAlignmentIteration {json.dumps(rank2)}\n"
        f"INFO 08-11 07:18:41 [core.py:496] VibeSimAlignmentIteration {json.dumps(rank3)}\n"
        "(EngineCore_DP1 pid=21) "
        f"INFO 08-11 07:18:41 [core.py:496] VibeSimAlignmentIteration {json.dumps(rank1)}\n"
    )
    output = tmp_path / "metrics.jsonl"

    assert record_extraction.extract_metrics_jsonl(server_log, output, dp_size=4) == 3
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert rows == [
        {**rank2, "dp_rank": 2},
        {**rank3, "dp_rank": 3},
        {**rank1, "dp_rank": 1},
    ]


def test_data_parallel_iteration_record_recovers_after_coalesced_human_record(tmp_path):
    rank3 = _dp_iteration_record_v2(31, 494.981252)
    server_log = tmp_path / "server.log"
    server_log.write_text(
        "(EngineCore_DP3 pid=23) "
        "INFO 08-11 07:18:44 [core.py:434] Iteration(31): "
        "iteration elapsed time: 494.98 ms\n"
        "(EngineCore_DP1 pid=21) (EngineCore_DP3 pid=23) "
        "INFO 08-11 07:18:44 [core.py:434] Iteration(32): "
        "iteration elapsed time: 494.67 ms\n"
        f"INFO 08-11 07:18:44 [core.py:496] VibeSimAlignmentIteration {json.dumps(rank3)}\n"
    )
    output = tmp_path / "metrics.jsonl"

    assert record_extraction.extract_metrics_jsonl(server_log, output, dp_size=4) == 1
    assert json.loads(output.read_text()) == {**rank3, "dp_rank": 3}


def test_data_parallel_iteration_records_recover_three_way_coalescing(tmp_path):
    records = [
        _dp_iteration_record_v2(13, 493.871095),
        _dp_iteration_record_v2(14, 494.744194),
        _dp_iteration_record_v2(14, 494.583565),
    ]
    server_log = tmp_path / "server.log"
    server_log.write_text(
        "(EngineCore_DP3 pid=23) (EngineCore_DP2 pid=22) (EngineCore_DP1 pid=21) "
        "INFO 08-11 07:18:35 [core.py:434] Iteration(13): iteration elapsed time: 493.87 ms\n"
        "INFO 08-11 07:18:35 [core.py:434] Iteration(14): iteration elapsed time: 494.74 ms\n"
        "INFO 08-11 07:18:35 [core.py:434] Iteration(14): iteration elapsed time: 494.58 ms\n"
        "(EngineCore_DP3 pid=23) (EngineCore_DP2 pid=22) (EngineCore_DP1 pid=21) "
        f"INFO 08-11 07:18:35 [core.py:496] VibeSimAlignmentIteration {json.dumps(records[0])}\n"
        f"INFO 08-11 07:18:35 [core.py:496] VibeSimAlignmentIteration {json.dumps(records[1])}\n"
        f"INFO 08-11 07:18:35 [core.py:496] VibeSimAlignmentIteration {json.dumps(records[2])}\n"
    )
    output = tmp_path / "metrics.jsonl"

    assert record_extraction.extract_metrics_jsonl(server_log, output, dp_size=4) == 3
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert rows == [
        {**records[0], "dp_rank": 3},
        {**records[1], "dp_rank": 2},
        {**records[2], "dp_rank": 1},
    ]


def test_data_parallel_iteration_framing_survives_an_explicit_interposed_rank(tmp_path):
    rank1 = _dp_iteration_record_v2(25, 497.520939)
    rank2 = _dp_iteration_record_v2(24, 495.916893)
    rank3 = _dp_iteration_record_v2(25, 497.362183)
    server_log = tmp_path / "server.log"
    server_log.write_text(
        "(EngineCore_DP1 pid=21) (EngineCore_DP3 pid=23) (EngineCore_DP2 pid=22) "
        "INFO 08-11 07:18:41 [core.py:434] Iteration(25): iteration elapsed time: 497.52 ms\n"
        "INFO 08-11 07:18:41 [core.py:434] Iteration(25): iteration elapsed time: 497.36 ms\n"
        "INFO 08-11 07:18:41 [core.py:434] Iteration(24): iteration elapsed time: 495.92 ms\n"
        "(EngineCore_DP1 pid=21) (EngineCore_DP3 pid=23) "
        f"INFO 08-11 07:18:41 [core.py:496] VibeSimAlignmentIteration {json.dumps(rank1)}\n"
        "(EngineCore_DP2 pid=22) "
        f"INFO 08-11 07:18:41 [core.py:496] VibeSimAlignmentIteration {json.dumps(rank2)}\n"
        f"INFO 08-11 07:18:41 [core.py:496] VibeSimAlignmentIteration {json.dumps(rank3)}\n"
    )
    output = tmp_path / "metrics.jsonl"

    assert record_extraction.extract_metrics_jsonl(server_log, output, dp_size=4) == 3
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert rows == [
        {**rank1, "dp_rank": 1},
        {**rank2, "dp_rank": 3},
        {**rank3, "dp_rank": 2},
    ]


def test_data_parallel_capture_rejects_untagged_iteration_records(tmp_path):
    """Silently folding every rank onto rank 0 would destroy dp_size-1 of the data."""
    server_log = tmp_path / "server.log"
    server_log.write_text(
        f"INFO VibeSimAlignmentIteration {json.dumps(_dp_iteration_record(4, 8))}\n"
    )

    with pytest.raises(ValueError, match="no EngineCore_DP<k> log prefix"):
        record_extraction.extract_metrics_jsonl(server_log, tmp_path / "metrics.jsonl", dp_size=2)


def test_data_parallel_capture_rejects_delayed_or_unframed_prefixless_records(tmp_path):
    record = _dp_iteration_record(4, 8)
    delayed = tmp_path / "delayed.log"
    delayed.write_text(
        "(EngineCore_DP0 pid=11) (EngineCore_DP1 pid=12) "
        "INFO 08-11 07:18:41 [core.py:434] Iteration(4): 1 context request\n"
        "WARNING unrelated intervening line\n"
        f"INFO 08-11 07:18:41 [core.py:496] VibeSimAlignmentIteration {json.dumps(record)}\n"
    )
    unframed = tmp_path / "unframed.log"
    unframed.write_text(
        "(EngineCore_DP0 pid=11) (EngineCore_DP1 pid=12) WARNING unrelated body\n"
        f"INFO 08-11 07:18:41 [core.py:496] VibeSimAlignmentIteration {json.dumps(record)}\n"
    )

    for server_log in (delayed, unframed):
        with pytest.raises(ValueError, match="no EngineCore_DP<k> log prefix"):
            record_extraction.extract_metrics_jsonl(
                server_log, tmp_path / f"{server_log.stem}.jsonl", dp_size=4
            )


def test_data_parallel_capture_rejects_ambiguous_human_record_match(tmp_path):
    record = _dp_iteration_record_v2(14, 494.736342)
    server_log = tmp_path / "server.log"
    server_log.write_text(
        "(EngineCore_DP1 pid=21) (EngineCore_DP2 pid=22) "
        "INFO 08-11 07:18:35 [core.py:434] Iteration(14): iteration elapsed time: 494.74 ms\n"
        "INFO 08-11 07:18:35 [core.py:434] Iteration(14): iteration elapsed time: 494.74 ms\n"
        "(EngineCore_DP1 pid=21) (EngineCore_DP2 pid=22) "
        f"INFO 08-11 07:18:35 [core.py:496] VibeSimAlignmentIteration {json.dumps(record)}\n"
        f"INFO 08-11 07:18:35 [core.py:496] VibeSimAlignmentIteration {json.dumps(record)}\n"
    )

    with pytest.raises(ValueError, match="multiple framed human records"):
        record_extraction.extract_metrics_jsonl(server_log, tmp_path / "metrics.jsonl", dp_size=4)


def test_worker_rank_banner_supplies_the_pid_to_rank_join(tmp_path):
    """nsys gives pid → device; this banner gives pid → rank. Together: rank → device."""
    server_log = tmp_path / "server.log"
    server_log.write_text(
        "(Worker pid=101) INFO [parallel_state.py:1568] world_size=2 rank=1 local_rank=1 "
        "distributed_init_method=tcp://127.0.0.1:1 backend=nccl\n"
        "(Worker pid=100) INFO [parallel_state.py:1568] world_size=2 rank=0 local_rank=0 "
        "distributed_init_method=tcp://127.0.0.1:1 backend=nccl\n"
    )

    assert vllm_server.extract_worker_device_ranks(server_log) == {100: 0, 101: 1}


def test_worker_rank_banner_rejects_an_incomplete_population(tmp_path):
    server_log = tmp_path / "server.log"
    server_log.write_text(
        "(Worker pid=100) INFO [parallel_state.py:1568] world_size=2 rank=0 local_rank=0 "
        "distributed_init_method=tcp://127.0.0.1:1 backend=nccl\n"
    )

    with pytest.raises(ValueError, match="world_size=2"):
        vllm_server.extract_worker_device_ranks(server_log)


def test_structured_vllm_request_timing_is_extracted_separately(tmp_path):
    record = {
        "schema_version": 1,
        "engine_request_id": "cmpl-vibesim_7-0",
        "engine_core_ttft_ms": 12.5,
        "engine_queue_wait_ms": 3.0,
        "engine_first_schedule_to_first_token_ms": 9.5,
    }
    server_log = tmp_path / "server.log"
    server_log.write_text(f"INFO VibeSimAlignmentRequestTiming {json.dumps(record)}\n")
    output = tmp_path / "request_timings.jsonl"

    assert record_extraction.extract_request_timings_jsonl(server_log, output) == 1
    assert json.loads(output.read_text()) == {**record, "request_id": "vibesim_7"}


def test_structured_vllm_request_timing_v2_includes_server_tpot(tmp_path):
    record = {
        "schema_version": 2,
        "engine_request_id": "cmpl-vibesim_7-0",
        "engine_core_ttft_ms": 12.5,
        "engine_queue_wait_ms": 3.0,
        "engine_first_schedule_to_first_token_ms": 9.5,
        "engine_core_decode_ms": 180.0,
        "num_output_tokens": 10,
        "engine_core_tpot_ms": 20.0,
    }
    server_log = tmp_path / "server.log"
    server_log.write_text(f"INFO VibeSimAlignmentRequestTiming {json.dumps(record)}\n")
    output = tmp_path / "request_timings.jsonl"

    assert record_extraction.extract_request_timings_jsonl(server_log, output) == 1
    assert json.loads(output.read_text()) == {**record, "request_id": "vibesim_7"}


def test_structured_vllm_tokens_request_timing_normalizes_native_envelope(tmp_path):
    record = {
        "schema_version": 2,
        "engine_request_id": "generate-tokens-vibesim_7",
        "engine_core_ttft_ms": 12.5,
        "engine_queue_wait_ms": 3.0,
        "engine_first_schedule_to_first_token_ms": 9.5,
        "engine_core_decode_ms": 180.0,
        "num_output_tokens": 10,
        "engine_core_tpot_ms": 20.0,
    }
    server_log = tmp_path / "server.log"
    server_log.write_text(f"INFO VibeSimAlignmentRequestTiming {json.dumps(record)}\n")
    output = tmp_path / "request_timings.jsonl"

    assert (
        record_extraction.extract_request_timings_jsonl(
            server_log, output, expected_request_ids={"vibesim_7"}
        )
        == 1
    )
    assert json.loads(output.read_text()) == {**record, "request_id": "vibesim_7"}


def test_structured_vllm_request_timing_v3_joins_api_sse_durations(tmp_path):
    engine_record = {
        "schema_version": 2,
        "engine_request_id": "cmpl-vibesim_7-0",
        "engine_core_ttft_ms": 12.5,
        "engine_queue_wait_ms": 3.0,
        "engine_first_schedule_to_first_token_ms": 9.5,
        "engine_core_decode_ms": 180.0,
        "num_output_tokens": 10,
        "engine_core_tpot_ms": 20.0,
    }
    api_record = {
        "schema_version": 3,
        "api_request_id": "cmpl-vibesim_7",
        "output_tokens": 10,
        "token_events": 9,
        "first_token_event_tokens": 1,
        "api_frontend_prepare_ms": 1.0,
        "api_first_output_wait_ms": 13.0,
        "api_stream_activation_ms": 1.0,
        "api_add_request_ms": 1.5,
        "api_collector_wait_ms": 9.0,
        "api_engine_output_wait_ms": 7.0,
        "api_output_fanout_ms": 2.0,
        "api_collector_wakeup_ms": 0.5,
        "api_generator_resume_ms": 1.0,
        "api_first_output_serialize_ms": 0.1,
        "api_token_output_receive_span_ms": 181.0,
        "api_token_sse_yield_span_ms": 182.0,
        "api_terminal_tail_ms": 0.2,
        "engine_core_ttft_ms": 12.5,
        "engine_core_decode_ms": 180.0,
    }
    server_log = tmp_path / "server.log"
    server_log.write_text(
        "\n".join(
            [
                f"INFO VibeSimAlignmentRequestTiming {json.dumps(engine_record)}",
                f"INFO VibeSimAlignmentApiRequestTiming {json.dumps(api_record)}",
            ]
        )
    )
    output = tmp_path / "request_timings.jsonl"

    assert record_extraction.extract_request_timings_jsonl(server_log, output) == 1
    row = json.loads(output.read_text())
    assert row["schema_version"] == 3
    assert row["engine_timing_schema_version"] == 2
    assert row["api_timing_schema_version"] == 3
    assert row["request_id"] == "vibesim_7"
    assert row["api_request_id"] == "cmpl-vibesim_7"
    assert row["api_token_sse_yield_span_ms"] == 182.0
    assert row["api_collector_wait_ms"] == 9.0
    assert row["api_engine_output_wait_ms"] == 7.0
    assert row["api_output_fanout_ms"] == 2.0


def _worker_record(**overrides) -> dict:
    row = {
        "schema_version": 1,
        "input_adapter": "sglang_text",
        "pid": 100,
        "device_id": 0,
        "visible_devices": "4,5",
        "tp_rank": 0,
        "dp_rank": 0,
        "pp_rank": 0,
        "tp_size": 1,
        "dp_size": 2,
    }
    row.update(overrides)
    return row


def _worker_log(tmp_path, rows) -> Path:
    server_log = tmp_path / "server.log"
    server_log.write_text(
        "\n".join(f"INFO VibeSimAlignmentWorker {json.dumps(row)}" for row in rows)
    )
    return server_log


def test_sglang_worker_records_state_the_device_to_dp_rank_mapping(tmp_path):
    """The direct statement replaces the pid join, for the engine that makes it."""
    server_log = _worker_log(
        tmp_path,
        [
            _worker_record(pid=100, device_id=0, dp_rank=0),
            _worker_record(pid=101, device_id=1, dp_rank=1),
        ],
    )

    mapping = record_extraction.extract_dp_rank_by_device(
        server_log, records=engine_records.SGLANG_RECORDS
    )

    assert mapping == {0: 0, 1: 1}


def test_vllm_reads_no_worker_records_even_when_the_log_has_them(tmp_path):
    """`None` means "this engine states it elsewhere", not "no ranks found".

    vLLM's mapping comes from the pid banner, and returning an empty dict here
    would read downstream as a stated mapping covering no devices.
    """
    server_log = _worker_log(tmp_path, [_worker_record()])

    assert record_extraction.extract_dp_rank_by_device(server_log) is None


def test_sglang_worker_records_reject_per_process_visible_devices(tmp_path):
    """Two ranks each seeing one device both call it device 0.

    `gpu_id` is an index into the process's visible set. When the sets differ the
    ids are not comparable, and the mapping would silently fold both ranks onto
    device 0 instead of failing.
    """
    server_log = _worker_log(
        tmp_path,
        [
            _worker_record(pid=100, device_id=0, dp_rank=0, visible_devices="4"),
            _worker_record(pid=101, device_id=0, dp_rank=1, visible_devices="5"),
        ],
    )

    with pytest.raises(ValueError, match="do not share one CUDA_VISIBLE_DEVICES"):
        record_extraction.extract_dp_rank_by_device(
            server_log, records=engine_records.SGLANG_RECORDS
        )


def test_sglang_worker_records_reject_a_partial_rank_population(tmp_path):
    """A log missing a rank describes half a run, and would attribute it whole."""
    server_log = _worker_log(tmp_path, [_worker_record(pid=100, device_id=0, dp_rank=0)])

    with pytest.raises(ValueError, match="not the full 0..1"):
        record_extraction.extract_dp_rank_by_device(
            server_log, records=engine_records.SGLANG_RECORDS
        )


def test_sglang_worker_records_reject_two_ranks_claiming_one_device(tmp_path):
    """Whichever won would take the other rank's kernels with it."""
    server_log = _worker_log(
        tmp_path,
        [
            _worker_record(pid=100, device_id=0, dp_rank=0),
            _worker_record(pid=101, device_id=0, dp_rank=1),
        ],
    )

    with pytest.raises(ValueError, match="claimed by DP ranks"):
        record_extraction.extract_dp_rank_by_device(
            server_log, records=engine_records.SGLANG_RECORDS
        )


def _sglang_v3_records(**api_overrides):
    """One SGLang engine+API record pair, in the shape a live server emits."""
    engine_record = {
        "schema_version": 2,
        "input_adapter": "sglang_text",
        "engine_request_id": "vibesim_7",
        "engine_core_ttft_ms": 12.5,
        "engine_queue_wait_ms": 3.0,
        "engine_first_schedule_to_first_token_ms": 9.5,
        "engine_core_decode_ms": 180.0,
        "num_output_tokens": 10,
        "engine_core_tpot_ms": 20.0,
    }
    api_record = {
        "schema_version": 3,
        "input_adapter": "sglang_text",
        "api_request_id": "vibesim_7",
        "output_tokens": 10,
        "api_frontend_prepare_ms": 1.0,
        # The parent span, with the two dispatch phases nested inside it and no
        # name for the remainder: SGLang cannot split its own IPC handoff.
        "api_first_output_wait_ms": 13.0,
        "api_stream_activation_ms": 1.0,
        "api_add_request_ms": 1.5,
        "api_token_output_receive_span_ms": 181.0,
        "api_terminal_tail_ms": 0.2,
    }
    api_record.update(api_overrides)
    return engine_record, api_record


def _write_records(server_log, engine_record, api_record):
    server_log.write_text(
        "\n".join(
            [
                f"INFO VibeSimAlignmentRequestTiming {json.dumps(engine_record)}",
                f"INFO VibeSimAlignmentApiRequestTiming {json.dumps(api_record)}",
            ]
        )
    )


def test_sglang_request_timing_v3_accepts_a_partially_split_first_output_wait(tmp_path):
    """An engine that names only some phases inside the span is still valid.

    SGLang reports the dispatch phases and the parent wait but not vLLM's
    collector/generator split, so requiring the parts to sum to the whole -- as
    the check did when vLLM was the only engine -- would reject every truthful
    SGLang row.
    """
    engine_record, api_record = _sglang_v3_records()
    server_log = tmp_path / "server.log"
    _write_records(server_log, engine_record, api_record)
    output = tmp_path / "request_timings.jsonl"

    assert (
        record_extraction.extract_request_timings_jsonl(
            server_log, output, records=engine_records.SGLANG_RECORDS
        )
        == 1
    )
    row = json.loads(output.read_text())
    assert row["schema_version"] == 3
    assert row["request_id"] == "vibesim_7"
    assert row["api_first_output_wait_ms"] == 13.0
    # vLLM-only plumbing must not be invented for an engine that has none.
    assert "api_collector_wait_ms" not in row


def test_sglang_tensor_parallel_request_copies_join_one_api_record(tmp_path):
    engine_record, api_record = _sglang_v3_records()
    server_log = tmp_path / "server.log"
    server_log.write_text(
        "\n".join(
            [
                *(
                    _sglang_prefixed(
                        "VibeSimAlignmentRequestTiming",
                        engine_record,
                        tp_rank=tp_rank,
                    )
                    for tp_rank in range(4)
                ),
                f"INFO VibeSimAlignmentApiRequestTiming {json.dumps(api_record)}",
            ]
        )
    )
    output = tmp_path / "request_timings.jsonl"

    assert (
        record_extraction.extract_request_timings_jsonl(
            server_log, output, records=engine_records.SGLANG_RECORDS
        )
        == 1
    )
    assert json.loads(output.read_text())["request_id"] == "vibesim_7"


def test_sglang_request_copies_keep_one_request_per_dp_group(tmp_path):
    def request_record(request_id: str) -> dict:
        return {
            "schema_version": 1,
            "engine_request_id": request_id,
            "engine_core_ttft_ms": 12.5,
            "engine_queue_wait_ms": 3.0,
            "engine_first_schedule_to_first_token_ms": 9.5,
        }

    records = [request_record("vibesim_0"), request_record("vibesim_1")]
    server_log = tmp_path / "server.log"
    server_log.write_text(
        "\n".join(
            _sglang_prefixed(
                "VibeSimAlignmentRequestTiming",
                records[dp_rank],
                dp_rank=dp_rank,
                tp_rank=tp_rank,
            )
            for dp_rank in range(2)
            for tp_rank in range(2)
        )
    )
    output = tmp_path / "request_timings.jsonl"

    assert (
        record_extraction.extract_request_timings_jsonl(
            server_log, output, records=engine_records.SGLANG_RECORDS
        )
        == 2
    )
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert [row["request_id"] for row in rows] == ["vibesim_0", "vibesim_1"]


def test_sglang_request_timing_v3_rejects_dispatch_phases_exceeding_the_wait(tmp_path):
    """Containment is still a real check, not a check that was dropped.

    A phase boundary stamped in the wrong place shows up as dispatch phases that
    do not fit inside the span they are nested in.
    """
    engine_record, api_record = _sglang_v3_records(api_add_request_ms=99.0)
    server_log = tmp_path / "server.log"
    _write_records(server_log, engine_record, api_record)

    with pytest.raises(ValueError, match="do not fit inside"):
        record_extraction.extract_request_timings_jsonl(
            server_log,
            tmp_path / "request_timings.jsonl",
            records=engine_records.SGLANG_RECORDS,
        )


def test_structured_vllm_request_timing_v2_rejects_inconsistent_tpot(tmp_path):
    record = {
        "schema_version": 2,
        "engine_request_id": "cmpl-vibesim_7-0",
        "engine_core_ttft_ms": 12.5,
        "engine_queue_wait_ms": 3.0,
        "engine_first_schedule_to_first_token_ms": 9.5,
        "engine_core_decode_ms": 180.0,
        "num_output_tokens": 10,
        "engine_core_tpot_ms": 19.0,
    }
    server_log = tmp_path / "server.log"
    server_log.write_text(f"INFO VibeSimAlignmentRequestTiming {json.dumps(record)}\n")

    with pytest.raises(ValueError, match="does not equal"):
        record_extraction.extract_request_timings_jsonl(
            server_log, tmp_path / "request_timings.jsonl"
        )


def test_request_timing_extraction_filters_frontend_preflight_requests(tmp_path):
    def record(engine_request_id: str) -> dict:
        return {
            "schema_version": 1,
            "engine_request_id": engine_request_id,
            "engine_core_ttft_ms": 12.5,
            "engine_queue_wait_ms": 3.0,
            "engine_first_schedule_to_first_token_ms": 9.5,
        }

    server_log = tmp_path / "server.log"
    server_log.write_text(
        "\n".join(
            f"INFO VibeSimAlignmentRequestTiming {json.dumps(row)}"
            for row in [
                record("cmpl-prefix-cache-probe-0"),
                record("cmpl-vibesim_7-0"),
                record("cmpl-vibesim_8-0"),
            ]
        )
    )
    output = tmp_path / "request_timings.jsonl"

    assert (
        record_extraction.extract_request_timings_jsonl(
            server_log,
            output,
            expected_request_ids={"vibesim_7", "vibesim_8"},
        )
        == 2
    )
    assert [json.loads(line)["request_id"] for line in output.read_text().splitlines()] == [
        "vibesim_7",
        "vibesim_8",
    ]


def test_vllm_text_adapter_preserves_exact_shape_and_join():
    parsed = {
        "iteration_details": [
            {
                "iteration": 34,
                "metrics": {
                    "schema_version": 1,
                    "input_adapter": "vllm_text",
                    "prefill_tokens": 8,
                    "decode_requests": 2,
                    "decode_tokens_scheduled": 2,
                    "prefill_chunk_pairs": [[4, 8]],
                    "decode_kv_lens": [100, 120],
                },
                "ranges": [{"phase": "forward", "kernel_count": 2}],
            }
        ]
    }
    cases, case_map, excluded = build_cases(parsed, "forward")

    assert cases == [
        {
            "groups": [
                {
                    "prefill_chunk_pairs": [[4, 8]],
                    "decode_kv_lens": [100, 120],
                }
            ]
        }
    ]
    assert case_map == [{"case_index": 0, "measured_iteration": 34, "stage": "mixed"}]
    assert excluded == []


def _rank_record(prefill_tokens: int, decode_kv_lens: list[int]) -> dict:
    return {
        "schema_version": 1,
        "input_adapter": "vllm_text",
        "prefill_tokens": prefill_tokens,
        "decode_requests": len(decode_kv_lens),
        "decode_tokens_scheduled": len(decode_kv_lens),
        "prefill_chunk_pairs": [[0, prefill_tokens]] if prefill_tokens else [],
        "decode_kv_lens": decode_kv_lens,
    }


def _dp_parsed(metrics_by_dp_rank: dict[str, dict], aggregate: dict) -> dict:
    return {
        "dp_rank_by_device": {"0": 0, "1": 1, "2": 2},
        "iteration_details": [
            {
                "iteration": 34,
                "metrics": aggregate,
                "metrics_by_dp_rank": metrics_by_dp_rank,
                "ranges": [{"phase": "forward", "kernel_count": 2}],
            }
        ],
    }


def test_per_dp_rank_groups_keep_each_ranks_own_batch():
    """One synchronized step runs a different batch on every rank; one pooled
    group would model a batch that no rank ever executed."""
    parsed = _dp_parsed(
        {
            "0": _rank_record(8, [100]),
            "1": _rank_record(0, [120, 130]),
            "2": _rank_record(4, []),
        },
        aggregate=_rank_record(12, [100, 120, 130]),
    )

    cases, case_map, excluded = build_cases(parsed, "forward", "per_dp_rank")

    assert cases == [
        {
            "groups": [
                {"prefill_chunk_pairs": [[0, 8]], "decode_kv_lens": [100]},
                {"prefill_chunk_pairs": [], "decode_kv_lens": [120, 130]},
                {"prefill_chunk_pairs": [[0, 4]], "decode_kv_lens": []},
            ]
        }
    ]
    assert case_map == [{"case_index": 0, "measured_iteration": 34, "stage": "mixed"}]
    assert excluded == []


def test_per_dp_rank_gives_an_idle_rank_an_empty_group():
    """A rank that scheduled nothing still runs a forward pass to keep the EP
    collectives in lockstep, so its group is empty rather than absent."""
    parsed = _dp_parsed(
        {"0": _rank_record(0, [100]), "2": _rank_record(0, [140])},
        aggregate=_rank_record(0, [100, 140]),
    )

    cases, _, _ = build_cases(parsed, "forward", "per_dp_rank")

    assert cases[0]["groups"] == [
        {"prefill_chunk_pairs": [], "decode_kv_lens": [100]},
        {"prefill_chunk_pairs": [], "decode_kv_lens": []},
        {"prefill_chunk_pairs": [], "decode_kv_lens": [140]},
    ]


def test_per_dp_rank_requires_a_dp_aware_parse():
    parsed = {
        "iteration_details": [
            {
                "iteration": 34,
                "metrics": _rank_record(8, [100]),
                "ranges": [{"phase": "forward", "kernel_count": 2}],
            }
        ]
    }

    with pytest.raises(ValueError, match="no dp_rank_by_device map"):
        build_cases(parsed, "forward", "per_dp_rank")


def _labeled_doc(phases: dict | None = None) -> dict:
    return {
        "schema_version": 2,
        "encoding": "folded-v1",
        "source_parsed": "profile/parsed.json",
        "folding_policy": {
            "kind": "exact_contiguous_repeat",
            "match_fields": ["name", "suggested_category"],
            "row_identity": "sequence_id:expanded_ordinal",
        },
        "phases": phases
        or {
            "forward": {
                "unique_sequences": [
                    {
                        "sequence_id": "sequence_a",
                        "iterations": [34],
                        "expanded_kernel_count": 1,
                        "program": [
                            {
                                "kernels": [
                                    {
                                        "name": "attention_kernel",
                                        "suggested_category": "attention",
                                        "label": {
                                            "status": "mapped",
                                            "operation": "attention",
                                            "type": "attention",
                                            "role": "attention main",
                                            "simulated_slots": ["unified.attn"],
                                        },
                                    }
                                ]
                            }
                        ],
                    }
                ]
            }
        },
    }


def test_labeled_sequences_require_explicit_status(tmp_path):
    path = tmp_path / "kernel_sequences_labeled.json"
    doc = _labeled_doc()
    del doc["phases"]["forward"]["unique_sequences"][0]["program"][0]["kernels"][0]["label"]
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="must contain name, suggested_category, and label"):
        load_labeled_kernel_sequences(path)


def test_labeled_inventory_accepts_literal_encoding(tmp_path):
    path = tmp_path / "labeled.json"
    document = _labeled_doc()
    document["encoding"] = "literal-v1"
    document["folding_policy"] = {"kind": "none", "source": "label-initialize-unfold"}
    path.write_text(json.dumps(document))

    normalized = load_labeled_kernel_sequences(path)

    assert normalized["encoding"] == "literal-v1"


def test_labeled_inventory_requires_cross_rank_for_unmapped_decisions(tmp_path):
    path = tmp_path / "labeled.json"
    document = _labeled_doc()
    label = document["phases"]["forward"]["unique_sequences"][0]["program"][0]["kernels"][0][
        "label"
    ]
    label.clear()
    label["status"] = "unmapped"
    path.write_text(json.dumps(document))

    with pytest.raises(ValueError, match="unmapped label must declare cross_rank"):
        load_labeled_kernel_sequences(path)


def test_labeled_sequences_validate_embedded_operation(tmp_path):
    path = tmp_path / "kernel_sequences_labeled.json"
    doc = _labeled_doc()
    path.write_text(json.dumps(doc))
    normalized = load_labeled_kernel_sequences(path)
    label = normalized["phases"]["forward"]["unique_sequences"][0]["program"][0]["kernels"][0][
        "label"
    ]
    assert label["operation"] == "attention"
    assert label["simulated_slots"] == ["unified.attn"]


def test_labeled_sequences_accept_multiple_simulated_slots(tmp_path):
    path = tmp_path / "kernel_sequences_labeled.json"
    doc = _labeled_doc()
    label = doc["phases"]["forward"]["unique_sequences"][0]["program"][0]["kernels"][0]["label"]
    label["simulated_slots"] = ["unified.attn.main", "unified.attn.combine"]
    path.write_text(json.dumps(doc))

    normalized = load_labeled_kernel_sequences(path)

    assert normalized["phases"]["forward"]["unique_sequences"][0]["program"][0]["kernels"][0][
        "label"
    ]["simulated_slots"] == ["unified.attn.main", "unified.attn.combine"]


@pytest.mark.parametrize("slots", [[], ["unified.attn", "unified.attn"]])
def test_labeled_sequences_reject_invalid_simulated_slots(tmp_path, slots):
    path = tmp_path / "kernel_sequences_labeled.json"
    doc = _labeled_doc()
    label = doc["phases"]["forward"]["unique_sequences"][0]["program"][0]["kernels"][0]["label"]
    label["simulated_slots"] = slots
    path.write_text(json.dumps(doc))

    with pytest.raises(ValueError, match="simulated_slots"):
        load_labeled_kernel_sequences(path)


def test_labeled_sequences_accept_slot_shared_by_different_operations(tmp_path):
    # A single simulated slot may be the aggregate boundary for several
    # operations (e.g. a fused vs. unfused all-reduce sharing one tp_allreduce
    # slot). The loader accepts this; the analyzer resolves the per-iteration
    # owner from the operations actually present.
    path = tmp_path / "kernel_sequences_labeled.json"
    doc = _labeled_doc()
    sequence = doc["phases"]["forward"]["unique_sequences"][0]
    second = json.loads(json.dumps(sequence["program"][0]["kernels"][0]))
    second["name"] = "second_kernel"
    second["label"]["operation"] = "second_operation"
    sequence["program"][0]["kernels"].append(second)
    sequence["expanded_kernel_count"] = 2
    path.write_text(json.dumps(doc))

    normalized = load_labeled_kernel_sequences(path)

    kernels = normalized["phases"]["forward"]["unique_sequences"][0]["program"][0]["kernels"]
    assert [kernel["label"]["operation"] for kernel in kernels] == [
        "attention",
        "second_operation",
    ]
    assert all(kernel["label"]["simulated_slots"] == ["unified.attn"] for kernel in kernels)


def test_labeled_sequences_reject_inconsistent_slots_for_one_operation(tmp_path):
    path = tmp_path / "kernel_sequences_labeled.json"
    doc = _labeled_doc()
    sequence = doc["phases"]["forward"]["unique_sequences"][0]
    second = json.loads(json.dumps(sequence["program"][0]["kernels"][0]))
    second["name"] = "second_kernel"
    second["label"]["simulated_slots"] = ["unified.attn.other"]
    sequence["program"][0]["kernels"].append(second)
    sequence["expanded_kernel_count"] = 2
    path.write_text(json.dumps(doc))

    with pytest.raises(ValueError, match="inconsistent label metadata"):
        load_labeled_kernel_sequences(path)


def test_alignment_analyzer_and_renderer_end_to_end(tmp_path):
    analyzer = REPO_ROOT / "target" / "debug" / "analyze"
    if not analyzer.is_file():
        pytest.skip("build analyzer first")

    profile = tmp_path / "profile"
    predict = tmp_path / "timing_predict"
    analysis = tmp_path / "analysis"
    sim = tmp_path / "sim"
    (predict / "raw" / "cost_manifest").mkdir(parents=True)
    (predict / "raw" / "cost_log").mkdir(parents=True)
    (sim / "raw").mkdir(parents=True)
    profile.mkdir(exist_ok=True)
    analysis.mkdir()
    (sim / "raw" / "params.json").write_text(
        json.dumps({"pools": {"main": {"groups": [{"worker": {"gpu_time_multiplier": 1.25}}]}}})
    )

    manifest = {
        "sections": [
            {
                "section": "iter",
                # Deliberately pin an archived manifest shape here: the current
                # simulator writes `kernel_config`, while Analyzer must still be
                # able to re-analyze runs written with `config` and `backends`.
                "slots": [
                    {
                        "name": "unified.qkv",
                        "kind": "single_gemm",
                        "config": "n=6144 k=4096",
                        "backends": ["torch", "torch_linear"],
                    },
                    {
                        "name": "unified.attn",
                        "kind": "flashinfer_attn_decode",
                        "config": "",
                    },
                    {
                        "name": "unified.attn.combine",
                        "kind": "elementwise",
                        "config": "",
                    },
                    {"name": "unified.lm_head", "kind": "single_gemm", "config": ""},
                ],
                "nodes": [
                    {"Sum": {"children": {"start": 1, "end": 5}}},
                    {"Leaf": 0},
                    {"Leaf": 1},
                    {"Leaf": 2},
                    {"Leaf": 3},
                ],
                "node_labels": ["unified", None, None, None, None],
            }
        ]
    }
    (predict / "raw" / "cost_manifest" / "worker_predict_0.json").write_text(json.dumps(manifest))
    pq.write_table(
        pa.table(
            {
                "pool_tag": ["predict", "predict"],
                "worker_id": pa.array([0, 0], type=pa.uint16()),
                "iter_id": pa.array([0, 1], type=pa.uint64()),
                "section": ["iter", "iter"],
                "total_time_ms": [3.8, 4.2],
                "slot_time_ms": pa.array(
                    [[2.2, 0.8, 0.3, 0.5], [2.4, 0.9, 0.3, 0.6]],
                    type=pa.list_(pa.float32()),
                ),
            }
        ),
        predict / "raw" / "cost_log" / "worker_predict_0.parquet",
    )

    parsed = {
        "schema_version": 2,
        "kernel_names": {"1": "nvjet_qkv", "2": "flashinfer_decode", "3": "nvjet_lm_head"},
        "iteration_details": [
            _measured_iteration(34, 2_000_000, 1_000_000, 500_000, start_ns=0),
            _measured_iteration(35, 2_100_000, 1_100_000, 600_000, start_ns=10_000_000),
        ],
    }
    parsed_path = profile / "parsed.json"
    parsed_path.write_text(json.dumps(parsed))
    metrics_path = profile / "metrics.jsonl"
    metrics_path.write_text(
        "\n".join(
            json.dumps(
                {
                    "schema_version": 2,
                    "input_adapter": "vllm_text",
                    "iteration_index": iteration,
                    "observed_start_monotonic_ns": start_ns,
                    "observed_end_monotonic_ns": start_ns + 3_000_000,
                    "observed_elapsed_ms": 3.0,
                    "prefill_tokens": 0,
                    "decode_requests": 1,
                    "decode_tokens_scheduled": 1,
                    "prefill_chunk_pairs": [],
                    "decode_kv_lens": [100 + offset],
                }
            )
            for offset, (iteration, start_ns) in enumerate(
                [(34, 1_000_000_000), (35, 1_010_000_000)]
            )
        )
    )
    case_map = predict / "timing_predict_case_map.json"
    case_map.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "cases": [
                    {"case_index": 0, "measured_iteration": 34, "stage": "decode"},
                    {"case_index": 1, "measured_iteration": 35, "stage": "decode"},
                ],
            }
        )
    )
    labeled = predict / "kernel_sequences_labeled.json"

    def mapped(name, category, operation, kernel_type, role, slots):
        return {
            "name": name,
            "suggested_category": category,
            "label": {
                "status": "mapped",
                "operation": operation,
                "type": kernel_type,
                "role": role,
                "simulated_slots": slots,
            },
        }

    labeled.write_text(
        json.dumps(
            _labeled_doc(
                {
                    "forward": {
                        "unique_sequences": [
                            {
                                "sequence_id": "sequence_forward",
                                "iterations": [34, 35],
                                "expanded_kernel_count": 2,
                                "program": [
                                    {
                                        "kernels": [
                                            mapped(
                                                "nvjet_qkv",
                                                "gemm_or_cutlass",
                                                "dense_gemm",
                                                "gemm",
                                                "qkv projection",
                                                ["unified.qkv"],
                                            ),
                                            mapped(
                                                "flashinfer_decode",
                                                "attention",
                                                "attention",
                                                "attention",
                                                "decode attention",
                                                ["unified.attn", "unified.attn.combine"],
                                            ),
                                        ]
                                    }
                                ],
                            }
                        ]
                    },
                    "postprocess": {
                        "unique_sequences": [
                            {
                                "sequence_id": "sequence_postprocess",
                                "iterations": [34, 35],
                                "expanded_kernel_count": 1,
                                "program": [
                                    {
                                        "kernels": [
                                            mapped(
                                                "nvjet_lm_head",
                                                "gemm_or_cutlass",
                                                "model.lm_head",
                                                "gemm",
                                                "final vocabulary projection",
                                                ["unified.lm_head"],
                                            )
                                        ]
                                    }
                                ],
                            }
                        ]
                    },
                }
            )
        )
    )

    replay = profile / "replay.jsonl"
    replay.write_text("\n".join([_replay_row("1", 1.0, 1.2), _replay_row("2", 1.0, 1.3)]))
    request_timings = profile / "request_timings.jsonl"
    request_timings.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "schema_version": 2,
                        "request_id": "vibesim_1",
                        "engine_core_ttft_ms": 30.0,
                        "engine_core_decode_ms": 180.0,
                        "num_output_tokens": 10,
                        "engine_core_tpot_ms": 20.0,
                    }
                ),
                json.dumps(
                    {
                        "schema_version": 2,
                        "request_id": "vibesim_2",
                        "engine_core_ttft_ms": 35.0,
                        "engine_core_decode_ms": 225.0,
                        "num_output_tokens": 10,
                        "engine_core_tpot_ms": 25.0,
                    }
                ),
            ]
        )
    )
    pq.write_table(
        pa.table(
            {
                "request_id": pa.array([1, 2], type=pa.uint32()),
                "completed": [True, True],
                "arrival_time_ms": [0.0, 0.0],
                "num_output_tokens": pa.array([10, 10], type=pa.uint32()),
                "ttft_ms": pa.array([40.0, 50.0], type=pa.float32()),
                "tpot_mean_ms": pa.array([18.0, 25.0], type=pa.float32()),
                "finish_decode_time_ms": pa.array([200.0, 300.0], type=pa.float32()),
            }
        ),
        sim / "raw" / "request_slo.parquet",
    )

    (profile / "profile_result.json").write_text(json.dumps({"log_dir": str(profile)}))
    # End-to-end fixture exercises all three alignment subjects in one analyzer
    # invocation, so it writes the union of both typed manifests' fields. Each
    # subject deserializes only its own type (kernel-align vs e2e-align) and
    # ignores the other's fields.
    (analysis / "alignment_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 9,
                "profile_log_dir": str(profile),
                "workload_profile_log_dir": str(profile),
                "simulation_log_dir": str(sim),
                "analysis_log_dir": str(analysis),
                "parsed_nsys": str(parsed_path),
                "metrics_jsonl": str(metrics_path),
                "replay_result": str(replay),
                "request_timings_result": str(request_timings),
                "predict_log_dir": str(predict),
                "timing_predict_case_map": str(case_map),
                "labeled_kernel_sequences": str(labeled),
                "throughput_bins": 4,
            }
        )
    )

    subprocess.run([str(analyzer), "alignment", str(analysis)], cwd=REPO_ROOT, check=True)
    subprocess.run(
        [
            str(REPO_ROOT / ".venv" / "bin" / "python"),
            str(REPO_ROOT / "analyzer" / "python"),
            "render",
            str(analysis),
        ],
        cwd=REPO_ROOT,
        check=True,
    )

    iteration_report = json.loads(
        (analysis / "reports" / "alignment_iteration_report.json").read_text()
    )
    iteration_payload = json.loads(
        (analysis / "payloads" / "alignment_iteration_series.json").read_text()
    )
    e2e_report = json.loads((analysis / "reports" / "alignment_e2e_report.json").read_text())
    assert iteration_report["mapping"]["coverage"]["measured_duration_fraction"] == 1.0
    # Schema 2 and later stream run-wide audit rows into the sibling JSONL named
    # by the report. Follow that contract instead of the deliberately empty
    # bootstrap array retained for compatibility.
    assert iteration_report["schema_version"] == 3
    assert iteration_report["kernels"] == []
    kernel_detail = iteration_report["kernel_detail"]
    assert kernel_detail["rows"] == 3
    inventory = (analysis / "reports" / kernel_detail["file"]).read_text().splitlines()
    assert len(inventory) == 3
    assert {json.loads(row)["operation"] for row in inventory} == {
        "attention",
        "dense_gemm",
        "model.lm_head",
    }
    assert iteration_report["iterations"][0]["measured_ms"] == 3.5
    # The barrier path's identities close exactly on every emitted row.
    for row in iteration_report["iterations"]:
        assert row["measured_ms"] == pytest.approx(row["critical_busy_ms"] + row["collective_ms"])
        assert row["wall_ms"] == pytest.approx(
            row["measured_ms"] + row["idle_internal_ms"] + row["idle_boundary_ms"]
        )
        assert row["critical_busy_ms"] == pytest.approx(
            row["measured_kernel_sum_ms"]
            - row["hidden_same_stream_ms"]
            - row["hidden_cross_stream_ms"]
        )
    # The iteration pass self-computes the duty-cycle multiplier from measured
    # quantities alone: Σ measured_gpu_cycle_ms / Σ measured_ms over iterations
    # that have a next-iteration cycle. Only iteration 0 has a cycle here
    # (10.0 ms), so recommended == 10.0 / 3.5. The sim params multiplier (1.25)
    # is deliberately ignored.
    recommended = 10.0 / 3.5
    assert iteration_report["meta"]["recommended_gpu_time_multiplier"] == pytest.approx(recommended)
    assert iteration_report["iterations"][0]["measured_gpu_cycle_ms"] == 10.0
    assert iteration_report["iterations"][0]["simulated_gpu_cycle_ms"] == pytest.approx(
        3.8 * recommended
    )
    assert iteration_report["iterations"][1]["measured_gpu_cycle_ms"] is None
    # Per-iteration detail lives in a byte-range-addressed shard so a client can
    # read one iteration without parsing the rest; the payload carries the index.
    # Each range is one zstd frame of the JSON line and its newline.
    detail = iteration_payload["breakdown_detail"]
    assert detail["encoding"] == "zstd-frames"
    shard = (analysis / "payloads" / detail["file"]).read_bytes()
    iteration_id = str(iteration_report["iterations"][0]["iteration_id"])
    offset, length = detail["byte_ranges"][iteration_id]
    line = pa.decompress(
        shard[offset : offset + length],
        decompressed_size=detail["decoded_lengths"][iteration_id],
        codec="zstd",
        asbytes=True,
    )
    assert line.endswith(b"\n")
    breakdown = json.loads(line)
    assert "operations" not in breakdown
    assert [kernel["name"] for kernel in breakdown["measured_kernels"]] == [
        "nvjet_qkv",
        "flashinfer_decode",
        "nvjet_lm_head",
    ]
    assert [kernel["phase"] for kernel in breakdown["measured_kernels"]] == [
        "forward",
        "forward",
        "postprocess",
    ]
    assert [kernel["calls"] for kernel in breakdown["measured_kernels"]] == [1, 1, 1]
    assert [kernel["name"] for kernel in breakdown["simulated_kernels"]] == [
        "unified.qkv",
        "unified.attn",
        "unified.attn.combine",
        "unified.lm_head",
    ]
    assert [kernel["multiplicity"] for kernel in breakdown["simulated_kernels"]] == [1, 1, 1, 1]
    assert [phase["phase"] for phase in breakdown["phase_summary"]] == [
        "forward",
        "postprocess",
    ]
    assert [item["operation"] for item in breakdown["operation_summary"]] == [
        "attention",
        "dense_gemm",
        "model.lm_head",
    ]
    attention = next(
        item for item in breakdown["operation_summary"] if item["operation"] == "attention"
    )
    assert attention["measured_ms"] == 1.0
    assert attention["simulated_ms"] == pytest.approx(1.1)
    attention_mapping = next(
        item
        for item in iteration_report["mapping"]["operations"]
        if item["operation"] == "attention"
    )
    assert attention_mapping["simulated_slots"] == [
        "unified.attn",
        "unified.attn.combine",
    ]
    # Every timeline detail row carries the reference rank's occupancy exactly
    # as the report row states it, so the wall-clock card reads it rather than
    # re-deriving it from the intervals.
    timeline_payload = json.loads((analysis / "payloads" / "alignment_timeline.json").read_text())
    timeline_report = json.loads(
        (analysis / "reports" / "alignment_timeline_report.json").read_text()
    )
    timeline_detail = timeline_payload["iteration_detail"]
    timeline_shard = (analysis / "payloads" / timeline_detail["file"]).read_bytes()
    assert timeline_report["iterations"]
    for row in timeline_report["iterations"]:
        key = str(row["iteration_id"])
        offset, length = timeline_detail["byte_ranges"][key]
        record = json.loads(
            pa.decompress(
                timeline_shard[offset : offset + length],
                decompressed_size=timeline_detail["decoded_lengths"][key],
                codec="zstd",
                asbytes=True,
            )
        )
        assert record["reference_rank"] == row["reference_rank"]
        assert record["reference_rank"]["inter_phase_ms"] >= 0
    assert e2e_report["meta"]["request_id_audit"]["shared_ids"] == 2
    assert e2e_report["latency"]["client_ttft"]["measured_ms"]["mean"] == 40.0
    assert e2e_report["latency"]["server_ttft"]["measured_ms"]["mean"] == 32.5
    assert e2e_report["latency"]["server_tpot"]["measured_ms"]["mean"] == 22.5
    assert e2e_report["throughput"]["measured_client_completion_tps"] == pytest.approx(20 / 0.3)
    assert "measured_server_gpu_span_ms" not in e2e_report["throughput"]
    assert "measured_server_gpu_span_tps" not in e2e_report["throughput"]
    e2e_payload = json.loads((analysis / "payloads" / "alignment_e2e_series.json").read_text())
    assert e2e_payload["throughput_summary"] == e2e_report["throughput"]
    assert (analysis / "plots" / "alignment_iteration_overview.png").is_file()
    assert (analysis / "plots" / "alignment_iteration_gpu_cycle_overview.png").is_file()
    assert (analysis / "plots" / "iter_34_to_35" / "iter_34_breakdown.png").is_file()
    assert (analysis / "plots" / "alignment_e2e_completion_throughput.png").is_file()
    assert (analysis / "plots" / "alignment_client_ttft_cdf_comparison.png").is_file()
    assert (analysis / "plots" / "alignment_server_ttft_cdf_comparison.png").is_file()
    assert (analysis / "plots" / "alignment_server_tpot_cdf_comparison.png").is_file()


def _measured_iteration(
    iteration: int,
    gemm_ns: int,
    attention_ns: int,
    lm_head_ns: int,
    *,
    start_ns: int,
) -> dict:
    return {
        "iteration": iteration,
        "iteration_type": "decode",
        "ranges": [
            {
                "device_id": 0,
                "phase": "forward",
                "start_ns": start_ns,
                "end_ns": start_ns + gemm_ns + attention_ns,
                "kernel_busy_union_ns": gemm_ns + attention_ns,
                "kernels": [
                    {
                        "name_id": 1,
                        "category": "gemm_or_cutlass",
                        "start_ns": start_ns,
                        "end_ns": start_ns + gemm_ns,
                    },
                    {
                        "name_id": 2,
                        "category": "attention",
                        "start_ns": start_ns + gemm_ns,
                        "end_ns": start_ns + gemm_ns + attention_ns,
                    },
                ],
            },
            {
                "device_id": 0,
                "phase": "postprocess",
                "start_ns": start_ns + gemm_ns + attention_ns,
                "end_ns": start_ns + gemm_ns + attention_ns + lm_head_ns,
                "kernels": [
                    {
                        "name_id": 3,
                        "category": "gemm_or_cutlass",
                        "start_ns": start_ns + gemm_ns + attention_ns,
                        "end_ns": start_ns + gemm_ns + attention_ns + lm_head_ns,
                    }
                ],
            },
        ],
    }


def _replay_row(request_id: str, submit: float, complete: float) -> str:
    return json.dumps(
        {
            "source": {"type": "independent_request", "data": {"id": request_id}},
            "outcome": {
                "status": "SUCCESS",
                "submit_timestamp": submit,
                "post_timestamp": submit,
                "complete_timestamp": complete,
                "output_len_actual": 10,
                "first_token_ms": 40.0,
                "total_duration_ms": (complete - submit) * 1000.0,
            },
        }
    )


def _forward_record(
    dp_rank: int, ordinal: int, iteration: int | None, *, dummy: bool = False
) -> dict:
    """A schema-5 vLLM forward record; a dummy carries no index and no work."""
    return {
        "schema_version": 5,
        "input_adapter": "vllm_text",
        "iteration_index": iteration,
        "forward_ordinal": ordinal,
        "is_dummy": dummy,
        "dp_rank": dp_rank,
        "max_forwards_in_flight": 2,
        "prefill_tokens": 0 if dummy else 8,
        "decode_requests": 0,
        "decode_tokens_scheduled": 0,
        "prefill_chunk_pairs": [] if dummy else [[0, 8]],
        "decode_kv_lens": [],
        "decode_query_lens": [],
        "decode_request_progress": [],
        "observed_start_monotonic_ns": 100 * (ordinal + 1),
        "observed_end_monotonic_ns": 100 * (ordinal + 1) + 50,
        "observed_elapsed_ms": 0.00005,
    }


def _forward_log(*records: dict) -> str:
    return "".join(
        f"(EngineCore_DP{record['dp_rank']} pid=1{record['dp_rank']}) INFO "
        f"VibeSimAlignmentIteration {json.dumps(record)}\n"
        for record in records
    )


def test_forward_ordinal_records_keep_dummies_and_their_own_rank(tmp_path):
    """Schema 5: every forward is a record; identity is (dp_rank, forward_ordinal)."""
    records = [
        _forward_record(0, 0, 11),
        _forward_record(1, 0, 3),
        _forward_record(0, 1, 12),
        _forward_record(1, 1, None, dummy=True),
    ]
    server_log = tmp_path / "server.log"
    server_log.write_text(_forward_log(*records))
    output = tmp_path / "metrics.jsonl"

    assert record_extraction.extract_metrics_jsonl(server_log, output, dp_size=2) == 4
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert rows == records


@pytest.mark.parametrize(
    ("records", "message"),
    [
        (
            [_forward_record(1, 0, 3), _forward_record(1, 0, 4)],
            "duplicate alignment forward record for dp_rank=1 forward_ordinal=0",
        ),
        (
            [{**_forward_record(1, 0, None, dummy=True), "prefill_tokens": 8}],
            "dummy forward record must carry no iteration index and no work",
        ),
        ([_forward_record(1, 0, None)], "real forward record needs an integer iteration_index"),
        ([{**_forward_record(1, 0, 3), "forward_ordinal": -1}], "forward_ordinal >= 0"),
        ([{**_forward_record(1, 0, 3), "dp_rank": 2}], "dp_rank 2 in a dp_size=2 capture"),
        (
            [{**_forward_record(1, 0, 3), "max_forwards_in_flight": 0}],
            "max_forwards_in_flight >= 1",
        ),
        (
            [_forward_record(1, 0, 3), _forward_record(1, 1, 3)],
            "duplicate alignment iteration record for dp_rank=1 iteration=3",
        ),
    ],
)
def test_forward_ordinal_records_are_validated(tmp_path, records, message):
    server_log = tmp_path / "server.log"
    server_log.write_text(_forward_log(*records))

    with pytest.raises(ValueError, match=message):
        record_extraction.extract_metrics_jsonl(server_log, tmp_path / "m.jsonl", dp_size=2)


def test_forward_ordinal_record_must_match_its_log_prefix(tmp_path):
    record = _forward_record(1, 0, 3)
    server_log = tmp_path / "server.log"
    server_log.write_text(
        f"(EngineCore_DP0 pid=10) INFO VibeSimAlignmentIteration {json.dumps(record)}\n"
    )

    with pytest.raises(ValueError, match="claims dp_rank 1 but was logged by EngineCore_DP0"):
        record_extraction.extract_metrics_jsonl(server_log, tmp_path / "m.jsonl", dp_size=2)


@pytest.mark.parametrize(
    ("records", "dp_size", "message"),
    [
        # Rank 1 never appears: its records are lost, not idle (idle records dummies).
        ([_forward_record(0, 0, 0), _forward_record(0, 1, 1)], 2, r"no forward of dp_rank\(s\) \[1\]"),
        (
            [
                _forward_record(0, 0, 0),
                _forward_record(0, 1, 1),
                _forward_record(0, 2, 2),
                _forward_record(1, 0, 0),
                _forward_record(1, 2, 1),
            ],
            2,
            r"dp_rank 1 records forwards 0..2 but not \[1\]",
        ),
        (
            [_forward_record(0, 0, 0), _forward_record(1, 5, 0)],
            2,
            "recorded forwards do not overlap",
        ),
        (
            [_forward_record(0, 0, 0), _forward_record(0, 1, None, dummy=True)],
            1,
            "dp_size=1 capture records a DP dummy forward",
        ),
    ],
)
def test_forward_ordinal_records_must_cover_every_rank(tmp_path, records, dp_size, message):
    server_log = tmp_path / "server.log"
    server_log.write_text(_forward_log(*records))

    with pytest.raises(ValueError, match=message):
        record_extraction.extract_metrics_jsonl(
            server_log, tmp_path / "m.jsonl", dp_size=dp_size
        )


def test_forward_ordinal_ranks_may_start_at_different_forwards(tmp_path):
    """Ragged ends are legal (the measurement log starts at a byte offset); the
    runs only have to be unbroken and to share forwards."""
    records = [
        _forward_record(0, 0, 0),
        _forward_record(0, 1, 1),
        _forward_record(1, 1, None, dummy=True),
        _forward_record(1, 2, 0),
        _forward_record(0, 2, None, dummy=True),
    ]
    server_log = tmp_path / "server.log"
    server_log.write_text(_forward_log(*records))

    assert record_extraction.extract_metrics_jsonl(
        server_log, tmp_path / "m.jsonl", dp_size=2
    ) == 5


def test_a_raw_report_is_converted_by_the_importer_beside_nsys(tmp_path, monkeypatch):
    # As in an engine image, whose host name and output path are neutral already.
    monkeypatch.setattr(nsys_capture, "shares_host", lambda _kind: False)
    monkeypatch.setattr(nsys_capture, "OUT", tmp_path)
    root = tmp_path / "nsight"
    for name, body in (
        ("target-linux-x64/nsys", "#!/bin/sh\n"),
        ("host-linux-x64/QdstrmImporter", '#!/bin/sh\ncp "$2" "$4"\n'),
    ):
        path = root / name
        path.parent.mkdir(parents=True)
        path.write_text(body)
        path.chmod(0o755)
    executable = nsys_capture.ResolvedNsysExecutable(root / "target-linux-x64/nsys", "1", True)
    raw = tmp_path / "case.a.qdstrm"
    raw.write_text("events")
    report = nsys_capture.import_report(executable, raw)
    assert (report.name, report.read_text()) == ("case.a.nsys-rep", "events")
    assert sorted(path.name for path in tmp_path.iterdir()) == ["case.a.nsys-rep", "nsight"]


def _unshares(*flags: str) -> bool:
    return (
        shutil.which("unshare") is not None
        and subprocess.run(["unshare", *flags, "true"], capture_output=True).returncode == 0
    )


@pytest.mark.skipif(not _unshares("-rum"), reason="this host forbids unprivileged user namespaces")
def test_on_a_host_the_importer_sees_a_neutral_path_and_host_name(tmp_path, monkeypatch):
    monkeypatch.delenv("VIBESIM_CAPTURE_RUNTIME", raising=False)
    importer = tmp_path / "nsight/host-linux-x64/QdstrmImporter"
    importer.parent.mkdir(parents=True)
    importer.write_text('#!/bin/sh\necho "$2 $(hostname) $(pwd)" > "$4"\n')
    importer.chmod(0o755)
    executable = nsys_capture.ResolvedNsysExecutable(
        tmp_path / "nsight/target-linux-x64/nsys", "1", True
    )
    raw = tmp_path / "a case.qdstrm"
    raw.write_text("events")
    report = nsys_capture.import_report(executable, raw)
    assert report.read_text() == "/mnt/a case.qdstrm capture /\n"
    assert not raw.exists()


@pytest.mark.skipif(
    not _unshares("-cpf", "--mount-proc"), reason="this host forbids unprivileged user namespaces"
)
def test_on_a_host_nsys_sees_no_process_but_its_own(monkeypatch):
    """nsys copies the environment of every process it can read into the report."""
    monkeypatch.setattr(nsys_capture, "shares_host", lambda _kind: True)
    listing = [*nsys_capture.private_processes(), "sh", "-c", "echo /proc/[0-9]*; id -u; exit 7"]
    seen = subprocess.run(listing, capture_output=True, text=True)
    processes, uid = seen.stdout.split("\n")[:2]
    assert processes.split() == ["/proc/1", "/proc/2"]
    assert (int(uid), seen.returncode) == (os.getuid(), 7)

    monkeypatch.setattr(nsys_capture, "shares_host", lambda _kind: False)
    assert nsys_capture.private_processes() == []


@pytest.mark.parametrize("unshare", ["forbidden", "missing"])
def test_a_host_without_user_namespaces_still_converts(tmp_path, monkeypatch, unshare):
    monkeypatch.setattr(nsys_capture, "shares_host", lambda _kind: True)
    monkeypatch.setattr(nsys_capture, "readable_credentials", lambda: [])
    if unshare == "missing":
        monkeypatch.setattr(nsys_capture.shutil, "which", lambda _name: None)
    else:
        refused = subprocess.CompletedProcess([], 1)
        monkeypatch.setattr(nsys_capture.subprocess, "run", lambda *_a, **_k: refused)
    raw = tmp_path / "nsys" / "a.qdstrm"
    assert nsys_capture.start_capture([raw]) == nsys_capture.private_processes() != []
    argv = nsys_capture.import_argv(Path("/importer"), raw, raw.with_suffix(".rep"))
    assert argv == ["/importer", "-i", str(raw), "-o", str(raw.with_suffix(".rep")), "-f"]
    assert json.loads((tmp_path / "nsys/a.privacy.json").read_text())["private"] == [
        "captured under this host's name",
        "converted under this machine's name and path",
    ]
    assert raw.parent.stat().st_mode & 0o777 == 0o700


@pytest.mark.parametrize("seen", [[], ["RUNPOD_API_KEY"]])
def test_a_container_report_is_private_only_if_a_credential_was_readable(
    tmp_path, monkeypatch, seen
):
    monkeypatch.setattr(nsys_capture, "shares_host", lambda _kind: False)
    monkeypatch.setattr(nsys_capture, "readable_credentials", lambda: seen)
    assert nsys_capture.start_capture([tmp_path / "a.nsys-rep"]) == []
    reasons = json.loads((tmp_path / "a.privacy.json").read_text())["private"]
    assert len(reasons) == len(seen)
    assert all("RUNPOD_API_KEY" in reason for reason in reasons)


def test_a_report_converted_under_a_path_of_its_own_is_private(tmp_path, monkeypatch):
    """A container may mount the run where the host has it."""
    monkeypatch.setattr(nsys_capture, "shares_host", lambda _kind: False)
    monkeypatch.setattr(nsys_capture, "readable_credentials", lambda: [])
    record = tmp_path / "a.privacy.json"
    nsys_capture.start_capture([tmp_path / "a.nsys-rep"], converted_in=tmp_path)
    assert json.loads(record.read_text())["private"] == ["converted under this machine's path"]
    monkeypatch.setattr(nsys_capture, "OUT", tmp_path)
    nsys_capture.start_capture([tmp_path / "a.nsys-rep"], converted_in=tmp_path)
    assert json.loads(record.read_text())["private"] == []


def test_a_proc_of_other_processes_counts_as_the_hosts(monkeypatch):
    monkeypatch.setattr(nsys_capture.os, "readlink", lambda _path: str(os.getpid() + 1))
    assert nsys_capture.shares_host("pid")


def test_a_record_is_sealed_to_the_first_finished_report(tmp_path, monkeypatch):
    monkeypatch.setattr(nsys_capture, "shares_host", lambda _kind: False)
    monkeypatch.setattr(nsys_capture, "readable_credentials", lambda: [])
    report, old = tmp_path / "a.nsys-rep", tmp_path / "old.nsys-rep"
    old.write_bytes(b"captured before there were records")
    nsys_capture.start_capture([report])
    record = tmp_path / "a.privacy.json"
    assert "report_sha256" not in json.loads(record.read_text())
    report.write_bytes(b"events")
    nsys_capture.seal_reports(tmp_path)
    sealed = record.read_text()
    assert json.loads(sealed)["report_sha256"] == hashlib.sha256(b"events").hexdigest()
    report.write_bytes(b"other events")
    nsys_capture.seal_reports(tmp_path)
    assert record.read_text() == sealed
    assert not (tmp_path / "old.privacy.json").exists()
