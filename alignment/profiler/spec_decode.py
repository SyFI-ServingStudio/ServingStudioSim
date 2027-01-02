"""Normalize an engine's acceptance evidence over one replay.

It is either the engine's cumulative counters or its step records.
"""

from __future__ import annotations

import json
from pathlib import Path


def replay_delta(before: dict, after: dict) -> dict:
    def delta(name: str, left: int, right: int) -> int:
        if any(type(value) is not int or value < 0 for value in (left, right)):
            raise ValueError(f"spec-decode {name} must contain nonnegative integer counters")
        if right < left:
            raise ValueError(f"spec-decode {name} decreased across replay")
        return right - left

    counts = {
        name: delta(name, before[name], after[name])
        for name in ("num_drafts", "num_draft_tokens", "num_accepted_tokens")
    }
    left_positions = before["accepted_per_position"]
    right_positions = after["accepted_per_position"]
    # No position before the first draft (vLLM's Rust frontend): each has counted zero.
    if not left_positions and before["num_drafts"] == 0:
        left_positions = dict.fromkeys(right_positions, 0)
    if left_positions.keys() != right_positions.keys():
        raise ValueError("spec-decode position population changed across replay")
    positions = {
        position: delta(f"position {position}", left_positions[position], count)
        for position, count in right_positions.items()
    }
    if sorted(map(int, positions)) != list(range(len(positions))):
        raise ValueError("spec-decode positions must be contiguous starting at zero")
    drafts = counts["num_drafts"]
    draft_tokens = counts["num_draft_tokens"]
    accepted = counts["num_accepted_tokens"]
    prefix = [drafts, *(positions[str(pos)] for pos in range(len(positions)))]
    if accepted > draft_tokens or any(a < b for a, b in zip(prefix, prefix[1:])):
        raise ValueError("spec-decode accepted counters exceed their draft prefix")
    if sum(positions.values()) != accepted:
        raise ValueError("spec-decode position counters do not sum to accepted tokens")
    return {
        **_summary("replay_prometheus_delta", drafts, draft_tokens, accepted, positions),
        "before": before,
        "after": after,
    }


def from_progress(metrics_jsonl: Path) -> dict | None:
    """The same counts from the replay's `decode_request_progress` rows, None if the engine records none.

    One verify of one request is one draft. A request that had finished before
    the step was processed is left out: the engine discards that verify's
    output and counts none of it.
    """
    recorded = False
    drafts = draft_tokens = accepted = 0
    width = 0
    reached: dict[int, int] = {}
    with Path(metrics_jsonl).open() as rows:
        for line in rows:
            record = json.loads(line)
            recorded |= "decode_request_progress" in record
            for step in record.get("decode_request_progress") or []:
                if step.get("request_finished_before") or not step["drafted_tokens"]:
                    continue
                count = step["accepted_draft_tokens"]
                drafts += 1
                draft_tokens += step["drafted_tokens"]
                accepted += count
                width = max(width, step["drafted_tokens"])
                reached[count] = reached.get(count, 0) + 1
    if not recorded:
        return None
    if not drafts:
        raise ValueError(f"{metrics_jsonl} has no verify step of a running request")
    positions = {
        str(position): sum(n for count, n in reached.items() if count > position)
        for position in range(width)
    }
    return _summary("decode_request_progress", drafts, draft_tokens, accepted, positions)


def _summary(
    scope: str, drafts: int, draft_tokens: int, accepted: int, positions: dict[str, int]
) -> dict:
    return {
        "schema_version": 1,
        "counter_scope": scope,
        "num_drafts": drafts,
        "draft_tokens": draft_tokens,
        "accepted_tokens": accepted,
        "accepted_tokens_per_position": positions,
        "acceptance_rate": accepted / draft_tokens if draft_tokens else None,
        "acceptance_rate_percent": 100 * accepted / draft_tokens if draft_tokens else None,
        "mean_acceptance_length": 1 + accepted / drafts if drafts else None,
        "per_position_acceptance_rates": {
            position: count / drafts if drafts else None for position, count in positions.items()
        },
    }
