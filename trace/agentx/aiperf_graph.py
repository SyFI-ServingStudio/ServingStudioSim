"""Stage 1 of the AgentX -> ServingStudio Sim conversion: AIPerf's own replay graph, without prompts.

Runs under the agentx-harness venv (it imports `aiperf`), NOT under this repo's uv env:

    <agentx-venv>/bin/python -I trace/agentx/aiperf_graph.py <traces.jsonl> <graph.json.gz>

`<traces.jsonl>` is the HF dataset file of `semianalysisai/cc-traces-weka-062126-256k` (the corpus
`--public-dataset semianalysis_cc_traces_weka_062126_256k` downloads). Every trace row is validated as a `WekaTrace`
and handed to AIPerf's `WekaTraceLoader.convert_to_conversations`, so the conversation split (root, subagent chains,
flattened-agent chains), the SPAWN branches and SPAWN_JOIN gates, the end-to-start inter-turn delays, the recorded
turn timestamps and the cross-stream replay barriers are AIPerf's, not re-derived here. Only the prompt synthesis is
stubbed out (`ConversationReconstructor` -> a no-op): it turns hash blocks into token text, which a simulator does not
need and which would cost hours. Each turn keeps the source request's identity (`source_trace_id`,
`source_outer_idx`, `source_inner_idx`), so stage 2 (`agentx_to_sessions.py`) reads the hash ids from the same file.

Output: gzip JSON {"aiperf_version", "source", "source_sha256", "roots": [root ids in dataset (= sampler) order],
"conversations": [{session_id, is_root, parent, scope, branches: [{branch_id, children, is_background,
start_ms}], turns: [{t_ms, delay_ms, api_ms, kind, outer, inner, max_tokens, branch_ids, joins: [branch_id],
preds: [[conversation_id, turn_index]], hit_blocks, total_blocks}]}]}.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import sys
from importlib.metadata import version
from pathlib import Path


def main(src: Path, dst: Path) -> None:
    from aiperf.common.enums import PrerequisiteKind
    from aiperf.dataset.loader import weka_synth_buf
    from aiperf.dataset.loader import weka_trace as wt
    from aiperf.dataset.loader._delay_cap import DelayCapTracker
    from aiperf.dataset.loader.weka_trace_models import WekaTrace

    class _Delta:
        delta_messages = [{"role": "user", "content": ""}]
        reset_context = False

    class _NoSynthesis:
        """Stands in for ConversationReconstructor: no tokens, same call surface."""

        def __init__(self, **_kw):
            pass

        def init_turn_0(self, **_kw):
            pass

        def advance_turn(self, **_kw):
            pass

        def turn_delta(self):
            return _Delta()

    weka_synth_buf.ConversationReconstructor = _NoSynthesis

    class _PromptGen:
        """The only prompt-generator state convert_to_conversations touches with synthesis stubbed."""

        class _Rng:
            def set_trace_id(self, _tid):
                pass

        def __init__(self):
            self._cache: dict = {}
            self._bpe_stable_terminator_tokens = None
            self._hash_id_corpus_rng = self._Rng()

    # The loader's __init__ reads a full BenchmarkRun; set the attributes it would resolve for the agentx scenario
    # instead: HF delegation mode (no file path), no ISL/OSL/context caps (the corpus is pre-capped at 256k; the
    # scenario forbids input truncation), recorded delays (forbid_ignore_trace_delays), no inter-turn delay cap
    # (forbid_inter_turn_delay_cap), the plugin's default_block_size 64.
    loader = wt.WekaTraceLoader.__new__(wt.WekaTraceLoader)
    loader._path = None
    loader.prompt_generator = _PromptGen()
    loader._configured_model_names = []
    loader._max_isl = loader._max_osl = loader._max_context_length = None
    loader._ignore_trace_delays = False
    loader._use_think_time_only = False
    loader._inter_turn_delay_cap_seconds = None
    loader._user_block_size_override = 64
    loader._block_size = 64
    loader._fixed_schedule_start_offset = loader._fixed_schedule_end_offset = None
    loader._delay_cap_tracker = DelayCapTracker(cap_seconds=None)
    loader._tool_shaped_messages = False
    # Keep the in-process serial path: the parallel pool path is byte-identical by AIPerf's contract and
    # needs a real prompt generator in each worker.
    wt.Environment.DATASET.WEKA_PARALLEL_THRESHOLD = 10**9

    data: dict[str, list[WekaTrace]] = {}
    roots: list[str] = []
    with open(src, "rb") as f:
        for line in f:
            if line.strip():
                trace = WekaTrace.model_validate_json(line)
                data[trace.id] = [trace]
                roots.append(trace.id)
    convs = loader.convert_to_conversations(data)

    def turn(t):
        return {
            "t_ms": t.timestamp,
            "delay_ms": t.delay,
            "api_ms": t.api_time_ms,
            "kind": t.source_kind,
            "outer": t.source_outer_idx,
            "inner": t.source_inner_idx,
            "max_tokens": t.max_tokens,
            "branch_ids": list(t.branch_ids),
            "joins": [p.branch_id for p in t.prerequisites if p.kind == PrerequisiteKind.SPAWN_JOIN],
            "preds": [[r.conversation_id, r.turn_index] for r in (t.replay_predecessors or [])],
            "hit_blocks": t.theoretical_prefix_cache_hit_blocks,
            "total_blocks": t.theoretical_prefix_cache_total_blocks,
        }

    out = {
        "aiperf_version": version("aiperf") if _has("aiperf") else None,
        "agentx_harness_version": version("agentx-harness"),
        "source": str(src),
        "source_sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
        "roots": roots,
        "conversations": [
            {
                "session_id": c.session_id,
                "is_root": c.is_root,
                "parent": c.parent_conversation_id,
                "scope": c.replay_scope_id,
                "branches": [
                    {
                        "branch_id": b.branch_id,
                        "children": list(b.child_conversation_ids),
                        "mode": str(b.mode),
                        "is_background": b.is_background,
                        "start_ms": b.start_timestamp_ms,
                    }
                    for b in c.branches
                ],
                "turns": [turn(t) for t in c.turns],
            }
            for c in convs
        ],
    }
    dst.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(dst, "wt") as f:
        json.dump(out, f, separators=(",", ":"))
    n_turns = sum(len(c["turns"]) for c in out["conversations"])
    print(json.dumps({"roots": len(roots), "conversations": len(convs), "turns": n_turns, "out": str(dst)}))


def _has(dist: str) -> bool:
    from importlib.metadata import PackageNotFoundError

    try:
        version(dist)
        return True
    except PackageNotFoundError:
        return False


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(Path(sys.argv[1]), Path(sys.argv[2]))
