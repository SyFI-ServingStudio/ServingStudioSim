"""Runner entry of the four official MiniMax MSA v2 kinds (``official_dspark``,
``official_target_attention``, ``official_target_moe``, ``official_verify_head``).

Their rows are measured by replaying MiniMax's full-depth eight-rank decode CUDA
graphs (DCP8 and TP7-batch) and selecting each launch by its source role, rank
and CUPTI activity. That replay campaign (graph capture, launch selection,
routing evidence) is kept on the archived ``minimax-m4`` branch under
``alignment/msa_official``; this tree reads the B300 rows it wrote. A spec this
tree has no row for cannot be measured here, so each one fails with the place
to measure it instead of a misleading single-kernel number.
"""

from __future__ import annotations

from profiling.runners.metrics import RunnerResult

REPLAY_HOME = (
    "the official MSA v2 graph replay (archived minimax-m4 branch, alignment/msa_official)"
)


def profile_batch(specs: list[dict]) -> list[RunnerResult]:
    """One failed result per spec: these rows come only from the graph replay."""
    return [
        RunnerResult(
            metrics=None,
            error=f"{spec.get('backend', 'minimax_msa_v2_sm103')} rows come from {REPLAY_HOME}",
        )
        for spec in specs
    ]
