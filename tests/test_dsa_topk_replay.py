"""The ring of tools/dsa-topk-capture/replay.py against a slot-by-slot version of its rule."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "dsa-topk-capture"))
from replay import Ring  # noqa: E402


def _reference(slots: int, steps: list[np.ndarray]) -> list[int]:
    """The rule of cluster.cu: walk from the hand, skip slots this step selected, take the rest."""
    row_in: list[int | None] = [None] * slots
    hand, misses = 0, []
    for selected in steps:
        wanted = set(selected.tolist())
        missing = [row for row in selected.tolist() if row not in row_in]
        for row in missing:
            while row_in[hand] in wanted:
                hand = (hand + 1) % slots
            row_in[hand] = row
            hand = (hand + 1) % slots
        misses.append(len(missing))
    return misses


def test_the_ring_replays_the_kernels_rule():
    generator = np.random.default_rng(0)
    # Half of each step's rows come from a hot set, so hits pin slots in the hand's way.
    steps = [
        np.unique(np.concatenate([generator.integers(0, 60, 40), generator.integers(0, 2000, 40)]))
        for _ in range(300)
    ]
    ring = Ring(600, 2000)
    assert [ring.access(step, index) for index, step in enumerate(steps)] == _reference(600, steps)


def test_a_hit_does_not_protect_a_row():
    # LRU would keep row 0, which every step selects before it would leave.
    ring = Ring(4, 10)
    assert ring.access(np.array([0, 1]), 0) == 2
    assert ring.access(np.array([0, 2, 3]), 1) == 2
    assert ring.access(np.array([4]), 2) == 1  # replaces row 0, the oldest
    assert ring.access(np.array([0]), 3) == 1


def test_a_preloaded_ring_replaces_the_oldest_row_first():
    ring = Ring(4, 10)
    ring.preload(np.arange(6))  # holds 2..5
    assert ring.access(np.array([6]), 0) == 1
    assert ring.access(np.array([3, 4, 5]), 1) == 0
    assert ring.access(np.array([2]), 2) == 1
