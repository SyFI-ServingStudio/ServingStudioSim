"""The context lengths of a decode batch whose requests differ in length.

A ragged ``context_mode`` holds ``{power,exp,one_long}_fill<NN>``: the longest
request has ``context_len`` keys and the others are sized so that the batch
holds about NN percent of ``batch_size * context_len``.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable

RAGGED_SHAPE = r"(power|exp|one_long)_fill([1-9][0-9]?)"
_SHAPE = re.compile(RAGGED_SHAPE)


def _solve(fill_of: Callable[[float], float], target: float) -> float:
    """The x in [0, 1000] with fill_of(x) == target, for a decreasing fill_of."""
    low, high = 0.0, 1000.0
    for _ in range(200):
        mid = 0.5 * (low + high)
        if fill_of(mid) > target:
            low = mid
        else:
            high = mid
    return 0.5 * (low + high)


def ragged_context_lens(
    batch_size: int, context_len: int, shape: str, *, least: int = 1
) -> tuple[int, ...]:
    """Each request's key count, none below ``least``.

    - ``power``: request b holds ``context_len * ((b + 1) / batch_size) ** p``,
      the longest last (fill 50 is a linear ramp);
    - ``exp``: request b holds ``context_len * exp(-lam * b / (batch_size - 1))``,
      the longest first;
    - ``one_long``: the first request holds ``context_len``, the others are equal.

    ``p`` and ``lam`` are solved for the fill before rounding.
    """
    match = _SHAPE.fullmatch(shape)
    if match is None:
        raise ValueError(f"unknown ragged context shape {shape!r}")
    if batch_size == 1:
        return (context_len,)
    family, fill = match.group(1), int(match.group(2)) / 100.0
    if family == "one_long":
        rest = max(0.0, (fill * batch_size - 1.0) / (batch_size - 1))
        shares = [1.0] + [rest] * (batch_size - 1)
    else:

        def shares_at(x: float) -> list[float]:
            if family == "power":
                return [((b + 1) / batch_size) ** x for b in range(batch_size)]
            return [math.exp(-x * b / (batch_size - 1)) for b in range(batch_size)]

        shares = shares_at(_solve(lambda x: sum(shares_at(x)) / batch_size, fill))
    return tuple(min(context_len, max(least, round(context_len * share))) for share in shares)
