"""Rows a runner prepares or checks at a time.

A launch of a million rows fits on the device, but its fp32 inputs or fp32
reference often do not. Runners go through those in slices of rows; the timed
launch is always the whole one.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any

ROWS = 65536


def row_slices(num_rows: int, rows: int = ROWS) -> Iterator[slice]:
    """Consecutive slices that cover ``num_rows`` rows."""
    for start in range(0, num_rows, rows):
        yield slice(start, min(start + rows, num_rows))


def relative_frobenius_error(actual: Any, reference: Callable[[slice], Any]) -> float:
    """||actual - reference|| over ||reference||; ``reference`` gives the rows of a slice."""
    difference = norm = 0.0
    for rows in row_slices(actual.shape[0]):
        expected = reference(rows).double()
        difference += (actual[rows].double() - expected).square().sum().item()
        norm += expected.square().sum().item()
    return (difference / max(norm, 1e-60)) ** 0.5
