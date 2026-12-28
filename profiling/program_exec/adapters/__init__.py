"""Adapters: interface in ``base.py``, one file per kernel family. Importing this registers all."""

from profiling.program_exec.adapters import comm, common, dsa, kda  # noqa: F401
from profiling.program_exec.adapters.base import (
    ADAPTERS,
    Adapter,
    Launch,
    Segment,
    Value,
    find_adapter,
    register,
)

__all__ = ["ADAPTERS", "Adapter", "Launch", "Segment", "Value", "find_adapter", "register"]
