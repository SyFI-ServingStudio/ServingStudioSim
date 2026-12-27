"""适配器：接口在 ``base.py``，按 kernel 家族分文件。import 本包就注册全部。"""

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
