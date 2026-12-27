"""TP 组：每个 rank 一个进程，进程里共用的通信资源。只在 worker 里用；一个 rank 时不建组。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Group:
    rank: int
    world_size: int
    #: 同步和交换对象走 CPU（gloo），不发射 GPU kernel。
    cpu_group: Any
    #: MNNVL all-reduce 的 workspace，按 (hidden, dtype)；各层共用一份，和 vLLM 一样。
    workspaces: dict[tuple[int, Any], Any] = field(default_factory=dict)

    def barrier(self) -> None:
        import torch.distributed as dist

        dist.barrier(group=self.cpu_group)

    def gather(self, value: Any) -> list[Any]:
        import torch.distributed as dist

        gathered: list[Any] = [None] * self.world_size
        dist.all_gather_object(gathered, value, group=self.cpu_group)
        return gathered

    def close(self) -> None:
        for workspace in self.workspaces.values():
            workspace.destroy()
        self.workspaces.clear()


_current: Group | None = None


def start(rank: int, world_size: int) -> Group:
    """在 torch.distributed 已初始化的进程里登记本 rank。"""
    global _current
    import torch.distributed as dist

    _current = Group(rank, world_size, dist.new_group(backend="gloo"))
    return _current


def current() -> Group | None:
    return _current


def barrier() -> None:
    """让各 rank 同时开始；一个 rank 时什么都不做。"""
    if _current is not None:
        _current.barrier()
