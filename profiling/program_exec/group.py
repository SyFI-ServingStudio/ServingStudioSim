"""TP group: one process per rank, and its shared resources. Worker only; none for one rank."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Group:
    rank: int
    world_size: int
    #: Barriers and object exchange go through the CPU (gloo) and launch no GPU kernel.
    cpu_group: Any
    #: MNNVL all-reduce workspaces by (hidden, dtype); all layers share one, as in vLLM.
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
    """Register this rank, in a process where torch.distributed is initialized."""
    global _current
    import torch.distributed as dist

    _current = Group(rank, world_size, dist.new_group(backend="gloo"))
    return _current


def current() -> Group | None:
    return _current


def barrier() -> None:
    """Start all ranks together; does nothing with one rank."""
    if _current is not None:
        _current.barrier()
