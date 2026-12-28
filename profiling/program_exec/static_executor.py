"""Execute a program at the static addresses that ``launcher/memory_layout.py`` laid out. Worker
only (torch and CUDA).

Each of the three regions (long-lived, fixed, pool) is one torch buffer, and every tensor is a view
at an offset in it. Engine functions that accept ``out=`` write in place (``output_buffer`` /
``output_address`` in the adapters); for the others the output is copied to its static address and
dropped. Later calls read only from static addresses.
"""

from __future__ import annotations

import importlib.util
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import torch

from profiling.program_exec.adapters.base import Addresses, Value, use_addresses
from profiling.program_exec.executor import Executor
from profiling.program_exec.ir import Call, ProgramError


def _memory_layout() -> Any:
    """Loaded by file path: importing ``launcher`` needs packages that the engine image lacks."""
    import sys

    path = Path(__file__).resolve().parents[2] / "launcher/memory_layout.py"
    spec = importlib.util.spec_from_file_location("static_memory_layout", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


memory_layout = _memory_layout()

#: The engine's block table: a declared workspace, held here as companion data of the pool cache.
BLOCK_TABLE = "block_table"

#: Tests set it to "cpu".
DEVICE = "cuda"


def synchronize() -> None:
    if DEVICE == "cuda":
        torch.cuda.synchronize()


def item_bytes(tensor: Any) -> int:
    return tensor.element_size()


def span_elements(shape: Any, stride: Any) -> int:
    """Elements spanned from the first to the last one."""
    if 0 in tuple(shape):
        return 0
    return 1 + sum((size - 1) * step for size, step in zip(shape, stride, strict=True))


def packed_stride(shape: Any, stride: Any) -> tuple[int, ...]:
    """The stride at a static address: unchanged when the tensor has no gaps, otherwise (a part of
    another output) row-major contiguous."""
    if span_elements(shape, stride) == math.prod(shape):
        return tuple(stride)
    packed = [1] * len(shape)
    for axis in reversed(range(len(shape) - 1)):
        packed[axis] = packed[axis + 1] * max(1, shape[axis + 1])
    return tuple(packed)


def raw_bytes(tensor: Any) -> Any:
    """The bytes of a tensor without gaps, in address order."""
    flat = tensor.as_strided((span_elements(tensor.shape, tensor.stride()),), (1,))
    return flat.view(torch.uint8)


def tensors_of(value: Value) -> list[tuple[str, Any]]:
    """All tensors of a value: (name, tensor)."""
    if value.pieces is not None:
        parts = [(f"piece{index}", piece) for index, piece in enumerate(value.pieces)]
    else:
        parts = [("", value.tensor)]
    return parts + [(name, t) for name, t in value.aux.items() if isinstance(t, torch.Tensor)]


def fill_free_blocks(pattern: int) -> int:
    """Fill every free block of torch's caching allocator with ``pattern``, so bytes that an engine
    function leaves unwritten in its own new output show up."""
    if DEVICE != "cuda":
        return 0
    torch.cuda.synchronize()
    device = torch.device("cuda", torch.cuda.current_device())
    filled = 0
    for segment in torch.cuda.memory_snapshot():
        address = segment["address"]
        for block in segment["blocks"]:
            if block["state"] == "inactive":
                start = block.get("address", address)
                # A tensor over the block that does not own it, as torch's own CUDA graphs do.
                storage = torch._C._construct_storage_from_data_pointer(
                    start, device, block["size"]
                )
                torch.empty(0, dtype=torch.uint8, device=device).set_(storage).fill_(pattern)
                filled += block["size"]
            address += block["size"]
    torch.cuda.synchronize()
    return filled


# ───── Listing and layout ─────


@dataclass
class Listing:
    """The listing of ``unison-export --listing``; its tensor ids are the IR's."""

    run: Mapping[str, Any]
    #: Call index in the IR → position in the listing.
    positions: Mapping[int, int]
    #: Storage id → name in the listing.
    names: Mapping[int, str]
    #: Storage id → name of its attached buffer (FP8 scale).
    attached: Mapping[int, str]

    @classmethod
    def of(cls, run: Mapping[str, Any], document: Mapping[str, Any]) -> Listing:
        calls = document["calls"]
        if [entry["name"] for entry in calls] != [entry["name"] for entry in run["calls"]]:
            raise ProgramError("the listing and the IR are not the same program")
        storages = memory_layout.named_storages(run)
        names = {entry["id"]: entry["storage"] for entry in storages if entry["id"] is not None}
        attached: dict[int, str] = {}
        for entry in storages:
            if entry["attached_to"] is None:
                continue
            if entry["attached_to"] in attached:
                raise ProgramError(f"{entry['storage']}: only one attached buffer per tensor")
            attached[entry["attached_to"]] = entry["storage"]
        positions = {entry["index"]: position for position, entry in enumerate(calls)}
        return cls(run, positions, names, attached)

    def workspaces(self, call: Call) -> dict[str, str]:
        """Workspaces this call declares: name → its buffer in the layout."""
        position = self.positions[call.index]
        return {
            workspace["name"]: workspace["share_key"]
            or f"#{position} {kernel['slot']} {workspace['name']}"
            for kernel in self.run["calls"][position]["kernels"]
            if kernel["launches"]
            for workspace in kernel["workspaces"] or ()
        }

    def declared_bytes(self, call: Call) -> dict[str, int | None] | None:
        """Bytes of each declared workspace; None when a kernel declares nothing."""
        kernels = self.run["calls"][self.positions[call.index]]["kernels"]
        kernels = [kernel for kernel in kernels if kernel["launches"]]
        if any(kernel["workspaces"] is None for kernel in kernels):
            return None
        return {w["name"]: w["bytes"] for kernel in kernels for w in kernel["workspaces"]}


def measured_sizes(
    executor: Executor, listing: Listing, values: Mapping[int, Value]
) -> tuple[dict[str, int], list[dict[str, Any]], list[dict[str, Any]]]:
    """Tensors larger than listed, or listed without a size: (name → actual bytes, a note per
    difference, companion data that the listing lacks).

    ``values`` holds every storage's value after one run with normal allocation.
    """
    declared = {
        entry["storage"]: entry["bytes"] for entry in memory_layout.named_storages(listing.run)
    }
    sizes: dict[str, int] = {}
    notes: list[dict[str, Any]] = []
    unlisted: list[dict[str, Any]] = []

    def note(name: str, tensors: list[Any]) -> None:
        # Tensors that make up one storage are placed end to end.
        actual = sum(tensor.numel() * item_bytes(tensor) for tensor in tensors)
        listed = declared[name]
        if listed is None or actual > listed:
            sizes[name] = actual
        if actual != listed:
            dtypes = sorted({str(tensor.dtype) for tensor in tensors})
            shapes = [list(tensor.shape) for tensor in tensors]
            notes.append(
                {
                    "name": name, "listed": listed, "actual": actual,
                    "dtype": dtypes, "shape": shapes,
                }
            )  # fmt: skip

    for storage, value in values.items():
        name = listing.names.get(storage)
        if name is None:
            continue  # no kernel touches it in this batch
        note(name, list(value.pieces or (value.tensor,)))
        for part, tensor in tensors_of(value):
            if part not in value.aux:
                continue
            if part == "scale" and storage in listing.attached:
                note(listing.attached[storage], [tensor])
            elif part != "page_table":
                size = tensor.numel() * item_bytes(tensor)
                unlisted.append({"name": f"{name} {part}", "bytes": size})
    return sizes, notes, unlisted


# ───── Execution ─────


@dataclass
class StaticMemory(Addresses):
    """The buffers of the three regions, and where the current call's outputs and workspaces are."""

    executor: Executor
    listing: Listing
    layout: Any
    regions: dict[str, Any] = field(default_factory=dict)
    call: Call | None = None
    #: A declared workspace that the engine function does not accept from outside never shows here.
    given_workspaces: set[tuple[str, str]] = field(default_factory=set)

    @classmethod
    def allocate(cls, executor: Executor, listing: Listing, layout: Any) -> StaticMemory:
        memory = cls(executor, listing, layout)
        for region in memory_layout.REGIONS:
            size = max(memory_layout.ALIGNMENT, layout.peak(region))
            memory.regions[region] = torch.empty(size, dtype=torch.uint8, device=DEVICE)
            aligned = memory.regions[region].data_ptr() % memory_layout.ALIGNMENT == 0
            if DEVICE == "cuda" and not aligned:
                raise ProgramError("the buffer from torch is not aligned")
        return memory

    @property
    def buffers(self) -> dict[str, Any]:
        return {buffer.name: buffer for buffer in self.layout.buffers}

    def buffer(self, name: str) -> Any:
        if (buffer := self.buffers.get(name)) is None:
            raise ProgramError(f"{name} has no static address")
        start = self.layout.offsets[name]
        return self.regions[buffer.region][start : start + buffer.bytes]

    def view(self, name: str, shape: Any, stride: Any, dtype: Any, offset: int = 0) -> Any:
        """A tensor that starts at byte ``offset`` of the buffer ``name``."""
        size = span_elements(shape, stride) * torch.empty(0, dtype=dtype).element_size()
        buffer = self.buffer(name)
        if offset + size > buffer.numel():
            raise ProgramError(
                f"{name} has {buffer.numel()} bytes, too small for {tuple(shape)} {dtype}"
            )
        return buffer[offset : offset + size].view(dtype).as_strided(tuple(shape), tuple(stride))

    def _name(self, storage: int, part: str) -> str:
        return self.listing.attached[storage] if part else self.listing.names[storage]

    def output(self, operand: str, shape: Any, stride: Any, dtype: Any, part: str) -> Any:
        storage = self.executor.program.storage_of(dict(self.call.writes)[operand])
        return self.view(self._name(storage, part), shape, packed_stride(shape, stride), dtype)

    def workspace(self, name: str) -> Any | None:
        buffer = self.listing.workspaces(self.call).get(name)
        if buffer is None:
            return None
        self.given_workspaces.add((self.call.label, name))
        given = self.buffer(buffer)
        # Other calls use the pool too; clear it first when the kernel declares zeros on entry.
        return given.zero_() if self.buffers[buffer].zero_on_entry else given

    def place(self, storage: int, value: Value) -> tuple[Value, list[str]]:
        """Move a value to its static address: (value there, parts copied). No copy if in place."""
        copied: list[str] = []

        def put(name: str, tensor: Any, part: str, offset: int = 0) -> Any:
            stride = packed_stride(tensor.shape, tensor.stride())
            target = self.view(name, tensor.shape, stride, tensor.dtype, offset)
            if target.data_ptr() != tensor.data_ptr():
                target.copy_(tensor)
                copied.append(part or "output")
            elif target.stride() != tensor.stride():
                raise ProgramError(f"{name}: written in place, but the stride differs")
            if isinstance(
                tensor, torch.nn.Parameter
            ):  # inductor compiles a different kernel for a Parameter
                target = torch.nn.Parameter(target, requires_grad=False)
            return target

        name = self.listing.names[storage]
        pieces, offset = [], 0
        for index, piece in enumerate(value.pieces or (value.tensor,)):
            pieces.append(put(name, piece, f"piece{index}" if value.pieces else "", offset))
            offset += piece.numel() * item_bytes(piece)
        aux = dict(value.aux)
        if isinstance(aux.get("scale"), torch.Tensor) and storage in self.listing.attached:
            aux["scale"] = put(self.listing.attached[storage], aux["scale"], "scale")
        if "page_table" in aux and BLOCK_TABLE in self.buffers:
            aux["page_table"] = put(BLOCK_TABLE, aux["page_table"], "page_table")
        checked = None
        if value.checked is not None:  # a view of the same buffer: keep its offset in the tensor
            start = value.checked.data_ptr() - value.tensor.data_ptr()
            checked = self.view(
                name, value.checked.shape, value.checked.stride(), value.checked.dtype, start
            )
        placed = replace(
            value,
            tensor=pieces[0],
            pieces=tuple(pieces) if value.pieces is not None else None,
            aux=aux,
            checked=checked,
        )
        return placed, copied


#: ``observe(call, outputs)``: sees a call's outputs after it ran, as (operand, storage id, value).
Observe = Callable[[Call, list[tuple[str, int, Value]]], None]
#: ``segment_for(call)``: wraps every launch of the call, to measure memory.
SegmentFor = Callable[[Call], Callable[[str, Callable[[], Any]], Any]]


def _plain_segments(_call: Call) -> Callable[[str, Callable[[], Any]], Any]:
    return lambda _label, launch: launch()


def outputs_of(executor: Executor, call: Call, outputs: Mapping[str, Value]) -> list:
    """Storages of an adapter's results: written operands, and read operands written in place."""
    program = executor.program
    written = {operand: program.storage_of(tensor) for operand, tensor in call.writes}
    found = []
    for operand, storage in written.items():
        if operand not in outputs:
            raise ProgramError(f"{call.label}.{operand} has no output (a placeholder?)")
        found.append((operand, storage, outputs[operand]))
    for operand, tensor in call.reads:
        if operand in outputs and operand not in written:
            found.append((operand, program.storage_of(tensor), outputs[operand]))
    return found


def snapshot(value: Value) -> Value:
    """Copy every tensor, companion data included; layouts are kept."""

    def copy(tensor: Any) -> Any:
        stride = packed_stride(tensor.shape, tensor.stride())
        made = torch.empty_strided(tuple(tensor.shape), stride, dtype=tensor.dtype, device=DEVICE)
        return made.copy_(tensor)

    return replace(
        value,
        tensor=copy(value.tensor),
        pieces=None if value.pieces is None else tuple(copy(piece) for piece in value.pieces),
        aux={k: copy(v) if isinstance(v, torch.Tensor) else v for k, v in value.aux.items()},
        checked=None,
    )


def run_plain(
    executor: Executor,
    initial_state: Mapping[int, Value],
    *,
    pattern: int,
    observe: Observe,
    segment_for: SegmentFor = _plain_segments,
) -> dict[int, Value]:
    """Run once with normal allocation from the same request state. All outputs are kept to the end;
    free memory is filled with ``pattern`` before each launch."""
    use_addresses(None)
    for storage, value in initial_state.items():
        executor.resident[storage].tensor.copy_(value.tensor)
    values = {**executor.resident, **executor.ports}
    for call, launch in executor.launches:
        if call.is_placeholder:
            continue
        fill_free_blocks(pattern)
        inputs = {operand: executor._read(values, tensor) for operand, tensor in call.reads}
        outputs = launch.run(inputs, segment_for(call))
        found = outputs_of(executor, call, outputs)
        observe(call, found)
        values.update({storage: value for _, storage, value in found})
    synchronize()
    return values


@dataclass
class StaticRun:
    values: dict[int, Value]
    #: Call → outputs that were copied into place; the others were written there directly.
    copied: dict[str, list[str]]


def run_static(
    executor: Executor,
    memory: StaticMemory,
    resident: Mapping[int, Value],
    initial_state: Mapping[int, Value],
    *,
    pattern: int,
    observe: Observe,
    segment_for: SegmentFor = _plain_segments,
    poison_dead: bool = False,
) -> StaticRun:
    """Run once at static addresses. Fills the fixed region and the pool with ``pattern``, then
    places the request state and input ports.

    ``resident``: parameters and state placed by :meth:`StaticMemory.place`. ``poison_dead`` refills
    each pool buffer after its last use in the layout, which exposes a lifetime that is too short.
    """
    for region in (memory_layout.FIXED, memory_layout.POOL):
        memory.regions[region].fill_(pattern)
    for storage, value in initial_state.items():
        resident[storage].tensor.copy_(value.tensor)
    values = dict(resident)
    for storage, value in executor.ports.items():
        if storage in memory.listing.names:
            values[storage], _ = memory.place(storage, value)
    dying: dict[int, list[str]] = {}
    for buffer in memory.layout.in_region(memory_layout.POOL):
        dying.setdefault(buffer.last, []).append(buffer.name)
    copied: dict[str, list[str]] = {}
    done = -1
    use_addresses(memory)
    try:
        for call, launch in executor.launches:
            if call.is_placeholder:
                continue
            position = memory.listing.positions[call.index]
            if poison_dead:
                for passed in range(done + 1, position):
                    for name in dying.get(passed, ()):
                        memory.buffer(name).fill_(pattern)
                done = position - 1
            memory.call = call
            inputs = {operand: executor._read(values, tensor) for operand, tensor in call.reads}
            outputs = launch.run(inputs, segment_for(call))
            found = []
            for operand, storage, value in outputs_of(executor, call, outputs):
                placed, parts = memory.place(storage, value)
                if parts:
                    copied.setdefault(call.label, []).extend(f"{operand}:{p}" for p in parts)
                found.append((operand, storage, placed))
                values[storage] = placed
            del inputs, outputs
            observe(call, found)
    finally:
        use_addresses(None)
        memory.call = None
    synchronize()
    return StaticRun(values, copied)
