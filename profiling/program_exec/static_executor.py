"""按 ``launcher/memory_layout.py`` 排好的静态地址执行一个程序。只在 worker 里 import（要 torch
和 CUDA）。

三个区（长期、固定、池）各一块 torch 缓冲，程序的每个张量是其中按偏移切的视图。引擎函数接受
``out=`` 的直接写到位
（适配器里的 ``output_buffer`` / ``output_address``）；不接受的跑完拷到静态地址，丢掉原输出。
后面的调用只从静态地址读。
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
    """按文件载入：``launcher`` 包的 __init__ 要引擎镜像里没有的依赖。"""
    import sys

    path = Path(__file__).resolve().parents[2] / "launcher/memory_layout.py"
    spec = importlib.util.spec_from_file_location("static_memory_layout", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


memory_layout = _memory_layout()

#: 引擎的 block table：声明成 workspace，执行器里是池 cache 的伴随数据。
BLOCK_TABLE = "block_table"

#: 测试里换成 "cpu"。
DEVICE = "cuda"


def synchronize() -> None:
    if DEVICE == "cuda":
        torch.cuda.synchronize()


def item_bytes(tensor: Any) -> int:
    return tensor.element_size()


def span_elements(shape: Any, stride: Any) -> int:
    """第一个到最后一个元素跨多少个元素。"""
    if 0 in tuple(shape):
        return 0
    return 1 + sum((size - 1) * step for size, step in zip(shape, stride, strict=True))


def packed_stride(shape: Any, stride: Any) -> tuple[int, ...]:
    """放到静态地址时用的 stride：原来就没有空隙的保持原样，有空隙的（别人输出里的一段）
    改成按行连续。"""
    if span_elements(shape, stride) == math.prod(shape):
        return tuple(stride)
    packed = [1] * len(shape)
    for axis in reversed(range(len(shape) - 1)):
        packed[axis] = packed[axis + 1] * max(1, shape[axis + 1])
    return tuple(packed)


def raw_bytes(tensor: Any) -> Any:
    """没有空隙的张量占的字节，按地址次序。"""
    flat = tensor.as_strided((span_elements(tensor.shape, tensor.stride()),), (1,))
    return flat.view(torch.uint8)


def tensors_of(value: Value) -> list[tuple[str, Any]]:
    """一个值的全部张量：(名字, 张量)。"""
    if value.pieces is not None:
        parts = [(f"piece{index}", piece) for index, piece in enumerate(value.pieces)]
    else:
        parts = [("", value.tensor)]
    return parts + [(name, t) for name, t in value.aux.items() if isinstance(t, torch.Tensor)]


def fill_free_blocks(pattern: int) -> int:
    """把 torch 缓存分配器里空闲的块全填成 ``pattern``：
    引擎函数自己新分配的输出里没写到的地方就看得出来。"""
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
                # 指向这块的张量，不归它释放；torch 自己的 CUDA graph 也这样重建张量。
                storage = torch._C._construct_storage_from_data_pointer(
                    start, device, block["size"]
                )
                torch.empty(0, dtype=torch.uint8, device=device).set_(storage).fill_(pattern)
                filled += block["size"]
            address += block["size"]
    torch.cuda.synchronize()
    return filled


# ───── 清单和排布 ─────


@dataclass
class Listing:
    """``unison-export --listing`` 的清单；它的张量编号和 IR 相同。"""

    run: Mapping[str, Any]
    #: IR 的调用下标 → 清单里的位置。
    positions: Mapping[int, int]
    #: 存储编号 → 清单里的名字。
    names: Mapping[int, str]
    #: 存储编号 → 附属缓冲（FP8 的 scale）的名字。
    attached: Mapping[int, str]

    @classmethod
    def of(cls, run: Mapping[str, Any], document: Mapping[str, Any]) -> Listing:
        calls = document["calls"]
        if [entry["name"] for entry in calls] != [entry["name"] for entry in run["calls"]]:
            raise ProgramError("清单和 IR 不是同一个程序")
        storages = memory_layout.named_storages(run)
        names = {entry["id"]: entry["storage"] for entry in storages if entry["id"] is not None}
        attached: dict[int, str] = {}
        for entry in storages:
            if entry["attached_to"] is None:
                continue
            if entry["attached_to"] in attached:
                raise ProgramError(f"{entry['storage']}：一个张量只支持一块附属缓冲")
            attached[entry["attached_to"]] = entry["storage"]
        positions = {entry["index"]: position for position, entry in enumerate(calls)}
        return cls(run, positions, names, attached)

    def workspaces(self, call: Call) -> dict[str, str]:
        """这个调用声明的 workspace：名字 → 它在排布里的缓冲。"""
        position = self.positions[call.index]
        return {
            workspace["name"]: workspace["share_key"]
            or f"#{position} {kernel['slot']} {workspace['name']}"
            for kernel in self.run["calls"][position]["kernels"]
            if kernel["launches"]
            for workspace in kernel["workspaces"] or ()
        }

    def declared_bytes(self, call: Call) -> dict[str, int | None] | None:
        """每个声明的 workspace 的字节；有 kernel 没声明时是 None。"""
        kernels = self.run["calls"][self.positions[call.index]]["kernels"]
        kernels = [kernel for kernel in kernels if kernel["launches"]]
        if any(kernel["workspaces"] is None for kernel in kernels):
            return None
        return {w["name"]: w["bytes"] for kernel in kernels for w in kernel["workspaces"]}


def measured_sizes(
    executor: Executor, listing: Listing, values: Mapping[int, Value]
) -> tuple[dict[str, int], list[dict[str, Any]], list[dict[str, Any]]]:
    """实际张量比清单大、或清单没有大小的：(名字 → 实际字节, 逐条说明, 清单里没有的伴随数据)。

    ``values`` 是普通分配执行一遍后每个存储的值。
    """
    declared = {
        entry["storage"]: entry["bytes"] for entry in memory_layout.named_storages(listing.run)
    }
    sizes: dict[str, int] = {}
    notes: list[dict[str, Any]] = []
    unlisted: list[dict[str, Any]] = []

    def note(name: str, tensors: list[Any]) -> None:
        # 一个存储分几个张量输出时首尾相接。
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
            continue  # 这一批没有 kernel 碰的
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


# ───── 执行 ─────


@dataclass
class StaticMemory(Addresses):
    """三个区的缓冲，和当前调用的输出、workspace 在哪。"""

    executor: Executor
    listing: Listing
    layout: Any
    regions: dict[str, Any] = field(default_factory=dict)
    call: Call | None = None
    #: 声明了、但引擎函数不接受外面传入的 workspace 就不会出现在这里。
    given_workspaces: set[tuple[str, str]] = field(default_factory=set)

    @classmethod
    def allocate(cls, executor: Executor, listing: Listing, layout: Any) -> StaticMemory:
        memory = cls(executor, listing, layout)
        for region in memory_layout.REGIONS:
            size = max(memory_layout.ALIGNMENT, layout.peak(region))
            memory.regions[region] = torch.empty(size, dtype=torch.uint8, device=DEVICE)
            aligned = memory.regions[region].data_ptr() % memory_layout.ALIGNMENT == 0
            if DEVICE == "cuda" and not aligned:
                raise ProgramError("torch 给的缓冲没有对齐")
        return memory

    @property
    def buffers(self) -> dict[str, Any]:
        return {buffer.name: buffer for buffer in self.layout.buffers}

    def buffer(self, name: str) -> Any:
        if (buffer := self.buffers.get(name)) is None:
            raise ProgramError(f"{name} 没有静态地址")
        start = self.layout.offsets[name]
        return self.regions[buffer.region][start : start + buffer.bytes]

    def view(self, name: str, shape: Any, stride: Any, dtype: Any, offset: int = 0) -> Any:
        """``name`` 那块里从第 ``offset`` 字节开始的一个张量。"""
        size = span_elements(shape, stride) * torch.empty(0, dtype=dtype).element_size()
        buffer = self.buffer(name)
        if offset + size > buffer.numel():
            raise ProgramError(f"{name} 有 {buffer.numel()} 字节，{tuple(shape)} {dtype} 放不下")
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
        # 池里别的调用用过；声明了进 kernel 时要全是 0 的，每次先清。
        return given.zero_() if self.buffers[buffer].zero_on_entry else given

    def place(self, storage: int, value: Value) -> tuple[Value, list[str]]:
        """把一个值放到它的静态地址：(静态地址上的值, 拷贝了哪些部分)。已经在那里的不拷贝。"""
        copied: list[str] = []

        def put(name: str, tensor: Any, part: str, offset: int = 0) -> Any:
            stride = packed_stride(tensor.shape, tensor.stride())
            target = self.view(name, tensor.shape, stride, tensor.dtype, offset)
            if target.data_ptr() != tensor.data_ptr():
                target.copy_(tensor)
                copied.append(part or "output")
            elif target.stride() != tensor.stride():
                raise ProgramError(f"{name}：写到位了，但 stride 不同")
            if isinstance(
                tensor, torch.nn.Parameter
            ):  # inductor 按是不是 Parameter 编出不同的 kernel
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
        if value.checked is not None:  # 从同一块里取的视图：按它在原张量里的位置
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


#: ``observe(call, outputs)``：一个调用跑完后看它的输出，(操作数, 存储编号, 值)。
Observe = Callable[[Call, list[tuple[str, int, Value]]], None]
#: ``segment_for(call)``：包住这个调用的每次发射，测内存用。
SegmentFor = Callable[[Call], Callable[[str, Callable[[], Any]], Any]]


def _plain_segments(_call: Call) -> Callable[[str, Callable[[], Any]], Any]:
    return lambda _label, launch: launch()


def outputs_of(executor: Executor, call: Call, outputs: Mapping[str, Value]) -> list:
    """适配器的返回值对应的存储：写操作数，和原地写的读操作数。"""
    program = executor.program
    written = {operand: program.storage_of(tensor) for operand, tensor in call.writes}
    found = []
    for operand, storage in written.items():
        if operand not in outputs:
            raise ProgramError(f"{call.label}.{operand} 没有输出（占位？）")
        found.append((operand, storage, outputs[operand]))
    for operand, tensor in call.reads:
        if operand in outputs and operand not in written:
            found.append((operand, program.storage_of(tensor), outputs[operand]))
    return found


def snapshot(value: Value) -> Value:
    """张量各拷一份，伴随数据也是；保留布局。"""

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
    """普通分配执行一遍，从同一份请求状态开始。全部输出留到最后；每次发射前空闲显存填成
    ``pattern``。"""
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
    #: 调用 → 拷贝到位的输出；不在这里的直接写到静态地址。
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
    """在静态地址上执行一遍。先把固定区和池填成 ``pattern``，再放请求状态和输入端口。

    ``resident`` 是 :meth:`StaticMemory.place` 放好的参数和状态。``poison_dead``：
    每个池缓冲过了排布里的
    最后一次使用就填成 ``pattern``，寿命排短了的会暴露。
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
