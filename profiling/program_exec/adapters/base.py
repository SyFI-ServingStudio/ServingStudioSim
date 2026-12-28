"""每个 (kind, backend)，或复合 op 的一组 (kind, backend)，一个适配器：把 IR 绑定的张量接到
``profiling/runners`` 已有的准备和发射代码上。

适配器只认 kernel，不认模型：

- ``shapes(args)`` 是 args 决定的操作数 shape 和 dtype，不需要 torch，CPU 上就能和 IR 对；
- ``prepare(torch, args)`` 用 runner 自己的函数造一整套操作数，返回 :class:`Launch`。它的
  ``owned`` 是适配器造好、交给执行器保管的参数和请求状态；``run`` 只从 ``inputs`` 读 IR 绑定的
  张量，其余用 runner 造的那份；
- 一次调用发射多个 slot，或行为取决于批次（哪些行是 decode）的 op 覆盖 ``check_call`` 和
  ``prepare_call``；
- ``supplies`` 说明 IR 里没有、由适配器补的东西，执行器写进输出。

一个张量除了数据还可能带着 IR 没有的伴随数据（FP8 的 scale、状态池的索引），放在
:attr:`Value.aux`。
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, ClassVar

from profiling.db.args import DType
from profiling.program_exec.ir import Batch, Call, ProgramError, TensorSpec

BF16, FP32, FP8 = DType.BF16.value, DType.FP32.value, DType.FP8_E4M3.value
Shapes = dict[str, tuple[tuple[int, ...], str]]
#: ``segment(name, launch)`` 执行一段发射并返回它的结果；计时器据此把 kernel 记到段上。段名见
#: :meth:`~profiling.program_exec.ir.Call.slot_of`；其他名字是 IR 没有、但这条路径
#: 真的会发射的 kernel。
#: 一次执行里同一个段名只能用一次，段外不能有任何 GPU 发射。
Segment = Callable[[str, Callable[[], Any]], Any]


@dataclass(frozen=True)
class Value:
    tensor: Any
    aux: Mapping[str, Any] = field(default_factory=dict)
    #: IR 看到的 shape，当 tensor 的布局不同（状态池多一个 NULL slot、权重打乱）时给。
    ir_shape: tuple[int, ...] | None = None
    #: 最后一维分成几块、各自一个张量（kernel 分开输出）。这时 ``tensor`` 是第一块。
    pieces: tuple[Any, ...] | None = None
    #: 只有 IR 那个张量的一部分时：是哪一部分。
    partial: str | None = None
    #: 核对 NaN / Inf 时只看它，给混着别种字节（fp8 key 旁边的 UE8M0 scale）的 tensor。
    checked: Any | None = None

    @property
    def shape(self) -> tuple[int, ...]:
        if self.ir_shape is not None:
            return self.ir_shape
        if self.pieces is not None:
            return (*self.tensor.shape[:-1], sum(piece.shape[-1] for piece in self.pieces))
        return tuple(self.tensor.shape)

    @property
    def elements(self) -> int:
        return sum(piece.numel() for piece in self.pieces or (self.tensor,))

    def part(self, start: int, width: int) -> Value:
        """最后一维的 [start, start + width)。"""
        if self.pieces is None:
            return Value(self.tensor[..., start : start + width])
        offset = 0
        for piece in self.pieces:
            if (offset, piece.shape[-1]) == (start, width):
                return Value(piece)
            offset += piece.shape[-1]
        raise ProgramError(f"分块输出里没有 [{start}, {start + width})")


@dataclass(frozen=True)
class Launch:
    #: inputs（按 IR 读操作数的名字）→ 输出（按写操作数的名字）。原地写的操作数也要返回。
    #: 返回读操作数的名字会换掉那个张量的值，用来给它加伴随数据。
    run: Callable[[Mapping[str, Value], Segment], dict[str, Value]]
    owned: Mapping[str, Value] = field(default_factory=dict)
    #: 操作数是程序的输入端口时用的值，给不能随机填的张量；没给的端口是随机数。
    port_values: Mapping[str, Value] = field(default_factory=dict)
    #: IR 没有的状态（例如 MLA cache），执行器核对时一起看有没有 NaN / Inf。
    watched: Mapping[str, Any] = field(default_factory=dict)


class Addresses:
    """静态地址执行时（``static_executor.py``）当前调用的输出和 workspace 放在哪。"""

    def output(self, operand: str, shape: Any, stride: Any, dtype: Any, part: str) -> Any:
        """这个输出在静态地址上的视图。"""
        raise NotImplementedError

    def workspace(self, name: str) -> Any | None:
        """这个调用声明的 workspace（uint8）；清单里没有这个名字时是 None。"""
        raise NotImplementedError


_addresses: Addresses | None = None


def use_addresses(addresses: Addresses | None) -> None:
    """之后的 ``run`` 都把输出写到 ``addresses`` 给的地方；None 恢复成各自分配。"""
    global _addresses
    _addresses = addresses


def output_buffer(operand: str, template: Any, part: str = "") -> Any:
    """引擎里由调用者分配的输出：平时就是 ``template``，静态执行时是形状和 stride 相同的静态视图。

    ``part`` 是伴随数据的名字（``Value.aux`` 的键）。
    """
    if _addresses is None:
        return template
    return _addresses.output(operand, template.shape, template.stride(), template.dtype, part)


def output_address(operand: str, shape: Any, dtype: Any) -> Any | None:
    """引擎函数自己分配输出、但也接受 ``out=`` 时用：静态执行时是连续的静态视图，平时是 None。"""
    if _addresses is None:
        return None
    stride = [1] * len(shape)
    for axis in reversed(range(len(shape) - 1)):
        stride[axis] = stride[axis + 1] * shape[axis + 1]
    return _addresses.output(operand, shape, stride, dtype, "")


def workspace_buffer(name: str, template: Any = None) -> Any:
    """调用者给的 workspace：静态执行时是声明的那块静态地址，否则是 ``template``。"""
    buffer = None if _addresses is None else _addresses.workspace(name)
    return template if buffer is None else buffer


def only_launch(call: Call) -> Mapping[str, Any]:
    """只有一个 slot、只发射一次的调用的参数。"""
    if len(call.slots) != 1 or len(call.slots[0].launches) != 1 or call.slots[0].repeat != 1:
        raise ProgramError(f"{call.label}：这个适配器只支持一次发射")
    return call.slots[0].launches[0]


def check_shapes(expected: Shapes, operands: Mapping[str, TensorSpec]) -> None:
    if set(expected) != set(operands):
        raise ProgramError(f"操作数是 {sorted(operands)}，适配器要 {sorted(expected)}")
    for name, (shape, dtype) in expected.items():
        tensor = operands[name]
        if (tensor.shape, tensor.dtype) != (shape, dtype):
            raise ProgramError(
                f"{name}（{tensor.name}）在 IR 里是 {tensor.shape} {tensor.dtype}，"
                f"kernel 参数要 {shape} {dtype}"
            )


class Adapter:
    kind: ClassVar[str]
    backend: ClassVar[str]
    #: 复合 op：它的 slot 依次是哪些 (kind, backend)。空的就是 (kind, backend) 一个。
    slots: ClassVar[tuple[tuple[str, str], ...]] = ()
    supplies: ClassVar[tuple[str, ...]] = ()
    #: 和 IR 语义不同、但不影响能不能执行的地方。
    notes: ClassVar[tuple[str, ...]] = ()
    #: 多个 kernel 重叠时按并集算时间的段；和注册的 runner 用的口径一致。
    interval_union: ClassVar[frozenset[str]] = frozenset()
    #: 段 → 注册的 runner 只计名字含它的 kernel（``Timer.cupti`` 的 ``kernel_name``）；
    #: 同段其他 kernel 另列。
    counted_kernel: ClassVar[Mapping[str, str]] = {}
    #: 同镜像孤立时间能不能用注册表里的 runner 量。
    registered: ClassVar[bool] = True
    #: 各 rank 一起发射、互相等待的 kernel；孤立测量要另起一组进程。
    collective: ClassVar[bool] = False

    @property
    def key(self) -> tuple[tuple[str, str], ...]:
        return self.slots or ((self.kind, self.backend),)

    def shapes(self, args: Mapping[str, Any]) -> Shapes:
        raise NotImplementedError

    def derive_args(
        self, operands: Mapping[str, TensorSpec], given: Mapping[str, Any]
    ) -> dict[str, Any]:
        raise ProgramError(f"{self.key} 不能用来替换占位")

    def check(self, args: Mapping[str, Any], operands: Mapping[str, TensorSpec]) -> None:
        check_shapes(self.shapes(args), operands)

    def check_call(self, call: Call, operands: Mapping[str, TensorSpec], batch: Batch) -> None:
        self.check(only_launch(call), operands)

    def prepare(self, torch: Any, args: Mapping[str, Any]) -> Launch:
        raise NotImplementedError

    def prepare_call(self, torch: Any, call: Call, batch: Batch) -> Launch:
        return self.prepare(torch, only_launch(call))


ADAPTERS: dict[tuple[tuple[str, str], ...], Adapter] = {}


def register(adapter: type[Adapter]) -> type[Adapter]:
    instance = adapter()
    ADAPTERS[instance.key] = instance
    return adapter


def find_adapter(key: tuple[tuple[str, str], ...]) -> Adapter:
    try:
        return ADAPTERS[key]
    except KeyError:
        names = sorted(" + ".join(f"{kind}/{backend}" for kind, backend in k) for k in ADAPTERS)
        raise ProgramError(f"没有 {key} 的适配器；已有 {names}") from None
