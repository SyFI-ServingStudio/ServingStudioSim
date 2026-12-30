"""One adapter per (kind, backend), or per tuple of them for a composite op. It connects the tensors
the IR binds to the prepare and launch code already in ``profiling/runners``.

An adapter knows its kernel, never the model:

- ``shapes(args)`` gives the operand shapes and dtypes that args imply, without torch, so the IR can
  be checked on a CPU;
- ``prepare(torch, args)`` builds all operands with the runner's own functions and returns a
  :class:`Launch`. Its ``owned`` holds the parameters and request state the adapter built, for the
  executor to keep. ``run`` takes IR-bound tensors from ``inputs`` and the rest from the runner;
- an op whose call launches several slots, or depends on the batch (which rows are decode),
  overrides ``check_call`` and ``prepare_call``;
- ``supplies`` names what the adapter adds because the IR lacks it; it goes into the output.

Companion data that the IR lacks (FP8 scales, state pool indices) is in :attr:`Value.aux`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, ClassVar

from profiling.db.args import DType
from profiling.program_exec.ir import Batch, Call, ProgramError, TensorSpec

BF16, FP32, FP8 = DType.BF16.value, DType.FP32.value, DType.FP8_E4M3.value
Shapes = dict[str, tuple[tuple[int, ...], str]]
#: ``segment(name, launch)`` runs one set of launches and returns its result; the timer uses it to
#: attribute kernels to segments. Names: :meth:`~profiling.program_exec.ir.Call.slot_of`; any other
#: name is a kernel that the IR lacks but this path really launches. Each name is used once per
#: execution, and nothing may launch on the GPU outside a segment.
Segment = Callable[[str, Callable[[], Any]], Any]


@dataclass(frozen=True)
class Value:
    tensor: Any
    aux: Mapping[str, Any] = field(default_factory=dict)
    #: The shape the IR sees, when tensor's layout differs (an extra NULL slot, shuffled weights).
    ir_shape: tuple[int, ...] | None = None
    #: The last dimension split into separate kernel outputs; ``tensor`` is the first of them.
    pieces: tuple[Any, ...] | None = None
    #: Which part of the IR tensor this is, when it holds only a part.
    partial: str | None = None
    #: Check only this for NaN / Inf, when tensor mixes in other bytes (UE8M0 scales by fp8 keys).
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
        """[start, start + width) of the last dimension."""
        if self.pieces is None:
            return Value(self.tensor[..., start : start + width])
        offset = 0
        for piece in self.pieces:
            if (offset, piece.shape[-1]) == (start, width):
                return Value(piece)
            offset += piece.shape[-1]
        raise ProgramError(f"the split output has no piece [{start}, {start + width})")


@dataclass(frozen=True)
class Launch:
    #: inputs (by the IR's read operand) → outputs (by written operand), in-place writes included.
    #: Returning a read operand's name replaces that tensor's value, to add companion data.
    run: Callable[[Mapping[str, Value], Segment], dict[str, Value]]
    owned: Mapping[str, Value] = field(default_factory=dict)
    #: Values for operands that are input ports and cannot be random; other ports get random data.
    port_values: Mapping[str, Value] = field(default_factory=dict)
    #: State the IR lacks (such as the MLA cache), included in the executor's NaN / Inf check.
    watched: Mapping[str, Any] = field(default_factory=dict)


class Addresses:
    """Static addresses of the current call's outputs and workspaces (``static_executor.py``)."""

    def output(self, operand: str, shape: Any, stride: Any, dtype: Any, part: str) -> Any:
        """View of this output at its static address."""
        raise NotImplementedError

    def workspace(self, name: str) -> Any | None:
        """A workspace the call declares (uint8); None when the listing has no such name."""
        raise NotImplementedError


_addresses: Addresses | None = None


def use_addresses(addresses: Addresses | None) -> None:
    """Later ``run`` calls write outputs where ``addresses`` says; None: each allocates its own."""
    global _addresses
    _addresses = addresses


def output_buffer(operand: str, template: Any, part: str = "") -> Any:
    """An output that the engine's caller allocates: ``template``, or in a static run a static view
    of the same shape and stride.

    ``part`` names companion data (a key of ``Value.aux``).
    """
    if _addresses is None:
        return template
    return _addresses.output(operand, template.shape, template.stride(), template.dtype, part)


def output_address(operand: str, shape: Any, dtype: Any) -> Any | None:
    """For engine functions with ``out=``: contiguous static view, or None outside a static run."""
    if _addresses is None:
        return None
    stride = [1] * len(shape)
    for axis in reversed(range(len(shape) - 1)):
        stride[axis] = stride[axis + 1] * shape[axis + 1]
    return _addresses.output(operand, shape, stride, dtype, "")


def workspace_buffer(name: str, template: Any = None) -> Any:
    """A workspace the caller gives: its declared address in a static run, else ``template``."""
    buffer = None if _addresses is None else _addresses.workspace(name)
    return template if buffer is None else buffer


def only_launch(call: Call) -> Mapping[str, Any]:
    """Args of a call with one slot that launches once."""
    if len(call.slots) != 1 or len(call.slots[0].launches) != 1 or call.slots[0].repeat != 1:
        raise ProgramError(f"{call.label}: this adapter supports only one launch")
    return call.slots[0].launches[0]


def check_shapes(expected: Shapes, operands: Mapping[str, TensorSpec]) -> None:
    if set(expected) != set(operands):
        raise ProgramError(f"operands are {sorted(operands)}, the adapter needs {sorted(expected)}")
    for name, (shape, dtype) in expected.items():
        tensor = operands[name]
        if (tensor.shape, tensor.dtype) != (shape, dtype):
            raise ProgramError(
                f"{name} ({tensor.name}) is {tensor.shape} {tensor.dtype} in the IR, "
                f"the kernel args need {shape} {dtype}"
            )


class Adapter:
    kind: ClassVar[str]
    backend: ClassVar[str]
    #: Composite op: the (kind, backend) of each slot in order. Empty means just (kind, backend).
    slots: ClassVar[tuple[tuple[str, str], ...]] = ()
    supplies: ClassVar[tuple[str, ...]] = ()
    #: Where it differs from the IR's meaning without affecting whether it can run.
    notes: ClassVar[tuple[str, ...]] = ()
    #: Segments timed as the union of overlapping kernels, as the registered runner does.
    interval_union: ClassVar[frozenset[str]] = frozenset()
    #: Segment → the registered runner counts only kernels whose name contains this (``kernel_name``
    #: of ``Timer.cupti``); the segment's other kernels are listed apart.
    counted_kernel: ClassVar[Mapping[str, str]] = {}
    #: Whether a registered runner can measure the isolated time in the same image.
    registered: ClassVar[bool] = True
    #: Ranks launch it together and wait for each other; isolated runs need their own processes.
    collective: ClassVar[bool] = False

    @property
    def key(self) -> tuple[tuple[str, str], ...]:
        return self.slots or ((self.kind, self.backend),)

    def shapes(self, args: Mapping[str, Any]) -> Shapes:
        raise NotImplementedError

    def derive_args(
        self, operands: Mapping[str, TensorSpec], given: Mapping[str, Any]
    ) -> dict[str, Any]:
        raise ProgramError(f"{self.key} cannot replace a placeholder")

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
        raise ProgramError(f"no adapter for {key}; there are {names}") from None
