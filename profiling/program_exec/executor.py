"""在一张 GPU 上按录制顺序发射一个程序的全部 kernel。只在 worker 里 import（要 torch 和 CUDA）。"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any

import torch

from profiling.program_exec.adapters import Launch, Segment, Value, find_adapter
from profiling.program_exec.ir import Call, Program, ProgramError, TensorSpec

_TORCH_DTYPES = {
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
    "fp32": torch.float32,
    "fp8_e4m3": torch.float8_e4m3fn,
}


@dataclass
class Executor:
    """程序的执行状态：输入端口（每次执行重新开始）、参数和请求状态（跨执行保留）。"""

    program: Program
    launches: list[tuple[Call, Launch]] = field(default_factory=list)
    ports: dict[int, Value] = field(default_factory=dict)
    resident: dict[int, Value] = field(default_factory=dict)
    #: 占位 op 的输出：固定的有限数据。
    placeholder_outputs: dict[int, Value] = field(default_factory=dict)
    layout_differences: list[str] = field(default_factory=list)

    @classmethod
    def prepare(cls, program: Program, log: Callable[[str], None] = lambda _: None) -> Executor:
        executor = cls(program)
        for call in program.calls:
            log(f"prepare {call.label} {call.key}")
            launch = find_adapter(call.key).prepare_call(torch, call, program.batch)
            for operand, tensor in call.reads:
                storage = program.storage_of(tensor)
                if operand in launch.owned and storage not in executor.resident:
                    owned = launch.owned[operand]
                    if owned.partial and owned.ir_shape is None:
                        # 只建了一部分的状态：适配器的 check_call 核对过 IR 的 shape。
                        owned = replace(owned, ir_shape=program.tensors[storage].shape)
                    executor.resident[storage] = owned
                if operand in launch.port_values and program.tensors[storage].kind == "input_port":
                    executor.ports.setdefault(storage, launch.port_values[operand])
            executor.launches.append((call, launch))
            if call.is_placeholder:
                for _, tensor in call.writes:
                    executor.placeholder_outputs[tensor] = executor._random(program.tensors[tensor])
        for tensor in program.tensors.values():
            if (
                tensor.kind == "input_port"
                and tensor.view is None
                and tensor.id not in executor.ports
            ):
                executor.ports[tensor.id] = executor._random(tensor)
        executor._check_resident()
        return executor

    def _random(self, spec: TensorSpec) -> Value:
        generator = torch.Generator(device="cuda").manual_seed(1000 + spec.id)
        data = torch.randn(spec.shape, generator=generator, device="cuda", dtype=torch.float32)
        return Value(data.to(_TORCH_DTYPES[spec.dtype]))

    def _check_resident(self) -> None:
        """参数和请求状态：每个都要有适配器造，元素个数、dtype 与 IR 相同。"""
        for call, _ in self.launches:
            for operand, tensor in call.reads:
                spec = self.program.tensors[self.program.storage_of(tensor)]
                if spec.kind not in ("parameter", "request_state"):
                    continue
                if spec.id not in self.resident:
                    raise ProgramError(f"{call.name}.{operand}（{spec.name}）没有适配器造它")
                self._check_value(call, operand, spec, self.resident[spec.id])

    def _check_value(self, call: Call, operand: str, spec: TensorSpec, value: Value) -> None:
        actual = value.tensor
        dtypes = {_TORCH_DTYPES[spec.dtype]}
        if spec.dtype == "fp32":
            # Rust 的 DType 没有整数：int32 和 int64 的下标张量在 IR 里都记成 fp32。
            dtypes |= {torch.int32, torch.int64}
        if value.shape != spec.shape or actual.dtype not in dtypes:
            raise ProgramError(
                f"{call.label}.{operand}（{spec.name}）：IR 是 {spec.shape} {spec.dtype}，"
                f"实际是 {value.shape} {actual.dtype}"
            )
        if tuple(actual.shape) != spec.shape:
            if value.elements < spec.elements and value.partial is None:
                raise ProgramError(
                    f"{call.label}.{operand}：只有 {value.elements} 个元素，IR 要 {spec.elements}"
                )
            pieces = value.pieces or (actual,)
            shapes = " + ".join(str(tuple(piece.shape)) for piece in pieces)
            note = f"{spec.name}: IR {spec.shape}，实际张量 {shapes}"
            if value.partial:
                note += f"，{value.partial}"
            if note not in self.layout_differences:
                self.layout_differences.append(note)

    def _read(self, values: dict[int, Value], tensor: int) -> Value | None:
        """按 IR 的视图从存储取一个张量；这一迭代没有执行写它的调用时是 None。"""
        spec = self.program.tensors[tensor]
        if spec.view is None:
            return None if tensor in self.program.unwritten else values[tensor]
        base = self._read(values, spec.view["base"])
        if base is None:
            return None
        match spec.view["kind"]:
            case "part":
                return base.part(spec.view["offset"], spec.shape[-1])
            case "with_rows" if base.tensor.shape[0] != spec.shape[0]:
                first = spec.view["first_row"]
                return Value(base.tensor[first : first + spec.shape[0]], base.aux)
            case _:
                return base

    def run(
        self, segment_for: Callable[[Call], Segment], *, check: bool = False
    ) -> dict[int, Value]:
        """执行一次程序，返回执行完各存储的值。``segment_for(call)`` 给这个调用的计时段。"""
        values = {**self.resident, **self.ports}
        for call, launch in self.launches:
            inputs = {operand: self._read(values, tensor) for operand, tensor in call.reads}
            outputs = launch.run(inputs, segment_for(call))
            for operand, tensor in call.writes:
                value = outputs[operand] if operand in outputs else self.placeholder_outputs[tensor]
                if check:
                    self._check_value(call, operand, self.program.tensors[tensor], value)
                values[self.program.storage_of(tensor)] = value
            for operand, tensor in call.reads:
                if operand in outputs:
                    values[tensor] = outputs[operand]
        return values

    def check_once(self) -> dict[str, Any]:
        """执行一次并核对每个输出的 shape / dtype，再看输出端口和状态有没有 NaN / Inf。"""
        values = self.run(lambda call: lambda label, launch: launch(), check=True)
        torch.cuda.synchronize()
        report = {}
        for name, tensors in self.program.output_ports:
            for tensor in tensors:
                report[name] = _summary(self._read(values, tensor).tensor)
        for storage, value in self.resident.items():
            spec = self.program.tensors[storage]
            if spec.kind == "request_state":
                report[spec.name] = _summary(
                    value.tensor if value.checked is None else value.checked
                )
        for call, launch in self.launches:
            for name, tensor in launch.watched.items():
                report[f"{call.label}: {name}"] = _summary(tensor)
        return report


def _summary(tensor: Any) -> dict[str, Any]:
    peak = 0.0
    finite = True
    for chunk in tensor.split(max(1, math.ceil(tensor.shape[0] / 8))):
        if chunk.dtype == torch.float8_e4m3fn:
            chunk = chunk.float()
        finite = finite and bool(torch.isfinite(chunk).all())
        peak = max(peak, float(chunk.abs().max()))
    return {"finite": finite, "abs_max": peak}
