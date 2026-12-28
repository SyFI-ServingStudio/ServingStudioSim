"""执行 IR（``simulator unison-export`` 的输出）：读入、视图解析、占位替换。不 import torch。"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

IR_VERSION = 4

#: IR 的 ``math`` 已经说清算什么的占位换成哪个真实 kernel；形参名按 IR 里操作数的顺序。
#: 出处都是 vLLM 5629b2614。
KERNEL_OF_MATH: Mapping[str, Mapping[str, Any]] = {
    # 直接写的 ``a + b``
    "add": {
        "kind": "tensor_add",
        "backend": "torch",
        "reads": ["left", "right"],
        "writes": ["output"],
    },
    # SiluAndMulWithClamp.forward_cuda 和 swiglu_limit_func 调同一个 silu_and_mul_with_clamp
    "clamped_swiglu": {
        "kind": "clamped_swiglu",
        "backend": "vllm_inductor",
        "reads": ["input"],
        "writes": ["output"],
    },
    # glm5next/common/kda.py 的 _cast_sigmoid
    "sigmoid": {
        "kind": "kda_beta_sigmoid",
        "backend": "vllm_glm5next",
        "reads": ["input"],
        "writes": ["output"],
    },
    # glm5next/common/attention.py 的 _fused_indexer_k_norm
    "layer_norm": {
        "kind": "indexer_key_norm",
        "backend": "vllm_glm5next",
        "reads": ["key", "weight", "bias"],
        "writes": ["output"],
    },
    # glm5next/common/attention.py 的 _fused_indexer_weight_scale
    "indexer_weight_scale": {
        "kind": "indexer_weight_scale",
        "backend": "vllm_glm5next",
        "reads": ["head_weights", "query_scale"],
        "writes": ["output"],
    },
    # glm5next/nvidia/sparse_indexer.py 的 _kpool_compress_insert：k[idx]、gate_score[idx]
    "gather_pools": {
        "kind": "prefill_pool_gather",
        "backend": "torch_index",
        "reads": ["key", "gate_score"],
        "writes": ["key_pools", "gate_score_pools"],
    },
    # 下面三个在 glm5next/nvidia/ops/kpool_compress.py：kpool_compress_and_write_cache、
    # kpool_seed_tail_cache、expand_pools_and_append_tail
    "write_pools": {
        "kind": "kpool_prefill_write",
        "backend": "vllm_glm5next",
        "reads": ["key_pools", "gate_score_pools", "position_bias", "pool_cache"],
        "writes": ["pool_cache"],
    },
    "seed_pool_tail": {
        "kind": "kpool_tail_seed",
        "backend": "vllm_glm5next",
        "reads": ["key", "gate_score", "tail_cache"],
        "writes": ["tail_cache"],
    },
    "expand_pools": {
        "kind": "expand_pools_and_append_tail",
        "backend": "vllm_glm5next",
        "reads": ["pools"],
        "writes": ["output"],
    },
    # 下面几个是 glm5next/nvidia/sparse_indexer.py 里直接写的 torch 表达式
    "to_int64": {
        "kind": "pool_ids_to_int64",
        "backend": "torch",
        "reads": ["input"],
        "writes": ["output"],
    },
    "clear_token_indices": {
        "kind": "token_indices_clear",
        "backend": "torch",
        "reads": [],
        "writes": ["token_indices"],
    },
    "write_token_indices": {
        "kind": "token_indices_write",
        "backend": "torch",
        "reads": ["indices", "token_indices"],
        "writes": ["token_indices"],
    },
    # glm5next/common/sparse_indexer.py 的 _fill_causal_indices
    "write_causal_indices": {
        "kind": "token_indices_causal_fill",
        "backend": "torch",
        "reads": ["token_indices"],
        "writes": ["token_indices"],
    },
    "gather_pool_keys": {
        "kind": "pool_key_gather",
        "backend": "vllm_cuda",
        "reads": ["pool_cache"],
        "writes": ["pool_keys"],
    },
    # glm5next/common/attention.py 的 weights_proj(hidden.float())
    "to_fp32": {
        "kind": "tensor_to_fp32",
        "backend": "torch",
        "reads": ["input"],
        "writes": ["output"],
    },
    # mamba/ops/gather_initial_states.py、scatter_states.py
    "gather_request_state": {
        "kind": "kda_state_gather",
        "backend": "vllm_triton",
        "reads": ["state"],
        "writes": ["state"],
    },
    "scatter_request_state": {
        "kind": "kda_state_scatter",
        "backend": "vllm_triton",
        "reads": ["state"],
        "writes": ["state"],
    },
}


class ProgramError(ValueError):
    """IR 不合法，或某个调用执行不了。"""


@dataclass(frozen=True)
class TensorSpec:
    id: int
    name: str
    kind: str
    dtype: str
    shape: tuple[int, ...]
    view: Mapping[str, Any] | None
    #: 参数在 checkpoint 里的 dtype，加载时转成 ``dtype``；None 是没有写明要转换。
    checkpoint_dtype: str | None = None

    @property
    def elements(self) -> int:
        return math.prod(self.shape)


@dataclass(frozen=True)
class Slot:
    """一个调用里的一种 kernel：逐次发射的参数，整组重复 ``repeat`` 遍。"""

    kind: str
    backend: str
    launches: tuple[Mapping[str, Any], ...]
    repeat: int
    #: 仿真对这个 slot 全部发射的预测（``time_ms`` 可能是 None：profile.db 没有行）。
    prediction: Mapping[str, Any]


@dataclass(frozen=True)
class Call:
    """一次执行的调用：按形参名绑定的张量 id，和执行的 slot（复合 op 有几个）。"""

    index: int
    name: str
    layer: int | None
    reads: tuple[tuple[str, int], ...]
    writes: tuple[tuple[str, int], ...]
    slots: tuple[Slot, ...]
    #: 它算的公式和常数（Rust 的 ``OpMath``）；没写的是 None。
    math: Mapping[str, Any] | None = None
    #: 换掉 elementwise 占位时：用的那一项。
    substitution: Mapping[str, Any] | None = None

    @property
    def key(self) -> tuple[tuple[str, str], ...]:
        """适配器按它查：各 slot 的 (kind, backend)。"""
        return tuple((slot.kind, slot.backend) for slot in self.slots)

    @property
    def label(self) -> str:
        return self.name if self.layer is None else f"L{self.layer} {self.name}"

    @property
    def is_placeholder(self) -> bool:
        """计时用的是字节数相同的 elementwise，不是这个 op 的真实 kernel。"""
        return all(slot.kind == "elementwise" for slot in self.slots)

    def slot_of(self, segment: str) -> Slot | None:
        """计时段对应的 slot；IR 外的发射没有。

        只有一个 slot 时它的段叫 ""，否则段名是 kind。
        """
        if len(self.slots) == 1:
            return self.slots[0] if segment == "" else None
        return next((slot for slot in self.slots if slot.kind == segment), None)

    def operands(self) -> dict[str, int]:
        return {**dict(self.reads), **dict(self.writes)}


@dataclass(frozen=True)
class Batch:
    """这次迭代的请求。行序同 vLLM：先 decode（每请求 1 行），再各个 prefill chunk。"""

    tokens: int
    #: 每个 prefill 请求 (已在 cache 里的 token 数, 这次的 token 数)。
    prefill_chunks: tuple[tuple[int, int], ...]
    #: 每个 decode 请求的上下文长度，含这次的 token。
    decode_contexts: tuple[int, ...]

    @property
    def decode_rows(self) -> int:
        return len(self.decode_contexts)

    @property
    def prefill_rows(self) -> int:
        return sum(tokens for _, tokens in self.prefill_chunks)

    def requests_and_positions(self) -> list[tuple[int, int]]:
        """每行属于第几个请求、是它的第几个 token。"""
        rows = [(request, length - 1) for request, length in enumerate(self.decode_contexts)]
        for index, (prefix, tokens) in enumerate(self.prefill_chunks):
            request = self.decode_rows + index
            rows += [(request, prefix + offset) for offset in range(tokens)]
        return rows


@dataclass(frozen=True)
class Program:
    name: str
    gpu_name: str
    #: TP 组里的第几个 rank。
    rank: int
    batch: Batch
    tensors: Mapping[int, TensorSpec]
    calls: tuple[Call, ...]
    output_ports: tuple[tuple[str, tuple[int, ...]], ...]
    #: 这一迭代没有执行的调用本该写的存储（例如纯 decode 时 prefill indexer 的输出），读到 None。
    unwritten: frozenset[int] = frozenset()

    def storage_of(self, tensor_id: int) -> int:
        """视图底下真正占存储的张量。"""
        while (view := self.tensors[tensor_id].view) is not None:
            tensor_id = view["base"]
        return tensor_id


def parse(document: Mapping[str, Any]) -> Program:
    if document.get("version") != IR_VERSION:
        raise ProgramError(f"只认识 IR 版本 {IR_VERSION}，收到 {document.get('version')}")
    tensors = {
        entry["id"]: TensorSpec(
            entry["id"],
            entry["name"],
            entry["kind"],
            entry["dtype"],
            tuple(entry["shape"]),
            entry["view"],
            entry["checkpoint_dtype"],
        )
        for entry in document["tensors"]
    }
    calls = []
    skipped = []
    for entry in document["calls"]:
        if entry["kind"] == "identity":
            continue
        if not entry["executed"]:
            skipped += [write["tensor"] for write in entry["writes"]]
            continue
        if entry["kind"] == "wait" or entry["stream"] != "default":
            raise ProgramError(f"{entry['name']}：执行器只支持单 stream 的串行程序")
        slots = tuple(
            _parse_slot(document["slots"][slot])
            for slot in entry["slots"]
            if document["slots"][slot]["executed"]
        )
        if not slots:
            raise ProgramError(f"{entry['name']}：标成执行，但没有执行的 slot")
        calls.append(
            Call(
                index=entry["index"],
                name=entry["name"],
                layer=entry["layer"],
                reads=tuple((read["name"], read["tensor"]) for read in entry["reads"]),
                writes=tuple((write["name"], write["tensor"]) for write in entry["writes"]),
                slots=slots,
                math=entry["math"],
            )
        )
    ports = tuple((port["name"], tuple(port["tensors"])) for port in document["output_ports"])
    batch = Batch(
        document["batch"]["tokens"],
        tuple((prefix, tokens) for prefix, tokens in document["batch"]["prefill_chunk_pairs"]),
        tuple(document["batch"]["decode_kv_lens"]),
    )
    program = Program(
        document["program"],
        document["gpu_name"],
        document["rank"],
        batch,
        tensors,
        tuple(calls),
        ports,
    )
    written = {program.storage_of(tensor) for call in calls for _, tensor in call.writes}
    unwritten = {
        storage
        for storage in map(program.storage_of, skipped)
        if storage not in written and tensors[storage].kind == "activation"
    }
    program = replace(program, unwritten=frozenset(unwritten))
    _check_data_flow(program)
    return program


def _parse_slot(entry: Mapping[str, Any]) -> Slot:
    if entry["backend"] is None:
        backends = sorted({launch["backend"] for launch in entry["launches"]})
        raise ProgramError(f"{entry['name']}: launches of one slot use different backends {backends}, which the adapters do not run")
    launches = tuple(
        {key: value for key, value in launch["args"].items() if key != "backend"}
        for launch in entry["launches"]
    )
    return Slot(entry["kind"], entry["backend"], launches, entry["repeat"], entry["prediction"])


def load(path: Path) -> Program:
    return parse(json.loads(path.read_text(encoding="utf-8")))


def _check_data_flow(program: Program) -> None:
    """每次读的存储要么常驻或是端口，要么前面有调用写过。"""
    written = {tensor.id for tensor in program.tensors.values() if tensor.kind != "activation"}
    written |= program.unwritten
    for call in program.calls:
        for operand, tensor in call.reads:
            if program.storage_of(tensor) not in written:
                raise ProgramError(
                    f"{call.name}.{operand} 读了还没写过的 {program.tensors[tensor].name}"
                )
        written.update(program.storage_of(tensor) for _, tensor in call.writes)


def substitute(program: Program, substitutions: Mapping[str, Mapping[str, Any]]) -> Program:
    """把 elementwise 占位换成真实 kernel。

    IR 的 ``math`` 说清了算什么的按 :data:`KERNEL_OF_MATH` 换，其余查 ``substitutions``
    （同一个调用两边都有时用后者）。
    ``substitutions``：调用名 → ``{kind, backend, reads, writes, args?}``。``reads`` / ``writes``
    按 IR 的顺序给出目标适配器的
    形参名；``args`` 是 IR 推不出的参数，其余由适配器的 ``derive_args``
    从张量 shape 和 ``math`` 的常数推。
    不是占位的调用不许换。替换表可以含这个程序没执行的调用（:func:`unused_substitutions`）。
    """
    from profiling.program_exec.adapters import find_adapter

    calls = []
    for call in program.calls:
        entry = substitutions.get(call.name)
        if entry is None and call.is_placeholder and call.math is not None:
            entry = KERNEL_OF_MATH.get(call.math["op"])
        if entry is None:
            calls.append(call)
            continue
        if not call.is_placeholder:
            raise ProgramError(f"{call.name} 已经是真实 kernel {call.key}，不替换")
        if len(entry["reads"]) != len(call.reads) or len(entry["writes"]) != len(call.writes):
            raise ProgramError(f"{call.name}：替换表的形参个数和调用的操作数个数不同")
        (placeholder,) = call.slots
        renamed = replace(
            call,
            reads=tuple(zip(entry["reads"], (tensor for _, tensor in call.reads), strict=True)),
            writes=tuple(zip(entry["writes"], (tensor for _, tensor in call.writes), strict=True)),
            substitution=entry,
        )
        adapter = find_adapter(((entry["kind"], entry["backend"]),))
        shapes = {name: program.tensors[tensor] for name, tensor in renamed.operands().items()}
        args = adapter.derive_args(shapes, {**(call.math or {}), **entry.get("args", {})})
        slot = Slot(entry["kind"], entry["backend"], (args,), 1, placeholder.prediction)
        calls.append(replace(renamed, slots=(slot,)))
    return replace(program, calls=tuple(calls))


def unused_substitutions(
    program: Program, substitutions: Mapping[str, Mapping[str, Any]]
) -> list[str]:
    return sorted(set(substitutions) - {call.name for call in program.calls})


def validate(program: Program) -> None:
    """不碰 GPU 的检查：每个调用都有适配器，且 args 要求的 shape / dtype 与 IR 的张量一致。"""
    from profiling.program_exec.adapters import find_adapter

    for call in program.calls:
        operands = {name: program.tensors[tensor] for name, tensor in call.operands().items()}
        try:
            find_adapter(call.key).check_call(call, operands, program.batch)
        except ProgramError as error:
            raise ProgramError(f"{call.label}（{call.key}）：{error}") from None


def validate_group(programs: Sequence[Program]) -> None:
    """一个 TP 组各 rank 的程序能不能一起执行。

    rank 依次是 0, 1, …，每一步是同样的 kernel，集合通信的参数处处相同，组的大小就是 rank 数。
    """
    from profiling.program_exec.adapters import find_adapter

    ranks = [program.rank for program in programs]
    if ranks != list(range(len(programs))):
        raise ProgramError(f"rank 应依次是 0 到 {len(programs) - 1}，实际是 {ranks}")
    first = programs[0]
    for program in programs[1:]:
        if [call.key for call in program.calls] != [call.key for call in first.calls]:
            raise ProgramError(f"rank {program.rank} 和 rank 0 执行的 kernel 序列不同")
        if program.batch != first.batch:
            raise ProgramError(f"rank {program.rank} 和 rank 0 的批次不同")
    for steps in zip(*(program.calls for program in programs), strict=True):
        if not find_adapter(steps[0].key).collective:
            continue
        launches = [slot.launches for slot in steps[0].slots]
        for rank, call in enumerate(steps):
            if [slot.launches for slot in call.slots] != launches:
                raise ProgramError(f"{call.label}：rank {rank} 和 rank 0 的通信参数不同")
        size = launches[0][0]["num_gpus"]
        if size != len(programs):
            raise ProgramError(
                f"{steps[0].label}：通信组有 {size} 个 rank，程序有 {len(programs)} 个"
            )
