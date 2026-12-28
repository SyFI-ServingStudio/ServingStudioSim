"""容器里的入口：``python -m profiling.program_exec.static_run --input IN --output OUT``。

静态地址执行的核对和 workspace 实测，单 rank。``stages``：

- ``compare``（总是做）：普通分配跑三遍，静态地址跑三遍，每个调用的输出、
输出端口和请求状态逐位比较。

  普通分配的第 1、3 遍把空闲显存填 0xFF，第 2 遍填 0x00。1 和 3 不同的调用自己就不确定；1 和 3
  相同、
  和 2 不同的读了没写过的内存。某个字节第 1 遍是 0xFF、第 2 遍是 0x00，就是 kernel 没有写它，
  不比较，
  只报个数。静态地址的三遍：池填 0xFF；填 0x00；填 0xFF，且每块过了最后一次使用就再填一次。
  不确定的调用另列；它的输出换成第 1 遍的，后面的调用照样能逐位比较。
- ``moe``：fused MoE 的 workspace 大小、选中的 tactic，和从外面传入的 workspace 是不是真的用了。
- ``propagate``：普通分配再跑一遍，不确定的调用的输出不换回第 1 遍的，看差别传到哪一个调用为止。
- ``counterexample``：让一块缓冲压住另一块还活着的，比较必须失败。

每次发射的显存用 torch 的计数量，torch 之外的用驱动的已用显存量。每个阶段做完就写一次结果。
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
import traceback
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import torch

from profiling.program_exec import ir as program_ir
from profiling.program_exec import static_executor as static
from profiling.program_exec.adapters.base import Value
from profiling.program_exec.executor import Executor
from profiling.program_exec.ir import Call, Program

_STARTED = time.time()
_ONES, _ZEROS = 0xFF, 0x00


def _log(message: str) -> None:
    print(f"[static +{time.time() - _STARTED:7.1f}s] {message}", file=sys.stderr, flush=True)


# ───── 程序 ─────


def engine_scale_layout(program: Program) -> Program:
    """routed 专家的输入 scale 按列写。

    IR 的参数是计价那一行的 ``ue8m0_row_major``，要多一次转置拷贝；vLLM 5629b2614 按列写，
    它的转置本来就连续。
    """
    consumed = {
        program.storage_of(dict(call.reads)["quantized"])
        for call in program.calls
        if call.key[0][0] == "nvfp4_fused_moe"
    }
    calls = []
    for call in program.calls:
        if (
            call.key[0][0] == "fp8_per_token_group_quant"
            and dict(call.writes)["output"] in consumed
        ):
            (slot,) = call.slots
            launches = tuple(
                {**args, "scale_format": "ue8m0_column_major"} for args in slot.launches
            )
            call = dataclasses.replace(call, slots=(dataclasses.replace(slot, launches=launches),))
        calls.append(call)
    return dataclasses.replace(program, calls=tuple(calls))


def without_unnamed_launches(program: Program) -> tuple[Program, list[str]]:
    """去掉还是占位、且 IR 没有写操作数的调用：(程序, 去掉的)。有操作数的占位不能执行，报错。"""
    skipped = []
    for call in program.calls:
        if not call.is_placeholder:
            continue
        if call.reads or call.writes:
            raise program_ir.ProgramError(f"{call.label} 有操作数，但没有真实 kernel 的适配器")
        skipped.append(call.label)
    calls = tuple(call for call in program.calls if not call.is_placeholder)
    return dataclasses.replace(program, calls=calls), skipped


# ───── 比较 ─────


@dataclasses.dataclass
class Reference:
    """普通分配第 1 遍每个调用的输出，和哪些字节 kernel 没有写。"""

    outputs: dict[tuple[int, str, str], Any] = dataclasses.field(default_factory=dict)
    unwritten: dict[tuple[int, str, str], Any] = dataclasses.field(default_factory=dict)

    def record(self, call: Call, found: list[tuple[str, int, Value]]) -> None:
        for operand, _, value in found:
            for part, tensor in static.tensors_of(static.snapshot(value)):
                self.outputs[call.index, operand, part] = tensor

    def comparison(
        self,
        differences: list[dict[str, Any]],
        *,
        find_unwritten: bool = False,
        replace: bool = True,
    ) -> static.Observe:
        """逐位比较的观察者。不同的记进 ``differences``；``replace`` 时再把输出换成参照的。"""

        def observe(call: Call, found: list[tuple[str, int, Value]]) -> None:
            for operand, _, value in found:
                for part, tensor in static.tensors_of(value):
                    key = (call.index, operand, part)
                    expected = self.outputs[key]
                    actual = tensor
                    if actual.stride() != expected.stride():
                        actual = torch.empty_strided(
                            tuple(expected.shape), expected.stride(),
                            dtype=expected.dtype, device=expected.device,
                        ).copy_(tensor)  # fmt: skip
                    left, right = static.raw_bytes(expected), static.raw_bytes(actual)
                    differs = left != right
                    if find_unwritten:
                        self.unwritten[key] = differs & (left == _ONES) & (right == _ZEROS)
                    if key in self.unwritten:
                        differs = differs & ~self.unwritten[key]
                    count = int(differs.sum())
                    if not count:
                        continue
                    differences.append(
                        {
                            "call": call.label, "operand": operand, "part": part,
                            "bytes": count, "of": left.numel(),
                            "same_set_per_row": _same_rows(expected, tensor),
                        }
                    )  # fmt: skip
                    if replace:
                        tensor.copy_(expected)

        return observe

    def unwritten_bytes(self, program: Program) -> list[dict[str, Any]]:
        labels = {call.index: call.label for call in program.calls}
        return [
            {"call": labels[index], "operand": operand, "part": part, "bytes": count}
            for (index, operand, part), mask in self.unwritten.items()
            if (count := int(mask.sum()))
        ]


def _same_rows(expected: Any, actual: Any) -> bool | None:
    """整数输出（选中的下标）：每行排序后是否相同。"""
    if expected.dtype not in (torch.int32, torch.int64) or expected.dim() != 2:
        return None
    return bool(torch.equal(expected.sort(dim=1).values, actual.sort(dim=1).values))


def final_values(executor: Executor, values: Mapping[int, Value]) -> dict[str, Any]:
    """输出端口（最后的 hidden 在里面）和请求状态。"""
    program = executor.program
    found = {
        f"port {name}[{index}]": executor._read(values, tensor).tensor
        for name, tensors in program.output_ports
        for index, tensor in enumerate(tensors)
    }
    for storage in executor.resident:
        if program.tensors[storage].kind == "request_state":
            found[f"state {program.tensors[storage].name}"] = values[storage].tensor
    return found


def compare_final(expected: Mapping[str, Any], actual: Mapping[str, Any]) -> dict[str, int]:
    """名字 → 不同的字节数。"""

    def flat(tensor: Any) -> Any:
        return tensor.contiguous().view(torch.uint8)

    return {name: int((flat(t) != flat(actual[name])).sum()) for name, t in expected.items()}


# ───── 显存 ─────


def outside_torch() -> int:
    """驱动报告的已用显存里不归 torch 缓存分配器的部分：上下文、代码、库自己的分配。

    驱动按 2 MiB 给。
    """
    free, total = torch.cuda.mem_get_info()
    return total - free - torch.cuda.memory_reserved()


class MemoryMeter:
    """包住每次发射，记它在 torch 分配器里分配了什么。发射前后各同步一次。"""

    def __init__(self) -> None:
        self.records: list[dict[str, Any]] = []
        torch.cuda.memory._record_memory_history(
            enabled="all", context=None, stacks="python", max_entries=1_000_000
        )

    def close(self) -> None:
        torch.cuda.memory._record_memory_history(enabled=None)

    @staticmethod
    def _trace() -> list[dict[str, Any]]:
        return torch.cuda.memory._snapshot()["device_traces"][0]

    def segment_for(self, call: Call) -> Callable[[str, Callable[[], Any]], Any]:
        def segment(label: str, launch: Callable[[], Any]) -> Any:
            torch.cuda.synchronize()
            events, outside = len(self._trace()), outside_torch()
            torch.cuda.reset_peak_memory_stats()
            before = torch.cuda.memory_stats()["requested_bytes.all.current"]
            result = launch()
            torch.cuda.synchronize()
            stats = torch.cuda.memory_stats()
            retained = stats["requested_bytes.all.current"] - before
            peak = stats["requested_bytes.all.peak"] - before
            self.records.append(
                {
                    "call": call.label, "segment": label,
                    # 发射后还在的：函数自己分配的输出，和库留下的缓存。
                    "retained": retained,
                    "peak": peak,
                    "peak_beyond_retained": peak - max(retained, 0),
                    # 每次分配按分配器取整后的大小。
                    "allocations": [
                        event["size"]
                        for event in self._trace()[events:]
                        if event["action"] == "alloc"
                    ],
                    "outside_torch_change": outside_torch() - outside,
                }
            )  # fmt: skip
            return result

        return segment


# ───── fused MoE ─────


class MoeProbe:
    """记下 FlashInfer 给 fused MoE 选的 tactic，和一次真实调用的全部参数。"""

    def __init__(self) -> None:
        from flashinfer.autotuner import AutoTuner

        from profiling.runners.moe import fp8_block_fused_moe as runner

        self.runner, self.call = runner, runner._call
        self.tactics: list[list[int]] = []
        self.arguments: dict[str, Any] | None = None
        self.keep = False
        choose = AutoTuner.choose_one
        probe = self

        def choosing(tuner: Any, custom_op: str, *args: Any, **kwargs: Any) -> Any:
            chosen = choose(tuner, custom_op, *args, **kwargs)
            if "fp8_block_scale_moe" in custom_op:
                probe.tactics.append(chosen[1])
            return chosen

        def calling(arguments: dict[str, Any]) -> Any:
            if probe.keep:
                batch = ("hidden_states", "hidden_states_scale", "routing_logits")
                copies = {name: arguments[name].clone() for name in batch}
                probe.arguments = {**arguments, **copies}
            return probe.call(arguments)

        AutoTuner.choose_one = choosing
        runner._call = calling

    def tactic(self) -> tuple[int, int]:
        tile, config = self.tactics[-1]
        return int(tile), int(config)

    def workspace_bytes(self, tactic: tuple[int, int] | None) -> int:
        from flashinfer.fused_moe import trtllm_fused_moe_workspace_size

        given = self.arguments
        weights = ("gemm1_weights", "gemm1_weights_scale", "gemm2_weights", "gemm2_weights_scale")
        rows, hidden = given["hidden_states"].shape
        return trtllm_fused_moe_workspace_size(
            rows,
            hidden,
            given["intermediate_size"],
            given["num_experts"],
            given["top_k"],
            quant_mode="fp8_block_scale",
            local_num_experts=given["local_num_experts"],
            use_shuffled_weight=True,
            weight_layout=given["weight_layout"],
            tactic=tactic,
            **{name: given[name] for name in weights},
        )


def moe_workspace(probe: MoeProbe, declared: int | None) -> dict[str, Any]:
    """从外面传入 workspace：够大时不该再分配，且缓冲里有字节被改；小了会悄悄改回现分配。"""
    tactic = probe.tactic()
    needed = probe.workspace_bytes(tactic)
    rows = probe.arguments["hidden_states"].shape[0]
    report: dict[str, Any] = {
        "rows": rows, "tactic": list(tactic), "bytes": needed, "declared": declared,
        "bytes_over_all_tactics": probe.workspace_bytes(None), "launches": [],
    }  # fmt: skip
    arguments = {
        k: v for k, v in probe.arguments.items() if k not in ("output", "workspace_buffer")
    }
    output = torch.empty_like(arguments["hidden_states"], dtype=torch.bfloat16)
    guard = 1 << 20
    expected = None
    for name, size, pattern in (
        ("engine allocates", None, 0),
        ("given, filled 0xFF", needed, _ONES),
        ("given, filled 0x00", needed, _ZEROS),
        ("given, 1 MiB short", needed - guard, _ONES),
    ):
        buffer = None
        if size is not None:
            buffer = torch.full((size + guard,), pattern, dtype=torch.uint8, device="cuda")
        given = {} if buffer is None else {"workspace_buffer": buffer[:size]}
        output.zero_()
        meter = MemoryMeter()
        fake = Call(0, name, None, (), (), ())
        meter.segment_for(fake)("", lambda: probe.call({**arguments, "output": output, **given}))  # noqa: B023
        meter.close()
        (record,) = meter.records
        entry = {"name": name, "allocations": record["allocations"], "peak": record["peak"]}
        if buffer is not None:
            changed = (buffer[:size] != pattern).nonzero()
            entry |= {
                "buffer_bytes": size,
                "bytes_changed": int(changed.numel()),
                "highest_byte_changed": int(changed.max()) if changed.numel() else None,
                "bytes_changed_past_the_end": int((buffer[size:] != pattern).sum()),
            }
        result = output.view(torch.uint8)
        if expected is None:
            expected = result.clone()
        entry["output_bytes_different"] = int((expected != result).sum())
        report["launches"].append(entry)
        _log(f"moe {entry}")
    used = report["launches"][1:3]
    report["ok"] = report["tactic"] == list(probe.tactic()) and all(
        not entry["allocations"]
        and entry["bytes_changed"] > 0
        and not entry["bytes_changed_past_the_end"]
        and not entry["output_bytes_different"]
        for entry in used
    )
    report["short_buffer_is_noticed"] = bool(report["launches"][3]["allocations"])
    return report


# ───── 反例 ─────


def overlapping(layout: Any, program: Program, listing: static.Listing) -> tuple[Any, str, str]:
    """把一块缓冲挪到另一块还活着的上面：(坏的排布, 被压的, 压上去的)。

    只弄坏一个浮点激活：被压的那块在它存活期间独占那段地址，所以挪过去的不会碰到别的，下标不会坏，
    GPU 不会访问越界。
    """
    activations = {
        listing.names[tensor.id]: tensor
        for tensor in program.tensors.values()
        if tensor.id in listing.names and tensor.kind == "activation" and tensor.dtype == "bf16"
    }
    written = {
        listing.names[program.storage_of(tensor)]: listing.positions[call.index]
        for call in reversed(program.calls)
        for _, tensor in call.writes
    }
    pool = [b for b in layout.in_region(static.memory_layout.POOL) if b.name in activations]
    pairs = [
        (victim, other)
        for victim in pool
        for other in pool
        if written.get(other.name) == other.first
        and victim.first < other.first
        and other.last < victim.last
        and other.bytes <= victim.bytes
    ]
    victim, other = max(pairs, key=lambda pair: (pair[1].bytes, pair[0].name, pair[1].name))
    offsets = {**layout.offsets, other.name: layout.offsets[victim.name]}
    return dataclasses.replace(layout, offsets=offsets), victim.name, other.name


# ───── 全部 ─────


def _bytes_by_region(layout: Any) -> dict[str, int]:
    return {region: layout.peak(region) for region in static.memory_layout.REGIONS}


def run(request: Mapping[str, Any], save: Callable[[dict[str, Any]], None]) -> bool:
    from profiling.profilers.energy import set_energy_enabled
    from profiling.program_exec.worker import _environment
    from reference_engines import autotune_guard

    autotune_guard.install()
    set_energy_enabled(False)
    (document,) = request["irs"]
    program = program_ir.substitute(program_ir.parse(document), request["substitutions"])
    program_ir.validate(program)
    program, skipped = without_unnamed_launches(engine_scale_layout(program))
    listing = static.Listing.of(request["listing"], document)
    if torch.cuda.get_device_name() != program.gpu_name:
        raise RuntimeError(f"IR 是给 {program.gpu_name} 导出的")
    torch.zeros(1, device="cuda")
    result: dict[str, Any] = {
        "environment": _environment(torch), "rows": program.batch.tokens,
        "skipped_without_operands": skipped, "stages": list(request["stages"]),
    }  # fmt: skip

    probe = MoeProbe()
    outside = [("start", outside_torch())]

    def preparing(message: str) -> None:
        outside.append((f"before {message}", outside_torch()))
        _log(message)

    executor = Executor.prepare(program, preparing)
    outside.append(("prepared", outside_torch()))
    result["outside_torch_while_preparing"] = outside
    initial_state = {
        storage: static.snapshot(value)
        for storage, value in executor.resident.items()
        if program.tensors[storage].kind == "request_state"
    }
    # 先占一大块再放掉：后面新分配的都从填过的空闲块里切，不会拿到驱动刚给的新页。
    del_me = torch.empty(8 << 30, dtype=torch.uint8, device="cuda")
    del del_me

    # ── 普通分配三遍 ──
    reference = Reference()
    meters = {"plain_first": MemoryMeter()}
    values = static.run_plain(
        executor, initial_state, pattern=_ONES, observe=reference.record,
        segment_for=meters["plain_first"].segment_for,
    )  # fmt: skip
    meters["plain_first"].close()
    final = {name: t.clone() for name, t in final_values(executor, values).items()}
    sizes, notes, unlisted = static.measured_sizes(executor, listing, values)
    del values
    _log("plain 1 done")
    against_zeros: list[dict[str, Any]] = []
    static.run_plain(
        executor, initial_state, pattern=_ZEROS,
        observe=reference.comparison(against_zeros, find_unwritten=True),
    )  # fmt: skip
    _log("plain 2 done")
    repeated: list[dict[str, Any]] = []
    meters["plain_warm"] = MemoryMeter()
    probe.keep = True
    values = static.run_plain(
        executor, initial_state, pattern=_ONES, observe=reference.comparison(repeated),
        segment_for=meters["plain_warm"].segment_for,
    )  # fmt: skip
    probe.keep = False
    meters["plain_warm"].close()
    _log("plain 3 done")
    unstable = sorted({entry["call"] for entry in repeated})
    result["plain"] = {
        "differs_when_repeated": repeated,
        "differs_with_other_free_memory": [
            entry for entry in against_zeros if entry["call"] not in unstable
        ],
        "bytes_no_kernel_wrote": reference.unwritten_bytes(program),
        "final": compare_final(final, final_values(executor, values)),
    }
    del values

    if "propagate" in request["stages"]:
        reached: list[dict[str, Any]] = []
        values = static.run_plain(
            executor, initial_state, pattern=_ONES,
            observe=reference.comparison(reached, replace=False),
        )  # fmt: skip
        result["propagate"] = {
            "differs": reached,
            "final": compare_final(final, final_values(executor, values)),
        }
        del values
        _log(f"propagate {[entry['call'] for entry in reached]} {result['propagate']['final']}")

    # ── 排布 ──
    declared = {call.label: listing.declared_bytes(call) for call in program.calls}
    moe_calls = [call for call in program.calls if call.key[0][0] == "nvfp4_fused_moe"]
    for call in moe_calls:
        needed, listed = probe.workspace_bytes(probe.tactic()), declared[call.label]["trtllm_moe"]
        result["moe_workspace"] = {
            "tactic": list(probe.tactic()), "bytes": needed, "declared": listed,
        }  # fmt: skip
        if listed is None or needed > listed:
            sizes[listing.workspaces(call)["trtllm_moe"]] = needed
    layout = static.memory_layout.lay_out(
        *static.memory_layout.buffers_of(listing.run, None, sizes)
    )
    static.memory_layout.check(layout)
    static.memory_layout.replay(listing.run, layout)
    result["layout"] = static.memory_layout.layout_json(layout)
    result["sizes_differ_from_listing"] = notes
    result["not_in_listing"] = unlisted
    result["declared_workspaces"] = declared
    _log(f"layout {_bytes_by_region(layout)}")
    save(result)

    # ── 静态地址三遍 ──
    memory = static.StaticMemory.allocate(executor, listing, layout)
    resident = {storage: memory.place(storage, v)[0] for storage, v in executor.resident.items()}
    result["static"] = {}
    ok = True
    for name, pattern, poison_dead in (
        ("filled 0xFF", _ONES, False),
        ("filled 0x00", _ZEROS, False),
        ("filled 0xFF, and again after its last use", _ONES, True),
    ):
        differences: list[dict[str, Any]] = []
        segment_for = static._plain_segments
        if not meters.get("static"):
            meters["static"] = MemoryMeter()
            segment_for = meters["static"].segment_for
        ran = static.run_static(
            executor, memory, resident, initial_state, pattern=pattern,
            observe=reference.comparison(differences), segment_for=segment_for,
            poison_dead=poison_dead,
        )  # fmt: skip
        meters["static"].close()
        failures = [entry for entry in differences if entry["call"] not in unstable]
        at_the_end = compare_final(final, final_values(executor, ran.values))
        result["static"][name] = {
            "failures": failures,
            "unstable_calls_that_differ": [e for e in differences if e["call"] in unstable],
            "final": at_the_end,
        }
        ok = ok and not failures and not any(at_the_end.values())
        _log(f"static {name}: {len(failures)} failures, final {at_the_end}")
    outputs = {f"{call.label}: {operand}" for call in program.calls for operand, _ in call.writes}
    result["copied_into_place"] = ran.copied
    result["written_in_place"] = sorted(
        entry
        for entry in outputs
        if not any(
            part.split(":")[0] == entry.split(": ")[1]
            for part in ran.copied.get(entry.split(": ")[0], ())
        )
    )
    result["workspaces_given_from_outside"] = sorted(memory.given_workspaces)
    result["memory"] = {name: meter.records for name, meter in meters.items()}
    result["static_matches_plain"] = ok
    save(result)

    if "moe" in request["stages"] and moe_calls:
        result["moe_external_workspace"] = moe_workspace(
            probe, declared[moe_calls[0].label]["trtllm_moe"]
        )
        ok = ok and result["moe_external_workspace"]["ok"]
        save(result)
    if "counterexample" in request["stages"]:
        broken, victim, other = overlapping(layout, program, listing)
        entry = {"overwritten": victim, "by": other, "rejected_by": []}
        for check in (
            lambda: static.memory_layout.check(broken),
            lambda: static.memory_layout.replay(listing.run, broken),
        ):
            try:
                check()
            except static.memory_layout.LayoutError as error:
                entry["rejected_by"].append(str(error))
        memory.layout = broken
        differences = []
        ran = static.run_static(
            executor, memory, resident, initial_state, pattern=_ONES,
            observe=reference.comparison(differences),
        )  # fmt: skip
        entry["differences"] = [e for e in differences if e["call"] not in unstable]
        entry["ok"] = bool(entry["differences"]) and len(entry["rejected_by"]) == 2
        result["counterexample"] = entry
        ok = ok and entry["ok"]
        _log(f"counterexample {entry}")
    result["autotuned"] = autotune_guard.tuned()
    result["ok"] = ok
    save(result)
    return ok


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()

    def save(result: dict[str, Any]) -> None:
        text = json.dumps(result, ensure_ascii=False, indent=1)
        arguments.output.write_text(text, encoding="utf-8")

    try:
        ok = run(json.loads(arguments.input.read_text(encoding="utf-8")), save)
    except Exception:
        _log(traceback.format_exc())
        raise SystemExit(1) from None
    _log(f"ok={ok}")
    if not ok:
        raise SystemExit("有核对没通过，见输出")


if __name__ == "__main__":
    main()
