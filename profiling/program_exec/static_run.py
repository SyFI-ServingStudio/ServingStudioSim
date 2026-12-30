"""In the container: ``python -m profiling.program_exec.static_run --input IN --output OUT``.

Checks execution at static addresses and measures workspaces, on one rank. ``stages``:

- ``compare`` (always): three runs with normal allocation and three at static addresses; every
  call's outputs, the output ports and the request state are compared bit by bit.

  Free memory is filled with 0xFF in normal runs 1 and 3 and with 0x00 in run 2. A call that differs
  between 1 and 3 is not deterministic: it is listed apart and its outputs are replaced by run 1's,
  so later calls still compare bit by bit. One that differs only in 2 reads memory nobody wrote. A
  byte that is 0xFF in 1 and 0x00 in 2 was not written by the kernel: counted, not compared. The
  static runs fill the pool with 0xFF; 0x00; and 0xFF again after each buffer's last use.
- ``moe``: the fused MoE's workspace size and tactic, and whether a given workspace is really used.
- ``propagate``: one more normal run that keeps the outputs of the non-deterministic calls, to see
  how far the differences travel.
- ``counterexample``: put one buffer on top of another live one; the comparison must fail.

Memory per launch comes from torch's counters, outside torch from the driver's used memory. Results
are written after every stage.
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


# ───── Program ─────


def engine_scale_layout(program: Program) -> Program:
    """Write the routed experts' input scale column-major.

    The IR has the priced row's ``ue8m0_row_major``, which needs an extra transpose copy; vLLM
    5629b2614 writes it column-major, so its transpose is already contiguous.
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
    """Drop placeholders without operands: (program, dropped). One with operands is an error."""
    skipped = []
    for call in program.calls:
        if not call.is_placeholder:
            continue
        if call.reads or call.writes:
            raise program_ir.ProgramError(
                f"{call.label} has operands, but no adapter for its real kernel"
            )
        skipped.append(call.label)
    calls = tuple(call for call in program.calls if not call.is_placeholder)
    return dataclasses.replace(program, calls=calls), skipped


# ───── Comparison ─────


@dataclasses.dataclass
class Reference:
    """Each call's outputs in normal run 1, and the bytes that no kernel wrote."""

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
        """Observer that records bit differences in ``differences``; ``replace`` restores them."""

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
    """For integer outputs (selected indices): whether each row is the same after sorting."""
    if expected.dtype not in (torch.int32, torch.int64) or expected.dim() != 2:
        return None
    return bool(torch.equal(expected.sort(dim=1).values, actual.sort(dim=1).values))


def final_values(executor: Executor, values: Mapping[int, Value]) -> dict[str, Any]:
    """The output ports (the final hidden states among them) and the request state."""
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
    """Name → bytes that differ."""

    def flat(tensor: Any) -> Any:
        return tensor.contiguous().view(torch.uint8)

    return {name: int((flat(t) != flat(actual[name])).sum()) for name, t in expected.items()}


# ───── Memory ─────


def outside_torch() -> int:
    """Used memory, per the driver, outside torch's caching allocator: context, code, libraries.

    The driver reports it in units of 2 MiB.
    """
    free, total = torch.cuda.mem_get_info()
    return total - free - torch.cuda.memory_reserved()


class MemoryMeter:
    """Wraps each launch and records its torch allocations. Synchronizes before and after."""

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
                    # Still there after the launch: the function's own outputs and library caches.
                    "retained": retained,
                    "peak": peak,
                    "peak_beyond_retained": peak - max(retained, 0),
                    # Each allocation as rounded by the allocator.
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
    """Records the tactic FlashInfer picks for the fused MoE and all arguments of one real call."""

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
    """Pass a workspace in: a big one is used, a small one is silently replaced by an allocation."""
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


# ───── Counterexample ─────


def overlapping(layout: Any, program: Program, listing: static.Listing) -> tuple[Any, str, str]:
    """Move a buffer onto another live one: (broken layout, overwritten, overwriting).

    Only one float activation is damaged: the victim owns those addresses while it is live, so the
    moved buffer touches nothing else, indices stay valid and the GPU makes no illegal access.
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


# ───── Everything ─────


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
        raise RuntimeError(f"the IR was exported for {program.gpu_name}")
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
    # Take and release a big block: later allocations come from filled free blocks, not new pages.
    del_me = torch.empty(8 << 30, dtype=torch.uint8, device="cuda")
    del del_me

    # ── Three runs with normal allocation ──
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

    # ── Layout ──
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

    # ── Three runs at static addresses ──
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
        raise SystemExit("a check failed, see the output")


if __name__ == "__main__":
    main()
