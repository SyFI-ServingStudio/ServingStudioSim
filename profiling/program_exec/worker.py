"""In the container: ``python -m profiling.program_exec.worker --input IN --output OUT``.

Input ``{irs, substitutions, mode, ...}``: ``irs`` has one program per rank of the TP group; with
more than one, each rank gets a process and a GPU. Output: every rank's measurements per call and a
description of the run; ``report.py`` adds the predictions on the host. ``mode``: ``smoke`` runs
each adapter once; ``layer`` also takes all timings.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
import traceback
from pathlib import Path
from typing import Any

from profiling.program_exec import ir as program_ir
from profiling.program_exec.adapters import find_adapter
from reference_engines import autotune_guard

_STARTED = time.time()


def _rank_label() -> str:
    from profiling.program_exec import group

    member = group.current()
    return "" if member is None else f" rank{member.rank}"


def _log(message: str) -> None:
    print(
        f"[program_exec{_rank_label()} +{time.time() - _STARTED:7.1f}s] {message}",
        file=sys.stderr,
        flush=True,
    )


def _environment(torch: Any) -> dict[str, Any]:
    from importlib.metadata import PackageNotFoundError, version

    def package(name: str) -> str | None:
        try:
            return version(name)
        except PackageNotFoundError:
            return None

    return {
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        **{name: package(name) for name in ("vllm", "flashinfer-python", "triton", "tilelang")},
    }


def _smoke_isolated(program: program_ir.Program) -> list[dict[str, Any]]:
    """Prepare each adapter once on its own, so one failure does not hide the others."""
    import torch

    results = []
    for key in dict.fromkeys(call.key for call in program.calls):
        call = next(call for call in program.calls if call.key == key)
        _log(f"smoke {key}")
        error = None
        try:
            find_adapter(key).prepare_call(torch, call, program.batch)
            torch.cuda.synchronize()
        except Exception:
            error = traceback.format_exc()
            _log(error)
        results.append({"key": key, "ok": error is None, "error": error})
        torch.cuda.empty_cache()
    return results


def _measure_program(program: program_ir.Program, request: dict[str, Any]) -> dict[str, Any]:
    import torch

    from profiling.profilers.cupti_kernel_profiler import CuptiKernelProfiler
    from profiling.program_exec import measure
    from profiling.program_exec.executor import Executor

    executor = Executor.prepare(program, _log)
    output: dict[str, Any] = {
        "memory_gib": torch.cuda.max_memory_allocated() / 2**30,
        "check_first": measure.timed(_log, "check", executor.check_once),
    }
    measure.warm_up(executor, 10)
    profiler = CuptiKernelProfiler()
    captured = measure.capture_segments(executor, profiler, clear_l2=False)
    pattern = [(key, record.name) for key, record in captured]
    if request["mode"] == "layer":
        iterations = request["iterations"]
        # With several ranks the whole burst is queued before the GPU is released: fewer repeats.
        repeats = 8 if len(request["irs"]) == 1 else 3
        serial, layer = measure.timed(
            _log,
            "serial",
            lambda: measure.measure_serial(
                executor,
                profiler,
                pattern,
                captures=max(4, iterations // (repeats - 1)),
                repeats=repeats,
            ),
        )
        output["layer"] = layer
        segments = {
            "serial": serial,
            "serial_clear_l2": measure.timed(
                _log,
                "serial, L2 cleared before each call",
                lambda: measure.measure_segments(
                    executor, profiler, iterations=iterations, clear_l2=True
                ),
            ),
            "serial_synced": measure.timed(
                _log,
                "serial, synchronized after each call",
                lambda: measure.measure_segments(
                    executor, profiler, iterations=iterations, clear_l2=False
                ),
            ),
        }
    else:
        # Only check that a back-to-back run splits into segments; keep no timings.
        measure.measure_serial(executor, profiler, pattern, captures=1, repeats=3)
        segments = {}
    output["check_last"] = executor.check_once()
    output["layout_differences"] = executor.layout_differences
    output["calls"] = [
        {
            "index": call.index,
            "segments": {
                label: {
                    "kernels": [name for key, name in pattern if key == (index, label)],
                    **{name: values.get((index, label)) for name, values in segments.items()},
                }
                for index, label in dict.fromkeys(key for key, _ in pattern)
                if index == call.index
            },
        }
        for call in program.calls
    ]
    return output


def _measure_isolated(
    program: program_ir.Program, repeats: int, output: dict[str, Any], *, collective: bool
) -> None:
    """Each call's ``isolated``: segment → time per repeat, for collectives only or all the others.

    A failing runner does not lose the other measurements; its isolated column stays empty.
    """
    import torch

    from profiling.program_exec import measure

    errors = output.setdefault("isolated_errors", {})
    for _ in range(repeats):
        known: dict[str, float] = {}
        for call, entry in zip(program.calls, output["calls"], strict=True):
            adapter = find_adapter(call.key)
            if not adapter.registered or adapter.collective != collective:
                continue
            for slot in call.slots:
                segment = "" if len(call.slots) == 1 else slot.kind
                name = f"{call.label} {slot.kind}/{slot.backend}"
                if name in errors:
                    continue
                measured = len(known)
                try:
                    time_ms = measure.measure_isolated(slot, known)
                except Exception as error:
                    errors[name] = str(error)
                    _log(f"isolated {name} FAILED: {error}")
                    continue
                entry.setdefault("isolated", {}).setdefault(segment, []).append(time_ms)
                if len(known) > measured:
                    _log(f"isolated {name}: {time_ms * 1000:.2f} us")
                    torch.cuda.empty_cache()


def _measure_rank(program: program_ir.Program, request: dict[str, Any]) -> dict[str, Any]:
    """All measurements of one rank."""
    autotune_guard.install()
    import torch

    from profiling.profilers.energy import set_energy_enabled

    set_energy_enabled(False)
    if torch.cuda.get_device_name() != program.gpu_name:
        raise RuntimeError(
            f"the IR was exported for {program.gpu_name}, this is {torch.cuda.get_device_name()}"
        )
    output: dict[str, Any] = {"rank": program.rank, "environment": _environment(torch)}
    if request["mode"] == "smoke":
        output["smoke"] = _smoke_isolated(program)
        if not all(result["ok"] for result in output["smoke"]):
            return output
    output.update(_measure_program(program, request))
    gc.collect()
    torch.cuda.empty_cache()
    if request["mode"] == "layer":
        # Isolated runs build their own operands: free the program's parameters and state first.
        _measure_isolated(program, request["isolated_repeats"], output, collective=False)
    output["autotuned"] = autotune_guard.tuned()
    return output


def _rank_entry(
    *, rank: int, world_size: int, programs: list[program_ir.Program], request: dict[str, Any]
) -> list[dict[str, Any]]:
    """One rank's process; every rank returns the whole group's results."""
    from profiling.program_exec import group

    member = group.start(rank, world_size)
    try:
        return member.gather(_measure_rank(programs[rank], request))
    finally:
        member.close()


def run(request: dict[str, Any]) -> dict[str, Any]:
    programs = [
        program_ir.substitute(program_ir.parse(document), request["substitutions"])
        for document in request["irs"]
    ]
    for program in programs:
        program_ir.validate(program)
    program_ir.validate_group(programs)
    if len(programs) == 1:
        ranks = [_measure_rank(programs[0], request)]
    else:
        from profiling.runners.comm._launcher import TorchMpLauncher

        # gloo to synchronize, nccl for GPU communication, like the registered all-reduce runner.
        launcher = TorchMpLauncher(len(programs), backend="cpu:gloo,cuda:nccl")
        ranks = launcher.run(_rank_entry, programs=programs, request=request)
        if request["mode"] == "layer":
            # Collective runners start their own processes: run once after the ranks exit, for all.
            _measure_isolated(programs[0], request["isolated_repeats"], ranks[0], collective=True)
            for program, output in zip(programs[1:], ranks[1:], strict=True):
                _copy_collectives(program, ranks[0], output)
    return {"environment": ranks[0]["environment"], "mode": request["mode"], "ranks": ranks}


def _copy_collectives(
    program: program_ir.Program, source: dict[str, Any], target: dict[str, Any]
) -> None:
    for call, measured, entry in zip(program.calls, source["calls"], target["calls"], strict=True):
        if find_adapter(call.key).collective:
            entry["isolated"] = measured.get("isolated", {})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    result = run(json.loads(arguments.input.read_text(encoding="utf-8")))
    arguments.output.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    _log(f"wrote {arguments.output}")
    if not all(entry["ok"] for rank in result["ranks"] for entry in rank.get("smoke", ())):
        raise SystemExit("an adapter failed the smoke test, see smoke in the output")


if __name__ == "__main__":
    main()
