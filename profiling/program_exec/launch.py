"""宿主机入口。

    python -m profiling.program_exec.launch export CASE.json --output DIR [--set NAME=VALUE ...]
    python -m profiling.program_exec.launch run DIR --mode smoke|layer
    python -m profiling.program_exec.launch static DIR compare [moe] [propagate] [counterexample]
    python -m profiling.program_exec.launch report DIR

``export``（CPU）建 simulator，每个 rank 写一份 ``DIR/ir.rank<r>.json``，并做不碰 GPU 的检查；
``run``（Slurm 作业里）在 case 指定的 profiler 镜像里执行（每个 rank 一个进程、一张卡），写
``DIR/<mode>.json``；``static``（同样在作业里，单卡）按静态地址执行并和普通分配逐位比较
（``static_run.py``），写 ``DIR/static.<阶段>.json``；``report``（CPU）写
``DIR/comparison.{json,md}``。
实测只写到 DIR，不进 profile_db。
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from profiling.program_exec import ir as program_ir

REPO_ROOT = Path(__file__).resolve().parents[2]


def export(case_path: Path, directory: Path, overrides: dict[str, str]) -> None:
    from launcher.exec import _build_subprocess_env, binary_path, cargo_build

    case = json.loads(case_path.read_text(encoding="utf-8"))
    case["export"].update(overrides)
    options = dict(case["export"])
    options["token_corpus_file"] = str(Path(options["token_corpus_file"]).expanduser())
    directory.mkdir(parents=True, exist_ok=True)
    arguments = [f"--{name.replace('_', '-')}={value}" for name, value in options.items()]
    if not cargo_build("release", build_analyzer=False):
        raise SystemExit("simulator 编译失败")
    binary, environment = binary_path("release"), _build_subprocess_env()
    for stale in (*directory.glob("ir.rank*.json"), *directory.glob("listing.rank*.json")):
        stale.unlink()
    for rank in range(int(options["tp_size"])):
        output = directory / f"ir.rank{rank}.json"
        subprocess.run(
            [
                binary,
                "unison-export",
                *arguments,
                f"--rank={rank}",
                f"--output={output}",
                f"--listing={directory / f'listing.rank{rank}.json'}",
            ],
            cwd=REPO_ROOT,
            env=environment,
            check=True,
        )
    (directory / "case.json").write_text(
        json.dumps(case, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    program = _programs(directory)[0]
    for call in program.calls:
        kernels = " + ".join(f"{slot.kind}/{slot.backend}" for slot in call.slots)
        print(f"{call.label:44s} {kernels}{'  [占位]' if call.is_placeholder else ''}")
    if unused := program_ir.unused_substitutions(program, case["substitutions"]):
        print(f"替换表里这个程序没用到的：{', '.join(unused)}")


def _ir_paths(directory: Path) -> list[Path]:
    """每个 rank 一份，按 rank 排。"""
    count = len(list(directory.glob("ir.rank*.json")))
    return [directory / f"ir.rank{rank}.json" for rank in range(count)]


def _programs(directory: Path) -> list[program_ir.Program]:
    """各 rank 换掉占位、检查过的程序。"""
    case = json.loads((directory / "case.json").read_text(encoding="utf-8"))
    programs = [
        program_ir.substitute(program_ir.load(path), case["substitutions"])
        for path in _ir_paths(directory)
    ]
    for program in programs:
        program_ir.validate(program)
    program_ir.validate_group(programs)
    return programs


def worker_environment(program: program_ir.Program) -> dict[str, str]:
    """程序里每个注册的 kernel 要求的 worker 环境之并；互相矛盾就拒绝。autotune 一律允许并持久化：
    这里的预热就是有意的调优。"""
    from profiling.db.registry import find_kernel_profiler_spec
    from profiling.program_exec.adapters import find_adapter

    environment = {"VIBESIM_AUTOTUNE": "allow"}
    for call in program.calls:
        if not find_adapter(call.key).registered:
            continue
        for slot in call.slots:
            spec = find_kernel_profiler_spec(slot.kind, slot.backend)
            for name, value in dict(spec.worker_env or ()).items():
                if environment.setdefault(name, value) != value:
                    raise ValueError(
                        f"{call.label}：worker 环境 {name} 冲突（{environment[name]} / {value}）"
                    )
    return environment


def _needs_imex_channel(program: program_ir.Program) -> bool:
    """有没有 kernel 要分配跨卡的 fabric 内存。"""
    from profiling.db.registry import find_kernel_profiler_spec
    from profiling.program_exec.adapters import find_adapter

    return any(
        find_kernel_profiler_spec(slot.kind, slot.backend).imex_channel
        for call in program.calls
        if find_adapter(call.key).registered
        for slot in call.slots
    )


def _in_container(
    directory: Path,
    module: str,
    request: Mapping[str, Any],
    output_name: str,
) -> int:
    """在 case 指定的镜像里跑一个 worker 模块，结果写到 ``directory/output_name``；返回退出码。"""
    from profiling.exec.env import ContainerProfileEnv, resolve_profile_env
    from profiling.exec.local import _container_worker_command

    if "SLURM_JOB_ID" not in os.environ:
        raise SystemExit("run 要在 Slurm 作业里执行")
    case: Mapping[str, Any] = json.loads((directory / "case.json").read_text(encoding="utf-8"))
    programs = _programs(directory)
    environment = resolve_profile_env(case["profile_env"])
    if not isinstance(environment, ContainerProfileEnv):
        raise SystemExit(f"{case['profile_env']} 解析成宿主机环境；这里只在 profiler 镜像里跑")
    environment.validate()
    request = {
        "irs": [json.loads(path.read_text(encoding="utf-8")) for path in _ir_paths(directory)],
        "substitutions": case["substitutions"],
        **request,
    }
    with tempfile.TemporaryDirectory(dir=directory) as exchange:
        (Path(exchange) / "input.json").write_text(json.dumps(request), encoding="utf-8")
        command, process_environment = _container_worker_command(
            environment,
            list(range(len(programs))),
            Path(exchange),
            worker_env=worker_environment(programs[0]),
            imex_channel=_needs_imex_channel(programs[0]),
            worker_arguments=(
                "-m",
                module,
                "--input",
                "/io/input.json",
                "--output",
                "/io/output.json",
            ),
        )
        print(f"image {environment.image}", file=sys.stderr, flush=True)
        completed = subprocess.run(command, env=process_environment, check=False)
        output = Path(exchange) / "output.json"
        if output.exists():
            result = json.loads(output.read_text(encoding="utf-8"))
            result["environment"]["image"] = environment.image
            (directory / output_name).write_text(
                json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8"
            )
    return completed.returncode


def run(directory: Path, mode: str, iterations: int, isolated_repeats: int) -> None:
    request = {"mode": mode, "iterations": iterations, "isolated_repeats": isolated_repeats}
    if code := _in_container(directory, "profiling.program_exec.worker", request, f"{mode}.json"):
        raise SystemExit(code)


def static(directory: Path, stages: list[str]) -> None:
    listing = json.loads((directory / "listing.rank0.json").read_text(encoding="utf-8"))
    request = {"listing": listing, "stages": stages}
    name = f"static.{'-'.join(stages)}.json"
    if code := _in_container(directory, "profiling.program_exec.static_run", request, name):
        raise SystemExit(code)


def report(directory: Path) -> None:
    from profiling.db.layout import DEFAULT_ROOT
    from profiling.program_exec import report as program_report

    measured = json.loads((directory / "layer.json").read_text(encoding="utf-8"))
    comparisons = [
        program_report.compare(program, rank, DEFAULT_ROOT)
        for program, rank in zip(_programs(directory), measured["ranks"], strict=True)
    ]
    print(program_report.write(comparisons, directory))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    export_parser = commands.add_parser("export")
    export_parser.add_argument("case", type=Path)
    export_parser.add_argument("--output", type=Path, required=True)
    export_parser.add_argument(
        "--set", action="append", default=[], metavar="NAME=VALUE", help="覆盖 case 的 export 参数"
    )
    run_parser = commands.add_parser("run")
    run_parser.add_argument("directory", type=Path)
    run_parser.add_argument("--mode", choices=("smoke", "layer"), required=True)
    run_parser.add_argument("--iterations", type=int, default=140)
    run_parser.add_argument("--isolated-repeats", type=int, default=3)
    static_parser = commands.add_parser("static")
    static_parser.add_argument("directory", type=Path)
    static_parser.add_argument(
        "stages",
        nargs="+",
        choices=("compare", "moe", "propagate", "counterexample"),
        help="见 static_run.py",
    )
    report_parser = commands.add_parser("report")
    report_parser.add_argument("directory", type=Path)
    arguments = parser.parse_args()
    match arguments.command:
        case "export":
            overrides = dict(setting.split("=", 1) for setting in arguments.set)
            export(arguments.case, arguments.output.resolve(), overrides)
        case "run":
            run(
                arguments.directory.resolve(),
                arguments.mode,
                arguments.iterations,
                arguments.isolated_repeats,
            )
        case "static":
            static(arguments.directory.resolve(), arguments.stages)
        case "report":
            report(arguments.directory.resolve())


if __name__ == "__main__":
    main()
