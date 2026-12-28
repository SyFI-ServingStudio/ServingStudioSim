"""Run or record the arch goldens (README.md here): one process per test, several at once.

One process with many test threads is not faster than one thread, because every price query takes the embedded Python
interpreter's lock.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PACKAGES = ("language", "op", "model-*", "simulator")
MODULES = ("language::", "op::", "model::", "arch_selector::", "commands::export_case", "commands::trace_case")
# Timing printouts and trace exports compare nothing; `eval_*` are manual evaluations of the exchange model.
SKIPPED = ("time", "export", "::eval_")
# Of a failing test's output: some tests print whole kernel configs.
MOST_LINES, LONGEST_LINE = 200, 600


def build() -> dict[str, str]:
    """Each crate's test binary, by crate: optimized a little, because a debug one takes minutes for the priced tests."""
    packages = [word for package in PACKAGES for word in ("-p", package)]
    command = ["cargo", "test", "--profile", "golden", *packages, "--lib", "--test", "compiler", "--no-run", "--message-format=json-render-diagnostics"]
    done = subprocess.run(command, cwd=ROOT, stdout=subprocess.PIPE, text=True)
    if done.returncode:
        sys.exit(done.returncode)
    messages = map(json.loads, done.stdout.splitlines())
    return {message["target"]["name"]: message["executable"] for message in messages if message["reason"] == "compiler-artifact" and message["executable"]}


def list_tests(crate: str, binary: str, env: dict[str, str]) -> list[tuple[str, str, str]]:
    """(path, binary, name in it) of each test. The tests of the crate `op` have paths in `op::`, those of `model_x` in `model::x::`."""
    listed = subprocess.run([binary, "--list"], cwd=ROOT, env=env, capture_output=True, text=True, check=True).stdout
    prefix = {"simulator": "", "compiler": "language::"}.get(crate, crate.replace("model_", "model::", 1) + "::")
    return [(prefix + name, binary, name) for name in re.findall(r"^(\S+): test$", listed, re.M)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true", help="write the files instead of checking them")
    parser.add_argument("--filter", default="", help="only tests whose path contains this")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    # The tests read profiles, never measure: without a visible GPU a missing row fails instead of being profiled.
    env = {**os.environ, "PYTHONPATH": str(ROOT), "CUDA_VISIBLE_DEVICES": ""}
    env.pop("UPDATE_ARCH_GOLDEN", None)
    if args.record:
        env["UPDATE_ARCH_GOLDEN"] = "1"
    tests = [test for crate, binary in build().items() for test in list_tests(crate, binary, env)]
    tests = [test for test in tests if test[0].startswith(MODULES) and args.filter in test[0] and not any(word in test[0] for word in SKIPPED)]
    # The slowest first, so that they do not run alone at the end.
    tests.sort(key=lambda test: "deployment_tests" not in test[0])

    def run(test: tuple[str, str, str]) -> tuple[str, int, float, str]:
        path, binary, name = test
        start = time.monotonic()
        done = subprocess.run([binary, "--exact", name, "--include-ignored", "--nocapture"], cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        return path, done.returncode, time.monotonic() - start, done.stdout

    failed, opened, rounding = [], set(), [0.0]
    with ThreadPoolExecutor(args.workers) as pool:
        for test, code, seconds, output in pool.map(run, tests):
            print(f"{'ok  ' if code == 0 else 'FAIL'} {seconds:6.1f} s  {test}", flush=True)
            print("".join(re.findall(r"^note: (?!run with).*\n", output, re.M)), end="")
            opened.update(re.findall(r"^golden (\S+):", output, re.M))
            rounding += map(float, re.findall(r"f32 totals within ([0-9.]+) epsilon", output))
            if code:
                failed.append(test)
                print("\n".join(line[:LONGEST_LINE] for line in output.splitlines()[-MOST_LINES:]))
            elif args.record:
                # From `golden <name>: ... changed` on: the lines that say what the recording changed.
                print("".join(re.findall(r"^golden .*\n(?:(?:── |    ).*\n)*", output, re.M)), end="")

    files = {str(path.relative_to(HERE)).removesuffix(".json.zst") for path in HERE.rglob("*.json.zst")}
    unopened = sorted(files - opened) if not args.filter and not failed else []
    for name in unopened:
        print(f"no test opens {name}.json.zst: delete it")
    size = sum(path.stat().st_size for path in HERE.rglob("*.json.zst"))
    print(f"{len(tests)} tests, {len(failed)} failed; {len(files)} golden files, {size / 1e6:.2f} MB; f32 totals within {max(rounding)} epsilon")
    sys.exit(bool(failed or unopened))


if __name__ == "__main__":
    main()
