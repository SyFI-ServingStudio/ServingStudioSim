"""Can the hand-written models (`simulator/src/{arch,worklet,op}`) be deleted as whole folders?

    uv run --no-sync python tools/check_handwritten_split.py            # references from the rest of the repo
    uv run --no-sync python tools/check_handwritten_split.py --compile  # delete them in a copy and compile it

The first lists every line outside the three folders that names an item inside them, and fails on any that is neither the
branch that picks the implementation (`BRANCHES`) nor test code. The second is the proof: in a temporary copy the three folders
are gone, except stubs of the builders those branches call, and `cargo check` passes.
"""

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "simulator/src"
FOLDERS = ("arch", "worklet", "op")
# Where a selector picks the hand-written builder over the DSL one. They import `arch::build` and nothing else.
BRANCHES = {"arch_selector/build.rs", *(f"deployment/{name}.rs" for name in ("afd", "pd", "pp", "unified"))}
REFERENCE = re.compile(r"\b(?:crate|simulator)::(?:\{[^;]*?\b)?(arch|worklet|op)::([\w:{][^;\n]*)")


def code_only(text: str) -> str:
    """`text` with comments blanked, so that line numbers stay."""
    return re.sub(r"//[^\n]*", "", text)


def test_start(path: Path, code: str) -> int:
    """Where the file's test code starts: a test file is all test code."""
    if "tests" in path.parts or path.stem.endswith("tests") or "#![cfg(test)]" in code:
        return 0
    module = re.search(r"#\[cfg\(test\)\]\s*(?:pub(?:\([^)]*\))? )?mod \w+ \{", code)
    return module.start() if module else len(code)


def references() -> tuple[list[str], list[str], list[str]]:
    """(branches, tests, others) as `file:line: reference`."""
    branches, tests, others = [], [], []
    files = [path for path in SOURCE.rglob("*.rs") if path.relative_to(SOURCE).parts[0] not in FOLDERS]
    files += [path for folder in ("tests", "benches", "examples") for path in (ROOT / folder).rglob("*.rs")]
    for path in sorted(files):
        name = str(path.relative_to(SOURCE)) if SOURCE in path.parents else str(path.relative_to(ROOT))
        code = code_only(path.read_text())
        tests_from = test_start(path, code)
        for match in REFERENCE.finditer(code):
            line = f"{name}:{code.count(chr(10), 0, match.start()) + 1}: {match[1]}::{match[2].strip()}"
            if match.start() >= tests_from:
                tests.append(line)
            elif name in BRANCHES and match[1] == "arch" and match[2].startswith("build"):
                branches.append(line)
            else:
                others.append(line)
    return branches, tests, others


def stubs() -> str:
    """`arch/build.rs` with the bodies gone and each return type a DSL one."""
    source = code_only((SOURCE / "arch/build.rs").read_text())
    called = "\n".join(code_only((SOURCE / name).read_text()) for name in BRANCHES)
    selector = code_only((SOURCE / "arch_selector/build.rs").read_text())
    speculative = selector[selector.index("pub fn build_speculative_iter_model") :]
    lines = ["#![allow(dead_code, unused_variables)]", "use std::sync::Arc;", "use anyhow::Result;"]
    lines += ["use crate::arch_selector::config::*;", "use crate::contract::*;", "use crate::timing::PerfApiBridge;"]
    lines += ["use crate::unison::model::qwen3_moe::layerwise::{UnisonQwen3AttnLayerwiseModel, UnisonQwen3FfnLayerwiseModel};"]
    lines += ["pub struct Whole { pub whole: Arc<dyn IterwiseUnifiedModel> }"]
    for name, arguments in re.findall(r"^pub fn (\w+)\(([^{]*?)\)\s*->", source, re.M):
        if not re.search(rf"\b{name}\b", called):
            continue
        if "AttnArchSel" in arguments:
            model = "UnisonQwen3AttnLayerwiseModel"
        elif "FfnArchSel" in arguments:
            model = "UnisonQwen3FfnLayerwiseModel"
        elif re.search(rf"\b{name}\(sel, gpu, name, bridge\)\?\s*\.whole", selector):
            model = "Whole"
        elif re.search(rf"\b{name}\(", speculative.split("\npub fn ")[0]):
            model = "Arc<dyn SpeculativeUnifiedModel>"
        else:
            model = "Arc<dyn IterwiseUnifiedModel>"
        lines.append(f"pub fn {name}({arguments}) -> Result<{model}> {{ unreachable!() }}")
    return "\n".join(lines) + "\n"


def compile_without() -> int:
    with tempfile.TemporaryDirectory(prefix="handwritten-split-") as directory:
        copy = Path(directory)
        skip = shutil.ignore_patterns("target", "logs", ".git", ".venv", "__pycache__", "node_modules", "*.db", "src.old")
        for entry in ("Cargo.toml", "Cargo.lock", "build.rs", ".cargo", "simulator", "analyzer", "benches", "examples", "tests", "gpu", "profiling/kernels", "alignment/load_generator/req-frontend"):
            source = ROOT / entry
            (copy / entry).parent.mkdir(parents=True, exist_ok=True)
            if source.is_dir():
                shutil.copytree(source, copy / entry, ignore=skip, symlinks=True)
            elif source.exists():
                shutil.copy(source, copy / entry)
        rust = copy / "simulator/src"
        for folder in FOLDERS:
            shutil.rmtree(rust / folder)
        (rust / "arch").mkdir()
        (rust / "arch/mod.rs").write_text("pub mod build;\n")
        (rust / "arch/build.rs").write_text(stubs())
        library = rust / "lib.rs"
        library.write_text(re.sub(r"^pub mod (worklet|op);\n", "", library.read_text(), flags=re.M))
        # The hand-written arms of the pipeline deployment read fields of the pipelines they build.
        pipeline = rust / "deployment/pp.rs"
        text = pipeline.read_text()
        start = text.index("    match arch {\n        sel @ IterArchSel::MinimaxM4Pp")
        text = text[:start] + '    bail!("no hand-written pipelines")\n' + text[text.index("\n}\n", start) + 1 :]
        pipeline.write_text(text)
        environment = {**os.environ, "CARGO_TARGET_DIR": str(ROOT / "target/handwritten-split")}
        command = ["cargo", "check", "-p", "simulator", "--lib", "--bins", "--message-format", "short"]
        done = subprocess.run(command, cwd=copy, env=environment, stderr=subprocess.PIPE, text=True)
        print("\n".join(line for line in done.stderr.splitlines() if "error" in line) or "compiles without the hand-written models")
        return done.returncode


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--compile", action="store_true", help="also compile a copy without the three folders")
    arguments = parser.parse_args()
    branches, tests, others = references()
    for title, lines in (("picks the implementation", branches), ("tests that build a hand-written model", tests), ("NOT ALLOWED", others)):
        print(f"{title}: {len(lines)}", *lines, sep="\n  ")
    code = compile_without() if arguments.compile else 0
    sys.exit(1 if others or code else 0)


if __name__ == "__main__":
    main()
