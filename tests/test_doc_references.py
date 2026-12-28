"""Every repo file, `just` recipe and Rust symbol that a doc, skill or README names must exist.

Checked paths: relative links, paths that start with a top-level directory of this repo, every
`.rs` file, and a bare `.py` file name in a README. Files a run writes (`raw/run_meta.json`) and
files of other projects are not checked.
"""

import functools
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

# Reference -> why it does not have to exist in the checkout.
EXCEPTIONS: dict[str, str] = {
    "profiling/profile.db": "local measurement database, not in git",
    "presets/x.yaml": "placeholder preset in a command",
    "presets/predict_x.json": "placeholder preset in a command",
    "presets/unified_dense.yaml": "placeholder preset in a command",
    "presets/unified_moe.yaml": "placeholder preset in a command",
    "kind::mxf8f6f4": "PTX instruction modifier",
    "Interner::intern": "arrow symbol in a perf report",
    "Vec::from_iter": "standard library symbol in a perf report",
    "examples/benchmark.py": "file of a reference engine",
}

PATH_SUFFIXES = "rs|py|md|yaml|yml|json|toml|sh|tsv|csv|zst|db|proto|cu|cpp|h"
JUST_COMMAND = r"^\s*(?:\$ )?just ([a-z][a-z0-9_-]*)(?![\w*-])"
PLACEHOLDER = re.compile(r"[<>{}*$…]|\.\.\.|PRESET|NAME|\bfoo\b|\bmy_")
RUST_SYMBOL = re.compile(r"^(?:[A-Za-z_][A-Za-z0-9_]*::)+[A-Za-z_][A-Za-z0-9_]*(?:\(.*\))?!?$")
# Guides to other projects' source trees.
OTHER_PROJECTS = "skills/dev-llm-serving/references/"
# Rust paths that belong to the standard library or to another crate.
FOREIGN_ROOTS = {
    "std",
    "anyhow",
    "serde",
    "serde_json",
    "tokio",
    "pyo3",
    "arrow",
    "torch",
    "at",
    "c10",
    "cutlass",
}


@functools.cache
def tracked_files() -> frozenset[str]:
    listed = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    return frozenset(name for name in listed if (ROOT / name).exists())


@functools.cache
def tracked_directories() -> frozenset[str]:
    return frozenset(str(parent) for name in tracked_files() for parent in Path(name).parents)


def documents() -> list[str]:
    def is_document(name: str) -> bool:
        if not name.endswith(".md") or name.startswith(("doc/pr/", OTHER_PROJECTS)):
            return False
        return name.startswith(("doc/", "skills/")) or Path(name).name in {
            "README.md",
            "CALLING.md",
            "COST_TREE.md",
            "AGENTS.md",
            "CLAUDE.md",
            "CONTRIBUTING.md",
        }

    return sorted(name for name in tracked_files() if is_document(name))


@functools.cache
def submodules() -> tuple[str, ...]:
    """Their files are listed only in a checkout that has them."""
    return tuple(re.findall(r"^\s*path = (.+)$", (ROOT / ".gitmodules").read_text(), re.MULTILINE))


@functools.cache
def rust_identifiers() -> frozenset[str]:
    """Every identifier in the Rust sources, comments left out."""
    words: set[str] = set()
    for name in tracked_files():
        if name.endswith(".rs"):
            text = re.sub(r"//.*", "", (ROOT / name).read_text(errors="replace"))
            words.update(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", text))
            words.update(Path(name).with_suffix("").parts)
    return frozenset(words)


@functools.cache
def just_recipes() -> frozenset[str]:
    text = (ROOT / "justfile").read_text()
    return frozenset(re.findall(r"^([a-z][a-z0-9_-]*)(?: [^\n]*)?:(?!=)", text, re.MULTILINE))


def names_repo_path(path: str, document: str) -> bool:
    """Whether the text claims that `path` is a file or directory of this repo."""
    if path.startswith(("/", "~", ".", *submodules())):
        return False
    if re.fullmatch(r"trace/.*\.csv", path):  # downloaded or generated
        return False
    if "/" in path and path.split("/")[0] in tracked_directories():
        return True
    if path.endswith(".rs"):
        return True
    return "/" not in path and path.endswith(".py") and document.endswith("README.md")


def path_exists(reference: str, document: str) -> bool:
    """A path is written from the repo root, from the document, or as the tail of a tracked path."""
    reference = reference.rstrip("/").removeprefix("./")
    known = tracked_files() | tracked_directories()
    if reference in known:
        return True
    for base in (Path(document).parent, Path("simulator/src"), Path("simulator/engine/src")):
        if (ROOT / base / reference).exists():
            return True
    return any(name.endswith("/" + reference) for name in known)


def missing_references(document: str, text: str | None = None) -> list[str]:
    text = (ROOT / document).read_text() if text is None else text
    missing: list[str] = []

    def require(reference: str, exists: bool) -> None:
        if not exists and reference not in EXCEPTIONS and not PLACEHOLDER.search(reference):
            missing.append(reference)

    for target in re.findall(r"\]\(([^)\s]+)\)", text):
        target = target.split("#")[0]
        if target and "://" not in target and not target.startswith("mailto:"):
            require(target, (ROOT / document).parent.joinpath(target).exists())

    code = re.findall(r"`([^`\n]+)`", re.sub(r"```.*?```", "", text, flags=re.DOTALL))
    blocks = re.findall(r"```[^\n]*\n(.*?)```", text, re.DOTALL)
    for span in code:
        path = re.sub(r":\d[\d,-]*$", "", span)
        if re.fullmatch(rf"[\w./-]+(?:\.(?:{PATH_SUFFIXES})|/)", path):
            if names_repo_path(path, document):
                require(path, path_exists(path, document))
        elif RUST_SYMBOL.match(span):
            parts = re.sub(r"\(.*|!$", "", span).split("::")
            if parts[0] not in FOREIGN_ROOTS:
                named = [part for part in parts if part not in {"crate", "self", "super"}]
                require(span, all(part in rust_identifiers() for part in named))
    for block in blocks:
        for path in re.findall(rf"(?<![\w./~$}}-])([\w-]+/[\w./-]+\.(?:{PATH_SUFFIXES}))\b", block):
            if names_repo_path(path, document):
                require(path, path_exists(path, document))
    for commands in [*code, *blocks]:
        for recipe in re.findall(JUST_COMMAND, commands, re.MULTILINE):
            require(f"just {recipe}", recipe in just_recipes())
    return missing


@pytest.mark.parametrize("document", documents())
def test_references_exist(document: str) -> None:
    assert missing_references(document) == []


def test_a_stale_reference_is_found() -> None:
    text = (
        "`simulator/src/gone.rs` `just gone` `Gone::build` [link](gone.md)\n"
        "```bash\njust gone-too\n```\n"
    )
    assert sorted(missing_references("README.md", text)) == [
        "Gone::build",
        "gone.md",
        "just gone",
        "just gone-too",
        "simulator/src/gone.rs",
    ]


def test_exceptions_are_used() -> None:
    text = "\n".join((ROOT / name).read_text() for name in documents())
    assert [reference for reference in EXCEPTIONS if reference not in text] == []
