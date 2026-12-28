"""How many ops in ``simulator/src/unison/op/`` can run on a GPU. CPU only, reads the source:

    python -m profiling.program_exec.coverage [--json]

An op is an ``OpDescription``; the L1 kernels its ``build`` constructs, directly or through a
composite op of ``unison/op/compound``, are the kinds it may launch. It is executable when
adapters cover all its kinds; an adapter for several kinds counts only when the op has all of
them. Ops with only ``elementwise`` are counted apart: they run a placeholder of the same byte
size unless the case's substitution table names a real kernel.

This is an upper bound: an adapter for any backend covers a kind, and it can still reject a shape
(such as multi-token decode). The executable backends of each kind are listed separately.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from profiling.db.registry import known_backends
from profiling.program_exec.adapters import ADAPTERS

SOURCE = Path(__file__).resolve().parents[2] / "simulator" / "src"
_SPEC_KIND = re.compile(
    r"impl(?:<[^{]*?>)? KernelSpec for (\w+?)Spec\b[^{]*\{.*?const KIND: KernelKind =\s*\"(\w+)\"",
    re.S,
)
_BUILD = re.compile(r"\b([A-Z]\w*?)(Kernel|Op)(?:::<[^>]*>)?::(?:build\w*|new)\(")
_IMPL = re.compile(r"^impl(?:<.*?>)? (?:\w+ for )?(\w+)", re.M)


def _blocks(text: str) -> list[tuple[str, str]]:
    """Top-level ``impl`` blocks: (first line, text). A top-level ``}`` starts its line."""
    return [
        (match.group(0), text[match.start() : text.find("\n}", match.start())])
        for match in _IMPL.finditer(text)
    ]


def kernel_kinds() -> dict[str, str]:
    """``Foo`` of ``FooSpec`` → kind."""
    kinds: dict[str, str] = {}
    for path in sorted((SOURCE / "timing" / "kernels").rglob("*.rs")):
        kinds.update(_SPEC_KIND.findall(path.read_text(encoding="utf-8")))
    return kinds


def _composite_ops() -> dict[str, str]:
    """Composite ops of ``unison/op/compound``: name → the source of all its impl blocks."""
    sources: dict[str, str] = {}
    for path in sorted((SOURCE / "unison" / "op" / "compound").rglob("*.rs")):
        for head, body in _blocks(path.read_text(encoding="utf-8")):
            name = re.search(r"(?:for )?(\w+)$", head).group(1)
            sources[name] = sources.get(name, "") + body
    return sources


def op_kinds() -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    """Each op (``file::OpDescription name``) → its kinds; second: kernel names of unknown kind."""
    kinds, composites = kernel_kinds(), _composite_ops()

    def resolve(source: str, seen: frozenset[str]) -> tuple[set[str], set[str]]:
        found, unknown = set(), set()
        for name, suffix in _BUILD.findall(source):
            if suffix == "Kernel":
                if name in kinds:
                    found.add(kinds[name])
                else:
                    unknown.add(name + suffix)
            elif name + suffix in composites and name + suffix not in seen:
                inner = resolve(composites[name + suffix], seen | {name + suffix})
                found |= inner[0]
                unknown |= inner[1]
        return found, unknown

    ops, unresolved = {}, {}
    for path in sorted((SOURCE / "unison" / "op").glob("*.rs")):
        for head, body in _blocks(path.read_text(encoding="utf-8")):
            if "OpDescription for" not in head:
                continue
            name = f"{path.stem}::{head.rsplit(' ', 1)[1].removesuffix('OpDescription')}"
            ops[name], missing = resolve(body, frozenset())
            if missing or not ops[name]:
                unresolved[name] = missing
    return ops, unresolved


def _executable(kinds: set[str]) -> bool:
    groups = [{kind for kind, _ in key} for key in ADAPTERS]
    return bool(kinds) and kinds == set().union(*(group for group in groups if group <= kinds))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", action="store_true")
    arguments = parser.parse_args()
    adapted = {kind for key in ADAPTERS for kind, _ in key}
    ops, unresolved = op_kinds()
    used = set().union(*ops.values())
    placeholders = sorted(name for name, kinds in ops.items() if kinds == {"elementwise"})
    executable = sorted(
        name for name, kinds in ops.items() if _executable(kinds) and name not in placeholders
    )
    pairs = {pair for key in ADAPTERS for pair in key}
    result = {
        "kinds_with_adapter": sorted(used & adapted),
        "kinds_without_adapter": {
            kind: sorted(name for name, kinds in ops.items() if kind in kinds)
            for kind in sorted(used - adapted)
        },
        "backends": {
            kind: {
                "with_adapter": sorted(backend for name, backend in pairs if name == kind),
                "registered": sorted(known_backends(kind)),
            }
            for kind in sorted(used & adapted)
        },
        "executable_ops": executable,
        "placeholder_ops": placeholders,
        "other_ops": {
            name: sorted(kinds - adapted)
            for name, kinds in ops.items()
            if name not in executable and name not in placeholders
        },
        "unresolved": {name: sorted(names) for name, names in unresolved.items()},
        "adapters": sorted(" + ".join("/".join(pair) for pair in key) for key in ADAPTERS),
    }
    if arguments.json:
        print(json.dumps(result, ensure_ascii=False, indent=1))
        return
    covered, total = len(result["kinds_with_adapter"]), len(used)
    print(f"kinds: {covered} / {total} ({covered / total:.0%}) have an adapter")
    print(
        f"ops: {len(executable)} / {len(ops)} ({len(executable) / len(ops):.0%}) have every kind; "
        f"{len(placeholders)} more have only an elementwise placeholder"
    )
    print("executable ops: " + ", ".join(executable))
    print("ops with only a placeholder: " + ", ".join(placeholders))
    print("kinds with an adapter (backends with one / registered backends):")
    for kind, backends in result["backends"].items():
        names = ", ".join(backends["with_adapter"])
        print(
            f"  {kind}: {len(backends['with_adapter'])} / {len(backends['registered'])} ({names})"
        )
    print("kinds without an adapter (ops that use them):")
    for kind, users in result["kinds_without_adapter"].items():
        print(f"  {kind}: {', '.join(users)}")
    if unresolved:
        print("ops whose kinds the source does not all reveal:")
        for name, names in result["unresolved"].items():
            print(f"  {name}: {', '.join(names) or 'no kernel build found'}")


if __name__ == "__main__":
    main()
