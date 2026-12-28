"""``simulator/src/unison/op/`` 里的 op 有多少能在 GPU 上执行。CPU，只读源码：

    python -m profiling.program_exec.coverage [--json]

一个 op 是一个 ``OpDescription``；它的 ``build`` 建出的 L1 kernel 就是它可能发射的 kind。直接建的和
经 ``unison/op/compound`` 的复合 op 建的都算。它的 kind 全都由适配器覆盖才算能执行；几个 kind 合成的适配器
只在 op 有这全部几个 kind 时才算。只有 ``elementwise`` 的 op 另算：它执行的是字节数相同的占位，除非
case 的替换表给出真实 kernel。

这是上限：一个 kind 有任意一个 backend 的适配器就算有，适配器仍可能拒绝没支持的形状（例如多 token 的
decode）。每个 kind 有几个 backend 能执行单独列出。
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
    """顶层 ``impl`` 块：(首行, 内容)。源码里顶层的 ``}`` 都在行首。"""
    return [
        (match.group(0), text[match.start() : text.find("\n}", match.start())])
        for match in _IMPL.finditer(text)
    ]


def kernel_kinds() -> dict[str, str]:
    """``FooSpec`` 的 Foo → kind。"""
    kinds: dict[str, str] = {}
    for path in sorted((SOURCE / "timing" / "kernels").rglob("*.rs")):
        kinds.update(_SPEC_KIND.findall(path.read_text(encoding="utf-8")))
    return kinds


def _composite_ops() -> dict[str, str]:
    """``unison/op/compound`` 的复合 op 名 → 它全部 impl 块的源码。"""
    sources: dict[str, str] = {}
    for path in sorted((SOURCE / "unison" / "op" / "compound").rglob("*.rs")):
        for head, body in _blocks(path.read_text(encoding="utf-8")):
            name = re.search(r"(?:for )?(\w+)$", head).group(1)
            sources[name] = sources.get(name, "") + body
    return sources


def op_kinds() -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    """每个 op（``文件::OpDescription 名``）→ 它的 kind；第二个是认不出 kind 的 kernel 名。"""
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
    print(f"kind：{covered} / {total}（{covered / total:.0%}）有适配器")
    print(
        f"op：{len(executable)} / {len(ops)}（{len(executable) / len(ops):.0%}）的 kind 全都有；"
        f"另有 {len(placeholders)} 个只有 elementwise 占位"
    )
    print("能执行的 op：" + ", ".join(executable))
    print("只有占位的 op：" + ", ".join(placeholders))
    print("有适配器的 kind（有适配器的 backend 数 / 注册的 backend 数）：")
    for kind, backends in result["backends"].items():
        names = ", ".join(backends["with_adapter"])
        print(
            f"  {kind}: {len(backends['with_adapter'])} / {len(backends['registered'])}（{names}）"
        )
    print("没有适配器的 kind（用到它的 op）：")
    for kind, users in result["kinds_without_adapter"].items():
        print(f"  {kind}: {', '.join(users)}")
    if unresolved:
        print("读源码认不出全部 kind 的 op：")
        for name, names in result["unresolved"].items():
            print(f"  {name}: {', '.join(names) or '没找到 kernel 的 build'}")


if __name__ == "__main__":
    main()
