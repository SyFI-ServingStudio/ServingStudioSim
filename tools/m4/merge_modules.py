"""Union complete additive declarations in the Rust and profiling module lists."""
from pathlib import Path
import re
import subprocess

# Match whole declarations. Splitting a multiline re-export into its individual
# lines could move a type into a different module's use group.
rust_decl = re.compile(
    r"(?:pub(?:\(crate\))?\s+)?mod\s+\w+;"
    r"|pub use [\w:]+(?:(?:\{[\w\s,]+\})?);"
)
python_import = re.compile(r"\w+,[ \t]*(?:# noqa: F401)?")
hunk = re.compile(r"^<<<<<<< [^\n]*\n(.*?)^=======\n(.*?)^>>>>>>> [^\n]*\n", re.M | re.S)


def declarations(side, pattern):
    found = []
    pos = 0
    while side[pos:].strip():
        leading = re.match(r"\s*", side[pos:]).group()
        pos += len(leading)
        match = pattern.match(side, pos)
        if match is None:
            return None
        # Preserve indentation on Python imports and multiline Rust formatting.
        found.append(leading.split("\n")[-1] + match.group())
        pos = match.end()
    return found


def union_rust(decls):
    merged = {}
    for decl in decls:
        module = re.fullmatch(r"(?:pub(?:\(crate\))? )?mod (\w+);", decl)
        if module:
            key = ("mod", module[1])
            if key in merged and merged[key] != decl:
                return None
            merged[key] = decl
            continue
        export = re.fullmatch(r"pub use ((?:\w+::)+)(?:\{([\w\s,]+)\}|(\w+));", decl)
        if not export:
            merged[("verbatim", decl)] = decl
            continue
        key = ("use", export[1])
        if key in merged:
            previous = re.findall(r"\w+", merged[key][len("pub use " + export[1]):])
            incoming = re.findall(r"\w+", export[2] or export[3])
            names = list(dict.fromkeys(previous + incoming))
            merged[key] = "pub use " + export[1] + "{" + ", ".join(names) + "};"
        else:
            merged[key] = decl
    return list(merged.values())


for name in subprocess.check_output(
    ["git", "diff", "--name-only", "--diff-filter=U"], text=True
).splitlines():
    path = Path(name)
    if path.name == "mod.rs":
        pattern = rust_decl
    elif name == "profiling/kernels/__init__.py":
        pattern = python_import
    else:
        continue
    original = path.read_text()

    def merge(match):
        left, right = (declarations(side, pattern) for side in match.groups())
        if left is None or right is None:
            return match.group()
        unique = list(dict.fromkeys(left + right))
        if pattern is rust_decl:
            unique = union_rust(unique)
            if unique is None:
                return match.group()
        return "\n".join(unique) + "\n"

    merged = hunk.sub(merge, original)
    if merged != original and "<<<<<<<" not in merged:
        path.write_text(merged)
        subprocess.run(["git", "add", "--", name], check=True)
