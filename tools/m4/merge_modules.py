"""Resolve additive public Rust module declarations in lane merge conflicts."""
from pathlib import Path
import re
import subprocess

modules = re.compile(r"(?:pub(?:\(crate\))? )?mod [a-z0-9_]+;")
hunk = re.compile(r"^<<<<<<< [^\n]*\n(.*?)^=======\n(.*?)^>>>>>>> [^\n]*\n", re.M | re.S)

for name in subprocess.check_output(["git", "diff", "--name-only", "--diff-filter=U"], text=True).splitlines():
    path = Path(name)
    if path.name != "mod.rs":
        continue
    text = path.read_text()

    def merge(match):
        lines = [line for side in match.groups() for line in side.splitlines() if line.strip()]
        if lines and all(modules.fullmatch(line.strip()) for line in lines):
            return "\n".join(dict.fromkeys(lines)) + "\n"
        return match.group()

    merged = hunk.sub(merge, text)
    if merged != text and "<<<<<<<" not in merged:
        path.write_text(merged)
        subprocess.run(["git", "add", "--", name], check=True)
