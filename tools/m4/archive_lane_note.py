"""Relocate a lane's root Markdown note while preserving its relative links."""
import os
from pathlib import Path
import re
import sys

destination = Path(sys.argv[1])


def relocate(match):
    target = match[1]
    path, anchor, fragment = target.partition("#")
    if not path or path.startswith(("/", "?")) or re.match(r"^[\w+.-]+:", path):
        return match[0]
    return "](" + os.path.relpath(path, destination.parent) + anchor + fragment


destination.write_text(re.sub(r"\]\(([^\s)<>]+)", relocate, sys.stdin.read()))
