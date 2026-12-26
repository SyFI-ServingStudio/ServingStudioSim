"""Frozen H16 and H128 kernels for small verification batches on SM100a and SM103a.

Their CUDA parts (``h16_small_verify/attention.cu``, ``h128_parallel_split/merge.cu``)
are built from source on first use by :func:`native_library`.
"""

from __future__ import annotations

import fcntl
import hashlib
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

ARCHS = ("100a", "103a")


def native_library(source: Path, flags: tuple[str, ...]) -> Path:
    """Build ``source`` into a shared library for SM100a and SM103a, cached by content.

    The cache key covers the source bytes, the flags and the nvcc version, so an
    edited kernel or another toolkit rebuilds. Concurrent workers share one build.
    """

    nvcc = shutil.which("nvcc") or str(Path(os.getenv("CUDA_HOME", "/usr/local/cuda")) / "bin/nvcc")
    gencode = tuple(f"-gencode=arch=compute_{arch},code=sm_{arch}" for arch in ARCHS)
    command = (*flags, *gencode, "-Xcompiler=-fPIC", "--shared")
    digest = hashlib.sha256(subprocess.check_output([nvcc, "--version"]))
    digest.update(repr(command).encode())
    digest.update(source.read_bytes())
    root = Path(os.getenv("TORCH_EXTENSIONS_DIR", str(Path.home() / ".cache/torch_extensions")))
    folder = root / "sparse_shared_kv_small" / f"{source.stem}-{digest.hexdigest()[:24]}"
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / f"{source.stem}.so"
    with (folder / "build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not dest.exists():
            with tempfile.TemporaryDirectory(dir=folder) as tmp:
                output = Path(tmp) / dest.name
                subprocess.run([nvcc, *command, str(source), "-o", str(output)], check=True)
                os.replace(output, dest)
    return dest
