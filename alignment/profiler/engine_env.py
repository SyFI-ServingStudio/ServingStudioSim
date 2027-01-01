"""The part of this process's environment an engine server is started with.

nsys records the whole environment of the process it profiles in the
`.nsys-rep`, where it cannot be removed afterwards (and that of every other
process it can see: `nsys_capture.private_processes`). A shell that exports API
keys for other tools would put them into every report, so the engine gets what
an engine, its libraries or its compilers read, and nothing else. A variable
that is not listed here but that a capture needs belongs in the config's
`python_runtime.environment`, which also puts it on record.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping

_NAMES = frozenset(
    {
        # process basics
        "PATH", "HOME", "USER", "LOGNAME", "LANG", "LANGUAGE", "TZ", "TMPDIR", "XDG_CACHE_HOME",
        # linking and just-in-time compilation
        "LD_LIBRARY_PATH", "LD_PRELOAD", "LIBRARY_PATH", "CPATH", "CC", "CXX", "GDRCOPY_HOME",
    }
)  # fmt: skip
_PREFIXES = (
    "LC_", "PYTHON", "MALLOC_",
    # CPU threading
    "OMP_", "GOMP_", "KMP_", "MKL_", "OPENBLAS_", "NUMBA_",
    # GPU stacks and communication
    "CUDA", "NVIDIA_", "NVCC_", "NCCL_", "GLOO_", "UCX_", "UCC_",
    "ROCM_", "ROCR_", "HIP_", "HSA_", "RCCL_",
    # frameworks, kernel libraries and the engines
    "TORCH", "PYTORCH_", "TRITON_", "FLASHINFER_", "DG_", "HF_", "TRANSFORMERS_", "TOKENIZERS_",
    "VLLM_", "SGLANG_", "VIBESIM_", "MOESIM_",
)  # fmt: skip
#: A credential, whatever its prefix (`HF_TOKEN`, `VLLM_API_KEY`). A captured
#: server is unauthenticated on the loopback and reads local weights.
_CREDENTIAL = re.compile(r"(?:^|_)(?:TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIALS?|KEY)(?:_|$)")


def engine_environment(environ: Mapping[str, str] | None = None) -> dict[str, str]:
    """`environ` (default: this process's), less what no engine reads and every credential."""
    return {
        name: value
        for name, value in (os.environ if environ is None else environ).items()
        if (name in _NAMES or name.startswith(_PREFIXES)) and not _CREDENTIAL.search(name)
    }
