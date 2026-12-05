"""Sync each M4 attention phase with the merged sparse-attention registry."""
import json
from pathlib import Path
import re

from profiling.db.registry import known_backends

source = Path("simulator/src/arch/minimax_m4_ep_moe_dspark.rs")
text = source.read_text()
phases = {"decode": [], "prefill": []}
for backend in sorted(known_backends("sparse_shared_kv_mqa_attention")):
    # This comparator fails the repeated-tail-page correctness cases.
    if backend == "trtllm_selected_pages":
        continue
    if backend in {"triton", "tilelang"}:
        modes = phases.keys()
    elif "prefill" in backend or backend == "sm100_paged_umma":
        modes = ["prefill"]
    elif "decode" in backend or backend == "gluon_paged_tcgen05":
        modes = ["decode"]
    else:
        raise ValueError(f"Specify which phase the new {backend!r} backend supports")
    for mode in modes:
        phases[mode].append(backend)
for mode, backends in phases.items():
    prefix = f"sparse_attn_{mode}: vec!"
    text, count = re.subn(prefix + r"\[[^\]]*\]", prefix + json.dumps(backends), text)
    if count != 1:
        raise ValueError(f"Expected one default list for {mode}")
if text != source.read_text():
    source.write_text(text)
