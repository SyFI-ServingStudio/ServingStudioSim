"""The AMD GPUs of this host, as ``amd-smi`` (part of every ROCm image) lists them.

The AMD counterpart of the ``nvidia-smi`` queries in ``exec/local.py``. A card's
index is HIP's device index, which ``amd-smi`` does not number its cards by.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from typing import Any

from profiling.gpu_policy import require_gpu


@dataclass(frozen=True)
class AmdGpu:
    index: int
    # As ROCm's torch spells it.
    name: str
    # As HIP spells it (``GPU-<serial>``), in ``rocminfo`` and in ``*_VISIBLE_DEVICES``.
    uuid: str
    used_mb: int
    busy_pct: int


def list_amd_gpus() -> list[AmdGpu]:
    """Every AMD GPU ``amd-smi`` sees, by HIP index; empty on a host without ``amd-smi``.

    Raises for a card split into several devices (CPX and such): it keeps the
    card's name but has a fraction of its compute, so its times are not the card's.
    """
    require_gpu("querying amd-smi")
    try:
        cards = _amd_smi("list", "-e")
        static = _by_card(_amd_smi("static", "--asic", "--partition"))
        metric = _by_card(_amd_smi("metric", "--mem-usage", "--usage"))
    except FileNotFoundError:
        return []
    gpus = []
    for card in cards:
        facts, usage = static[card["gpu"]], metric[card["gpu"]]
        name = facts["asic"]["market_name"]
        partition = facts["partition"]["accelerator_partition"]
        if partition not in ("SPX", "N/A"):  # N/A: a card that cannot be split, like the MI210
            raise RuntimeError(f"{name} {card['hip_uuid']} is partitioned ({partition}), not whole")
        gpus.append(
            AmdGpu(
                index=card["hip_id"],
                name=name,
                uuid=card["hip_uuid"],
                used_mb=usage["mem_usage"]["used_vram"]["value"],
                busy_pct=usage["usage"]["gfx_activity"]["value"],
            )
        )
    return sorted(gpus, key=lambda gpu: gpu.index)


def _amd_smi(*arguments: str) -> Any:
    result = subprocess.run(
        ["amd-smi", *arguments, "--json"], capture_output=True, text=True, check=True
    )
    return json.loads(result.stdout)


def _by_card(document: dict[str, Any]) -> dict[int, dict[str, Any]]:
    return {card["gpu"]: card for card in document["gpu_data"]}


__all__ = ["AmdGpu", "list_amd_gpus"]
