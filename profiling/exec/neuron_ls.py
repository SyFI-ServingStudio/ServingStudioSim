"""The Trainium2 cores of this host, as ``neuron-ls`` (part of every Neuron image) lists them.

The AWS counterpart of ``exec/amd_smi.py``. The device of a row is one *logical* NeuronCore,
two physical ones (LNC 2), because that is what one tensor-parallel rank runs on; a Trainium2
chip has four. ``neuron-ls`` lists processes per chip, so a chip's cores are idle or busy
together and the idle cores of a host always make up whole chips.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass

from profiling.gpu_policy import require_gpu

#: What the engine reads: ``4-7``, or a comma-separated list (vllm_neuron/vllm/platform.py).
VISIBLE_CORES_ENV = "NEURON_VISIBLE_DEVICES"
LNC_ENV = "NEURON_LOGICAL_NC_CONFIG"
_LNC = 2


@dataclass(frozen=True)
class NeuronCore:
    index: int
    # An alias of ``Trainium2-LNC2`` in gpu/spec.json.
    name: str
    chip: int
    busy: bool

    @property
    def uuid(self) -> str:
        """The core's name in every process of this host; the driver gives it no UUID."""
        return f"neuron{self.chip}:nc{self.index}"


def list_neuron_cores() -> list[NeuronCore]:
    """Every logical core, by index; empty on a host without ``neuron-ls``.

    Raises for another chip generation or core size: its times are not those of the
    device the rows name.
    """
    require_gpu("querying neuron-ls")
    try:
        chips = _neuron_ls()
    except FileNotFoundError:
        return []
    cores = []
    for chip in chips:
        instance, lnc = chip["instance_type"], int(chip["logical_neuroncore_config"])
        if not instance.startswith("trn2") or lnc != _LNC:
            raise RuntimeError(
                f"a row's device is a Trainium2 core of LNC {_LNC}, not {instance} with LNC {lnc}"
            )
        cores += [
            NeuronCore(
                index=int(core),
                name="AWS Trainium2 LNC2",
                chip=int(chip["neuron_device"]),
                busy=bool(chip.get("neuron_processes")),
            )
            for core in chip["neuroncore_ids"]
        ]
    return sorted(cores, key=lambda core: core.index)


def parse_visible_cores(value: str) -> list[int]:
    """The indices ``NEURON_VISIBLE_DEVICES`` names."""
    first, dash, last = value.partition("-")
    if dash:
        return list(range(int(first), int(last) + 1))
    return [int(core) for core in value.split(",") if core.strip()]


def visible_neuron_cores() -> list[NeuronCore]:
    """The cores the engine started by this process will run on, in rank order."""
    cores = {core.index: core for core in list_neuron_cores()}
    visible = os.environ.get(VISIBLE_CORES_ENV)
    if visible is None:
        return list(cores.values())
    return [cores[index] for index in parse_visible_cores(visible) if index in cores]


def whole_chips(indices: Sequence[int]) -> list[NeuronCore]:
    """The cores at ``indices``, or an error unless they are all the cores of their chips:
    a chip's cores share its memory and links, so two measurements never share a chip."""
    cores = list_neuron_cores()
    chips = {core.chip for core in cores if core.index in indices}
    expected = [core for core in cores if core.chip in chips]
    if not indices or [core.index for core in expected] != list(indices):
        raise RuntimeError(
            f"cores {list(indices)} are not whole Trainium2 chips; this host's are "
            f"{[(core.chip, core.index) for core in cores]} (chip, core)"
        )
    return expected


def worker_environment(indices: Sequence[int]) -> dict[str, str]:
    """What gives a worker the chips ``indices`` make up. The engine sets
    ``NEURON_RT_VISIBLE_CORES`` itself, one core per rank."""
    whole_chips(indices)
    return {
        VISIBLE_CORES_ENV: ",".join(str(index) for index in indices),
        LNC_ENV: str(_LNC),
    }


def _neuron_ls() -> list[dict]:
    command = shutil.which("neuron-ls") or "/opt/aws/neuron/bin/neuron-ls"
    result = subprocess.run([command, "--json-output"], capture_output=True, text=True, check=True)
    return json.loads(result.stdout)


__all__ = [
    "NeuronCore",
    "list_neuron_cores",
    "parse_visible_cores",
    "visible_neuron_cores",
    "whole_chips",
    "worker_environment",
]
