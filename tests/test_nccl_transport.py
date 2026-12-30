"""CPU checks of the transport that NCCL's log shows, on lines recorded from NCCL 2.30.7."""

from __future__ import annotations

import os
import re

import pytest

from profiling.db.registry import find_kernel_profiler_spec
from profiling.runners.comm import _nccl_transport as transport
from profiling.runners.comm.sglang_nccl import profile_all_gather_batch
from profiling.runners.metrics import CommMetrics, RunnerResult

_HEAD = "NCCL INFO NCCL version 2.30.7+cuda13.3\n"
_RING = (
    "NCCL INFO Pattern 4, crossNic 0, nChannels 2, bw 20.000000/20.000000, "
    "type {link}/PIX, sameChannels 1\n"
)


def _log(link: str, *paths: str) -> str:
    """One recorded connection line per rank, each with its path."""
    return _HEAD + "".join(
        _RING.format(link=link)
        + (
            f"host:7:9 [{rank}] NCCL INFO Channel 00/0 : {rank}[{rank}] -> "
            f"{(rank + 1) % 4}[{(rank + 1) % 4}] via {path}\n"
        )
        for rank, path in enumerate(paths)
    )


NVLINK = _log("NVL", *["P2P/CUMEM"] * 4)
PCIE_P2P = _log("SYS", *["P2P/CUMEM"] * 4)
# A connection through host memory has no "/0" after its channel.
HOST = re.sub(r"Channel 00/0", "Channel 00", _log("SYS", *["SHM/direct"] * 4))


@pytest.mark.parametrize(
    ("log", "fabric"), [(NVLINK, "nvlink"), (PCIE_P2P, "pcie_p2p"), (HOST, "pcie")]
)
def test_a_ring_matches_only_the_fabric_it_runs_on(log, fabric):
    note = transport.check_transport(log, fabric, 4)
    assert "NCCL 2.30.7+cuda13.3" in note and "4 x " in note
    for other in {"nvlink", "pcie_p2p", "pcie"} - {fabric}:
        with pytest.raises(transport.WrongTransport):
            transport.check_transport(log, other, 4)


def test_a_mixed_ring_matches_no_fabric():
    mixed = _log("SYS", "P2P/CUMEM", "SHM/direct", "P2P/CUMEM", "SHM/direct")
    for fabric in ("nvlink", "pcie_p2p", "pcie"):
        with pytest.raises(transport.WrongTransport):
            transport.check_transport(mixed, fabric, 4)


def test_a_rank_without_a_logged_connection_is_refused():
    # NCCL logs none when it reduces inside the NVLink switch instead of on the ring.
    with pytest.raises(transport.WrongTransport, match=r"rank \[0, 1, 2, 3\]"):
        transport.check_transport(_HEAD + _RING.format(link="SYS"), "pcie", 4)
    with pytest.raises(transport.WrongTransport, match=r"rank \[3\]"):
        transport.check_transport(HOST.rsplit("host:", 1)[0], "pcie", 4)


def test_an_unknown_fabric_and_a_network_path_are_refused():
    with pytest.raises(transport.WrongTransport, match="infiniband"):
        transport.check_transport(NVLINK, "infiniband", 4)
    with pytest.raises(transport.WrongTransport, match="NET/Socket/0"):
        transport.check_transport(_log("SYS", *["NET/Socket/0"] * 4), "pcie", 4)


class _Launcher:
    num_gpus = 4


@pytest.mark.parametrize(("fabric", "kept"), [("pcie", True), ("pcie_p2p", False)])
def test_a_batch_has_rows_only_on_the_fabric_it_names(monkeypatch, fabric, kept):
    def run(launcher, per_rank, specs):
        assert os.environ["NCCL_DEBUG_SUBSYS"] == "INIT,GRAPH,P2P"
        with open(os.environ["NCCL_DEBUG_FILE"].replace("%p", "1"), "w") as log:
            log.write(HOST)
        return [RunnerResult(metrics=CommMetrics(time_ms=1.0, algbw_gbps=1.0, busbw_gbps=1.0))]

    monkeypatch.setattr(transport, "run_comm_batch", run)
    monkeypatch.setattr(transport, "_note", None)
    monkeypatch.delenv("NCCL_DEBUG", raising=False)
    (result,) = transport.run_on_fabric(_Launcher(), None, [{"fabric": fabric}])
    assert (result.error is None) == kept
    assert (transport.row_provenance(fabric=fabric) is not None) == kept
    assert "NCCL_DEBUG" not in os.environ


def test_one_rank_group_has_one_fabric():
    results = transport.run_on_fabric(_Launcher(), None, [{"fabric": "pcie"}, {"fabric": "nvlink"}])
    assert all("one fabric" in result.error for result in results)


def test_sglangs_gather_runs_in_its_image_and_refuses_other_operations():
    spec = find_kernel_profiler_spec("fixed_collective", "sglang_nccl")
    assert spec.subprocess_env == "sglang_env"
    assert spec.gpu_count_fn({"num_gpus": 4}) == 4
    call = {"num_gpus": 4, "operation": "broadcast", "bytes_per_peer": 64, "fabric": "pcie"}
    (result,) = profile_all_gather_batch([call])
    assert "only all_gather" in result.error
    (result,) = profile_all_gather_batch([{**call, "num_gpus": 1, "operation": "all_gather"}])
    assert "at least 2 GPUs" in result.error
