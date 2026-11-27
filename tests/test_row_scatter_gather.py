"""CPU tests for the ``row_scatter_gather`` NCCL runner's op pairing and spec checks."""

from __future__ import annotations

from types import SimpleNamespace

from profiling.kernels.row_scatter_gather import spec_error
from profiling.runners.comm.nccl_row_scatter_gather import _ops, peer_offsets


def _spec(**overrides):
    spec = {
        "num_gpus": 4,
        "peer_tokens": [3, 0, 5],
        "hidden_size": 8,
        "dtype": "bf16",
        "direction": "scatter",
        "fabric": "nvlink",
    }
    spec.update(overrides)
    return spec


def test_spec_error_accepts_idle_peers_and_rejects_bad_shapes():
    # A load-aware split leaves some peers idle; that must run, while a count list
    # that does not match the group or moves nothing must fail before the spawn.
    assert spec_error(_spec()) is None
    assert spec_error(_spec(peer_tokens=[3, 5])) is not None
    assert spec_error(_spec(peer_tokens=[0, 0, 0])) is not None
    assert spec_error(_spec(direction="broadcast")) is not None
    assert spec_error(_spec(dtype="fp16")) is not None


class _FakeDist:
    isend = "isend"
    irecv = "irecv"

    @staticmethod
    def P2POp(op, tensor, peer):  # noqa: N802 — mirrors torch.distributed.P2POp
        return SimpleNamespace(op=op, tensor=tensor, peer=peer)


def test_root_and_peers_post_matching_ops_and_skip_idle_peers():
    # The root must post exactly one op per peer with rows, sliced at that peer's
    # offset; an idle peer posts nothing. A root op toward an idle peer (or a
    # peer op with no root partner) would hang the grouped NCCL call.
    rows = list(range(8))  # stands in for the root's [8, hidden] buffer
    peers = [3, 0, 5]
    assert peer_offsets(peers) == [0, 3, 3]
    legs = (("scatter", "isend", "irecv"), ("gather", "irecv", "isend"))
    for direction, root_op, peer_op in legs:
        root = _ops(_FakeDist, 0, direction, rows, None, peers)
        assert [(o.op, o.peer, o.tensor) for o in root] == [
            (root_op, 1, [0, 1, 2]),
            (root_op, 3, [3, 4, 5, 6, 7]),
        ]
        assert _ops(_FakeDist, 2, direction, None, "own", peers) == []
        (only,) = _ops(_FakeDist, 3, direction, None, "own", peers)
        assert (only.op, only.peer) == (peer_op, 0)
