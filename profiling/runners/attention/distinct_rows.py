"""How much of a KV cache the launches of a profiled call read, each row once.

The queries of one launch select overlapping rows, and a row that several of
them read is fetched from HBM once: the later reads hit L2. A runner's bytes
therefore count the distinct rows its index operands name, not the
(query, row) pairs, which its FLOPs count.

This stays the least a launch must fetch when its rows together outgrow L2: it
can take the cache a block at a time, let every query read the block while it
is in L2, and keep only each query's running sums between blocks. A kernel that
walks its queries first fetches rows again, and that is a loss, not needed work.
"""

from __future__ import annotations

from typing import Any

# Index entries looked at per step, so a wide operand needs no second copy of itself.
_STEP = 1 << 24


def distinct_rows(torch: Any, indices: Any) -> int:
    """Rows named at least once in ``indices``; a negative entry is an unused slot."""
    flat = indices.reshape(-1)
    if not flat.numel():
        return 0
    seen = torch.zeros(max(int(flat.max()), 0) + 1, dtype=torch.bool, device=flat.device)
    for start in range(0, flat.numel(), _STEP):
        part = flat[start : start + _STEP]
        seen[part[part >= 0].long()] = True
    return int(seen.sum())


def distinct_block_tokens(torch: Any, blocks: Any, tokens: Any) -> int:
    """Tokens read at least once when row ``i`` reads the first ``tokens[i, j]``
    tokens of block ``blocks[i, j]``; a negative block is an unused slot."""
    used = blocks >= 0
    if not bool(used.any()):
        return 0
    ids = blocks[used].long()
    read = torch.zeros(int(ids.max()) + 1, dtype=torch.int64, device=blocks.device)
    read.scatter_reduce_(0, ids, tokens[used].long(), reduce="amax")
    return int(read.sum())


__all__ = ["distinct_block_tokens", "distinct_rows"]
