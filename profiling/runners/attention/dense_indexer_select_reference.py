"""Torch reference of the dense-matrix indexer selection.

``index_keys`` decodes the packed keys, ``row_scores`` scores one query row in FP32,
and the two checks compare a selection with those scores. The engines round to BF16
after the dot product, after the head weight and after the head sum, so a selected key
may score up to ``ROUNDING`` below the exact k-th best.
"""

from __future__ import annotations

from typing import Any

from profiling.runners.exceptions import KernelLaunchFailed

# Three BF16 roundings (2^-9 relative each) on terms of one sign, doubled for the key
# that was rounded down against the one that was rounded up, with a margin of about 1.3.
ROUNDING = 2**-6
_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def index_keys(torch: Any, pages: Any, slots: Any, page_size: int) -> Any:
    """FP32 ``[n, 128]`` keys at ``slots`` of ``[page_size * 64 | page_size * 4]`` byte
    pages: two e2m1 values a byte, low nibble first, and one ue8m0 scale per 32 values."""
    slots = slots.long()
    page, offset = slots // page_size, slots % page_size
    columns = torch.arange(64, device=pages.device)
    payload = pages[page[:, None], offset[:, None] * 64 + columns].int()
    codes = torch.stack([payload & 15, payload >> 4], dim=-1).flatten(1)
    magnitude = torch.tensor(_E2M1, device=pages.device)[(codes & 7).long()]
    values = torch.where(codes >= 8, -magnitude, magnitude)
    columns = torch.arange(4, device=pages.device)
    exponents = pages[page[:, None], page_size * 64 + offset[:, None] * 4 + columns]
    return values * torch.exp2(exponents.float() - 127).repeat_interleave(32, dim=1)


def row_scores(torch: Any, query: Any, weights: Any, keys: Any) -> Any:
    """``[n]`` FP32 scores of one row: ``[heads, dim]`` query, ``[heads]`` weights."""
    return (torch.relu(query.float() @ keys.T) * weights.float()[:, None]).sum(0)


def block_scores(torch: Any, scores: Any, block_size: int) -> Any:
    blocks = -(-scores.numel() // block_size)
    padded = scores.new_full((blocks * block_size,), -float("inf"))
    padded[: scores.numel()] = scores
    return padded.view(blocks, block_size).amax(1)


def check_blocks(torch: Any, scores: Any, blocks: Any, kept: int, block_size: int) -> None:
    """One row's published ``blocks``: its newest block, and best ones for the rest."""
    best = block_scores(torch, scores, block_size)
    chosen = blocks[blocks >= 0].long()
    want = min(kept, best.numel())
    if chosen.numel() != want or chosen.unique().numel() != want or int(chosen.max()) >= len(best):
        raise KernelLaunchFailed(f"indexer blocks: expected {want} distinct visible blocks")
    if not bool((chosen == best.numel() - 1).any()):
        raise KernelLaunchFailed("indexer blocks: the newest block is missing")
    best[-1] = float("inf")
    _check_best("indexer blocks", best, chosen)


def check_selection(
    torch: Any, scores: Any, chosen: Any, top_k: int, block_size: int, blocks: Any | None
) -> None:
    """One row's selected key ``chosen`` (``-1`` padded), inside ``blocks`` when given."""
    chosen = chosen[chosen >= 0].long()
    if blocks is not None:
        inside = torch.zeros(-(-scores.numel() // block_size), dtype=torch.bool)
        inside = inside.to(scores.device)
        inside[blocks[blocks >= 0].long()] = True
        columns = torch.arange(scores.numel(), device=scores.device)
        scores = scores.masked_fill(~inside[columns // block_size], -float("inf"))
    want = min(top_k, int(torch.isfinite(scores).sum()))
    if chosen.numel() != want or chosen.unique().numel() != want:
        raise KernelLaunchFailed(
            f"indexer selection: expected {want} distinct keys, got {chosen.unique().numel()}"
        )
    if want == 0:
        return
    if int(chosen.max()) >= scores.numel() or not bool(torch.isfinite(scores[chosen]).all()):
        raise KernelLaunchFailed("indexer selection: a key outside the row's visible candidates")
    _check_best("indexer selection", scores, chosen)


def _check_best(name: str, scores: Any, chosen: Any) -> None:
    threshold = float(scores.topk(chosen.numel()).values[-1])
    worst = float(scores[chosen].min())
    if worst < threshold - ROUNDING * abs(threshold):
        raise KernelLaunchFailed(
            f"{name}: a chosen score {worst:.4f} is below the best {chosen.numel()}'s "
            f"{threshold:.4f}"
        )
