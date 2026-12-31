"""SGLang's n-gram hash ids (``ple_ngram_ids``).

``_engram_hash_kernel`` (``kernels/ops/embeddings/engram_hash.py``) as ``EngramHasher.forward``
(``srt/layers/engram.py``) launches it:

- ``sglang_triton_verify``: ``engram_hash_ids(mode=MODE_VERIFY)``. Every request has the same
  number of tokens, so the kernel divides to find a token's request.
- ``sglang_triton_extend``: ``engram_hash_extend_and_commit``. The kernel searches the request
  starts. The launch after it, which writes each request's new history, is not part of the row.

Two things the args do not say, fixed here as the engine fixes them: 8 heads per table, so
``heads_per_ngram`` 16 is two tables hashed in one launch, and one lookup per predecessor in a
map from tokens to compressed ids.
"""

from __future__ import annotations

from typing import Any

from profiling.runners.exceptions import ProfilerNotImplemented
from profiling.runners.metrics import ComputeMetrics
from profiling.runners.ple.ple_ngram_ids import logical_bytes, query_start_loc
from profiling.runners.sglang_call import expect_equal, positive_ints, profile_call

HEADS_PER_TABLE = 8
_VOCAB = 129_280
_PAD = 1
_IMAGE_TOKEN = _VOCAB - 1
_HEAD_ROWS = 16_000_000
_KERNEL_NAME = "_engram_hash_kernel"


def _reference(
    torch: Any, ids: Any, positions: Any, requests: Any, offsets_in_run: Any, history: Any,
    token_map: Any, multipliers: Any, primes: Any, offsets: Any,
) -> Any:  # fmt: skip
    """The ids, one shift at a time on the CPU."""
    tables, size = multipliers.shape
    rows = torch.arange(len(ids))
    blocked = torch.zeros(len(ids), dtype=torch.bool)
    rolling = torch.zeros(len(ids), tables, dtype=torch.int64)
    out = []
    for shift in range(size):
        from_run = ids[(rows - shift).clamp_min(0)]
        column = (size - 2 - (shift - offsets_in_run - 1)).clamp(0, size - 2)
        token = torch.where(shift <= offsets_in_run, from_run, history[requests, column])
        blocked |= (positions < shift) | (token == _IMAGE_TOKEN)
        compressed = torch.where(blocked, _PAD, token_map[token])
        rolling ^= compressed[:, None] * multipliers[:, shift]
        if shift:
            out.append(rolling[:, :, None] % primes[:, shift - 1])
    return torch.stack(out, dim=2).flatten(2) + offsets


def _profile(
    backend: str, extend: bool, num_tokens: int, num_reqs: int, context: int, heads_per_ngram: int
) -> ComputeMetrics:
    positive_ints(
        backend, num_tokens=num_tokens, num_reqs=num_reqs, heads_per_ngram=heads_per_ngram
    )
    if num_reqs > num_tokens:
        raise ValueError(f"{backend}: every request needs a token")
    if context != 3 or heads_per_ngram % HEADS_PER_TABLE:
        raise ProfilerNotImplemented(
            f"{backend} hashes 3 predecessors with {HEADS_PER_TABLE} heads per table, "
            f"not {context} with {heads_per_ngram}"
        )
    if not extend and num_tokens % num_reqs:
        raise ValueError(f"{backend}: a verify call has the same tokens in every request")
    tables = heads_per_ngram // HEADS_PER_TABLE

    def prepare(torch: Any) -> tuple[Any, float]:
        from sglang.kernels.ops.embeddings.engram_hash import (
            MODE_VERIFY,
            engram_hash_extend_and_commit,
            engram_hash_ids,
        )
        from sglang.srt.managers.req_types import MM_PAD_SHIFT_VALUE

        g = torch.Generator().manual_seed(0)
        starts = torch.tensor(query_start_loc(num_tokens, num_reqs))
        lengths = starts.diff()
        requests = torch.arange(num_reqs).repeat_interleave(lengths)
        in_run = torch.arange(num_tokens) - starts[requests]
        ids = torch.randint(0, _IMAGE_TOKEN, (num_tokens,), generator=g)
        # The first request starts its sequence, so its first tokens lack predecessors.
        positions = in_run + torch.where(requests == 0, 0, 1024)
        history = torch.randint(0, _IMAGE_TOKEN, (num_reqs, context), generator=g).int()
        token_map = torch.randperm(_VOCAB, generator=g)
        multipliers = torch.randint(1, 1 << 40, (tables, context + 1), generator=g) | 1
        flat = torch.arange(tables * context * HEADS_PER_TABLE)
        primes = (_HEAD_ROWS + 2 * flat + 1).view(tables, context, HEADS_PER_TABLE)
        per_table = primes.flatten(1)
        offsets = per_table.cumsum(1) - per_table
        hashing = dict(token_map=token_map, multipliers=multipliers, primes=primes, offsets=offsets)
        want = _reference(torch, ids, positions, requests, in_run, history, **hashing)

        shared = {name: value.cuda() for name, value in hashing.items()}
        shared.update(pad_id=_PAD, image_token_id=_IMAGE_TOKEN, mm_pad_shift=MM_PAD_SHIFT_VALUE)
        d_ids, d_positions, d_history = ids.cuda(), positions.cuda(), history.cuda()
        slots = torch.arange(num_reqs, device="cuda")
        d_starts, d_lengths = starts[:-1].int().cuda(), lengths.int().cuda()
        committed = d_history.clone()

        def call() -> Any:
            if extend:
                return engram_hash_extend_and_commit(
                    d_ids, d_positions,
                    history=d_history, commit_history=committed, req_slots=slots,
                    starts=d_starts, lengths=d_lengths, num_real=num_tokens,
                    history_via_slots=True, out_cache_loc=None, **shared,
                )  # fmt: skip
            return engram_hash_ids(
                d_ids, d_positions, mode=MODE_VERIFY, history=d_history,
                num_real=num_tokens, req_slots=slots, block=num_tokens // num_reqs, **shared,
            )[0]  # fmt: skip

        expect_equal(backend, "the hash ids", call().cpu(), want)
        return call, logical_bytes(num_tokens, context, heads_per_ngram)

    return profile_call(
        backend,
        prepare,
        kernel_name=_KERNEL_NAME,
        other_kernels_left_out="the history commit is a launch of its own" if extend else None,
    )


def profile_ple_ngram_ids_sglang_triton_verify(
    num_tokens: int, num_reqs: int, ngram_context_len: int, heads_per_ngram: int
) -> ComputeMetrics:
    return _profile(
        "ple_ngram_ids:sglang_triton_verify", False,
        num_tokens, num_reqs, ngram_context_len, heads_per_ngram,
    )  # fmt: skip


def profile_ple_ngram_ids_sglang_triton_extend(
    num_tokens: int, num_reqs: int, ngram_context_len: int, heads_per_ngram: int
) -> ComputeMetrics:
    return _profile(
        "ple_ngram_ids:sglang_triton_extend", True,
        num_tokens, num_reqs, ngram_context_len, heads_per_ngram,
    )  # fmt: skip


__all__ = [
    "HEADS_PER_TABLE",
    "profile_ple_ngram_ids_sglang_triton_extend",
    "profile_ple_ngram_ids_sglang_triton_verify",
]
