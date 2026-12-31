"""SGLang's greedy accept of a verify step (``speculative_rejection_sample``, ``sglang_greedy``).

The call is ``DsparkVerifyEpilogue._accept_static_greedy``
(``srt/speculative/dspark_components/dspark_verify.py``), the accept a captured verify graph
ends with: the argmax of every logits row, the accepted length and bonus token of each request,
the new sequence lengths, the output tokens, and the copies into the buffers the host reads.
No rank broadcasts here: ``SGLANG_SPEC_TP_SYNC`` defaults to the start-up sites only.
"""

from __future__ import annotations

from typing import Any

from profiling.db.args import DType
from profiling.runners.exceptions import ProfilerNotImplemented
from profiling.runners.metrics import ComputeMetrics
from profiling.runners.sglang_call import expect_equal, generator, positive_ints, profile_call

_BACKEND = "speculative_rejection_sample:sglang_greedy"


class _NoSync:
    """The accept's rank broadcasts, all off."""

    def enabled(self, site: Any) -> bool:
        return False

    def sync(self, site: Any, values: Any) -> Any:
        return values


def profile_speculative_rejection_sample_sglang_greedy(
    num_requests: int, logits_per_request: int, vocab_size: int, logits_dtype: DType | str
) -> ComputeMetrics:
    positive_ints(
        _BACKEND,
        num_requests=num_requests,
        logits_per_request=logits_per_request,
        vocab_size=vocab_size,
    )
    if logits_per_request < 2:
        raise ValueError(f"{_BACKEND}: a request needs a draft token beside its bonus row")
    if DType.from_value(logits_dtype) is not DType.FP32:
        raise ProfilerNotImplemented(f"{_BACKEND} takes fp32 logits, not {logits_dtype}")

    def prepare(torch: Any) -> tuple[Any, float]:
        from sglang.srt.speculative.dspark_components.dspark_verify import (
            DsparkVerifyEpilogue,
            StaticVerifyIO,
        )

        g = generator(torch)
        rows = num_requests * logits_per_request
        logits = torch.randn(rows, vocab_size, device="cuda", generator=g)
        best = torch.randint(vocab_size, (rows,), device="cuda", generator=g)
        logits[torch.arange(rows, device="cuda"), best] = 100.0
        # Every draft is right: row i of a request holds the token row i - 1 predicts.
        candidates = best.view(num_requests, -1).roll(1, dims=1)
        seq_lens = torch.full((num_requests,), 1024, device="cuda")
        unused = torch.zeros(1, device="cuda")
        io = StaticVerifyIO(
            candidates=candidates,
            logits=logits,
            hidden=unused,
            seq_lens=seq_lens,
            req_pool_indices=unused,
            out_cache_loc=unused,
            positions=unused,
        )
        epilogue = DsparkVerifyEpilogue(
            max_bs=num_requests,
            verify_num_draft_tokens=logits_per_request,
            device=torch.device("cuda"),
            tp_sync=_NoSync(),
        )
        verify_lens = epilogue.verify_lens_buf[:num_requests]
        epilogue.begin_static_step(num_requests, True)

        def call() -> Any:
            return epilogue._accept_static_greedy(
                io, verify_lens=verify_lens, gate=epilogue.inject_gate_buf, gated=True
            )

        committed = call()
        accept = epilogue.read_accept(num_requests)
        full = torch.full_like(committed, logits_per_request)
        expect_equal(_BACKEND, "the committed lengths", committed, full)
        expect_equal(_BACKEND, "the output tokens", accept.out_tokens, best.view(num_requests, -1))
        expect_equal(_BACKEND, "the sequence lengths", accept.new_seq_lens, seq_lens + full)
        return call, 4 * rows * vocab_size

    return profile_call(_BACKEND, prepare)


__all__ = ["profile_speculative_rejection_sample_sglang_greedy"]
