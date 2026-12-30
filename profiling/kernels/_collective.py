"""Text shared by the kinds whose runners time with ``profiling.runners.comm._graph``."""

COLLECTIVE_METHOD = (
    "The row is the time from the moment every GPU has arrived until the last kernel of the "
    "slowest one ends, by CUPTI. A CUDA graph holds 24 calls, before and after each of which "
    "the GPUs meet in a one-element all-reduce; the row is the median over 23 of them and 5 "
    "replays. The graph is replayed without CUPTI too, and a call that CUPTI changes by more "
    "than 2.5 us and 2% has no row. Host launch time is not in it, nor a gap before the call "
    "starts. Buffers are warm in L2, as after the call that wrote them. "
    "Energy is not measured."
)
