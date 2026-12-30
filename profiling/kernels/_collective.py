"""Text shared by the kinds whose runners time with ``profiling.runners.comm._graph``."""

_METHOD = (
    "The row is the time from the moment every GPU has arrived until the last kernel of the "
    "slowest one ends, by CUPTI. A CUDA graph holds 24 calls, before and after each of which "
    "the GPUs meet in a one-element all-reduce; the row is the median over 23 of them and 5 "
    "replays, after 0.3 s of replays that are not timed. The graph is replayed without CUPTI "
    "too, as is one with the meetings alone, and a call that CUPTI changes by more than 2.5 us "
    "and 2%, its change to the meetings taken off, has no row. Host launch time is not in it, "
    "nor a gap before the call starts. "
)

#: Calls that only move data.
COLLECTIVE_METHOD = (
    _METHOD + "Buffers are warm in L2, as after the call that wrote them. Energy is not measured."
)

#: Calls that also compute with a layer's weights (``reads_weights``).
WEIGHTS_METHOD = (
    _METHOD + "L2 is cleared before each call, outside its time, because a step uses a layer's "
    "weights once."
)
