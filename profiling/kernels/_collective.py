"""Text shared by the kinds whose runners time with ``profiling.runners.comm._graph``."""

COLLECTIVE_METHOD = (
    "The row is the time from the moment every GPU has arrived until the slowest one is "
    "done. One CUDA graph holds 23 calls, after each of which the GPUs meet in a "
    "one-element all-reduce, and a second graph holds 23 such meetings alone; the "
    "difference of the two, read with CUDA events, is the calls' time. Of 13 replays the "
    "first two are dropped and the median of the rest is kept. Against CUPTI it is within "
    "2% from 60 us; a call below 12 us can read 2.5 us low. Host launch time is not in it, "
    "nor a gap before the call starts. Buffers are warm in L2, as after the call that "
    "wrote them. "
    "Energy is not measured."
)
