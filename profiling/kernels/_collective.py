"""Text shared by the kinds whose runners time with ``profiling.runners.comm._graph``."""

COLLECTIVE_METHOD = (
    "One CUDA graph holds an untimed call, in which the GPUs meet, and 23 back-to-back "
    "calls between two CUDA events. Of 13 replays the first two are dropped; the row is the "
    "median over the rest of the slowest GPU's time per call. Neither host launch time nor a "
    "gap before the call starts is in it. Buffers are warm in L2, as after the call that "
    "wrote them. "
    "Energy is not measured."
)
