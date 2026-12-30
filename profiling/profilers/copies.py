"""How a runner declares the memory copies and fills its timed callable makes."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Copies:
    """What a runner says of the memory copies and fills among its launches.

    ``torch.Tensor.copy_`` and ``zero_`` can run as a CUDA memcpy or memset, which CUPTI
    records apart from kernels. ``COUNT_COPIES`` counts them like kernels.
    ``Copies(left_out=REASON)`` drops them, for a copy that is not the operation's work.
    """

    left_out: str | None = None


COUNT_COPIES = Copies()
