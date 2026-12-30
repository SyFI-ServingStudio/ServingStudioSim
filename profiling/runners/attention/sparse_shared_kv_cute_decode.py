"""Paged shared-KV FP8 decode and speculative verification on SM10x (CuTe DSL / CUDA).

Dispatches by geometry to the frozen native kernels: small H128 and H16
verification batches (``sparse_shared_kv_small``), the H128 stream kernel
(``sparse_shared_kv_cute_stream``), and the H16 batched and warp kernels. Any
split merge is inside the measured launch boundary.
"""

import torch


def make_launch(args, page):
    q, kv, b, tab, req, pos, o = args
    r, h, d = q.shape
    width = b.shape[1]
    if h not in (16, 128) or d != 256 or page != 16 or o.shape[-1] != 192:
        raise ValueError("expected H16/128, QK256 V192, page16")
    if not 1 <= width <= 128:
        raise ValueError("expected 1..128 selected pages")
    small_h128 = h == 128 and r <= 18
    if small_h128:
        from .sparse_shared_kv_small.h128_parallel_split.kernel import make_launch as native
    elif h == 16 and r <= 18:
        from .sparse_shared_kv_small.h16_small_verify.kernel import make_launch as native
    elif h == 128:
        from .sparse_shared_kv_cute_stream import make_launch as native
    elif r >= 32 and width >= 64:
        from .sparse_shared_kv_cute_batched import make_launch as native
    else:
        from .sparse_shared_kv_cute_warp import make_launch as native
    # Prepare any contiguous staging buffers once. Refresh their inputs on
    # each launch so captured graphs see changes to the selections and KV.
    alignment = (16, 16, 4, 4, 4, 4, 32)
    prepared = tuple(
        tensor
        if tensor.is_contiguous() and tensor.data_ptr() % align == 0
        else torch.empty_like(tensor, memory_format=torch.contiguous_format)
        for tensor, align in zip(args, alignment, strict=True)
    )
    if h == 128 and not small_h128 and width < 128:
        selected = torch.full((r, 128), -1, device=b.device, dtype=b.dtype)
        prepared = (*prepared[:2], selected, *prepared[3:])
    launch = native(prepared, page)
    copies = [
        (dst[:, :width] if i == 2 else dst, src)
        for i, (src, dst) in enumerate(zip(args[:-1], prepared[:-1]))
        if src is not dst
    ]
    if not copies and prepared[-1] is o:
        return launch

    def staged():
        for dst, src in copies:
            dst.copy_(src)
        launch()
        if prepared[-1] is not o:
            o.copy_(prepared[-1])
        return o

    return staged
