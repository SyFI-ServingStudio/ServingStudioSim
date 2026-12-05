"""Paged shared-KV FP8 decode on SM10x.

The selected full pages of each row, followed by its single partial causal
page if present, form a virtual dense paged sequence. Compaction, attention
and the optional split merge are all in the measured launch boundary.
"""

from functools import lru_cache

import cutlass
import cutlass.cute as cute
import torch
import triton
from flashinfer.cute_dsl.attention.mla_config import MLAConfig
from flashinfer.cute_dsl.attention.mla_decode_fp8 import BlackwellMultiLatentAttentionForwardFP8
from flashinfer.cute_dsl.attention.wrappers import batch_mla as mla

from .sparse_shared_kv_cute_pages import compiled_map


class Paged192Config(MLAConfig):
    @property
    def mma_qk_tiler(self):
        return 128, 128, 64


class Paged192Attention(BlackwellMultiLatentAttentionForwardFP8):
    def __init__(self, cfg, s):
        super().__init__(cfg)
        self.splits = s

    @cute.kernel
    def reduction_kernel(
        self,
        mO: cute.Tensor,
        mLSE: cute.Tensor,
        mAccO: cute.Tensor,
        mAccLSE: cute.Tensor,
        split_kv: cutlass.Int32,
        cache_seqs: cute.Tensor,
        block_split_kvs: cute.Tensor,
    ):
        h, qi, r = cute.arch.block_idx()
        t, _, _ = cute.arch.thread_idx()
        length = cache_seqs[r]
        if length > 0:
            # Each active split has a contiguous range of selected 128-token tiles.
            tiles = cute.ceil_div(length, 128)
            per = cute.ceil_div(tiles, self.splits)
            n = cute.ceil_div(tiles, max(per, 1))
            m = cutlass.Float32(-1e30)
            den = cutlass.Float32(0)
            a = cutlass.Float32(0)
            b = cutlass.Float32(0)
            for i in cutlass.range_constexpr(self.splits):
                if i < n:
                    m = cute.arch.fmax(m, mAccLSE[h, i, qi, r])
            for i in cutlass.range_constexpr(self.splits):
                if i < n:
                    weight = cute.math.exp2(mAccLSE[h, i, qi, r] - m, fastmath=True)
                    den += weight
                    a += weight * mAccO[h, i, t, qi, r]
                    if t < 64:
                        b += weight * mAccO[h, i, t + 128, qi, r]
            norm = cute.arch.rcp_approx(cute.arch.fmax(den, 1e-30))
            mO[h, t, qi, r] = (a * norm).to(mO.element_type)
            if t < 64:
                mO[h, t + 128, qi, r] = (b * norm).to(mO.element_type)
            if t == 0:
                mLSE[h, qi, r] = m + cute.math.log2(cute.arch.fmax(den, 1e-30), fastmath=True)


@lru_cache(maxsize=32)
def _compiled(device, splits):
    # The wrapper compiles against symbolic shapes; all rows/contexts on a
    # device with the same split count can reuse the very same cubin.
    with torch.cuda.device(device):
        cfg = Paged192Config(
            acc_dtype=cutlass.Float32,
            lse_dtype=cutlass.Float32,
            latent_dim=192,
            rope_dim=64,
            mma_qk_tiler_mn=(128, 128),
            mma_pv_tiler_mn=(128, 64),
            max_active_clusters=mla.get_max_active_clusters(2),
            page_size=16,
            skip_correction_threshold=0.0,
            is_persistent=True,
            is_var_seq=True,
            is_var_split_kv=False,
            enable_pdl=False,
            is_fp8=True,
            mma_o_stage=3,
            load_k_stage=4,
            load_v_stage=4,
        )
        cls = Paged192Attention(cfg, splits)
        fakes = mla._make_mla_fake_tensors(
            cutlass.Float8E4M3FN, cutlass.BFloat16, splits == 1, False
        )
        stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
        return cute.compile(
            cls,
            *fakes[:8],
            cutlass.Int32(1),
            *fakes[8:],
            cutlass.Float32(1.0),
            cutlass.Float32(1.0),
            None,
            stream,
            options="--enable-tvm-ffi --opt-level 2",
        )


def make_launch(args, page, *, splits=None):
    q, kv, b, tab, req, pos, o = args
    r, h, d = q.shape
    width = b.shape[1]
    if h not in (16, 128) or d != 256 or page != 16 or o.shape[-1] != 192:
        raise ValueError("expected H16/128, QK256 V192, page16")
    if not 1 <= width <= 128:
        raise ValueError("expected 1..128 selected pages")
    if splits is None:
        small_h128 = h == 128 and r <= 18
        if small_h128:
            from .sparse_shared_kv_small.h128_parallel_split.kernel import make_launch as native
        elif h == 16 and r <= torch.cuda.get_device_properties(q.device).multi_processor_count:
            from .sparse_shared_kv_small.h16_small_verify.kernel import make_launch as native
        elif h == 128:
            from .sparse_shared_kv_cute_stream import make_launch as native
        elif r >= 32 and width >= 64:
            from .sparse_shared_kv_cute_batched import make_launch as native
        else:
            from .sparse_shared_kv_cute_warp import make_launch as native
        # Prepare any contiguous staging buffers once. Refresh their inputs on
        # each launch so captured graphs see changes to the selections and KV.
        prepared = tuple(
            t if t.is_contiguous() else torch.empty_like(t, memory_format=torch.contiguous_format)
            for t in args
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

        return staged()
    if h == 16:
        # The partially populated 2-CTA tile supports H<128 only without split KV.
        splits = 1
    # Two-CTA clusters divide a small global grid along the selected tokens.
    # One 128-token tile is the smallest real split; four is the measured
    # saturation point at batch=1, while large batches already fill the grid.
    if splits is None:
        sms = torch.cuda.get_device_properties(q.device).multi_processor_count
        splits = min(
            4,
            triton.next_power_of_2(triton.cdiv(width * 16, 128)),
            triton.next_power_of_2(triton.cdiv(sms, 4 * r)),
        )
    k = width
    bk = max(8, triton.next_power_of_2(k))
    obj = _compiled(q.device, splits)
    map_pages = compiled_map(q.device, k)
    ws = (
        None
        if splits == 1
        else torch.empty(
            mla.BlackwellMultiLatentAttentionForward.get_workspace_size(
                h, 1, 192, r, splits, cutlass.Float32
            ),
            dtype=torch.int8,
            device=q.device,
        )
    )
    table = torch.zeros(r, bk, dtype=torch.int32, device=q.device)
    lens = torch.empty(r, dtype=torch.int32, device=q.device)
    lse = torch.empty(r, 1, h, device=q.device)
    query, cache = q.view(torch.uint8), kv.view(torch.uint8)
    q = q.unsqueeze(1)
    kv = kv.view(-1, 16, 256)
    o3 = o
    o = o.unsqueeze(1)

    def fn():
        map_pages(b, tab, req, pos, table, lens, o3, query, cache)
        obj(
            q[..., 64:],
            q[..., :64],
            kv[..., 64:],
            kv[..., :64],
            table,
            o,
            lse,
            ws,
            splits,
            lens,
            None,
            1.0 / 16.0,
            1.0,
            None,
        )

    return fn
