"""IKET per-warp trace of the persistent single-stream decode kernel.

IKET timestamps delimit the original PTX instructions and preserve registers
between ranges. Cold latency comes from the uninstrumented dispatch.
"""

import argparse
import re

import cutlass
import cutlass.cute as cute
import torch
from batched import physical_inputs
from cuda.bindings import driver as cuda
from cutlass._mlir.dialects import llvm
from cutlass.cute.experimental import iket
from cutlass.cute.runtime import make_ptr
from cutlass.cutlass_dsl import dsl_user_op

from profiling.runners.attention.sparse_shared_kv_cute_stream import (
    PagedAttention,
    TailAttention,
    _descriptor,
    _mainloop,
    _output_descriptor,
    generate,
    geometry,
    merge_partials,
    tail_geometry,
)
from profiling.runners.attention.sparse_shared_kv_cute_stream.ptx import OUTPUT_BANK_FREE
from profiling.runners.attention.sparse_shared_kv_oracle import check_output, reference_rows

NAMES = {
    "W_P": "MMA wait for probabilities",
    "W_QK": "MMA wait for paged TMA",
    "W_LOAD": "Wait for free KV slot",
    "W_SOFT": "Softmax wait for QK",
    "W_MAX": "Softmax wait for prior max",
    "W_STAT": "Correction wait for row maximum",
    "W_PREV": "Correction wait for preceding PV",
    "W_EPI": "Epilogue wait for final PV",
    "PREP_WAIT": "Wait for free query bank",
    "PROD_ROW_WAIT": "Wait for page map",
    "W_QUERY": "MMA wait for query TMA",
    "W_DEN": "Wait for even denominator",
    "W_S": "Wait for score bank",
    "W_SCORE": "Wait for score bank",
    "W_SCORE_BANK": "Wait for score bank",
    "W_O_FREE": "Wait for output bank",
    "W_P_BANK": "Wait for PV before state reuse",
}


def segments(c):
    s = generate(c)
    ranges = []
    for lab, label in NAMES.items():
        p = re.search(r"\b" + lab + r":\s*mbarrier\.[^;]+;\s*@!ok bra " + lab + r";", s)
        if p:
            ranges.append((*p.span(), label))

    def span(start, end, label, after="", endinc=True):
        b = s.find(start, s.find(after) if after else 0)
        if b < 0:
            return
        j = s.find(end, b)
        if j < 0:
            return
        ranges.append((b, j + (len(end) if endinc else 0), label))

    span("    setp.eq.u32 pred,warp,12;", "ALLOC_END:", "Reserve TMEM")
    span(
        "    and.b32 side,t,1;",
        "@pred cp.async.bulk.tensor.4d.shared::cta.global.mbarrier::complete_tx::bytes "
        "[sp],[desc,{zz,zz,zz,phys}],[br];",
        "Issue 4 KiB page loads",
        after="PROD_NEW:",
    )
    commit = "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [br];"
    span("mov.u32 ap,", commit, "Issue QK", after="W_QK:")
    span(
        "mov.u32 ks,seqslot;" if c.prefetch else "rem.u32 ks,t,4;",
        commit,
        "Issue PV from the KV ring",
        after="W_P:",
    )
    span(
        "    add.u32 tmp,scol,0;",
        "    mov.f32 fa,0ff149f2ca;",
        "Read scores and reduce max",
        after="W_SOFT:",
        endinc=False,
    )
    span(
        "    fma.rn.f32 bias,m,",
        "@pred mbarrier.arrive.shared::cta.b64 _,[br];",
        "Exponent, sum and publish P",
        after="W_SOFT:",
    )
    span(
        "    sub.u32 tw,tid,448;",
        "fence.proxy.async.shared::cta;",
        "Stage next query and map",
        after="PREP_FREE:" if "PREP_FREE:" in s else "",
    )
    span(
        "    mad.lo.u32 sp,head,4,sm;",
        f"mbarrier.arrive.shared::cta.b64 _,[br+{OUTPUT_BANK_FREE}];"
        if c.prefetch
        else "bar.sync 3,128;",
        "Normalize and store BF16",
        after="W_EPI:",
    )
    # Crossing two inline asm ops retains the lexical register scope of the
    # kernel. Each polling loop branches to a label after the IKET push.
    items = []
    begin = 0
    for lo, hi, n in sorted(ranges):
        if lo < begin:
            continue
        items.extend([("", s[begin:lo]), (n, s[lo:hi])])
        begin = hi
    items.append(("", s[begin:]))
    return tuple(items)


@dsl_user_op
def segment(ptrs, sm, code, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [p.toint().ir_value() for p in ptrs] + [sm.toint().ir_value()],
        code,
        "l,l,l,l,l,l,l,l,r",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


class Traced(PagedAttention):
    def __init__(self, c):
        super().__init__(c)
        self.parts = segments(c)

    @cute.kernel
    def kernel(self, ptrs: tuple):
        sm = cute.arch.get_dyn_smem(cutlass.Uint8, alignment=1024)
        for i in cutlass.range_constexpr(len(self.parts)):
            if cutlass.const_expr(self.parts[i][0] != ""):
                iket.range_push(self.parts[i][0])
            segment(ptrs, sm, self.parts[i][1])
            if cutlass.const_expr(self.parts[i][0] != ""):
                iket.range_pop()


class TracedTail(TailAttention):
    @cute.kernel
    def kernel(self, ptrs: tuple):
        smem = cute.arch.get_dyn_smem(cutlass.Uint8, alignment=1024)
        iket.range_push("Process complete waves", self.config.rows)
        _mainloop(ptrs[:8], smem, self.config, self.tail.grid)
        iket.range_pop()
        cute.arch.barrier()
        if cute.arch.block_idx()[0] < self.tail.grid:
            iket.range_push("Process final context split", self.tail.splits)
            _mainloop(ptrs[8:], smem, self.tail, 0, True)
            iket.range_pop()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rows", type=int, default=1152)
    p.add_argument(
        "--target-k",
        type=int,
        help="Replay the DP8 workload bucket with this mean context in Ki tokens",
    )
    a = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    if a.target_k is None:
        args = physical_inputs(a.rows, 131072, 128, 9)
    else:
        from workload_bench import workload_inputs, workload_step

        if a.rows % 9:
            p.error("A workload verify step has nine rows per request")
        rank_step = workload_step("dp8", a.rows // 9, a.target_k)
        args = workload_inputs(rank_step["lengths"], 128, 3945)
    q, kv, ids, table, req, pos, out = args
    sms = torch.cuda.get_device_properties(q.device).multi_processor_count
    tail = tail_geometry(a.rows, table.shape[1], sms)
    c = tail[1] if tail else geometry(a.rows, table.shape[1], sms)
    expected = reference_rows(args, 16)
    start = tail[0].rows if tail else 0
    desc = _descriptor(kv)
    part = torch.empty(
        (c.rows, c.splits, 128, 192),
        dtype=torch.float32 if c.splits > 1 else out.dtype,
        device=q.device,
    )
    stats = torch.empty((c.rows, c.splits, 128, 2), dtype=torch.float32, device=q.device)
    output_map = _output_descriptor(part) if c.prefetch else stats
    tensors = q[start:], desc, ids[start:], table, req[start:], pos[start:], part, output_map
    if tail:
        prefix_map = _output_descriptor(out) if tail[0].prefetch else out
        tensors = (q, desc, ids, table, req, pos, out, prefix_map, *tensors)
    ptrs = tuple(
        make_ptr(cutlass.Uint8, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=4)
        for t in tensors
    )
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    kernel = cute.compile(TracedTail(*tail) if tail else Traced(c), ptrs, stream)
    torch.ones((256 << 20) // 4, device=q.device).sum()
    kernel(ptrs, stream)
    if c.splits > 1:
        merge_partials(part, stats, out[start:], c.splits)
    else:
        out.copy_(part[:, 0])
    check_output(out, expected)
    print("IKET full-row oracle passed", c, flush=True)
