"""Cold ordered ablations of the wide-head, single-stream CuTe mainloop."""

import argparse
from statistics import median

import cutlass
import cutlass.cute as cute
import torch
from batched import force_displacement, physical_inputs
from cuda.bindings import driver as cuda
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import make_ptr
from cutlass.cutlass_dsl import dsl_user_op

from profiling.profilers.timer import Timer
from profiling.runners.attention.sparse_shared_kv_cute_stream import (
    PagedAttention,
    _descriptor,
    _output_descriptor,
    generate,
    geometry,
    make_launch,
    merge_partials,
    tail_geometry,
)
from profiling.runners.attention.sparse_shared_kv_cute_stream.ptx import (
    CONTROL,
    KV_BYTES,
    KV_FREE,
    KV_READY,
    PERSISTENT_SLOTS,
)
from profiling.runners.attention.sparse_shared_kv_oracle import check_output, reference_rows

STAGES = ("setup", "ring", "scaffold", "qk", "softmax", "pv", "main", "full")


def body(c, stage):
    if not c.prefetch or stage in ("main", "full"):
        return _split_body(c, stage)
    source = generate(c)
    # The partial stages never store O in the query bank. The correction
    # group therefore handles the next row's first tile in its usual loop.
    end_wait = source.index("EPI_BANK_CLEAR:") + len("EPI_BANK_CLEAR:")
    begin_wait = source.index("setp.lt.u32 pred,iter,2; @pred bra EPI_BANK_CLEAR;")
    source = source[:begin_wait] + source[end_wait:]
    source = source.replace("setp.eq.u32 pred,iter,0; selp.u32 t,0,1,pred;", "mov.u32 t,0;")
    a = source.index("setp.lt.u32 pred,warp,8;")
    end = source[source.index("\nEND:") :]
    prep = source[source.index("    setp.eq.u32 pred,warp,13;") : source.index("PRODUCE:")]
    if stage == "setup":
        prep = prep[prep.index("setp.eq.u32 pred,lane,0;") :]
        i = prep.index("setp.lt.u32 pred,iter,2;")
        j = prep.index("PREP_FREE:", i)
        return source[:a] + "setp.ne.u32 pred,warp,14; @pred bra END;\n" + prep[:i] + prep[j:] + end
    if stage == "ring":
        prod = source[source.index("PRODUCE:") : source.index("MMA:")]
        consumer = f"""
        setp.eq.u32 pred,warp,14; @pred bra PREP;
        setp.eq.u32 pred,warp,13; @pred bra PRODUCE;
        setp.ne.u32 pred,tid,384; @pred bra END;
        R_ROW:
        mov.u32 t,0; mov.u32 sums0,0;
        R_TILE:
        mad.lo.u32 xx,iter,16,t; rem.u32 ks,xx,{PERSISTENT_SLOTS};
        div.u32 phase,xx,{PERSISTENT_SLOTS}; and.b32 phase,phase,1;
        mad.lo.u32 br,ks,8,sm;
        R_WAIT: mbarrier.test_wait.parity.shared::cta.b64 ok,[br+{KV_READY}],phase; @!ok bra R_WAIT;
        mad.lo.u32 sp,ks,32768,sm; ld.shared.u32 tmp,[sp+{2 * KV_BYTES}]; xor.b32 sums0,sums0,tmp;
        mbarrier.arrive.shared::cta.b64 _,[br+{KV_FREE}];
        add.u32 t,t,1; setp.lt.u32 pred,t,16; @pred bra R_TILE;
        mul.wide.u32 gp,bi,49152;add.u64 gp,gp,optr;st.global.u32 [gp],sums0;
        and.b32 tmp,iter,1;mad.lo.u32 br,tmp,8,sm;
        mbarrier.arrive.shared::cta.b64 _,[br+{CONTROL + 256}],8;
        add.u32 bi,bi,{c.grid}; add.u32 iter,iter,1;
        setp.lt.u32 pred,bi,{c.rows}; @pred bra R_ROW; bra END;
        PREP:
        """
        return source[:a] + consumer + prep[prep.index("setp.eq.u32 pred,lane,0;") :] + prod + end

    def cut(first, last, repl="", after=""):
        nonlocal source
        i = source.index(first, source.index(after))
        j = source.index(last, i)
        source = source[:i] + repl + "\n" + source[j:]

    sync = "tcgen05.fence::after_thread_sync;"
    cut(sync, "add.u32 iter,iter,1;", sync + " bar.sync 3,128;", after="W_EPI:")
    if stage == "pv":
        return source
    slot = "mov.u32 ks,seqslot;"
    cut(slot, "mad.lo.u32 br,ks,8,sm;", slot, after="W_P:")
    cut(sync, "CORR_SKIP:", sync, after="W_PREV:")
    if stage == "softmax":
        return source
    # Preserve the same credits as the full kernel. Each score bank has four
    # readers. Its P and row maximum stay live until the previous PV retires.
    soft = source.index("W_SOFT:")
    previous = source.index("    mad.lo.u32 ev,t,2,side;", soft)
    max_wait = source[previous : source.index("FIRST_MAX:", previous) + len("FIRST_MAX:")]
    previous = source.rindex("setp.eq.u32 pred,t,0;", soft, source.index("W_P_BANK:", soft))
    stop = source.index(sync, source.index("P_FREE:", previous)) + len(sync)
    p_wait = source[previous:stop]
    previous = source.index("mad.lo.u32 br,side,8,sm;", source.index("st.shared.f32 [sp],m;", soft))
    stop = source.index("@pred mbarrier.arrive.shared::cta.b64 _,[br];", previous) + len(
        "@pred mbarrier.arrive.shared::cta.b64 _,[br];"
    )
    max_ready = source[previous:stop]
    signal = f"""
        bar.warp.sync 0xffffffff; setp.eq.u32 pred,lane,0; mad.lo.u32 br,side,8,sm;
        @pred mbarrier.arrive.shared::cta.b64 _,[br+{CONTROL + 272}];
        {max_wait}
        {p_wait}
        {max_ready}
        mad.lo.u32 br,side,8,sm;
        @pred mbarrier.arrive.shared::cta.b64 _,[br+{CONTROL + 80}];
    """
    cut(sync, "add.u32 t,t,1;", sync + signal, after="W_SOFT:")
    cut("mad.lo.u32 idx,side,128,head;", "CORR_SKIP:", after="W_STAT:")
    if stage == "scaffold":
        cut("mov.u32 ap,qbase;", "mad.lo.u32 br,side,8,sm;", after="SCORE_CLEAR:")
    return source


def _split_body(c, stage):
    source = generate(c)
    if stage in ("main", "full"):
        return source
    start = source.index("setp.lt.u32 pred,warp,8;")
    end = source.index("\nEND:")
    if stage == "setup":
        return source[:start] + source[end:]
    if stage == "ring":
        # The consumer releases each SW64 slot after reading a word. The XOR
        # written for every row and split is checked against the page table.
        prod = source[source.index("PRODUCE:") : source.index("\nMMA:")]
        consumer = f"""
        setp.eq.u32 pred,warp,13; @pred bra PRODUCE;
        setp.ne.u32 pred,tid,384; @pred bra END;
        mov.u32 t,0; mov.u32 sums0,0;
        RING_LOOP:
        and.b32 ks,t,3; shr.u32 phase,t,2; and.b32 phase,phase,1;
        mad.lo.u32 br,ks,8,sm; add.u32 br,br,169088;
        RING_WAIT: mbarrier.test_wait.parity.shared::cta.b64 ok,[br],phase;
        @!ok bra RING_WAIT;
        mad.lo.u32 sp,ks,32768,sm; ld.shared.u32 tmp,[sp+32768]; xor.b32 sums0,sums0,tmp;
        mad.lo.u32 br,ks,8,sm; add.u32 br,br,169120; mbarrier.arrive.shared::cta.b64 _,[br];
        add.u32 t,t,1; setp.lt.u32 pred,t,{16 // c.splits}; @pred bra RING_LOOP;
        mad.lo.u32 idx,bi,{c.splits},split;
        mul.wide.u32 gp,idx,{128 * 192 * (4 if c.splits > 1 else 2)};
        add.u64 gp,gp,optr; st.global.u32 [gp],sums0; bra END;
        """
        return source[:start] + consumer + prod + source[end:]

    def between(s, first, last, replacement="", *, after=""):
        i = s.index(first, s.index(after))
        j = s.index(last, i)
        return s[:i] + replacement + "\n" + s[j:]

    fence = "tcgen05.fence::after_thread_sync;"
    source = between(source, fence, "\nEND:", fence, after="W_EPI:")
    if stage == "pv":
        return source
    source = between(
        source, "rem.u32 ks,t,4;", "mad.lo.u32 br,ks,8,sm;", "rem.u32 ks,t,4;", after="W_P:"
    )
    source = between(source, fence, "CORR_SKIP:", fence, after="W_PREV:")
    if stage == "softmax":
        return source
    signal = """
        bar.warp.sync 0xffffffff; setp.eq.u32 pred,lane,0;
        mad.lo.u32 br,side,8,sm; add.u32 br,br,169184; @pred mbarrier.arrive.shared::cta.b64 _,[br];
        mad.lo.u32 br,side,8,sm; add.u32 br,br,169168; @pred mbarrier.arrive.shared::cta.b64 _,[br];
    """
    source = between(source, fence, "add.u32 t,t,1;", fence + signal, after="W_SOFT:")
    source = between(source, "setp.lt.u32 pred,t,1;", "CORR_SKIP:", after="W_STAT:")
    if stage == "scaffold":
        source = between(
            source, fence, "mad.lo.u32 br,side,8,sm;", fence + " and.b32 side,t,1;", after="W_QK:"
        )
    elif stage != "qk":
        raise ValueError(stage)
    return source


@dsl_user_op
def _probe(ptrs, smem, c, stage, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [p.toint().ir_value() for p in ptrs] + [smem.toint().ir_value()],
        body(c, stage),
        "l,l,l,l,l,l,l,l,r",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


class Prefix(PagedAttention):
    def __init__(self, config, stage):
        super().__init__(config)
        self.stage = stage

    @cute.kernel
    def kernel(self, ptrs: tuple):
        smem = cute.arch.get_dyn_smem(cutlass.Uint8, alignment=1024)
        _probe(ptrs, smem, self.config, self.stage)


def run(rows, stages, repeats, ncu, rank_step=None):
    if rank_step is None:
        args = physical_inputs(rows, 131072, 128, 9)
        label = ("LEDGER", rows)
    else:
        from workload_bench import workload_inputs

        args = workload_inputs(rank_step["lengths"], 128, 3945)
        label = ("WORKLOAD_LEDGER", rank_step["regime"], rows, rank_step["target_mean"] // 1024)
    q, kv, ids, table, req, pos, out = args
    expected = reference_rows(args, 16)
    sms = torch.cuda.get_device_properties(q.device).multi_processor_count
    if tail_geometry(rows, table.shape[1], sms):
        from tail_ledger import measure

        return measure(args, expected, stages, repeats, ncu)
    full = make_launch(args, 16)
    full()
    check_output(out, expected)
    c = geometry(rows, table.shape[1], sms)
    splits = c.splits
    part = torch.empty(
        (rows, splits, 128, 192),
        dtype=torch.float32 if c.splits > 1 else out.dtype,
        device=q.device,
    )
    stats = torch.empty((rows, splits, 128, 2), dtype=torch.float32, device=q.device)
    desc = _descriptor(kv)
    output_map = _output_descriptor(part) if c.prefetch else stats
    ptrs = tuple(
        make_ptr(cutlass.Uint8, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=4)
        for t in (q, desc, ids, table, req, pos, part, output_map)
    )
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    calls = {}
    for stage in stages:
        if stage == "full":
            calls[stage] = full
            continue
        kernel = cute.compile(Prefix(c, stage), ptrs, stream)
        calls[stage] = lambda k=kernel: k(ptrs, stream)
        calls[stage]()
        torch.cuda.synchronize()
        if stage == "ring":
            physical = torch.where(ids >= 0, table[req.long()[:, None], ids.long().clamp_min(0)], 0)
            words = kv.view(torch.int32)[physical[:, ::8].long() * 16, 0].view(rows, splits, -1)
            check = words[..., 0].clone()
            for i in range(1, words.shape[-1]):
                check.bitwise_xor_(words[..., i])
            assert torch.equal(part.view(torch.int32)[:, :, 0, 0], check)
        if stage == "main":
            if splits > 1:
                merge_partials(part, stats, out, splits)
            else:
                out.copy_(part[:, 0])
            check_output(out, expected)

    if ncu:
        cold = torch.ones((256 << 20) // 4, device=q.device)
        for name, call in calls.items():
            cold.sum()
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStart()
            call()
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStop()
            print("PROFILE", rows, name, flush=True)
        return
    results = {s: [] for s in stages}
    for rep in range(repeats):
        for s in stages if rep % 2 == 0 else reversed(stages):
            us = 1000 * Timer.cupti(calls[s], warmup=3, min_duration_ms=5, min_rep=12, max_rep=64)
            results[s].append(us)
    for name, values in results.items():
        print(*label, c.splits, name, median(values), *values, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    shapes = p.add_mutually_exclusive_group()
    shapes.add_argument("--rows", type=int, nargs="+")
    shapes.add_argument("--workload-target", nargs="+", metavar="REQUESTS:MEAN_K")
    p.add_argument("--stages", nargs="+", choices=STAGES, default=STAGES)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--ncu", action="store_true")
    a = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    if not a.ncu:
        force_displacement()
    if a.workload_target:
        from workload_bench import workload_step

        for spec in a.workload_target:
            requests, mean_k = (int(x) for x in spec.split(":"))
            rank_step = workload_step("dp8", requests, mean_k)
            run(requests * 9, a.stages, a.repeats, a.ncu, rank_step)
    else:
        for rows in a.rows or (36, 1152):
            run(rows, a.stages, a.repeats, a.ncu)
