"""IKET per-warp trace of the persistent single-stream decode kernel.

Fragments come from the production PTX. The trace repeats completed waits to
separate waits from work. Two live softmax scalars spill into 2 KiB of unused
shared memory between scopes. Measure wall time on the uninstrumented dispatch.
"""

import argparse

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
    generate,
    geometry,
    merge_partials,
    tail_geometry,
)
from profiling.runners.attention.sparse_shared_kv_inputs import check_output, reference


def piece(c, name):
    s = generate(c)

    def select(start, end, source=s):
        i = source.index(start) + len(start)
        return source[i : source.index(end, i)]

    first = s.index("setp.eq.u32 pred,warp,12;")
    base = s[:first] + "mov.u32 bi,$9; mov.u32 t,$10;\n"
    if c.prefetch:
        base += (
            f"div.u32 tmp,bi,{c.grid}; and.b32 tmp,tmp,1; setp.eq.u32 pred,tmp,1; "
            "selp.u32 qbase,172032,0,pred; selp.u32 mbase,40832,0,pred;\n"
        )
    tmem = "add.u32 sp,sm,163840; ld.shared.u32 tbase,[sp];\n"

    def fragment(body):
        return base + body + "\nROLE_DONE:\n}"

    if name == "alloc":
        return fragment(select("and.b32 head,tid,127;", "ROW_LOOP:"))
    if name == "stage":
        return fragment(select("ROW_LOOP:", "setp.lt.u32 pred,warp,8;"))
    if name == "prefetch":
        begin = s.index("    add.u32 nrow,bi,")
        end = s.index("// Four 32 KiB slots", begin)
        return fragment(s[begin:end].replace("bra END;", "bra ROLE_DONE;"))
    if name == "join":
        return fragment("bar.sync 0;")
    if name == "free":
        return fragment(
            tmem
            + "setp.eq.u32 pred,warp,12;"
            + select("setp.eq.u32 pred,warp,12;", "EXIT:", s[s.index("\nEND:") :])
            + "EXIT:"
        )

    def wait(body, label):
        end = "@!ok bra " + label + ";"
        return body[: body.index(end) + len(end)]

    if name in ("load", "load_wait"):
        b = select("PROD_LOOP:", "add.u32 t,t,1;")
        if name == "load_wait":
            b = wait(b.replace("bra PROD_NEW;", "bra ROLE_DONE;"), "W_LOAD")
        elif c.prefetch:
            b += (
                f"setp.eq.u32 pred,t,{16 // c.splits - 1}; setp.eq.and.u32 pred,lane,0,pred; "
                "add.u32 br,sm,169328; @pred mbarrier.arrive.shared::cta.b64 _,[br];"
            )
        return fragment(b)
    if name in ("qk", "qk_wait", "pv", "pv_wait"):
        qk = name.startswith("qk")
        b = select("mov.u32 t,xit;", "MMA_NEXT:") if qk else select("sub.u32 t,xit,2;", "MMA_Q:")
        return fragment(tmem + (wait(b, "W_QK" if qk else "W_P") if name.endswith("wait") else b))
    if name in ("soft", "soft_wait"):
        pre = select("setmaxnreg.inc.sync.aligned.u32 192;", "mov.f32 old,")
        b = select("SOFT_LOOP:", "add.u32 t,t,1;")
        if name == "soft_wait":
            return fragment(tmem + pre + wait(b, "W_SOFT"))
        spill = "mad.lo.u32 xx,side,128,head; mad.lo.u32 xx,xx,4,sm; add.u32 xx,xx,169344; "
        init = (
            spill + "mov.f32 old,0ff149f2ca; mov.f32 den,0f00000000; setp.ne.u32 pred,t,0; "
            "@pred ld.shared.f32 old,[xx]; @pred ld.shared.f32 den,[xx+1024]; "
        )
        return fragment(
            tmem + pre + init + b + spill + "st.shared.f32 [xx],old; st.shared.f32 [xx+1024],den;"
        )
    pre = select("setmaxnreg.dec.sync.aligned.u32 88;", "mov.u32 t,0;")
    if name == "epi":
        return fragment(tmem + pre + select("@pred bra CORR_LOOP;", "\nEND:"))
    b = select("CORR_LOOP:", "@pred bra CORR_LOOP;").rsplit("add.u32 t,t,1;", 1)[0]
    if name == "rescale":
        return fragment(tmem + pre + b)
    if name == "rescale_wait":
        return fragment(tmem + pre + wait(b, "W_STAT"))
    raise ValueError(name)


@dsl_user_op
def step(ptrs, smem, c, row, tile, name, *, loc=None, ip=None):
    args = [p.toint().ir_value() for p in ptrs] + [
        smem.toint().ir_value(),
        cutlass.Int32(row).ir_value(),
        cutlass.Int32(tile).ir_value(),
    ]
    llvm.inline_asm(
        None, args, piece(c, name), "l,l,l,l,l,l,l,l,r,r,r", has_side_effects=True, loc=loc, ip=ip
    )


class Traced(PagedAttention):
    @cute.kernel
    def kernel(self, ptrs: tuple):
        c = self.config
        sm = cute.arch.get_dyn_smem(cutlass.Uint8, alignment=1024)
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        first = cute.arch.block_idx()[0] // c.splits
        nt = 16 // c.splits
        iket.range_push("Reserve TMEM")
        step(ptrs, sm, c, first, 0, "alloc")
        iket.range_pop()
        for row in range(first, c.rows, c.grid if c.splits == 1 else c.rows):
            iket.range_push("Load query and map pages", row)
            step(ptrs, sm, c, row, 0, "stage")
            iket.range_pop()
            if warp < 8:
                cute.arch.setmaxregister_increase(192)
                for t in range(nt // 2):
                    iket.range_push("Softmax wait for QK", t)
                    step(ptrs, sm, c, row, t, "soft_wait")
                    iket.range_pop()
                    iket.range_push("Max, exp, sum and publish P", t)
                    step(ptrs, sm, c, row, t, "soft")
                    iket.range_pop()
            elif warp < 12:
                cute.arch.setmaxregister_decrease(88)
                for t in range(nt):
                    iket.range_push("Wait for row maximum", t)
                    step(ptrs, sm, c, row, t, "rescale_wait")
                    iket.range_pop()
                    iket.range_push("Rescale output accumulator", t)
                    step(ptrs, sm, c, row, t, "rescale")
                    iket.range_pop()
                iket.range_push("Normalize and store BF16")
                step(ptrs, sm, c, row, 0, "epi")
                iket.range_pop()
            else:
                cute.arch.setmaxregister_decrease(40)
                if warp == 12:
                    if cute.arch.lane_idx() == 0:
                        for t in range(nt + 2):
                            if t >= 2:
                                iket.range_push("MMA wait for probabilities", t - 2)
                                step(ptrs, sm, c, row, t - 2, "pv_wait")
                                iket.range_pop()
                                iket.range_push("Issue PV from the KV ring", t - 2)
                                step(ptrs, sm, c, row, t - 2, "pv")
                                iket.range_pop()
                            if t < nt:
                                iket.range_push("MMA wait for paged TMA", t)
                                step(ptrs, sm, c, row, t, "qk_wait")
                                iket.range_pop()
                                iket.range_push("Issue QK", t)
                                step(ptrs, sm, c, row, t, "qk")
                                iket.range_pop()
                elif warp == 13:
                    for t in range(nt):
                        iket.range_push("Wait for free KV slot", t)
                        step(ptrs, sm, c, row, t, "load_wait")
                        iket.range_pop()
                        iket.range_push("Issue 4 KiB page loads", t)
                        step(ptrs, sm, c, row, t, "load")
                        iket.range_pop()
                elif cutlass.const_expr(c.prefetch):
                    iket.range_push("Stage next query and page map", row)
                    step(ptrs, sm, c, row, 0, "prefetch")
                    iket.range_pop()
            iket.range_push("Join persistent row")
            step(ptrs, sm, c, row, 0, "join")
            iket.range_pop()
        step(ptrs, sm, c, first, 0, "free")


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
    expected = torch.stack([reference(args, 16, i) for i in range(a.rows)])
    start = tail[0].rows if tail else 0
    desc = _descriptor(kv)
    part = torch.empty(
        (c.rows, c.splits, 128, 192),
        dtype=torch.float32 if c.splits > 1 else out.dtype,
        device=q.device,
    )
    stats = torch.empty((c.rows, c.splits, 128, 2), dtype=torch.float32, device=q.device)
    tensors = q[start:], desc, ids[start:], table, req[start:], pos[start:], part, stats
    if tail:
        tensors = (q, desc, ids, table, req, pos, out, out, *tensors)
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
