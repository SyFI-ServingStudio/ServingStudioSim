"""Measure the complete waves with progressively more work in the final, split wave."""

from statistics import median

import cutlass
import cutlass.cute as cute
import torch
from batched import force_displacement
from cuda.bindings import driver as cuda
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import make_ptr
from cutlass.cutlass_dsl import dsl_user_op
from stream_ledger import STAGES, body
from workload_bench import workload_inputs, workload_step

from profiling.profilers.timer import Timer
from profiling.runners.attention.sparse_shared_kv_cute_stream import (
    TailAttention,
    _descriptor,
    _mainloop,
    _output_descriptor,
    make_launch,
    merge_partials,
    tail_geometry,
)
from profiling.runners.attention.sparse_shared_kv_cute_stream.ptx import _scope_labels
from profiling.runners.attention.sparse_shared_kv_oracle import check_output, reference_rows


@dsl_user_op
def _tail_probe(ptrs, smem, config, stage, *, loc=None, ip=None):
    source = body(config, stage)
    begin = source.index("    setp.eq.u32 pred,warp,12;")
    end = source.index("ROW_LOOP:", begin)
    source = _scope_labels(source[:begin] + source[end:])
    llvm.inline_asm(
        None,
        [p.toint().ir_value() for p in ptrs] + [smem.toint().ir_value()],
        source,
        "l,l,l,l,l,l,l,l,r",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


class TailPrefix(TailAttention):
    def __init__(self, prefix, tail, stage):
        super().__init__(prefix, tail)
        self.stage = stage

    @cute.kernel
    def kernel(self, ptrs: tuple):
        smem = cute.arch.get_dyn_smem(cutlass.Uint8, alignment=1024)
        _mainloop(ptrs[:8], smem, self.config, self.tail.grid)
        cute.arch.barrier()
        if cute.arch.block_idx()[0] < self.tail.grid:
            _tail_probe(ptrs[8:], smem, self.tail, self.stage)


def measure(args, expected, stages=STAGES, repeats=3, ncu=False):
    q, kv, ids, table, req, pos, out = args
    prefix, tail = tail_geometry(
        len(q), table.shape[1], torch.cuda.get_device_properties(q.device).multi_processor_count
    )
    start = prefix.rows
    partial = torch.empty((tail.rows, tail.splits, 128, 192), dtype=torch.float32, device=q.device)
    stats = torch.empty((tail.rows, tail.splits, 128, 2), dtype=torch.float32, device=q.device)
    desc = _descriptor(kv)
    tensors = (
        q,
        desc,
        ids,
        table,
        req,
        pos,
        out,
        _output_descriptor(out) if prefix.prefetch else out,
        q[start:],
        desc,
        ids[start:],
        table,
        req[start:],
        pos[start:],
        partial,
        stats,
    )
    ptrs = tuple(
        make_ptr(cutlass.Uint8, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=4)
        for t in tensors
    )
    stream = cuda.CUstream(torch.cuda.current_stream(q.device).cuda_stream)
    prefix_args = q[:start], kv, ids[:start], table, req[:start], pos[:start], out[:start]
    prefix_expected = reference_rows(prefix_args, 16)
    calls = {"prefix": make_launch(prefix_args, 16)}
    calls["prefix"]()
    check_output(out[:start], prefix_expected)
    for stage in stages:
        if stage == "full":
            calls[stage] = make_launch(args, 16)
        else:
            k = cute.compile(TailPrefix(prefix, tail, stage), ptrs, stream)
            calls[stage] = lambda fn=k: fn(ptrs, stream)
        out.fill_(float("nan"))
        calls[stage]()
        check_output(out[:start], prefix_expected)
        if stage == "ring":
            blocks = ids[start:]
            phys = torch.where(
                blocks >= 0, table[req[start:].long()[:, None], blocks.long().clamp_min(0)], 0
            )
            words = kv.view(torch.int32)[phys[:, ::8].long() * 16, 0].view(
                tail.rows, tail.splits, -1
            )
            check = words[..., 0].clone()
            for i in range(1, words.shape[-1]):
                check.bitwise_xor_(words[..., i])
            assert torch.equal(partial.view(torch.int32)[:, :, 0, 0], check)
        if stage == "main":
            merge_partials(partial, stats, out[start:], tail.splits)
        if stage in ("main", "full"):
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
            print("PROFILE", len(q), name, flush=True)
        return
    times = {name: [] for name in calls}
    for rep in range(repeats):
        for name in calls if rep % 2 == 0 else reversed(calls):
            times[name].append(
                1000 * Timer.cupti(calls[name], warmup=3, min_duration_ms=5, min_rep=12, max_rep=64)
            )
    for name, values in times.items():
        print(
            "TAIL_LEDGER",
            len(q),
            prefix.rows,
            tail.splits,
            name,
            median(values),
            *values,
            flush=True,
        )


if __name__ == "__main__":
    force_displacement()
    torch.backends.cuda.matmul.allow_tf32 = False
    for requests, mean_k in ((99, 147), (34, 150), (36, 118)):
        args = workload_inputs(workload_step("dp8", requests, mean_k)["lengths"], 128, 3945)
        measure(args, reference_rows(args, 16))
