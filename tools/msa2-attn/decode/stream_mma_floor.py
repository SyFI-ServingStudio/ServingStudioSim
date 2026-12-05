"""Measure the issued QK/PV instruction rate using one resident 128-token KV tile."""

import argparse
import ctypes as ct
import subprocess
import tempfile
from pathlib import Path
from statistics import median

import torch
from batched import force_displacement, physical_inputs

from profiling.profilers.timer import Timer
from profiling.runners.attention.sparse_shared_kv_cute_stream import (
    Geometry,
    _descriptor,
    generate,
)


def _resident(c, repeats):
    s = generate(c)

    def take(start, stop, *, after=""):
        i = s.index(start, s.index(after))
        return s[i : s.index(stop, i)]

    prefix = s[: s.index("setp.lt.u32 pred,warp,8;")]
    produce = (
        take("PRODUCE:", "\n// Issue QK")
        .replace("setp.lt.u32 pred,t,16;", "setp.lt.u32 pred,t,1;")
        .replace("bra END;", "bra RESULT;")
    )
    qk = take("and.b32 side,t,1;", "mad.lo.u32 br,side,8,sm;", after="W_QK:").replace(
        "mad.lo.u32 scol,side,128,tbase;", "mov.u32 scol,tbase;"
    )
    pv = (
        take("rem.u32 ks,t,4;", "mad.lo.u32 br,ks,8,sm;", after="W_P:")
        .replace("rem.u32 ks,t,4;", "mov.u32 ks,0;")
        .replace("mad.lo.u32 pcol,side,128,tbase;", "add.u32 pcol,tbase,64;")
    )
    ones = "{" + ",".join(["xx"] * 32) + "}"
    code = f"""
        setp.ge.u32 pred,tid,128; @pred bra P_DONE;
        shl.b32 haddr,warp,21; add.u32 haddr,haddr,tbase; add.u32 pcol,haddr,128;
        mov.u32 xx,0x38383838;
        tcgen05.st.sync.aligned.32x32b.x32.b32 [pcol],{ones};
        add.u32 pcol,pcol,32; tcgen05.st.sync.aligned.32x32b.x32.b32 [pcol],{ones};
        tcgen05.wait::st.sync.aligned; tcgen05.fence::before_thread_sync;
        P_DONE: bar.sync 0; setp.eq.u32 pred,warp,13; @pred bra PRODUCE;
        setp.ne.u32 pred,warp,12; @pred bra RESULT;
        elect.sync _|pred,0xffffffff; @!pred bra RESULT;
        add.u32 br,sm,169088;
        BOOT: mbarrier.test_wait.parity.shared::cta.b64 ok,[br],0; @!ok bra BOOT;
        tcgen05.fence::after_thread_sync; mov.u32 ks,0; mov.u32 t,0;
        ISSUE: {qk} {pv}
        add.u32 t,t,1; setp.lt.u32 pred,t,{repeats}; @pred bra ISSUE;
        add.u32 br,sm,169120;
        tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [br]; bra RESULT;
    """
    check = """
        RESULT: setp.ne.u32 pred,warp,0; @pred bra END;
        add.u32 br,sm,169120;
        RETIRE: mbarrier.test_wait.parity.shared::cta.b64 ok,[br],0; @!ok bra RETIRE;
        tcgen05.fence::after_thread_sync;
        tcgen05.ld.sync.aligned.32x32b.x1.b32 {xx},[tbase];
        add.u32 tmp,tbase,256; tcgen05.ld.sync.aligned.32x32b.x1.b32 {yy},[tmp];
        tcgen05.wait::ld.sync.aligned; mul.wide.u32 gp,bi,8; add.u64 gp,gp,stats;
        setp.eq.u32 pred,lane,0; @pred st.global.v2.b32 [gp],{xx,yy};
    """
    return prefix + code + produce + check + s[s.index("\nEND:") :]


def assemble(c, repeats, arch):
    # The DSL-bundled assembler aborts on a long sequence with one final commit.
    # Use the toolkit's ptxas on the identical resident instruction stream.
    body = _resident(c, repeats)
    for i in range(9):
        body = body.replace(f"${i}", f"arg{i}")
    params = ", ".join(f".param .u64 p{i}" for i in range(8))
    header = f""".version 8.8
.target {arch}
.address_size 64
.extern .shared .align 1024 .b8 dynamic[];
.visible .entry resident({params}) .reqntid 512,1,1 .minnctapersm 1 {{
.reg .b64 arg<8>; .reg .b32 arg8; mov.u32 arg8,dynamic;
"""
    header += "".join(f"ld.param.u64 arg{i},[p{i}];\n" for i in range(8))
    with tempfile.TemporaryDirectory() as folder:
        ptx = Path(folder) / "resident.ptx"
        binary = ptx.with_suffix(".cubin")
        ptx.write_text(header + body + "\nret;\n}\n")
        subprocess.run(["ptxas", "-arch=" + arch, str(ptx), "-o", str(binary)], check=True)
        return binary.read_bytes()


def bind(cubin, c, tensors):
    lib = ct.CDLL("libcuda.so.1")

    def check(rc):
        if rc:
            raise RuntimeError(f"CUDA driver error {rc}")

    module, kernel = ct.c_void_p(), ct.c_void_p()
    check(lib.cuModuleLoadData(ct.byref(module), ct.c_char_p(cubin)))
    check(lib.cuModuleGetFunction(ct.byref(kernel), module, b"resident"))
    check(lib.cuFuncSetAttribute(kernel, 8, 172032))
    words = [ct.c_uint64(t.data_ptr()) for t in tensors]
    params = (ct.c_void_p * len(words))(*(ct.addressof(w) for w in words))
    stream = ct.c_void_p(torch.cuda.current_stream().cuda_stream)

    def call():
        _ = words, module, tensors
        check(lib.cuLaunchKernel(kernel, c.grid, 1, 1, 512, 1, 1, 172032, stream, params, None))

    return call


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--offline", action="store_true")
    args = p.parse_args()
    if args.offline:
        for arch in ("sm_100a", "sm_103a"):
            assemble(Geometry(592, 8192, 1, 592), 64, arch)
            print("Built resident control", arch)
        return
    force_displacement()
    rows = torch.cuda.get_device_properties(0).multi_processor_count * 4
    q, kv, blocks, tab, req, pos, out = physical_inputs(rows, 131072, 128, 9)
    c = Geometry(rows, tab.shape[1], 1, rows)
    desc = _descriptor(kv)
    result = torch.empty((rows, 2), dtype=torch.float32, device=q.device)
    tensors = (q, desc, blocks, tab, req, pos, out, result)
    page = tab[req.long()[:, None], blocks[:, :8].long()].long()
    tokens = (page[:, :, None] * 16 + torch.arange(16, device=q.device)).reshape(rows, 128)
    tile = kv.view(torch.uint8)[tokens].view(kv.dtype).float()
    dot = (q[:, 0].float() * tile[:, 0]).sum(-1)
    v = 2 * tile[:, :, 64].sum(-1)
    for repeats in (8, 32, 64, 128):
        call = bind(assemble(c, repeats, "sm_100a"), c, tensors)
        call()
        torch.testing.assert_close(result[:, 0], dot, rtol=0.0005, atol=0.002)
        torch.testing.assert_close(result[:, 1], v * repeats, rtol=0.002, atol=0.1)
        us = [1000 * Timer.cupti(call, warmup=2, min_duration_ms=5, max_rep=60) for _ in range(3)]
        flops = rows * repeats * 2 * 128 * 128 * (256 + 2 * 192)
        print("RESIDENT", rows, repeats, flops, median(us), *us, flush=True)


if __name__ == "__main__":
    main()
