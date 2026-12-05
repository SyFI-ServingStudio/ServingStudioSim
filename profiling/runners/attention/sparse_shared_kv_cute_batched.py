"""SM100a H16 sparse shared-KV decode: native swapAB fp8 UMMA and page TMA.

One CTA owns the 2,048 or fewer selected tokens of one row. A dedicated warp
issues 4-KiB sparse page TMA into a four-slot shared-memory ring. A separate
warp overlaps 128 token x 16 head QK with the preceding tile's PV in TMEM,
covering the actual 192 V channels with 64- and 128-row MMAs. Four softmax
warps keep running max/den stable, publishing an FP8 P and correcting O if
the score range changes. All page validity decisions occur on device.

Tested on B200 with CUTLASS DSL 4.5.1. QK/PV hardware descriptors were
checked against the Gluon reference and B200 output oracle. The 4-D paged
TMA descriptor is adapted with permission from m4-explore/x-fa4's frozen
row128-p159 kernel.py. Inline PTX is expanded by CuTe at compile time;
there is no external linker, binary, or dependency on a particular worktree.

Fast mode stores 4 * exp(score / 16) into the FP8 PV operand. It records the
maximum absolute raw score before quantization. An entire row is recomputed
in-place with the stable method if any raw score has magnitude >= 64 or no
fully valid page is present. These guards keep all quantized finite probabilities
within the well-resolved FP8 range and preserve exact singleton behavior.
Two passes share a single allocation: a warp relinquishes TMEM only after
all CTA lanes have made the same fallback decision. No safety check runs on host.
"""

import ctypes
import struct
from dataclasses import dataclass

import cutlass
import cutlass.cute as cute
import torch
from cuda.bindings import driver as cuda
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import make_ptr
from cutlass.cutlass_dsl import dsl_user_op

# SW64, version=1; SBO and LBO in 16B units at bits 32 and 16.
SW64_BASE = 0x8000400000000000
SW64 = SW64_BASE | (32 << 32)


def _k_strides(k_layout):
    """Return stride to next eight tokens and stride to next D64 (16B units)."""
    if k_layout == "strip":
        return 32, 512
    if k_layout == "page":
        return 128, 32
    raise ValueError("k_layout must be 'strip' or 'page'")


def p_byte_offset(token, head):
    """Physical E4M3 P store address relative to rp, 0<=token<128, head<16."""
    b = (token // 64) * 1024 + head * 64 + (token % 64)
    return b ^ ((b >> 3) & 0x30)


def _emit(b, dst, idesc, a_const, offsets, first_acc):
    # Both descriptor start fields are 16-byte units, bits [0:13].
    # ptxas rejects .u32 MMA destination-address operands despite the width;
    # normalize to .b32 so callers can use either type for their address.
    lines = [
        "{",
        ".reg .b32 ua, ub, ui, ud;",
        f"mov.b32 ud, {dst};",
        ".reg .b64 uba, ubb, uda, udb;",
        ".reg .pred uyes, uno;",
        "bfe.u32 ua, rk, 4, 14;",
        f"bfe.u32 ub, {b}, 4, 14;",
        "cvt.u64.u32 uba, ua;",
        "cvt.u64.u32 ubb, ub;",
        f"mov.b32 ui, {idesc:#010x};",
        "setp.eq.u32 uyes, 0, 0;",
        "setp.ne.u32 uno, 0, 0;",
    ]
    for i, (a_off, b_off) in enumerate(offsets):
        lines += [
            f"add.u64 uda, uba, {a_const + a_off:#018x};",
            f"add.u64 udb, ubb, {SW64 + b_off:#018x};",
            f"tcgen05.mma.cta_group::1.kind::f8f6f4 [ud], uda, udb, ui, {first_acc if i == 0 else 'uyes'};",
        ]
    return "\n".join([*lines, "}"])


def qk_ptx(k_layout="strip"):
    """S = K @ Q.T; M128 N16 K256, eight K32 steps. Inputs rk,rq,ts."""
    tok8, d64 = _k_strides(k_layout)
    return _emit(
        "rq",
        "ts",
        0x08040010,
        SW64_BASE | (tok8 << 32),
        ((d64 * (i // 2) + 2 * (i % 2), 64 * (i // 2) + 2 * (i % 2)) for i in range(8)),
        "uno",
    )


def _pv(m, dst, k_layout):
    tok8, d64 = _k_strides(k_layout)
    # Reference M64 uses zero LBO because it spans just one D64 chunk.
    leading = d64 if m == 128 or k_layout == "page" else 0
    a_const = SW64_BASE | (tok8 << 32) | (leading << 16)
    return _emit(
        "rp",
        dst,
        0x04048010 if m == 64 else 0x08048010,
        a_const,
        ((d64 * (m // 64) + 4 * tok8 * i, 64 * (i // 2) + 2 * (i % 2)) for i in range(4)),
        "pv_acc",
    )


def pv64_ptx(k_layout="strip"):
    """O64 = K[:,64:128].T @ P (+old O64 if pv_acc). Inputs rk,rp,ta,pv_acc."""
    return _pv(64, "ta", k_layout)


def pv128_ptx(k_layout="strip"):
    """O128 = K[:,128:256].T @ P (+old O128 if pv_acc). Inputs rk,rp,tb,pv_acc."""
    return _pv(128, "tb", k_layout)


def fl(x):
    return "0f" + struct.pack(">f", x).hex()


def vec(p, n, off=0):
    return "{" + ",".join(f"{p}{i}" for i in range(off, off + n)) + "}"


@dataclass(frozen=True)
class Cfg:
    r: int
    pages: int
    width: int
    stages: int = 3
    layout: str = "page"
    splits: int = 1

    @property
    def smem(self):
        return self.stages * 32768 + 20480


def generate(c):
    ST = c.stages
    W = c.width
    nt = (W + 8 * c.splits - 1) // (8 * c.splits)
    K = 4096
    P = K + ST * 32768
    SCR = P + 4096
    PHYS = SCR + 8192
    VALID = PHYS + 512
    STAT = VALID + 512
    TBASE = STAT + 256
    B = TBASE + 64
    assert B + 8 * (ST * 2 + 6) <= c.smem

    def bar(which, index=None):
        off = B + 8 * which
        return (
            f"add.u32 br,sm,{off};"
            if index is None
            else f"mad.lo.u32 br,{index},8,sm; add.u32 br,br,{off};"
        )

    def wait(label):
        return f"W_{label}: mbarrier.try_wait.parity.shared::cta.b64 ok,[br],phase; @!ok bra W_{label};"

    def commit():
        return "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [br];"

    def buf(off, idx=None, stride=1):
        return (
            f"add.u32 sp,sm,{off};"
            if idx is None
            else f"mad.lo.u32 sp,{idx},{stride},sm; add.u32 sp,sp,{off};"
        )

    ready = 0
    free = ST
    score = ST * 2
    pready = score + 2
    done = pready + 2
    # Initial input gather + independent Q swizzle, one warp issuing tensor-core work.
    s = f"""{{
.reg .b32 tid,warp,lane,row,split,sm,tbase,ts,ta,tb,rk,rq,rp,br,sp,i,j,t,z,ks,side,phase,phys,lg,pos,req,vt,idx,off,head,grp,pp,tmp,u,v,xx,yy,zz,tok,ds,ctl,raw,pk<4>;
.reg .b64 qptr,bptr,tableptr,reqptr,posptr,optr,desc,gp;
.reg .f32 x<16>,y<16>,mx,old,den,alpha,local,bias,sh,thresh;
.reg .b16 pa,pb; .reg .pred p,ok,changed,anychange,pv_acc;
mov.u64 qptr,$0; mov.u64 desc,$1; mov.u64 bptr,$2; mov.u64 tableptr,$3; mov.u64 reqptr,$4; mov.u64 posptr,$5; mov.u64 optr,$6; mov.u32 sm,$7;
mov.u32 tid,%tid.x; mov.u32 row,%ctaid.y; mov.u32 split,%ctaid.x; shr.u32 warp,tid,5; and.b32 lane,tid,31;
setp.lt.u32 p,tid,128; @!p bra MD_END;
mul.wide.u32 gp,row,4; add.u64 gp,gp,reqptr;ld.global.u32 req,[gp];mul.wide.u32 gp,row,4;add.u64 gp,gp,posptr;ld.global.s32 pos,[gp];
setp.lt.u32 p,tid,{W};mov.s32 lg,-1;mad.lo.u32 idx,row,{W},tid;mul.wide.u32 gp,idx,4;add.u64 gp,gp,bptr;@p ld.global.s32 lg,[gp];
setp.ge.s32 p,lg,0;mad.lo.u32 idx,req,{c.pages},lg;mul.wide.u32 gp,idx,4;add.u64 gp,gp,tableptr;mov.u32 phys,0;@p ld.global.u32 phys,[gp];
shl.b32 tmp,lg,4;sub.s32 vt,pos,tmp;add.s32 vt,vt,1;max.s32 vt,vt,0;min.s32 vt,vt,16;@!p mov.u32 vt,0;
{buf(PHYS, "tid", 4)} st.shared.u32 [sp],phys;st.shared.u32 [sp+512],vt;
MD_END: setp.lt.u32 p,tid,{2 * ST + 6}; @!p bra INIT_END;{bar(0, "tid")} mbarrier.init.shared::cta.b64 [br],1;
INIT_END: setp.eq.u32 p,warp,4; @!p bra ALLOC_END; {buf(TBASE)} tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [sp],64;
ALLOC_END: mov.u32 idx,tid;
QL: setp.ge.u32 p,idx,256; @p bra QE; shr.u32 head,idx,4;and.b32 tmp,idx,15;shr.u32 xx,tmp,2;and.b32 yy,tmp,3;shr.u32 zz,head,1;and.b32 zz,zz,3;xor.b32 yy,yy,zz;shl.b32 yy,yy,4;mad.lo.u32 sp,xx,1024,sm;mad.lo.u32 sp,head,64,sp;add.u32 sp,sp,yy;
mad.lo.u32 tmp,row,256,idx;mul.wide.u32 gp,tmp,16;add.u64 gp,gp,qptr;cp.async.cg.shared.global [sp],[gp],16;add.u32 idx,idx,192;bra QL;
QE: cp.async.commit_group;cp.async.wait_group 0;fence.proxy.async.shared::cta;bar.sync 0;{buf(TBASE)} ld.shared.u32 tbase,[sp];mov.u32 rq,sm;add.u32 ta,tbase,32;add.u32 tb,tbase,48;
setp.lt.u32 p,warp,4;@p bra SOFT;setp.eq.u32 p,warp,4;@p bra MMA;
PROD:mov.u32 t,0;
PL:rem.u32 ks,t,{ST};setp.lt.u32 p,t,{ST};@p bra PF;div.u32 phase,t,{ST};sub.u32 phase,phase,1;and.b32 phase,phase,1;{bar(free, "ks")}{wait("FREE")}
PF:shl.b32 xx,split,3; mad.lo.u32 idx,t,{c.splits * 8},xx;and.b32 pp,lane,7;add.u32 idx,idx,pp;{buf(PHYS, "idx", 4)}mov.u32 phys,0;setp.lt.u32 p,idx,128;@p ld.shared.u32 phys,[sp];{buf(K, "ks", 32768)}
{bar(ready, "ks")}setp.eq.u32 p,lane,0;@p mbarrier.arrive.expect_tx.shared::cta.b64 _,[br],32768;
"""
    if c.layout == "page":
        s += "shl.b32 phys,phys,1;mov.u32 xx,0;mad.lo.u32 sp,pp,4096,sp;setp.lt.u32 p,lane,8;@p cp.async.bulk.tensor.4d.shared::cta.global.mbarrier::complete_tx::bytes [sp],[desc,{xx,xx,xx,phys}],[br];\n"
    else:
        s += "shr.u32 xx,lane,3;mad.lo.u32 sp,xx,8192,sp;mad.lo.u32 sp,pp,1024,sp;shl.b32 xx,xx,6;shl.b32 phys,phys,4;cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [sp],[desc,{xx,phys}],[br];\n"
    s += f"""add.u32 t,t,1;setp.lt.u32 p,t,{nt};@p bra PL;bra END;
MMA:setp.ne.u32 p,lane,0;@p bra END;mov.u32 i,0;
ML:setp.ge.u32 p,i,{nt};@p bra M_PV;mov.u32 t,i;rem.u32 ks,t,{ST};div.u32 phase,t,{ST};and.b32 phase,phase,1;{bar(ready, "ks")}{wait("K")}tcgen05.fence::after_thread_sync;
{buf(K, "ks", 32768)}mov.u32 rk,sp;and.b32 side,t,1;mad.lo.u32 ts,side,16,tbase;
{qk_ptx(c.layout)} {bar(score, "side")} {commit()}
M_PV:setp.eq.u32 p,i,0;@p bra M_NEXT;sub.u32 t,i,1;and.b32 side,t,1;shr.u32 phase,t,1;and.b32 phase,phase,1;{bar(pready, "side")}{wait("P")}tcgen05.fence::after_thread_sync;
rem.u32 ks,t,{ST};{buf(K, "ks", 32768)}mov.u32 rk,sp;{buf(P, "side", 2048)}mov.u32 rp,sp;setp.ne.u32 pv_acc,t,0;
{pv64_ptx(c.layout)} {pv128_ptx(c.layout)} {bar(done, "side")}{commit()}{bar(free, "ks")}{commit()}
M_NEXT:add.u32 i,i,1;setp.le.u32 p,i,{nt};@p bra ML;bra END;
SOFT:mov.f32 old,{fl(-1.0e30)};mov.f32 den,0f00000000;mov.u32 t,0;
SL:and.b32 side,t,1;shr.u32 phase,t,1;and.b32 phase,phase,1;{bar(score, "side")}{wait("S")}tcgen05.fence::after_thread_sync;
shl.b32 tmp,warp,21;add.u32 ts,tmp,tbase;mad.lo.u32 ts,side,16,ts;tcgen05.ld.sync.aligned.32x32b.x16.b32 {vec("x", 16)},[ts];tcgen05.wait::ld.sync.aligned;
{buf(SCR, "tid", 64)}
"""
    for j in range(0, 16, 4):
        s += f"st.shared.v4.f32 [sp+{j * 4}],{vec('x', 4, j)};\n"
    s += f"""bar.sync 1,128;
// Warp = 4 heads, each 4-lane group owns 16 consecutive tokens.
and.b32 xx,lane,3; mad.lo.u32 head,warp,4,xx;shr.u32 grp,lane,2;shl.b32 tok,grp,4;
{buf(SCR, "grp", 1024)} mad.lo.u32 sp,head,4,sp;
shl.b32 xx,split,3; mad.lo.u32 idx,t,{c.splits * 8},xx;add.u32 idx,idx,grp;{buf(VALID, "idx", 4).replace("sp", "br")}mov.u32 vt,0;setp.lt.u32 p,idx,128;@p ld.shared.u32 vt,[br];mov.f32 mx,{fl(-1.0e30)};
"""
    for j in range(16):
        s += f"ld.shared.f32 x{j},[sp+{j * 64}];setp.lt.u32 p,{j},vt;@!p mov.f32 x{j},0fff800000;max.f32 mx,mx,x{j};\n"
    for d in (4, 8, 16):
        s += f"shfl.sync.bfly.b32 sh,mx,{d},31,-1;max.f32 mx,mx,sh;\n"
    s += f"""mul.f32 mx,mx,{fl(1.4426950408889634 / 16)};max.f32 mx,mx,old;sub.f32 thresh,mx,old;setp.gt.f32 changed,thresh,{fl(4)};selp.f32 mx,mx,old,changed;sub.f32 alpha,old,mx;ex2.approx.ftz.f32 alpha,alpha;mov.f32 old,mx;mul.f32 den,den,alpha;
{buf(STAT, "head", 4)}setp.eq.u32 p,grp,0;@p st.shared.f32 [sp],alpha;
sub.f32 bias,{fl(3)},mx;mov.f32 local,0f00000000;
"""
    for j in range(16):
        s += f"fma.rn.f32 x{j},x{j},{fl(1.4426950408889634 / 16)},bias;ex2.approx.ftz.f32 x{j},x{j};add.f32 local,local,x{j};\n"
    for j in range(4):
        s += f"cvt.rn.satfinite.e4m3x2.f32 pa,x{4 * j + 1},x{4 * j};cvt.rn.satfinite.e4m3x2.f32 pb,x{4 * j + 3},x{4 * j + 2};mov.b32 pk{j},{{pa,pb}};\n"
    s += f"""add.f32 den,den,local;{buf(P, "side", 2048)}shr.u32 xx,grp,2;shl.b32 xx,xx,10;mad.lo.u32 xx,head,64,xx;and.b32 yy,tok,63;add.u32 xx,xx,yy;shr.u32 yy,xx,3;and.b32 yy,yy,48;xor.b32 xx,xx,yy;add.u32 sp,sp,xx;st.shared.v4.b32 [sp],{vec("pk", 4)};
bar.red.or.pred anychange,1,128,changed;setp.ne.u32 p,t,0;and.pred p,p,anychange;@!p bra SC_DONE;
sub.u32 z,t,1;and.b32 side,z,1;shr.u32 phase,z,1;and.b32 phase,phase,1;{bar(done, "side")}{wait("D0")}tcgen05.fence::after_thread_sync;
"""

    def output(scale):
        ss = ""
        for m in (64, 128):
            n = 8 if m == 64 else 16
            mode = "16x32bx2.x8" if m == 64 else "32x32b.x16"
            imm = ",8" if m == 64 else ""
            o = "ta" if m == 64 else "tb"
            ss += f"shl.b32 tmp,warp,21;add.u32 ts,{o},tmp;tcgen05.ld.sync.aligned.{mode}.b32 {vec('x', n)},[ts]{imm};tcgen05.wait::ld.sync.aligned;\n"
            ss += (
                "shr.u32 head,lane,4;shl.b32 head,head,3;and.b32 xx,lane,15;mad.lo.u32 xx,warp,16,xx;"
                if m == 64
                else "mov.u32 head,0;add.u32 xx,tid,64;"
            ) + "\n"
            ss += buf(STAT, "head", 4) + "\n"
            if not scale:
                ss += f"mad.lo.u32 idx,row,16,head;mad.lo.u32 idx,idx,192,xx;mul.wide.u32 gp,idx,2;add.u64 gp,gp,optr;\n"
            for h in range(n):
                ss += f"ld.shared.f32 alpha,[sp+{4 * h}];mul.f32 x{h},x{h},alpha;\n"
                if not scale:
                    ss += f"cvt.rn.bf16.f32 pa,x{h};st.global.b16 [gp+{384 * h}],pa;\n"
            if scale:
                ss += f"tcgen05.st.sync.aligned.{mode}.b32 [ts]{imm},{vec('x', n)};tcgen05.wait::st.sync.aligned;\n"
        return ss

    s += (
        output(True)
        + f"""tcgen05.fence::before_thread_sync;
SC_DONE:fence.proxy.async.shared::cta;bar.sync 1,128;and.b32 side,t,1;{bar(pready, "side")}setp.eq.u32 p,tid,0;@p mbarrier.arrive.shared::cta.b64 _,[br];add.u32 t,t,1;setp.lt.u32 p,t,{nt};@p bra SL;
"""
    )
    for d in (4, 8, 16):
        s += f"shfl.sync.bfly.b32 sh,den,{d},31,-1;add.f32 den,den,sh;\n"
    s += (
        f"""and.b32 xx,lane,3;mad.lo.u32 head,warp,4,xx;max.f32 den,den,{fl(1.0e-30)};rcp.approx.ftz.f32 den,den;{buf(STAT, "head", 4)}setp.eq.u32 p,grp,0;@p st.shared.f32 [sp],den;bar.sync 1,128;mov.u32 side,{(nt - 1) & 1};mov.u32 phase,{((nt - 1) // 2) & 1};{bar(done, "side")}{wait("D1")}tcgen05.fence::after_thread_sync;
"""
        + output(False)
        + f"""END:bar.sync 0;setp.eq.u32 p,warp,4;@!p bra EXIT;tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;tcgen05.dealloc.cta_group::1.sync.aligned.b32 tbase,64;EXIT:
}}"""
    )
    return s


def elect(c, s, producer=True):
    s = s.replace("MMA:setp.ne.u32 p,lane,0;@p bra END;", "MMA:elect.sync _|p,-1;@!p bra END;")
    if not producer:
        return s
    s = s.replace("PROD:mov.u32 t,0;", "PROD:elect.sync _|p,-1;@!p bra END;mov.u32 t,0;")
    i = s.index("PF:shl.b32 xx,split,3;")
    j = s.index("add.u32 t,t,1;setp.lt.u32 p,t,", i)
    phys = 4096 + c.stages * 32768 + 4096 + 8192
    bar = phys + 512 + 512 + 256 + 64
    p = f"""PF:{{.reg .b32 ppn<8>,base,gptr,zero,coord;
        shl.b32 xx,split,3;mad.lo.u32 idx,t,{c.splits * 8},xx;mad.lo.u32 gptr,idx,4,sm;add.u32 gptr,gptr,{phys};
        ld.shared.v4.u32 {{ppn0,ppn1,ppn2,ppn3}},[gptr];ld.shared.v4.u32 {{ppn4,ppn5,ppn6,ppn7}},[gptr+16];
        mad.lo.u32 base,ks,32768,sm;add.u32 base,base,4096;mad.lo.u32 br,ks,8,sm;add.u32 br,br,{bar};
        mbarrier.arrive.expect_tx.shared::cta.b64 _,[br],32768;mov.u32 zero,0;
    """
    for j0 in range(8):
        p += f"shl.b32 coord,ppn{j0},1;add.u32 sp,base,{j0 * 4096};cp.async.bulk.tensor.4d.shared::cta.global.mbarrier::complete_tx::bytes [sp],[desc,{{zero,zero,zero,coord}}],[br];\n"
    return s[:i] + p + "}\n" + s[j:]


def gen(c):
    s = generate(c)
    nt = (c.width + 8 * c.splits - 1) // (8 * c.splits)
    P = 4096 + c.stages * 32768
    SCR = P + 4096
    PHYS = SCR + 8192
    VALID = PHYS + 512
    STAT = VALID + 512
    flag = STAT + 128
    s = s.replace(".reg .b16 pa,pb;", ".reg .f32 dsums<16>,ma; .reg .b16 pa,pb;")
    s = s.replace(
        "MD_END: setp.lt.u32",
        f"MD_END: setp.eq.u32 p,tid,0;add.u32 sp,sm,{flag};@p st.shared.u32 [sp],0; setp.lt.u32",
    )
    # With fewer than one full valid page the independent FP32 oracle can return
    # one token verbatim. A fixed probability scale cannot guarantee that exactness.
    s = s.replace(
        "MD_END: setp.eq.u32",
        f"setp.eq.u32 p,vt,16;vote.sync.ballot.b32 tmp,p,-1;mad.lo.u32 sp,warp,4,sm;add.u32 sp,sp,{flag + 4};setp.eq.u32 p,lane,0;@p st.shared.u32 [sp],tmp; MD_END: setp.eq.u32",
    )
    no_full = f"add.u32 sp,sm,{flag + 4};ld.shared.u32 xx,[sp];ld.shared.u32 yy,[sp+4];or.b32 xx,xx,yy;ld.shared.u32 yy,[sp+8];or.b32 xx,xx,yy;ld.shared.u32 yy,[sp+12];or.b32 xx,xx,yy;setp.eq.u32 p,xx,0;setp.eq.and.u32 p,tid,0,p;add.u32 sp,sm,{flag};@p st.shared.u32 [sp],1;"
    s = s.replace("SOFT:mov.f32 old,", "SOFT:" + no_full + "SOFT_INIT:mov.f32 old,")
    s = s.replace(
        "SOFT_INIT:mov.f32 old,",
        "SOFT_INIT:"
        + "".join(f"mov.f32 dsums{i},0f00000000;" for i in range(16))
        + "mov.f32 ma,0f00000000;mov.f32 old,",
    )
    i = s.index("tcgen05.wait::ld.sync.aligned;", s.index("SL:")) + len(
        "tcgen05.wait::ld.sync.aligned;"
    )
    j = s.index("SC_DONE:")
    k = s.index("add.u32 t,t,1;setp.lt.u32 p,t,", j)
    body = f"""\nshl.b32 xx,split,3;mad.lo.u32 idx,t,{8 * c.splits},xx;shr.u32 xx,tid,4;add.u32 idx,idx,xx;mad.lo.u32 sp,idx,4,sm;add.u32 sp,sp,{VALID};mov.u32 vt,0;setp.lt.u32 p,idx,128;@p ld.shared.u32 vt,[sp];and.b32 xx,tid,15;setp.lt.u32 p,xx,vt;
"""
    for h in range(16):
        body += f"abs.f32 sh,x{h};max.f32 ma,ma,sh;"
        body += f"fma.rn.f32 x{h},x{h},{fl(1.4426950408889634 / 16)},{fl(2)};ex2.approx.ftz.f32 x{h},x{h};@!p mov.f32 x{h},0f00000000;add.f32 dsums{h},dsums{h},x{h};\n"
    for h in range(4):
        body += f"cvt.rn.satfinite.e4m3x2.f32 pa,x{4 * h + 1},x{4 * h}; cvt.rn.satfinite.e4m3x2.f32 pb,x{4 * h + 3},x{4 * h + 2}; mov.b32 pk{h},{{pa,pb}};\n"
    body += f"""mad.lo.u32 sp,tid,16,sm;add.u32 sp,sp,{SCR};st.shared.v4.b32 [sp],{vec("pk", 4)}; bar.warp.sync -1;
ldmatrix.sync.aligned.m16n16.x2.trans.shared.b8 {vec("pk", 4)},[sp];
mad.lo.u32 br,side,2048,sm;add.u32 br,br,{P};shr.u32 xx,warp,1;shl.b32 xx,xx,10;shr.u32 yy,lane,2;mad.lo.u32 xx,yy,64,xx;and.b32 yy,warp,1;mad.lo.u32 xx,yy,32,xx;and.b32 yy,lane,3;mad.lo.u32 xx,yy,4,xx;
"""
    for h in range(4):
        body += f"add.u32 zz,xx,{(h % 2) * 512 + (h // 2) * 16};shr.u32 yy,zz,3;and.b32 yy,yy,48;xor.b32 yy,yy,zz;add.u32 sp,br,yy;st.shared.b32 [sp],pk{h};\n"
    body += s[j:k]
    s = s[:i] + body + s[k:]
    i = s.index("@p bra SL;") + len("@p bra SL;")
    j = s.index(f"mov.u32 side,{(nt - 1) & 1};mov.u32 phase,{((nt - 1) // 2) & 1}", i)
    # Overflow/underflow cannot survive the guard: |raw QK| < 64 => rounded P between .073 and 219.
    den = f"\nsetp.ge.f32 p,ma,{fl(64)};add.u32 sp,sm,{flag};@p atom.shared.or.b32 tmp,[sp],1;\n"
    for h in range(16):
        for d in (1, 2, 4, 8, 16):
            den += f"shfl.sync.bfly.b32 sh,dsums{h},{d},31,-1;add.f32 dsums{h},dsums{h},sh;"
        den += f"\nmad.lo.u32 sp,warp,64,sm;add.u32 sp,sp,{SCR + 4 * h};setp.eq.u32 p,lane,0;@p st.shared.f32 [sp],dsums{h};\n"
    den += f"""bar.sync 1,128;setp.lt.u32 p,tid,16;@!p bra DEN_END;mad.lo.u32 sp,tid,4,sm;add.u32 sp,sp,{SCR};ld.shared.f32 den,[sp];ld.shared.f32 sh,[sp+64];add.f32 den,den,sh;ld.shared.f32 sh,[sp+128];add.f32 den,den,sh;ld.shared.f32 sh,[sp+192];add.f32 den,den,sh;max.f32 den,den,{fl(1.0e-30)};rcp.approx.ftz.f32 den,den;mad.lo.u32 sp,tid,4,sm;add.u32 sp,sp,{STAT};st.shared.f32 [sp],den;DEN_END:bar.sync 1,128;"""
    return s[:i] + den + s[j:]


def first_pass(cfg):
    s = elect(cfg, gen(cfg))
    return s[: s.index("END:bar.sync 0;")] + "END:bar.sync 0; }"


def safe_pass(cfg):
    s = elect(cfg, generate(cfg))
    i = s.index("INIT_END: setp.eq.u32")
    j = s.index("ALLOC_END:", i)
    s = s[:i] + "INIT_END: " + s[j:]
    return s[: s.index("END:bar.sync 0;")] + "END:bar.sync 0; }"


@dsl_user_op
def release(buf, cfg, *, loc=None, ip=None):
    tbase = 4096 + cfg.stages * 32768 + 4096 + 8192 + 512 + 512 + 256
    llvm.inline_asm(
        None,
        [buf.toint().ir_value()],
        f"{{ .reg .b32 a,b; add.u32 a,$0,{tbase}; ld.shared.u32 b,[a]; tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned; tcgen05.dealloc.cta_group::1.sync.aligned.b32 b,64; }}",
        "r",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def body(args, smem, cfg, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [p.toint().ir_value() for p in args] + [smem.toint().ir_value()],
        safe_pass(cfg),
        "l,l,l,l,l,l,l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def fastbody(args, smem, cfg, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [p.toint().ir_value() for p in args] + [smem.toint().ir_value()],
        first_pass(cfg),
        "l,l,l,l,l,l,l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def guard(smem, cfg, *, loc=None, ip=None):
    offset = 4096 + cfg.stages * 32768 + 4096 + 8192 + 512 + 512 + 128
    return cutlass.Int32(
        llvm.inline_asm(
            cutlass.Int32.mlir_type,
            [smem.toint().ir_value()],
            f"ld.shared.u32 $0,[$1+{offset}];",
            "=r,r",
            has_side_effects=True,
            loc=loc,
            ip=ip,
        )
    )


class Swap:
    def __init__(self, cfg):
        self.cfg = cfg

    @cute.jit
    def __call__(
        self,
        q: cute.Pointer,
        desc: cute.Pointer,
        blocks: cute.Pointer,
        table: cute.Pointer,
        req: cute.Pointer,
        pos: cute.Pointer,
        out: cute.Pointer,
        stream: cuda.CUstream,
    ):
        self.kernel(q, desc, blocks, table, req, pos, out).launch(
            grid=(self.cfg.splits, self.cfg.r, 1),
            block=(192, 1, 1),
            min_blocks_per_mp=1,
            smem=self.cfg.smem,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        q: cute.Pointer,
        desc: cute.Pointer,
        blocks: cute.Pointer,
        table: cute.Pointer,
        req: cute.Pointer,
        pos: cute.Pointer,
        out: cute.Pointer,
    ):
        buf = cute.arch.get_dyn_smem(cutlass.Uint8, alignment=1024)
        fastbody((q, desc, blocks, table, req, pos, out), buf, self.cfg)
        if guard(buf, self.cfg) != 0:
            body((q, desc, blocks, table, req, pos, out), buf, self.cfg)
        if cute.arch.make_warp_uniform(cute.arch.warp_idx()) == 4:
            release(buf, self.cfg)


def make_launch(args, page, *, stages=4):
    """Return a current-stream closure for one complete split-free H16 call."""
    q, cache, blocks, table, req, pos, out = args
    if (page, q.shape[1:], out.shape[-1]) != (16, (16, 256), 192) or not 1 <= blocks.shape[
        1
    ] <= 128:
        raise ValueError(
            "H16 native kernel requires H16/D256/V192/page16 and at most 128 selected pages"
        )
    if q.dtype != torch.float8_e4m3fn or cache.dtype != q.dtype or out.dtype != torch.bfloat16:
        raise ValueError("H16 native kernel requires E4M3FN inputs with BF16 output")
    if stages < 2 or stages > 6 or not all(t.is_contiguous() for t in args):
        raise ValueError("Expected 2..6 shared stages and contiguous arguments")
    c = Cfg(q.shape[0], table.shape[1], blocks.shape[1], stages, "page")
    desc_buf = ctypes.create_string_buffer(256)
    desc_addr = (ctypes.addressof(desc_buf) + 63) & ~63
    u64, u32, ptr = ctypes.c_uint64, ctypes.c_uint32, ctypes.c_void_p
    lib = ctypes.CDLL("libcuda.so.1")
    error = lib.cuTensorMapEncodeTiled(
        ptr(desc_addr),
        0,
        4,
        ptr(cache.data_ptr()),
        (u64 * 4)(64, 8, 4, cache.shape[0] // 8),
        (u64 * 3)(256, 64, 2048),
        (u32 * 4)(64, 8, 4, 2),
        (u32 * 4)(1, 1, 1, 1),
        0,
        int(cuda.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_64B),
        2,
        0,
    )
    if error:
        raise RuntimeError(f"cuTensorMapEncodeTiled on the KV cache failed: {error}")
    desc = torch.tensor(list(ctypes.string_at(desc_addr, 128)), dtype=torch.uint8, device=q.device)
    owners = (q, desc, cache, blocks, table, req, pos, out)
    ptrs = [
        make_ptr(cutlass.Uint8, x.data_ptr(), cute.AddressSpace.gmem, assumed_align=4)
        for x in (q, desc, blocks, table, req, pos, out)
    ]
    stream = cuda.CUstream(torch.cuda.current_stream(q.device).cuda_stream)
    compiled = cute.compile(Swap(c), *ptrs, stream)

    def launch():
        _ = owners
        compiled(*ptrs, cuda.CUstream(torch.cuda.current_stream(q.device).cuda_stream))
        return out

    return launch
