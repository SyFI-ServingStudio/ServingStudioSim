"""Expand register-indexed instructions for the H128 SW64 attention kernel.

Each lane in a softmax warpgroup owns one head and all 128 scores of a tile.
The two warpgroups alternate tiles. QK and PV use the same four page slots.
The MMA warp releases a slot only after PV, which reads the non-RoPE suffix.
"""

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path


@dataclass(frozen=True)
class Geometry:
    rows: int
    pages: int
    splits: int
    grid: int

    @property
    def prefetch(self):
        return self.splits == 1 and self.rows > self.grid

    @property
    def shared_bytes(self):
        return 206848 if self.prefetch else 172032


def _regs(name, count):
    return "{" + ",".join(f"{name}{i}" for i in range(count)) + "}"


def _reduce(op, prefix):
    for stride in (4, 2, 1):
        for i in range(stride):
            yield f"{op} {prefix}{i},{prefix}{i},{prefix}{i + stride};"


def _row_max():
    for i in range(128):
        if i < 8:
            yield f"mov.f32 mx{i},x{i};"
        else:
            yield f"max.f32 mx{i % 8},mx{i % 8},x{i};"
    yield from _reduce("max.f32", "mx")


def _exp_pairs():
    # Every sixteenth pair uses the FA4 packed cubic to share work with the SFU.
    for lo in range(0, 128, 2):
        hi = lo + 1
        pair = f"{{x{lo},x{hi}}}"
        yield f"mov.b64 packed1,{pair};"
        yield "fma.rn.f32x2 packed2,packed1,cpair1,packed0;"
        yield f"mov.b64 {pair},packed2;"
        if lo % 32:
            yield f"ex2.approx.ftz.f32 x{lo},x{lo}; ex2.approx.ftz.f32 x{hi},x{hi};"
            continue
        yield f"""
            max.ftz.f32 x{lo},x{lo},0fc2fc0000;
            max.ftz.f32 x{hi},x{hi},0fc2fc0000;
            mov.b64 packed1,{pair};
            add.rm.ftz.f32x2 packed3,packed1,cpair5;
            sub.rn.ftz.f32x2 packed4,packed3,cpair5;
            sub.rn.ftz.f32x2 packed4,packed1,packed4;
            fma.rn.ftz.f32x2 packed5,packed4,cpair0,cpair2;
            fma.rn.ftz.f32x2 packed5,packed5,packed4,cpair3;
            fma.rn.ftz.f32x2 packed5,packed5,packed4,cpair4;
            mov.b64 {{xx,yy}},packed3;
            mov.b64 {{pp,off}},packed5;
            shl.b32 xx,xx,23;
            shl.b32 yy,yy,23;
            add.u32 xx,xx,pp;
            add.u32 yy,yy,off;
            mov.b32 x{lo},xx;
            mov.b32 x{hi},yy;
        """


def _pack_probabilities():
    for lo in range(0, 128, 4):
        for i in (lo, lo + 2):
            if i < 8:
                yield f"mov.f32 sum{i},x{i}; mov.f32 sum{i + 1},x{i + 1};"
            else:
                sums = f"{{sum{i % 8},sum{(i + 1) % 8}}}"
                yield f"""
                    mov.b64 packed0,{sums};
                    mov.b64 packed1,{{x{i},x{i + 1}}};
                    add.rn.f32x2 packed0,packed0,packed1;
                    mov.b64 {sums},packed0;
                """
            k = (i - lo) // 2
            yield f"cvt.rn.satfinite.e4m3x2.f32 pair{k},x{i + 1},x{i};"
        yield f"mov.b32 pk{lo // 4},{{pair0,pair1}};"

    # Materialize all high quartets before consuming either pair. The two
    # passes keep the actual rounded byte and its residual in agreement.
    for quartet in range(32):
        yield f"mov.b32 {{pair0,pair1}},pk{quartet};"
        for pair in range(2):
            lo = 4 * quartet + 2 * pair
            yield f"""
                cvt.rn.f16x2.e4m3x2 yy,pair{pair};
                cvt.rn.f16x2.f32 xx,x{lo + 1},x{lo};
                sub.rn.f16x2 xx,xx,yy;
                cvt.rn.satfinite.e4m3x2.f16x2 residual{pair},xx;
            """
        yield f"mov.b32 pk{quartet + 32},{{residual0,residual1}};"
    yield from _reduce("add.f32", "sum")


def _pv():
    # TMEM columns 64..95 and 96..127 hold high and residual P for one side.
    # The first PV on the first tile initializes O; all other products accumulate.
    for k in range(4):
        yield f"""
            add.u32 tmp,bp,{512 * k};
            cvt.u64.u32 dsB,tmp;
            or.b64 dsB,dsB,9223442955356864512;
        """
        for plane in range(2):
            accumulate = "pred" if k == 0 and plane == 0 else "1"
            yield f"""
                add.u32 tmp,pcol,{8 * k + 32 * plane};
                tcgen05.mma.cta_group::1.kind::f8f6f4 [ocol],[tmp],dsB,idesc,{accumulate};
            """


def _output_tiles(normalize, partial=False, output_offset=""):
    registers = _regs("x", 32)
    for channel in range(0, 192, 32):
        yield f"""
            add.u32 tmp,ocol,{channel};
            tcgen05.ld.sync.aligned.32x32b.x32.b32 {registers},[tmp];
            tcgen05.wait::ld.sync.aligned;
        """
        if not normalize:
            for i in range(32):
                yield f"mul.f32 x{i},x{i},alpha;"
            yield f"tcgen05.st.sync.aligned.32x32b.x32.b32 [tmp],{registers};"
            continue
        if partial:
            # Keep the split numerator in FP32. Rounding each partial to BF16
            # can erase a signed residual before the global normalization.
            for offset in range(0, 32, 4):
                values = "{" + ",".join(f"x{i}" for i in range(offset, offset + 4)) + "}"
                yield f"""
                    mad.lo.u32 xx,head,48,{(channel + offset) // 4};
                    shr.u32 yy,xx,3;
                    and.b32 yy,yy,7;
                    xor.b32 yy,xx,yy;
                    mad.lo.u32 yy,yy,16,sm;
                    st.shared.v4.f32 [yy],{values};
                """
            continue
        for offset in range(0, 32, 8):
            for i in range(offset, offset + 8, 2):
                yield f"""
                    mul.f32 x{i},x{i},nrm;
                    mul.f32 x{i + 1},x{i + 1},nrm;
                    cvt.rn.bf16x2.f32 pk{i // 2},x{i + 1},x{i};
                """
            packed = "{" + ",".join(f"pk{i}" for i in range(offset // 2, offset // 2 + 4)) + "}"
            yield f"""
                mad.lo.u32 xx,head,24,{(channel + offset) // 8};
                shr.u32 yy,xx,3;
                and.b32 yy,yy,7;
                xor.b32 yy,xx,yy;
                mad.lo.u32 yy,yy,16,sm;
                {output_offset}
                @pred st.shared.v4.b32 [yy],{packed};
            """


def _metadata(c, row, cursor, bank):
    pages_per_split = 128 // c.splits
    meta_offset = f"add.u32 sp,sp,{bank};" if bank else ""
    return f"""
    mov.u32 row,{row};
    mul.wide.u32 gp,row,4;
    add.u64 gp,gp,reqptr;
    ld.global.u32 req,[gp];
    mul.wide.u32 gp,row,4;
    add.u64 gp,gp,posptr;
    ld.global.s32 pos,[gp];
    mad.lo.u32 off,split,{pages_per_split},{cursor};
    mad.lo.u32 idx,row,128,off;
    mul.wide.u32 gp,idx,4;
    add.u64 gp,gp,bptr;
    ld.global.s32 lg,[gp];
    setp.lt.u32 pred,lg,{c.pages};
    mad.lo.u32 idx,req,{c.pages},lg;
    mul.wide.u32 gp,idx,4;
    add.u64 gp,gp,tableptr;
    mov.u32 phys,0;
    @pred ld.global.u32 phys,[gp];
    shl.b32 tmp,lg,4;
    sub.s32 valid,pos,tmp;
    add.s32 valid,valid,1;
    min.s32 valid,valid,16;
    max.s32 valid,valid,0;
    @!pred mov.u32 valid,0;
    mad.lo.u32 sp,{cursor},4,sm;
    add.u32 sp,sp,163968;
    {meta_offset}
    st.shared.u32 [sp],phys;
    st.shared.u32 [sp+1024],valid;
"""


def _query(row, step, label, bank):
    q_offset = f"add.u32 sp,sp,{bank};" if bank else ""
    return f"""
{label}:
    shr.u32 side,idx,11;
    mov.u32 row,{row};
    shr.u32 tok,idx,4;
    and.b32 tok,tok,127;
    and.b32 byte,idx,3;
    and.b32 chunk,idx,15;
    shr.u32 chunk,chunk,2;
    shr.u32 tmp,tok,1;
    and.b32 tmp,tmp,3;
    xor.b32 byte,byte,tmp;
    shl.b32 byte,byte,4;
    mad.lo.u32 off,chunk,8192,byte;
    mad.lo.u32 off,tok,64,off;
    mad.lo.u32 sp,side,32768,off;
    add.u32 sp,sp,sm;
    {q_offset}
    mad.lo.u32 pp,row,128,tok;
    shl.b32 pp,pp,4;
    and.b32 tmp,idx,15;
    add.u32 pp,pp,tmp;
    mul.wide.u32 gp,pp,16;
    add.u64 gp,gp,qptr;
    setp.lt.u32 pred,tok,128;
    selp.u32 tmp,16,0,pred;
    cp.async.cg.shared.global [sp],[gp],16,tmp;
    add.u32 idx,idx,{step};
    setp.lt.u32 pred,idx,2048;
    @pred bra {label};
    cp.async.commit_group;
    cp.async.wait_group 0;
"""


def _prefetch(c):
    if not c.prefetch:
        return ""
    return f"""
    add.u32 nrow,bi,{c.grid};
    setp.ge.u32 pred,nrow,{c.rows}; @pred bra END;
    sub.u32 nq,172032,qbase; sub.u32 nm,40832,mbase;
    add.u32 br,sm,169328;
NEXT_WAIT:
    mbarrier.test_wait.parity.shared::cta.b64 ok,[br],0; @!ok bra NEXT_WAIT;
    sub.u32 tw,tid,448;
NEXT_META:
    {_metadata(c, "nrow", "tw", "nm")}
    add.u32 tw,tw,64; setp.lt.u32 pred,tw,128; @pred bra NEXT_META;
    sub.u32 idx,tid,448;
    {_query("nrow", 64, "NEXT_Q", "nq")}
    fence.proxy.async.shared::cta;
    """


def _epilogue(c):
    if c.splits >= 4:
        # Each lane owns one head. Adjacent lanes write adjacent FP32 quartets.
        # The merge reads the resulting [channel quartet, head, channel] layout.
        lines = [
            f"""
            add.u32 ocol,haddr,256;
            mad.lo.u32 idx,bi,{c.splits},split;
            mad.lo.u32 idx,idx,6144,head;
            mul.wide.u32 gp,idx,16; add.u64 gp,gp,optr;
        """
        ]
        for channel in range(0, 192, 32):
            lines.append(f"add.u32 tmp,ocol,{channel};")
            lines.append(f"tcgen05.ld.sync.aligned.32x32b.x32.b32 {_regs('x', 32)},[tmp];")
            lines.append("tcgen05.wait::ld.sync.aligned;")
            for offset in range(0, 32, 4):
                values = "{" + ",".join(f"x{i}" for i in range(offset, offset + 4)) + "}"
                lines.append(f"st.global.v4.f32 [gp+{512 * (channel + offset)}],{values};")
        return "\n".join(lines)
    row_bytes = 768 if c.splits > 1 else 384
    drain_vectors = 6144 if c.splits > 1 else 3072
    output_offset = "add.u32 yy,yy,32768;" if c.prefetch else ""
    normalize = "\n".join(_output_tiles(True, partial=c.splits > 1, output_offset=output_offset))
    return f"""
    max.f32 den,den,0f0da24260;
    rcp.approx.ftz.f32 nrm,den;
    mad.lo.u32 ocol,side,0,haddr;
    add.u32 ocol,ocol,256;
    mov.u32 row,bi;
    mad.lo.u32 idx,row,128,head;
    mul.wide.u32 gp,idx,{row_bytes};
    add.u64 gp,gp,optr;
    setp.lt.u32 pred,row,{c.rows};
    setp.lt.and.u32 pred,head,128,pred;
{normalize}
    bar.sync 3,128;
    mad.lo.u32 row,row,{c.splits},split;
    mad.lo.u32 idx,row,128,0;
    mul.wide.u32 gp,idx,{row_bytes};
    add.u64 gp,gp,optr;
    mov.u32 xx,head;
DRAIN:
    shr.u32 yy,xx,3;
    and.b32 yy,yy,7;
    xor.b32 yy,xx,yy;
    mad.lo.u32 yy,yy,16,sm;
    {output_offset}
    ld.shared.v4.b32 {{pk0,pk1,pk2,pk3}},[yy];
    mul.wide.u32 dsA,xx,16;
    add.u64 dsA,dsA,gp;
    st.global.v4.b32 [dsA],{{pk0,pk1,pk2,pk3}};
    add.u32 xx,xx,128;
    setp.lt.u32 pred,xx,{drain_vectors};
    @pred bra DRAIN;
    add.u32 side,side,1;"""


@lru_cache(maxsize=1)
def _template():
    return Path(__file__).with_name("body.ptx.in").read_text()


def _scope_labels(source):
    # The prefix and tail inline PTX share a kernel symbol table.
    labels = re.findall(r"^([A-Z][A-Z_0-9]+):", source, re.MULTILINE)
    return re.sub(r"\b(?:" + "|".join(labels) + r")\b", lambda m: "TAIL_" + m[0], source)


def generate(c, keep_ctas=0, reuse_tmem=False):
    tiles = 16 // c.splits
    parts = {
        "MASK": "\n".join(
            f"setp.gt.u32 pred,vld{i // 16},{i % 16}; @!pred mov.f32 x{i},0fFF800000;"
            for i in range(128)
        ),
        "MAX": "\n".join(_row_max()),
        "EXP": "\n".join(_exp_pairs()),
        "PACK": "\n".join(_pack_probabilities()),
        "PV": "\n".join(_pv()),
        "RESCALE": "\n".join(_output_tiles(False)),
        "OUTPUT": _epilogue(c),
        "LOAD_META": _metadata(c, "bi", "tid", "mbase" if c.prefetch else None),
        "LOAD_Q": _query("bi", 512, "QLOAD", "qbase" if c.prefetch else None),
        "Q_BASE": "qbase" if c.prefetch else "0",
        "META_OFFSET": "add.u32 sp,sp,mbase;" if c.prefetch else "",
        "PREFETCH_NEXT": _prefetch(c),
        "SELECT_ROW": "",
        "PREFETCH_INIT": "",
        "START_PREFETCH": "",
        "SPLITS": c.splits,
        "PAGES_PER_SPLIT": tiles * 8,
        "PAGES": c.pages,
        "ROWS": c.rows,
        "NT": tiles,
        "NHALF": tiles // 2,
        "NEXIT": tiles + 2,
        "LASTBAR": 169120 + 8 * ((tiles - 1) % 4),
        "LASTPHASE": ((tiles - 1) // 4) % 2,
        "STORE_STATS": "",
        "NEXT_ROW": "",
    }
    parts["ALLOCATE"] = (
        ""
        if reuse_tmem
        else """
    setp.eq.u32 pred,warp,12;
    @!pred bra ALLOC_END;
    add.u32 tmp,sm,163840;
    tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [tmp],512;
ALLOC_END:
"""
    )
    parts["KEEP_TMEM"] = ""
    if keep_ctas:
        parts["KEEP_TMEM"] = (
            f"mov.u32 tmp,%ctaid.x; setp.lt.u32 pred,tmp,{keep_ctas}; @pred bra EXIT;"
        )
    if c.prefetch:
        parts["SELECT_ROW"] = f"""
            div.u32 tmp,bi,{c.grid}; and.b32 tmp,tmp,1;
            setp.eq.u32 pred,tmp,1;
            selp.u32 qbase,172032,0,pred; selp.u32 mbase,40832,0,pred;
            mov.u32 tmp,%ctaid.x; setp.ne.u32 pred,bi,tmp; @pred bra META_END;
        """
        parts["PREFETCH_INIT"] = """
            setp.eq.u32 pred,tid,0; add.u32 br,sm,169328;
            @pred mbarrier.init.shared::cta.b64 [br],1;
            mov.u32 tmp,%ctaid.x; setp.ne.u32 pred,bi,tmp; @pred bra QREADY;
        """
        parts["START_PREFETCH"] = """
            setp.eq.u32 pred,lane,0; add.u32 br,sm,169328;
            @pred mbarrier.arrive.shared::cta.b64 _,[br];
        """
    if c.splits > 1:
        parts["STORE_STATS"] = f"""
            mad.lo.u32 idx,bi,{c.splits},split;
            mad.lo.u32 idx,idx,128,head;
            mul.wide.u32 gp,idx,8;
            add.u64 gp,gp,stats;
            st.global.v2.f32 [gp],{{den,old}};
        """
    elif c.rows > c.grid:
        parts["NEXT_ROW"] = """
            mov.u32 tmp,%nctaid.x;
            add.u32 bi,bi,tmp;
            setp.lt.u32 pred,bi,@ROWS@;
            @pred bra ROW_LOOP;
        """.replace("@ROWS@", str(c.rows))
    source = re.sub(r"@([A-Z_]+)@", lambda m: str(parts[m[1]]), _template())
    return _scope_labels(source) if reuse_tmem else source
