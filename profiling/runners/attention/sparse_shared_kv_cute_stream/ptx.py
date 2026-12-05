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
            # Keep the residual in a second E4M3 plane. A single rounded
            # probability can give large relative PV error for signed values.
            pair = (i - lo) // 2
            yield f"""
                cvt.rn.satfinite.e4m3x2.f32 pair{pair},x{i + 1},x{i};
            """
            # Round P to three mantissa bits in FP32. The added power of
            # two has one E4M3 ULP as its FP32 ULP. Clamp its exponent for
            # subnormals. P is bounded by 32*exp(2), below E4M3 saturation.
            for k in (i, i + 1):
                yield f"""
                    mov.b32 xx,x{k};
                    and.b32 xx,xx,0x7f800000;
                    max.u32 xx,xx,0x3c800000;
                    add.u32 xx,xx,0x0a000000;
                    mov.b32 fa,xx;
                    add.rn.f32 fb,fa,x{k};
                    sub.rn.f32 fb,fb,fa;
                    sub.rn.f32 x{k},x{k},fb;
                """
            yield f"cvt.rn.satfinite.e4m3x2.f32 residual{pair},x{i + 1},x{i};"
        yield f"mov.b32 pk{lo // 4},{{pair0,pair1}};"
        yield f"mov.b32 pk{32 + lo // 4},{{residual0,residual1}};"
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


def _output_tiles(normalize, partial=False):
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
                @pred st.shared.v4.b32 [yy],{packed};
            """


@lru_cache(maxsize=1)
def _template():
    return Path(__file__).with_name("body.ptx.in").read_text()


def generate(c):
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
        "NORMALIZE": "\n".join(_output_tiles(True, partial=c.splits > 1)),
        "ROW_BYTES": 768 if c.splits > 1 else 384,
        "DRAIN_VECTORS": 6144 if c.splits > 1 else 3072,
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
    return re.sub(r"@([A-Z_]+)@", lambda m: str(parts[m[1]]), _template())
