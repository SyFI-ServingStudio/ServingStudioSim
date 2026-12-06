"""Expand register-indexed instructions for the H128 SW64 attention kernel.

Each lane in a softmax warpgroup owns one head and all 128 scores of a tile.
The two warpgroups alternate tiles. QK and PV use the same paged KV ring.
PV reads the non-RoPE suffix and releases the slot. Persistent CTAs have
independent QK and PV issue warps.
"""

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

# Two query banks and five KV slots each occupy 32 KiB. Pack the CTA's
# page maps, normalization state and barriers into the final 3 KiB.
KV_BYTES = 32768
PERSISTENT_SLOTS = 5
CONTROL = (2 + PERSISTENT_SLOTS) * KV_BYTES
PERSISTENT_BYTES = CONTROL + 3072
TMEM_POINTER = CONTROL + 352
OUTPUT_BANK_FREE = CONTROL + 320
PARTIAL_PAGE_BITS = CONTROL + 288
PAGE_MAPS = CONTROL + 384
ROW_MAXIMA = PAGE_MAPS + 1024
FINAL_DEN = ROW_MAXIMA + 1024
DEN_READY = FINAL_DEN + 512
KV_READY = DEN_READY + 16
KV_FREE = KV_READY + 8 * PERSISTENT_SLOTS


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
        return PERSISTENT_BYTES if self.prefetch else 172032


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

    yield from _reduce("add.f32", "sum")


def _pv():
    # PV consumes one 32-column E4M3 operand from TMEM.
    for k in range(4):
        accumulate = "pred" if k == 0 else "1"
        yield f"""
            add.u32 tmp,bp,{512 * k};
            cvt.u64.u32 dsB,tmp;
            or.b64 dsB,dsB,9223442955356864512;
            add.u32 tmp,pcol,{8 * k};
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
                yield f"mul.f32 x{i},x{i},nrm; mul.f32 x{i + 1},x{i + 1},nrm;"
                yield f"cvt.rn.bf16x2.f32 pk{(i - offset) // 2},x{i + 1},x{i};"
            packed = _regs("pk", 4)
            yield f"""
                mad.lo.u32 xx,head,24,{(channel + offset) // 8};
                shr.u32 yy,xx,3;
                and.b32 yy,yy,7;
                xor.b32 yy,xx,yy;
                mad.lo.u32 yy,yy,16,sm;
                @pred st.shared.v4.b32 [yy],{packed};
            """


def _metadata(c, row, cursor, bank):
    pages_per_split = 128 // c.splits
    meta_offset = f"add.u32 sp,sp,{bank};" if bank else ""
    if c.prefetch:
        # A signed logical index is validated before translation. A physical
        # page number uses fewer than 27 bits on both supported devices.
        base = PAGE_MAPS
        # A warp translates 32 pages. Its ballot covers four tiles. The two
        # maps each have four words, and their lifetime follows the query bank.
        bank_offset = (
            "and.b32 flagoff,iter,1; shl.b32 flagoff,flagoff,4;" if bank else "mov.u32 flagoff,0;"
        )
        store = f"""
            bfi.b32 phys,valid,phys,27,5; st.shared.b32 [sp],phys;
            setp.lt.u32 p2,valid,16; vote.sync.ballot.b32 bits,p2,0xffffffff;
            {bank_offset}
            shr.u32 xx,{cursor},5; mad.lo.u32 flagoff,xx,4,flagoff; add.u32 flagoff,flagoff,sm;
            setp.eq.u32 p2,lane,0; @p2 st.shared.b32 [flagoff+{PARTIAL_PAGE_BITS}],bits;
        """
    else:
        base = 163968
        store = "st.shared.u32 [sp],phys; st.shared.u32 [sp+1024],valid;"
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
    add.u32 sp,sp,{base};
    {meta_offset}
    {store}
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


def _advance(c, label):
    if not c.prefetch:
        return "bra END;"
    return f"""
        add.u32 iter,iter,1;
        add.u32 bi,bi,{c.grid};
        setp.lt.u32 pred,bi,{c.rows};
        @pred bra {label};
        bra END;
    """


def _row_schedule(c):
    # One prep warp publishes each query and page map. Eight softmax warps
    # return the bank after loading its final score mask. By that point QK
    # has finished with the query. KV slots have independent PV credits.
    schedule = dict.fromkeys(
        (
            "CURSOR_INIT",
            "ADVANCE_SLOT",
            "ROW_BANKS",
            "MAP_READY",
            "FIRST_RING",
            "PREFETCH_INIT",
            "WAIT_SCORE",
            "SCORE_READ",
            "STAT_CREDIT",
            "PV_NEXT",
            "PV_START",
            "PREFETCH_NEXT",
            "RELEASE_BANK",
        ),
        "",
    )
    schedule.update(
        PRODUCER_NEXT=_advance(c, "PRODUCE"),
        ISSUE_START="""
            mov.u32 xit,0;
        MMA_LOOP:
            setp.lt.u32 pred,xit,2; @pred bra MMA_Q;
            sub.u32 t,xit,2;
        """,
        QK_TILE=f"""
            setp.ge.u32 pred,xit,{16 // c.splits}; @pred bra MMA_NEXT;
            mov.u32 t,xit;
        """,
        QK_NEXT=f"""
        MMA_NEXT:
            add.u32 xit,xit,1;
            setp.lt.u32 pred,xit,{16 // c.splits + 2}; @pred bra MMA_LOOP;
            bra END;
        """,
        PV_OPERAND="mad.lo.u32 pcol,side,128,tbase; add.u32 pcol,pcol,64;",
        STORE_P="add.u32 pcol,scol,64;",
        SOFT_NEXT=_advance(c, "SOFT_ROW"),
        CORR_NEXT=_advance(c, "CORR_ROW"),
    )
    if not c.prefetch:
        return schedule
    banks = """
        and.b32 xx,iter,1;
        mul.lo.u32 qbase,xx,32768;
        mul.lo.u32 mbase,xx,512;
    """
    # The loader and both issuers traverse identical tile sequences. Each
    # warp keeps its slot and barrier phase across persistent row boundaries.
    advance_slot = f"""
        add.u32 seqslot,seqslot,1; setp.eq.u32 p2,seqslot,{PERSISTENT_SLOTS};
        @p2 mov.u32 seqslot,0; @p2 xor.b32 seqphase,seqphase,1;
    """
    schedule.update(
        # Each 128-column score bank can be overwritten as soon as its
        # four softmax warps have loaded the scores. Keep the two probability
        # operands in TMEM columns 448..511 until their respective PVs retire.
        CURSOR_INIT="""
            .reg .u32 seqslot,seqphase,bits,flagoff,curpage,partial;
            mov.u32 seqslot,0; mov.u32 seqphase,0;
        """,
        ADVANCE_SLOT=advance_slot,
        ISSUE_START="mov.u32 t,0; bra MMA_Q;",
        QK_TILE="",
        PV_NEXT=f"""
            {advance_slot}
            add.u32 t,t,1; setp.lt.u32 pred,t,16; @pred bra MMA_PV;
            {_advance(c, "PV_ROW")}
        """,
        QK_NEXT=f"""
            {advance_slot}
            add.u32 t,t,1; setp.lt.u32 pred,t,16; @pred bra MMA_Q;
            {_advance(c, "MMA_ROW")}
        """,
        PV_START="""
        PV_WARP:
            elect.sync _|pred,0xffffffff; @!pred bra END;
        PV_ROW:
            mov.u32 t,0; bra MMA_PV;
        """,
        WAIT_SCORE=f"""
            setp.lt.u32 pred,t,2; setp.eq.and.u32 pred,iter,0,pred; @pred bra SCORE_CLEAR;
            add.u32 xx,t,14; shr.u32 phase,xx,1; and.b32 phase,phase,1;
            mad.lo.u32 br,side,8,sm; add.u32 br,br,{CONTROL + 272};
        W_SCORE:
            mbarrier.test_wait.parity.shared::cta.b64 ok,[br],phase; @!ok bra W_SCORE;
        SCORE_CLEAR:
            tcgen05.fence::after_thread_sync;
        """,
        SCORE_READ=f"""
            tcgen05.fence::before_thread_sync; bar.warp.sync 0xffffffff;
            setp.eq.u32 pred,lane,0; mad.lo.u32 br,side,8,sm;
            @pred mbarrier.arrive.shared::cta.b64 _,[br+{CONTROL + 272}];
        """,
        PV_OPERAND="mad.lo.u32 pcol,side,32,tbase; add.u32 pcol,pcol,448;",
        # The previous PV must consume both this P bank and its rescale
        # factor. At a row boundary wait for tile 15, whose softmax also read
        # the previous row's final even maximum before starting a new row.
        STAT_CREDIT=f"""
            setp.eq.u32 pred,t,0; setp.eq.and.u32 pred,iter,0,pred; @pred bra P_FREE;
            mad.lo.u32 xx,t,2,side; setp.eq.u32 pred,xx,0;
            mad.lo.u32 xx,iter,16,xx; sub.u32 xx,xx,2; @pred add.u32 xx,xx,1;
            rem.u32 yy,xx,{PERSISTENT_SLOTS}; div.u32 phase,xx,{PERSISTENT_SLOTS};
            and.b32 phase,phase,1; mad.lo.u32 br,yy,8,sm; add.u32 br,br,{KV_FREE};
        W_P_BANK:
            mbarrier.test_wait.parity.shared::cta.b64 ok,[br],phase; @!ok bra W_P_BANK;
        P_FREE:
            tcgen05.fence::after_thread_sync;
        """,
        STORE_P="""
            mad.lo.u32 pcol,side,32,haddr; add.u32 pcol,pcol,448;
        """,
        ROW_BANKS=banks,
        FIRST_RING="setp.eq.and.u32 pred,iter,0,pred;",
        PREFETCH_INIT=f"""
            setp.lt.u32 pred,tid,4; @!pred bra CREDIT_END;
            mad.lo.u32 br,tid,8,sm;
            setp.lt.u32 p2,tid,2; selp.u32 tmp,1,8,p2;
            mbarrier.init.shared::cta.b64 [br+{CONTROL + 240}],tmp;
        CREDIT_END:
            setp.lt.u32 pred,tid,2; mad.lo.u32 br,tid,8,sm;
            @pred mbarrier.init.shared::cta.b64 [br+{OUTPUT_BANK_FREE}],1;
            setp.lt.u32 p2,tid,{PERSISTENT_SLOTS}; mad.lo.u32 br,tid,8,sm;
            @p2 mbarrier.init.shared::cta.b64 [br+{KV_READY}],1;
            @p2 mbarrier.init.shared::cta.b64 [br+{KV_FREE}],1;
            setp.eq.u32 p2,tid,0; @p2 mbarrier.init.shared::cta.b64 [sm+{DEN_READY}],4;
            setp.lt.u32 p2,tid,2; mad.lo.u32 br,tid,8,sm;
            @p2 mbarrier.init.shared::cta.b64 [br+{CONTROL + 272}],4;
        """,
        PREFETCH_NEXT=f"""
            setp.eq.u32 pred,warp,15; @pred bra PV_WARP;
            setp.eq.u32 pred,lane,0; add.u32 br,sm,{CONTROL + 240};
            @pred mbarrier.arrive.shared::cta.b64 _,[br];
            {_advance(c, "PREP_ROW")}
        PREP_ROW:
            {banks}
            setp.lt.u32 pred,iter,2; @pred bra PREP_FREE;
            and.b32 tmp,iter,1; mad.lo.u32 br,tmp,8,sm; add.u32 br,br,{CONTROL + 256};
            shr.u32 phase,iter,1; sub.u32 phase,phase,1; and.b32 phase,phase,1;
        PREP_WAIT:
            mbarrier.test_wait.parity.shared::cta.b64 ok,[br],phase; @!ok bra PREP_WAIT;
        PREP_FREE:
            sub.u32 tw,tid,448;
        NEXT_META:
            {_metadata(c, "bi", "tw", "mbase")}
            add.u32 tw,tw,32; setp.lt.u32 pred,tw,128; @pred bra NEXT_META;
            setp.lt.u32 pred,iter,2; @pred bra EPI_BANK_CLEAR;
            and.b32 xx,iter,1; mad.lo.u32 br,xx,8,sm;
            shr.u32 phase,iter,1; sub.u32 phase,phase,1; and.b32 phase,phase,1;
        WAIT_EPI_BANK:
            mbarrier.test_wait.parity.shared::cta.b64 ok,[br+{OUTPUT_BANK_FREE}],phase;
            @!ok bra WAIT_EPI_BANK;
        EPI_BANK_CLEAR:
            sub.u32 idx,tid,448;
            {_query("bi", 32, "NEXT_Q", "qbase")}
            fence.proxy.async.shared::cta; bar.warp.sync 0xffffffff;
            and.b32 tmp,iter,1; mad.lo.u32 br,tmp,8,sm; add.u32 br,br,{CONTROL + 240};
            setp.eq.u32 pred,lane,0; @pred mbarrier.arrive.shared::cta.b64 _,[br];
            {_advance(c, "PREP_ROW")}
        """,
        MAP_READY=f"""
            and.b32 tmp,iter,1; mad.lo.u32 br,tmp,8,sm; add.u32 br,br,{CONTROL + 240};
            shr.u32 phase,iter,1; and.b32 phase,phase,1;
        PROD_ROW_WAIT:
            mbarrier.test_wait.parity.shared::cta.b64 ok,[br],phase; @!ok bra PROD_ROW_WAIT;
        """,
        RELEASE_BANK=f"""
            bar.warp.sync 0xffffffff;
            and.b32 tmp,iter,1; mad.lo.u32 br,tmp,8,sm; add.u32 br,br,{CONTROL + 256};
            setp.eq.u32 pred,lane,0; @pred mbarrier.arrive.shared::cta.b64 _,[br];
        """,
    )
    return schedule


def _storage(c, tiles):
    """Shared addresses and dependency epochs for split and persistent CTAs."""
    persistent = c.prefetch
    slots = PERSISTENT_SLOTS if persistent else 4
    barriers = CONTROL if persistent else 169088
    base = 2 * KV_BYTES if persistent else KV_BYTES
    ready = KV_READY if persistent else 169088
    free = KV_FREE if persistent else 169120
    count_loads = []
    for j in range(8):
        count_loads.append(f"ld.shared.u32 vld{j},[sp+{j * 4}];")
        if persistent:
            count_loads.append(f"shr.u32 vld{j},vld{j},27;")
    counts = "\n".join(count_loads)
    if persistent:
        load_valid = f"""
            mad.lo.u32 curpage,t,2,side; and.b32 xx,iter,1; shl.b32 xx,xx,4;
            shr.u32 yy,curpage,2; mad.lo.u32 flagoff,yy,4,xx; add.u32 flagoff,flagoff,sm;
            ld.shared.u32 bits,[flagoff+{PARTIAL_PAGE_BITS}]; and.b32 xx,curpage,3;
            shl.b32 xx,xx,3; shr.u32 partial,bits,xx; and.b32 partial,partial,255;
        """
        check_valid = "setp.eq.u32 ok,partial,0; @ok bra ALL_VALID;\n" + counts
    else:
        load_valid = counts
        check_valid = """
    mov.u32 tmp,vld0;
    min.u32 tmp,tmp,vld1;
    min.u32 tmp,tmp,vld2;
    min.u32 tmp,tmp,vld3;
    min.u32 tmp,tmp,vld4;
    min.u32 tmp,tmp,vld5;
    min.u32 tmp,tmp,vld6;
    min.u32 tmp,tmp,vld7;
    setp.eq.u32 ok,tmp,16;
    @ok bra ALL_VALID;
        """
    plan = dict(
        KV_SLOTS=slots,
        KV_BASE=base,
        V_BASE=base + 512,
        PIPE_BARRIERS=barriers,
        KV_READY=ready,
        KV_FREE=free,
        SCORE_READY=barriers + 64,
        P_READY=barriers + 80,
        MAX_READY=barriers + 96,
        TMEM_POINTER=TMEM_POINTER if persistent else 163840,
        PAGES_BASE=PAGE_MAPS if persistent else 163968,
        MASK_BASE=PAGE_MAPS if persistent else 164992,
        STATE_BASE=ROW_MAXIMA if persistent else 166016,
        MAX_BASE=ROW_MAXIMA if persistent else 168064,
        UNPACK_PHYSICAL="and.b32 phys,phys,0x7FFFFFF;" if persistent else "",
        LOAD_VALID=load_valid,
        CHECK_VALID=check_valid,
        KV_SLOT="mov.u32 ks,seqslot;" if persistent else f"rem.u32 ks,t,{slots};",
        KV_PHASE="mov.u32 phase,seqphase;" if persistent else f"div.u32 phase,t,{slots};",
        PREVIOUS_SLOT=("mad.lo.u32 tmp,iter,16,tmp; " if persistent else "")
        + f"rem.u32 yy,tmp,{slots};",
    )
    if persistent:
        plan.update(
            PUBLISH_STATE="st.shared.f32 [sp],m;",
            # Only the last pair of tiles publishes a denominator. Both
            # groups contribute at the odd group's final running maximum.
            PUBLISH_DEN=f"""
                setp.ne.u32 pred,t,7; @pred bra DEN_DONE;
                mad.lo.u32 sp,head,4,sm; setp.ne.u32 pred,side,0; @pred bra DEN_ODD;
                st.shared.f32 [sp+{FINAL_DEN}],den; bar.warp.sync 0xffffffff;
                setp.eq.u32 pred,lane,0; @pred mbarrier.arrive.shared::cta.b64 _,[sm+{DEN_READY}];
                bra DEN_DONE;
            DEN_ODD:
                and.b32 phase,iter,1;
            W_DEN:
                mbarrier.test_wait.parity.shared::cta.b64 ok,[sm+{DEN_READY}],phase;
                @!ok bra W_DEN;
                ld.shared.f32 tmpf,[sp+{FINAL_DEN}]; fma.rn.f32 tmpf,tmpf,alpha,den;
                st.shared.f32 [sp+{FINAL_DEN}],tmpf;
            DEN_DONE:
            """,
            CORRECTION=f"""
                mad.lo.u32 idx,side,128,head; mad.lo.u32 sp,idx,4,sm; add.u32 sp,sp,{ROW_MAXIMA};
                ld.shared.f32 m,[sp]; mov.f32 fa,old; mov.f32 old,m;
                setp.eq.u32 pred,t,0; @pred bra CORR_SKIP;
                setp.gt.f32 changed,m,fa; vote.sync.any.pred anychange,changed,0xffffffff;
                @!anychange bra CORR_SKIP;
                sub.f32 alpha,fa,m; mul.f32 alpha,alpha,0f3db8aa3b; ex2.approx.ftz.f32 alpha,alpha;
                sub.u32 tmp,t,1;
            """,
            FINAL_DEN=f"ld.shared.f32 den,[sp+{FINAL_DEN}];",
            LAST_PV=f"""
                mad.lo.u32 xx,iter,16,15; rem.u32 yy,xx,{slots}; div.u32 phase,xx,{slots};
                and.b32 phase,phase,1; mad.lo.u32 br,yy,8,sm; add.u32 br,br,{free};
            """,
        )
    else:
        plan.update(
            PUBLISH_STATE="st.shared.f32 [sp],alpha; st.shared.f32 [sp+2048],m;",
            PUBLISH_DEN="st.shared.f32 [sp+1024],den;",
            CORRECTION="""
                setp.lt.u32 pred,t,1; @pred bra CORR_SKIP;
                mad.lo.u32 idx,side,128,head; mad.lo.u32 sp,idx,4,sm; add.u32 sp,sp,166016;
                ld.shared.f32 alpha,[sp]; setp.lt.f32 changed,alpha,0f3f800000;
                vote.sync.any.pred anychange,changed,0xffffffff; @!anychange bra CORR_SKIP;
                sub.u32 tmp,t,1;
            """,
            FINAL_DEN="""
                ld.shared.f32 den,[sp+167040]; ld.shared.f32 z,[sp+167552];
                ld.shared.f32 m,[sp+168064]; ld.shared.f32 old,[sp+168576];
                sub.f32 fa,m,old; mul.f32 fa,fa,0f3db8aa3b; ex2.approx.ftz.f32 fa,fa;
                fma.rn.f32 den,den,fa,z;
            """,
            LAST_PV=(
                f"add.u32 br,sm,{free + 8 * ((tiles - 1) % slots)}; "
                f"mov.u32 phase,{((tiles - 1) // slots) % 2};"
            ),
        )
    return plan


def _persistent_output(c):
    # The query is dead after its final QK. Its 32 KiB bank can stage two
    # 16 KiB SW128 output tiles while the prep warp fills the other bank.
    yield """
        .reg .f32 upper<32>;
        .reg .b32 bnorm;
        cvt.rn.bf16x2.f32 bnorm,nrm,nrm;
        add.u32 bp,qbase,sm; mad.lo.u32 ap,head,128,bp; and.b32 off,head,7;
        setp.eq.u32 p2,tid,256; shl.b32 zz,bi,7;
    """
    for tile in range(3):
        if tile == 2:
            yield "@p2 cp.async.bulk.wait_group.read 1; bar.sync 3,128;"
        for half, regs in enumerate(("x", "upper")):
            yield f"add.u32 tmp,ocol,{64 * tile + 32 * half};"
            yield f"tcgen05.ld.sync.aligned.32x32b.x32.b32 {_regs(regs, 32)},[tmp];"
        yield "tcgen05.wait::ld.sync.aligned;"
        if tile == 2:
            # Once every correction warp has read its last accumulator words,
            # tile zero of the following row can overwrite O during the drain.
            yield f"""
                add.u32 xx,bi,{c.grid}; setp.ge.u32 pred,xx,{c.rows}; @pred bra LAST_OUTPUT;
            W_NEXT_MAX:
                mbarrier.test_wait.parity.shared::cta.b64 ok,[sm+{CONTROL + 96}],0;
                @!ok bra W_NEXT_MAX;
                mad.lo.u32 sp,head,4,sm; ld.shared.f32 old,[sp+{ROW_MAXIMA}];
                tcgen05.fence::before_thread_sync; bar.warp.sync 0xffffffff;
                setp.eq.u32 pred,lane,0;
                @pred mbarrier.arrive.shared::cta.b64 _,[sm+{CONTROL + 80}];
            LAST_OUTPUT:
            """
        for half, regs in enumerate(("x", "upper")):
            for channel in range(0, 32, 8):
                for pair in range(4):
                    first = channel + 2 * pair
                    yield f"cvt.rn.bf16x2.f32 pk{pair},{regs}{first + 1},{regs}{first};"
                    yield f"mul.rn.bf16x2 pk{pair},pk{pair},bnorm;"
                yield f"xor.b32 xx,off,{4 * half + channel // 8}; mad.lo.u32 sp,xx,16,ap;"
                yield f"st.shared.v4.b32 [sp+{(tile % 2) * 16384}],{{pk0,pk1,pk2,pk3}};"
        yield f"""
            fence.proxy.async.shared::cta; bar.sync 3,128;
            add.u32 sp,bp,{(tile % 2) * 16384}; mov.u32 xx,{tile * 128};
            @p2 cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group [stats,{{xx,zz}}],[sp];
            @p2 cp.async.bulk.commit_group;
        """
    yield f"""
        @p2 cp.async.bulk.wait_group.read 0;
        and.b32 xx,iter,1; mad.lo.u32 br,xx,8,sm;
        @p2 mbarrier.arrive.shared::cta.b64 _,[br+{OUTPUT_BANK_FREE}];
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
    normalize = "\n".join(
        _persistent_output(c) if c.prefetch else _output_tiles(True, partial=c.splits > 1)
    )
    output = f"""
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
    """
    if c.prefetch:
        return output
    return (
        output
        + f"""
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
    ld.shared.v4.b32 {{pk0,pk1,pk2,pk3}},[yy];
    mul.wide.u32 dsA,xx,16;
    add.u64 dsA,dsA,gp;
    st.global.v4.b32 [dsA],{{pk0,pk1,pk2,pk3}};
    add.u32 xx,xx,128;
    setp.lt.u32 pred,xx,{drain_vectors};
    @pred bra DRAIN;
    add.u32 side,side,1;"""
    )


@lru_cache(maxsize=1)
def _template():
    return Path(__file__).with_name("body.ptx.in").read_text()


def _scope_labels(source):
    # The prefix and tail inline PTX share a kernel symbol table.
    labels = re.findall(r"^[ \t]*([A-Z][A-Z_0-9]+):", source, re.MULTILINE)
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
        "SOFT_REGS": 184 if c.prefetch else 192,
        "CORR_REGS": 104 if c.prefetch else 88,
        "FIRST_CORRECTION": (
            "setp.eq.u32 pred,iter,0; selp.u32 t,0,1,pred;" if c.prefetch else "mov.u32 t,0;"
        ),
        "LOAD_META": _metadata(c, "bi", "tid", None),
        "LOAD_Q": _query("bi", 512, "QLOAD", None),
        "Q_BASE": "qbase" if c.prefetch else "0",
        "META_OFFSET": "add.u32 sp,sp,mbase;" if c.prefetch else "",
        **_row_schedule(c),
        **_storage(c, tiles),
        "SPLITS": c.splits,
        "PAGES_PER_SPLIT": tiles * 8,
        "PAGES": c.pages,
        "ROWS": c.rows,
        "NT": tiles,
        "NHALF": tiles // 2,
        "STORE_STATS": "",
    }
    parts["ALLOCATE"] = (
        ""
        if reuse_tmem
        else f"""
    setp.eq.u32 pred,warp,12;
    @!pred bra ALLOC_END;
    add.u32 tmp,sm,{parts["TMEM_POINTER"]};
    tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [tmp],512;
ALLOC_END:
"""
    )
    parts["KEEP_TMEM"] = ""
    if keep_ctas:
        # The following split specialization reads the handle at its own
        # fixed offset, after the completed prefix releases shared storage.
        handoff = "@pred st.shared.u32 [sm+163840],tbase;" if c.prefetch else ""
        parts["KEEP_TMEM"] = (
            f"mov.u32 tmp,%ctaid.x; setp.lt.u32 pred,tmp,{keep_ctas}; {handoff} @pred bra EXIT;"
        )
    if c.splits > 1:
        parts["STORE_STATS"] = f"""
            mad.lo.u32 idx,bi,{c.splits},split;
            mad.lo.u32 idx,idx,128,head;
            mul.wide.u32 gp,idx,8;
            add.u64 gp,gp,stats;
            st.global.v2.f32 [gp],{{den,old}};
        """
    source = re.sub(r"@([A-Z_]+)@", lambda m: str(parts[m[1]]), _template())
    return _scope_labels(source) if reuse_tmem else source
