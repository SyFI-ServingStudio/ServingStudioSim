"""IKET split points in the actual TMA, MMA, softmax, correction and epilogue instruction bodies.
Trace-only: a 2 KiB shared scratch preserves two live FP32 softmax scalars between trace calls.
Extra wait operations on already-complete phases may affect these durations. Time the original separately.
"""
import cutlass
import cutlass.cute as cute
from cutlass.cute.experimental import iket
from cutlass.cutlass_dsl import dsl_user_op
from cutlass._mlir.dialects import llvm
from .kernel import FA4
from .ptxbody import generate,fl,use_chunk

def pieces(c,which):
    full=generate(c)
    split=full.index(' bra ALL_DONE;')
    s=full[2:split]+' }'
    s=s.replace('ld.shared.u32 tmp,[sm+169248]; setp.ne.u32 pred,tmp,0; @pred bra REPLAY_ROW;', '')
    if which=='replay':
        cleanup=full[full.index('REPLAY_ROW:',split)+len('REPLAY_ROW:'):full.index('}',split)]
        prefix='{ .reg .b32 sm,tid,br; .reg .pred pred; mov.u32 sm,$7; mov.u32 tid,%tid.x; '
        return prefix+cleanup+'}\n'+full[full.index('}',split)+1:full.index('\nALL_DONE:',split)]
    st=c.stages;n=c.bn;pg=n//16;nt=(2*((c.width+2*pg-1)//(2*pg)) if c.singleton else 2*((c.width+pg-1)//pg))
    off=(2-c.singleton)*32768+c.stages*c.bn*256
    # split before warp dispatch, whose spelling changes for setmaxnreg branch-local variants
    split=s.index('setp.lt.u32 pred,warp,8;'); head=s[:min(s.index('    // Coalesced Q'),s.index('    // The Q'))];base=head+f'add.u32 sp,sm,{off}; ld.shared.u32 tbase,[sp]; mov.u32 t,$8;\n'
    if c.pages<=128 or use_chunk(c):
        base+=f'ld.shared.v4.u32 {{xx,yy,zz,ev}},[sm+{off+6000}]; max.u32 xx,xx,yy; max.u32 zz,zz,ev; max.u32 xx,xx,zz; max.u32 xx,xx,1; add.u32 xx,xx,15; shr.u32 nhalf,xx,4; shl.b32 ntile,nhalf,1; add.u32 nexit,ntile,2;\n'
    # Only addition is duplicate uniform wait to isolate the wait from the adjacent active work.
    if which=='init':return s[:split]+'\n}'
    if which=='end':return base+s[s.index('    END: bar.sync 0;'):]
    def get(a,b):return s.split(a,1)[1].split(b,1)[0]
    def out(body):return base+body+'\nROLE_DONE:\n}'
    def splitwait(body,label):return body.split('@!ok bra '+label+';',1)[0]+'@!ok bra '+label+';'
    # Each fragment reinitializes pointers; all global or shared payloads remain the actual ones.
    if which in ('produce','load_wait'):
        body=get('PROD_LOOP:','add.u32 t,t,1;');body=body.replace('bra PROD_NEW;', 'bra ROLE_DONE;') if which=='load_wait' else body
        return out(splitwait(body,'W_LOAD') if which=='load_wait' else body)
    if which in ('qk','qk_wait','pv','pv_wait'):
        body=get('mov.u32 t,xit;', 'MMA_NEXT:') if which.startswith('qk') else get('sub.u32 t,xit,2;', 'MMA_Q:')
        if which.endswith('_wait'):body=splitwait(body,'W_QK' if which.startswith('qk') else ('W_P' if c.fast&1024 else 'W_C'))
        return out('setp.ne.u32 pred,lane,0; @pred bra ROLE_DONE; '+body)
    if which in ('sm','sm_wait'):
        pre=get('SOFT:','mov.f32 old,');pre=pre[pre.index('shr.u32 side'):]; body=get('SOFT_LOOP:','add.u32 t,t,1; setp.lt.u32 pred,t,');
        if which=='sm_wait':return out(pre+splitwait(body,'W_SOFT'))
        aux=f'mad.lo.u32 xx,side,128,head; mad.lo.u32 xx,xx,4,sm; add.u32 xx,xx,{off+6144};'
        init=aux+f'mov.f32 old,{fl(-1e30)}; mov.f32 den,0f00000000; setp.ne.u32 pred,t,0; @pred ld.shared.f32 old,[xx]; @pred ld.shared.f32 den,[xx+1024];\n'
        # Original final mbarrier publishes den before this instrumentation-only scratch spill.
        return out(pre+init+body+aux+'st.shared.f32 [xx],old; st.shared.f32 [xx+1024],den;')
    if which in ('corr','corr_wait','epi'):
        pre=get('CORRECT:','mov.u32 t,0;');pre=pre[pre.index('and.b32 xx,warp'):]
        if which=='epi':return out(pre+get(' @pred bra CORR_LOOP;','\n    END:'))
        body=get('CORR_LOOP:', 'add.u32 t,t,1; setp.lt.u32 pred,t,') if False else get('CORR_LOOP:',' @pred bra CORR_LOOP;').rsplit('add.u32 t,t,1;',1)[0]
        return out(pre+(splitwait(body,'W_STAT') if which=='corr_wait' else body))
    raise ValueError(which)

@dsl_user_op
def step(args,buf,cfg,it,which,*,loc=None,ip=None):
    llvm.inline_asm(None,[p.toint().ir_value() for p in args]+[buf.toint().ir_value(),cutlass.Int32(it).ir_value()],pieces(cfg,which),'l,l,l,l,l,l,l,r,r',has_side_effects=True,is_align_stack=False,asm_dialect=llvm.AsmDialect.AD_ATT,loc=loc,ip=ip)

@dsl_user_op
def ntiles(buf,off,*,loc=None,ip=None):
    asm=f'{{ .reg .u32 a,b,c,d; ld.shared.v4.u32 {{a,b,c,d}},[$1+{off+6000}]; max.u32 a,a,b; max.u32 c,c,d; max.u32 a,a,c; max.u32 a,a,1; add.u32 a,a,15; shr.u32 a,a,4; shl.b32 $0,a,1; }}'
    return cutlass.Int32(llvm.inline_asm(cutlass.Int32.mlir_type,[buf.toint().ir_value()],asm,'=r,r',has_side_effects=True,is_align_stack=False,asm_dialect=llvm.AsmDialect.AD_ATT,loc=loc,ip=ip))

@dsl_user_op
def needs_replay(buf,*,loc=None,ip=None):
    return cutlass.Int32(llvm.inline_asm(cutlass.Int32.mlir_type,[buf.toint().ir_value()],'{ bar.sync 0; ld.shared.u32 $0,[$1+169248]; }','=r,r',has_side_effects=True,is_align_stack=False,asm_dialect=llvm.AsmDialect.AD_ATT,loc=loc,ip=ip))

class TileTraced(FA4):
    @cute.kernel
    def kernel(self,q:cute.Pointer,desc:cute.Pointer,blocks:cute.Pointer,table:cute.Pointer,req:cute.Pointer,pos:cute.Pointer,out:cute.Pointer):
        b=cute.arch.get_dyn_smem(cutlass.Uint8,alignment=1024);args=(q,desc,blocks,table,req,pos,out)
        warp=cute.arch.make_warp_uniform(cute.arch.warp_idx()); pg=self.cfg.bn//16
        nt=2*((self.cfg.width+2*pg-1)//(2*pg)) if self.cfg.singleton else 2*((self.cfg.width+pg-1)//pg)
        iket.range_push('Prologue: stage Q and page map');step(args,b,self.cfg,0,'init');iket.range_pop()
        if cutlass.const_expr(self.cfg.pages<=128 or use_chunk(self.cfg)): nt=ntiles(b,32768+self.cfg.stages*128*256)
        if warp<8:
            if cutlass.const_expr(self.cfg.fast&8):cute.arch.setmaxregister_increase(192)
            for t in range(nt//2):
                iket.range_push('Softmax: wait for QK score',t);step(args,b,self.cfg,t,'sm_wait');iket.range_pop()
                iket.range_push('Softmax: max exp sum publish P',t);step(args,b,self.cfg,t,'sm');iket.range_pop()
        elif warp<12:
            if cutlass.const_expr(self.cfg.fast&8):cute.arch.setmaxregister_decrease(88)
            for t in range(nt):
                iket.range_push('Correction: wait for rowmax',t);step(args,b,self.cfg,t,'corr_wait');iket.range_pop()
                iket.range_push('Correction: rescale O if needed',t);step(args,b,self.cfg,t,'corr');iket.range_pop()
            iket.range_push('Epilogue: normalize, store BF16');step(args,b,self.cfg,0,'epi');iket.range_pop()
        else:
            if cutlass.const_expr(self.cfg.fast&8):cute.arch.setmaxregister_decrease(40)
            if warp==12:
                if cute.arch.lane_idx()==0:
                    for t in range(nt+2):
                        if t>=2:
                            iket.range_push('MMA: wait for P and O',t-2);step(args,b,self.cfg,t-2,'pv_wait');iket.range_pop()
                            iket.range_push('MMA: issue PV',t-2);step(args,b,self.cfg,t-2,'pv');iket.range_pop()
                        if t<nt:
                            iket.range_push('MMA: wait for gathered K',t);step(args,b,self.cfg,t,'qk_wait');iket.range_pop()
                            iket.range_push('MMA: issue QK',t);step(args,b,self.cfg,t,'qk');iket.range_pop()
            elif warp==13:
                for t in range(nt):
                    iket.range_push('Gather: wait for free KV stage',t);step(args,b,self.cfg,t,'load_wait');iket.range_pop()
                    iket.range_push('Gather: issue TMA for pages',t);step(args,b,self.cfg,t,'produce');iket.range_pop()
        if needs_replay(b)!=0:
            iket.range_push('Replay: ordered FP32 attention');step(args,b,self.cfg,0,'replay');iket.range_pop()
        else:
            iket.range_push('Join and TMEM release');step(args,b,self.cfg,0,'end');iket.range_pop()
