"""MSA2 sparse page attention. Import make_launch from this package. No cache pre-reordering or separate global V."""
import ctypes
from cuda.bindings import driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import dsl_user_op
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import make_ptr
from .ptxbody import Cfg,generate,grid_of,SMS

@dsl_user_op
def _body(args,buf,c,*,loc=None,ip=None):
    llvm.inline_asm(None,[p.toint().ir_value() for p in args]+[buf.toint().ir_value()],generate(c),
                    'l,l,l,l,l,l,l,r',has_side_effects=True,is_align_stack=False,
                    asm_dialect=llvm.AsmDialect.AD_ATT,loc=loc,ip=ip)

class FA4:
    def __init__(self,cfg):self.cfg=cfg
    @cute.jit
    def __call__(self,q:cute.Pointer,desc:cute.Pointer,blocks:cute.Pointer,table:cute.Pointer,req:cute.Pointer,pos:cute.Pointer,out:cute.Pointer,stream:cuda.CUstream):
        self.kernel(q,desc,blocks,table,req,pos,out).launch(grid=(grid_of(self.cfg),1,1),block=(512,1,1),min_blocks_per_mp=1,smem=self.cfg.smem,stream=stream)
    @cute.kernel
    def kernel(self,q:cute.Pointer,desc:cute.Pointer,blocks:cute.Pointer,table:cute.Pointer,req:cute.Pointer,pos:cute.Pointer,out:cute.Pointer):
        buf=cute.arch.get_dyn_smem(cutlass.Uint8,alignment=1024)
        _body((q,desc,blocks,table,req,pos,out),buf,self.cfg)

def _descriptor(kv):
    import torch
    cpu=ctypes.create_string_buffer(256);addr=(ctypes.addressof(cpu)+63)&~63
    u64,u32,vp=ctypes.c_uint64,ctypes.c_uint32,ctypes.c_void_p
    # Full 4KiB page: [64 contiguous bytes, 8 tokens, 4 channel strips, 2 token groups].
    # SW64 shared layout permits both K-major QK and a direct MN-major V alias starting at +512B.
    err=ctypes.CDLL('libcuda.so.1').cuTensorMapEncodeTiled(vp(addr),0,4,vp(kv.data_ptr()),
        (u64*4)(64,8,4,kv.shape[0]//8),(u64*3)(256,64,2048),(u32*4)(64,8,4,2),
        (u32*4)(1,1,1,1),0,int(cuda.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_64B),0,0)
    if err:raise RuntimeError(f'cuTensorMapEncodeTiled status {err}')
    return torch.tensor(list(ctypes.string_at(addr,128)),device=kv.device,dtype=torch.uint8)

def make_launch(args,page=16,*,trace=False):
    """Bind stable tensor addresses and compile. The returned callable uses the current CUDA stream.
    Logical page IDs must be -1 or in [0, table.shape[1]); request IDs must index the table.
    Preserve the cache layout and its address until the bound callable is released. No static selection.
    """
    import torch
    q,kv,blocks,table,req,pos,out=args;r,h,d=q.shape
    if r<=SMS:
        from .base1 import make_launch as base_launch
        return base_launch(args,page,trace=trace)
    if not all(t.is_cuda and t.device==q.device and t.is_contiguous() for t in args):raise ValueError('Expected contiguous tensors on one GPU')
    if page!=16 or d!=256 or h not in (16,128) or out.shape!=(r,h,192) or tuple(kv.shape[1:])!=(256,) or kv.shape[0]%16:raise ValueError('Unsupported MSA2 dimensions')
    if q.dtype!=torch.float8_e4m3fn or kv.dtype!=q.dtype or out.dtype!=torch.bfloat16 or any(x.dtype!=torch.int32 for x in (blocks,table,req,pos)):raise ValueError('Expected E4M3 Q/KV, INT32 metadata and BF16 output')
    if blocks.ndim!=2 or blocks.shape[0]!=r or not 1<=blocks.shape[1]<=128 or table.ndim!=2 or req.shape!=(r,) or pos.shape!=(r,):raise ValueError('Invalid page metadata shape')
    c=Cfg(r,h,table.shape[1],blocks.shape[1]);desc=_descriptor(kv)
    ptrs=[make_ptr(cutlass.Uint8,x.data_ptr(),cute.AddressSpace.gmem,assumed_align=4) for x in (q,desc,blocks,table,req,pos,out)]
    cls=FA4
    if trace:raise NotImplementedError('trace')
    stream=lambda:cuda.CUstream(torch.cuda.current_stream(q.device).cuda_stream)
    kernel=cute.compile(cls(c),*ptrs,stream())
    def launch():
        _=desc,args  # Own the descriptor and the input/output storage for the lifetime of the launch.
        kernel(*ptrs,stream());return out
    return launch
