"""From the export's parent: `python -m msa2_fa4_ring.compile_sm` (no GPU launch)."""
import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import make_ptr
from cuda.bindings import driver as cuda
from .kernel import FA4
from .ptxbody import Cfg
from .base1.kernel import FA4 as BaseFA4
from .base1.ptxbody import Cfg as BaseCfg
for arch in ('sm_100a','sm_103a'):
    p=make_ptr(cutlass.Uint8,4096,cute.AddressSpace.gmem,assumed_align=4)
    for cfg in (Cfg(2048,128,16384,128),Cfg(1024,128,128,128),Cfg(8192,128,512,128),Cfg(300,16,2,2),Cfg(1900,128,512,17)):
        cute.compile(FA4(cfg),*(p,)*7,cuda.CUstream(0),options='--gpu-arch='+arch+' --keep-ptx')
    for cfg in (BaseCfg(144,128,16384,128),BaseCfg(9,16,2,2),BaseCfg(19,128,512,17)):
        cute.compile(BaseFA4(cfg),*(p,)*7,cuda.CUstream(0),options='--gpu-arch='+arch+' --keep-ptx')
    print(arch,'production CuTe compile passed: persistent cross-row ring variant (route E) (long, chunk, short, H16, odd width) and R<=148 fallback; CuTe',cutlass.__version__,flush=True)
