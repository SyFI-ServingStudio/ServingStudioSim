"""From the export's parent: `python -m msa2_fa4.compile_sm` (no GPU launch)."""
import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import make_ptr
from cuda.bindings import driver as cuda
from .kernel import FA4
from .ptxbody import Cfg
for arch in ('sm_100a','sm_103a'):
    p=make_ptr(cutlass.Uint8,4096,cute.AddressSpace.gmem,assumed_align=4)
    for cfg in (Cfg(2048,128,16384,128),Cfg(1024,128,128,128),Cfg(8192,128,512,128),Cfg(9,16,2,2),Cfg(19,128,512,17)):
        compiled=cute.compile(FA4(cfg),*(p,)*7,cuda.CUstream(0),options='--gpu-arch='+arch)
    print(arch,'production CuTe compile passed: long, budget-filling chunk, short, odd width and H16; CuTe',cutlass.__version__,flush=True)
