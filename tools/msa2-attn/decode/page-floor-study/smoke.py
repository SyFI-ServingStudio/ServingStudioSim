"""Quick end-to-end backward-compatible ABI/ring/odd-tail smoke before common study."""
import ctypes as C
from pathlib import Path
import numpy as np
import torch
from profiling.profilers.cupti_kernel_profiler import CuptiKernelProfiler
D=Path(__file__).resolve().parent
l=C.CDLL(str(D/'libldg.so')).ldg_run;t=C.CDLL(str(D/'libtma.so')).tma_run
for f in (l,t):f.argtypes=[C.c_void_p]*5+[C.c_int]*7;f.restype=C.c_int
N=16387;P=32771;dev='cuda';rg=torch.Generator(device=dev).manual_seed(14)
pool=torch.randint(-2**31,2**31-1,(P,1024),device=dev,dtype=torch.int32,generator=rg);assert pool.data_ptr()%4096==0
pi=torch.randperm(P,device=dev,dtype=torch.int32,generator=rg);tab=torch.randperm(P,device=dev,dtype=torch.int32,generator=rg); inv=torch.empty_like(tab);inv[tab.long()]=torch.arange(P,device=dev,dtype=torch.int32);lg=inv[pi[:N].long()];sums=torch.zeros(P,device=dev,dtype=torch.int64);sms=torch.cuda.get_device_properties(0).multi_processor_count
pr=CuptiKernelProfiler(clear_l2_bytes=2**28)
for mode in [0,1,2]:
    ids=lg if mode==2 else pi; pg=pi[:N] if mode else torch.arange(N,device=dev);v=pool[pg.long()];ref=int((v.long()&0xffffffff).sum().item());p=[torch.cuda.current_stream().cuda_stream,pool.data_ptr(),ids.data_ptr(),tab.data_ptr(),sums.data_ptr()]
    for f,u,b,k in [(l,1,128,0),(l,4,256,0),(l,8,512,4),(t,1,1,2),(t,4,2,2),(t,-4,3,4),(t,260,3,2)]:
        def call(check):assert f(*p,N,mode,check,u,b,k,sms)==0
        sums.zero_();call(1);torch.cuda.synchronize();assert int(sums.sum())==ref,(mode,u,b,k,int(sums.sum()),ref)
        # Weak/transport TMA consumes first word of each group; verify it too.
        if f==t:
            g=u-256 if u>256 else abs(u); sums.zero_();call(0);torch.cuda.synchronize();assert int(sums.sum())==int((v[::g,0].long()&0xffffffff).sum())
        rec=pr.capture_once(lambda:call(0),launches_per_run=4);rs=[r.duration_ns for r in rec if 'page_ldg' in r.name or 'page_tma' in r.name];assert len(rs)==4,[r.name for r in rec];print('OK',mode,'LDG' if f==l else 'TMA',u,b,k,ref,round(np.mean(rs)/1000,3),'us',flush=True)
print('SMOKE_OK',flush=True)
