"""Paired NVLink locality ablation; same slot counts, tile, inputs, rank load and shared expert."""
import csv
from pathlib import Path
import torch
import torch.distributed as dist
from profiling.profilers.cupti_kernel_profiler import CuptiKernelProfiler
from profiling.runners.comm._launcher import TorchMpLauncher
from profiling.runners.moe.mega_moe_deepgemm import _Layer

def rank_run(*,rank,world_size):
    timer=CuptiKernelProfiler(device=torch.device('cuda',rank),clear_l2_bytes=256<<20)
    for ep in [16,32,64]:
        local=384//ep
        layer=_Layer(rank,8,7168,5120,local*8,1,4)
        try:
            layer.check(3)
            layer.allocate(1024)
            sync=torch.zeros(1,device='cuda')
            for t in [8,16,32,64,128,256,1024]:
                inp=layer._inputs(t)
                a=torch.arange(t*4,device='cuda').reshape(t,4)
                slots=a%local
                y=torch.empty((t,7168),device='cuda',dtype=torch.bfloat16)
                for rep in range(8):
                    # Rotate condition order; all destinations have identical slot counts.
                    for mode in (['local','fabric'] if rep%2==0 else ['fabric','local']):
                        dest=rank if mode=='local' else (rank+a%8)%8
                        inp['topk_idx']=dest*local+slots
                        layer._write_inputs(inp,t,layer._block_m(t))
                        def launch():
                            torch.cuda._sleep(10000000)
                            dist.all_reduce(sync)
                            layer._call(y)
                        if rep==0:
                            launch();torch.cuda.synchronize()
                        rec=timer.capture_once(launch,clear_l2_before_run=True)
                        hits=[r for r in rec if 'mega_moe_impl' in r.name]
                        assert len(hits)==1
                        dt=torch.tensor([hits[0].duration_ns/1e6],device='cuda',dtype=torch.float64)
                        dist.all_reduce(dt,op=dist.ReduceOp.MAX)
                        if rank==0 and rep:
                            with open('overlap_raw.csv','a') as f:
                                csv.writer(f).writerow([ep,t,rep,mode,dt.item()])
        finally:
            layer.destroy()

if __name__=='__main__':
    Path('overlap_raw.csv').write_text('ep,tokens,rep,route,time_ms\n')
    TorchMpLauncher(8).run(rank_run)
