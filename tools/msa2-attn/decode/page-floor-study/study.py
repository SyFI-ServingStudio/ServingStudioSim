"""Cold B200 random 4 KiB read-only envelope with no repeated physical pages.

Screen broad families, freeze finalists per access type, then measure repeated, paired
captures on held-out launches; every variant is independently fully checksummed.
"""
import argparse,ctypes as C,csv,itertools,math,os,random,time,sys
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
from profiling.profilers.cupti_kernel_profiler import CuptiKernelProfiler
from full_inputs import make_full_inputs
D=Path(__file__).resolve().parent;sys.path.append('/raid/kanzhu/membound-floor');from floor_lookup import floor_lookup

class Problem:
    def __init__(self,case,seed):
        rng=np.random.default_rng(seed);self.name=case; self.seed=seed
        if case in ('S1','S3'):
            bs=16 if case=='S1' else 128; a=make_full_inputs(bs,131072,16,9);q,kv,b,tab,req,pos,out=a
            self.x=kv.view(torch.int32).reshape(-1,1024);self.tab=tab.reshape(-1);w=tab.shape[1];pages=self.x.shape[0];tb=self.tab.cpu().numpy()
            ids=b.cpu().numpy().astype(np.int64);rr=req.cpu().numpy();val=np.where(ids>=0,np.clip(pos.cpu().numpy()[:,None]-ids*16+1,0,16),0);seen=np.zeros(pages,dtype=np.uint8)
            jj=(rr[:,None]*w+ids)[val>0];np.maximum.at(seen,jj,val[val>0].astype(np.uint8));_,first=np.unique(jj,return_index=True);logical=jj[np.sort(first)];self.n=len(logical)
            assert (self.n,int(seen.sum()))==((16987,271792) if case=='S1' else (135856,2173696)); self.partial=int(np.count_nonzero((seen>0)&(seen<16))); assert self.partial==0
            # Shared request's final row includes the final token of the last page.
            physical=tb[logical];self.ordered={'first_seen':logical,'global_random':logical[rng.permutation(self.n)],'global_sorted':logical[np.argsort(physical,kind='stable')]}
            phys_order=logical[np.lexsort((physical,logical//w))];self.ordered['request_sorted']=phys_order
            # Round-robin among per-request first-seen queues; interleaving does not change the physical set.
            counts=np.bincount(logical//w,minlength=bs);rank=np.arange(len(logical))-np.repeat(np.cumsum(np.r_[0,counts[:-1]]),counts);self.ordered['request_interleave']=logical[np.argsort(rank,kind='stable')]
            self.visible_bytes=int(seen.sum())*256
        else:
            # P<MiB>_<sample divisor>: sample without replacement from entire working set.
            mb,div=map(int,case[1:].split('_'));pages=mb*256;self.n=pages//div; self.partial=0;self.visible_bytes=self.n*4096
            gen=torch.Generator(device='cuda').manual_seed(seed+829)
            self.x=torch.randint(-2**31,2**31-1,(pages,1024),dtype=torch.int32,device='cuda',generator=gen)
            tb=rng.permutation(pages).astype(np.int32);self.tab=torch.tensor(tb,device='cuda');logical=rng.permutation(pages)[:self.n];self.ordered={'global_random':logical,'global_sorted':logical[np.argsort(tb[logical],kind='stable')]}
        if self.x.data_ptr()%4096:
            aligned=torch.empty(self.x.numel()*4+4096,dtype=torch.uint8,device='cuda');shift=(-aligned.data_ptr())%4096
            self.x=aligned[shift:shift+self.x.numel()*4].view(torch.int32).view_as(self.x).copy_(self.x)
        assert self.x.data_ptr()%4096==0
        self.phy={k:tb[v].astype(np.int32) for k,v in self.ordered.items()};self.log={k:v.astype(np.int32) for k,v in self.ordered.items()};
        pp=next(iter(self.phy.values()));assert len(np.unique(pp))==self.n
        self.phy['flat']=np.arange(self.n,dtype=np.int32)
        checks=[]; xors=[];first=[]
        # Independent unsigned 64b additive checksum + XOR of every 32b word of every physical page.
        for v in self.x.split(8192):
            checks.append((v.long()&0xffffffff).sum(1));first.append(v[:,0].long()&0xffffffff);x=v
            for _ in range(10):h=x.shape[1]//2;x=x[:,:h].bitwise_xor(x[:,h:])
            xors.append(x[:,0]);
        self.ch=torch.cat(checks).cpu().numpy();self.xor=torch.cat(xors).cpu().numpy().view(np.uint32);self.first=torch.cat(first).cpu().numpy();self.sums=torch.empty(max(self.n,148*16),dtype=torch.int64,device='cuda')
        self.ixcache={};self.want={};self.refxor={};self.refsample={}
        for k,v in self.phy.items():
            self.want[k]=int(self.ch[v].sum(dtype=np.uint64));self.refxor[k]=int(np.bitwise_xor.reduce(self.xor[v]));self.refsample[k]={g:int(self.first[v[::g]].sum(dtype=np.uint64)) for g in (1,2,4,8,16)}
            self.ixcache[k,1]=torch.as_tensor(v,device='cuda');self.ixcache[k,2]=torch.as_tensor(self.log[k],device='cuda') if k!='flat' else self.ixcache[k,1];self.ixcache[k,0]=self.ixcache[k,1]
        self.pool_pages=pages; self.nbytes=self.n*4096
        try:self.libflat=floor_lookup(self.nbytes,0)
        except ValueError:self.libflat=None
        print('CASE',case,'unique_pages',self.n,'read_B',self.nbytes,'visible_B',self.visible_bytes,'physical_pool_B',pages*4096,'partial_pages',self.partial,'library_RO_us',self.libflat,flush=True)

class Runner:
    def __init__(self,out,seed):
        self.prof=CuptiKernelProfiler(clear_l2_bytes=268435456);self.sms=torch.cuda.get_device_properties(0).multi_processor_count;self.stream=torch.cuda.current_stream().cuda_stream;self.rng=random.Random(seed);self.checked=set();self.fd=open(out,'a',buffering=1);self.w=csv.writer(self.fd);self.out=out
        if self.fd.tell()==0:self.w.writerow('case,seed,pool_B,read_B,unique_pages,order,mode,family,u,gshape,ctas,check,phase,burst,mean_us,median_us,min_us,max_us,TBps,ref64,library_flat_us'.split(','))
        self.func={}
        for n in ['ldg','tma']:
            f=getattr(C.CDLL(str(D/f'lib{n}.so')),n+'_run');f.argtypes=[C.c_void_p]*5+[C.c_int]*7;f.restype=C.c_int;self.func[n]=f
        print('COLD_BYTES',self.prof.clear_l2_bytes,'GPU',torch.cuda.get_device_name(),self.sms,'job',os.getenv('SLURM_JOB_ID'),flush=True)
    def test(self,p,order,mode,config,phase='screen',round=0,rep=7):
        fam,u,shape,ctas,check=config;f=self.func[fam];n=p.n
        if fam=='tma':cnt=self.sms*ctas
        else:cnt=math.ceil(n/(u*(2 if shape==512 else 1)));cnt=cnt if not ctas else min(cnt,self.sms*ctas)
        inputs=[self.stream,p.x.data_ptr(),p.ixcache[order,mode].data_ptr(),p.tab.data_ptr(),p.sums.data_ptr(),n,mode];
        def launch(ch=check):
            status=f(*inputs,ch,u,shape,ctas,self.sms)
            if status:raise RuntimeError((config,order,status))
        key=(p.name,p.seed,order,mode,fam,u,shape,ctas)
        if key not in self.checked:
            p.sums[:cnt].fill_(-9);launch(1); val=int(p.sums[:cnt].sum().item())&0xffffffffffffffff
            if val!=p.want[order]:raise AssertionError(('full checksum',p.name,key,val,p.want[order]))
            self.checked.add(key)
        if fam=='tma' and check==0:
            launch();val=int(p.sums[:cnt].sum().item());g=u-256 if u>256 else abs(u);assert val==p.refsample[order][g],('tma probe',val,p.refsample[order][g])
        if fam=='ldg' and check==2:
            launch();val=int(np.bitwise_xor.reduce(p.sums[:cnt].cpu().numpy()));assert val==p.refxor[order],('ldg xor',val,p.refxor[order])
        if phase=='profile':
            self.prof.clear_l2_cache();torch.cuda.synchronize();torch.cuda.cudart().cudaProfilerStart();launch();torch.cuda.synchronize();torch.cuda.cudart().cudaProfilerStop();print('NCU',p.name,order,mode,config,flush=True);return 0
        rec=self.prof.capture_once(launch,launches_per_run=rep,clear_l2_before_run=True,clear_l2_between_launches=True); measured=[v for v in rec if f'page_{fam}' in v.name]; assert len(measured)==rep,[(v.name,v.duration_ns) for v in rec]
        for a,b in zip(measured,measured[1:]):assert any(a.end_ns<=k.start_ns and k.end_ns<=b.start_ns and ('reduce' in k.name.lower()) for k in rec),'missing between-call displacement reduction'
        us=np.array([r.duration_ns for r in measured])*1e-3;t=us.mean();self.w.writerow([p.name,p.seed,p.pool_pages*4096,p.nbytes,n,order,mode,*config,phase,round,roundf(t),roundf(np.median(us)),roundf(us.min()),roundf(us.max()),roundf(p.nbytes/(t*1e6)),p.want[order],roundf(p.libflat) if p.libflat else '']);return t

def roundf(x):return f'{x:.6f}'
def configs():
    ld=[('ldg',u,bs,cs,1) for u,bs,cs in itertools.product([1,2,4,8],[128,256,512],[0,2,4,8])]
    tm=[]
    for cs,g,d in itertools.product([2,4],[1,2,4,8],[1,2,4,8]):
        # Cover requested window plus two wider regimes. g pages/stage; d outstanding stages/CTA.
        if g*d*cs>32:continue
        for m in (g,-g,256+g):
            if g==1 and m!=g:continue
            if g==2 and m>256:continue
            tm.append(('tma',m,d,cs,0))
    return ld+tm

def shortlist(result,fam,k):
    a=sorted((v,cfg) for cfg,v in result.items() if cfg[0]==fam);return [cfg for _,cfg in a[:k]]
def study(p,r,quick=False):
    C=configs() if not quick else [('ldg',u,b,cs,1) for u,b,cs in [(2,256,0),(4,256,0),(8,256,0),(8,128,0),(8,512,0),(8,256,4)]]+[('tma',g,d,cs,0) for g,d,cs in [(1,4,2),(4,2,2),(4,2,4),(-4,2,2),(260,2,2),(8,2,2)]]
    C=C.copy();r.rng.shuffle(C);screens={};candidates={}
    for order,mode in [('flat',0),('global_random',1)]:
        scores={c:r.test(p,order,mode,c,rep=5) for c in C};screens[order]=scores
        candidates[order]=shortlist(scores,'ldg',2)+shortlist(scores,'tma',2)
        print('SCREEN',p.name,order,'top',[(c,round(scores[c],3)) for c in candidates[order]],flush=True)
    R=list(dict.fromkeys(candidates['global_random']+candidates['flat'])); R+=list(dict.fromkeys([(fam,u,b,k,2) for fam,u,b,k,ch in R if fam=='ldg']))
    # In addition to validated transport approximations, explicitly time TMA with all-word sums.
    R+=list(dict.fromkeys([(fam,u,b,k,1) for fam,u,b,k,ch in R if fam=='tma' and ch==0]));comb=[]
    for order in p.phy:
        modes=(0,1) if order=='flat' else ((1,2) if p.name in ('S1','S3') or order=='global_random' else (1,))
        for mode,cfg in itertools.product(modes,R):comb.append((order,mode,cfg))
    r.rng.shuffle(comb)
    for j in range(3):
        for order,mode,cfg in (comb if j==0 else reversed(comb) if j==1 else sorted(comb,key=lambda _:r.rng.random())):r.test(p,order,mode,cfg,phase='confirm',round=j,rep=9)
    print('DONE',p.name,len(C),'screened_per_pattern',len(comb),'matched_combinations',flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--cases',nargs='+',required=True);ap.add_argument('--out',required=True);ap.add_argument('--quick',action='store_true');ap.add_argument('--seed',type=int,default=43117);ap.add_argument('--profile',nargs=7);opt=ap.parse_args();r=Runner(D/opt.out,opt.seed)
    for case in opt.cases:
        p=Problem(case,opt.seed)
        if opt.profile:
            order,mode,f,u,b,k,ch=opt.profile;r.test(p,order,int(mode),(f,int(u),int(b),int(k),int(ch)),phase='profile')
        else:study(p,r,opt.quick)
        del p;torch.cuda.empty_cache()
