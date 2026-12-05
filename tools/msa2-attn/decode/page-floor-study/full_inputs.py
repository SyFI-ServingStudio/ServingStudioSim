"""Uncapped independent per-request KV pools for paired H16/H128 sparse decode runs."""
import math
import numpy as np
import torch
from profiling.runners.attention.sparse_shared_kv_inputs import make_inputs,reference,check_output

def make_full_inputs(requests,context,heads,rows_per_request=9,*,device='cuda'):
    rows=requests*rows_per_request
    q,old,b,oldt,oldr,pos,out=make_inputs(rows,context,heads,256,192,16,128,rows_per_request,device=device)
    del old,oldt,oldr
    pages=math.ceil(context/16); size=requests*pages*4096
    if size+2**31>torch.cuda.mem_get_info(q.device)[0]: raise MemoryError(f'KV pool needs {size} bytes')
    gen=torch.Generator(device=q.device).manual_seed(3945)
    kv=torch.randint(0,256,(requests*pages*16,256),dtype=torch.uint8,device=q.device,generator=gen).bitwise_and_(0xbf).view(torch.float8_e4m3fn)
    table=torch.randperm(requests*pages,dtype=torch.int32,device=q.device,generator=gen).reshape(requests,pages)
    req=torch.arange(rows,dtype=torch.int32,device=q.device)//rows_per_request
    return q,kv,b,table,req,pos,out

def unique_bytes(a):
    q,kv,b,tab,req,pos,o=a
    ids=b.cpu().numpy().astype(np.int64);visible=pos.cpu().numpy()[:,None]-16*ids+1;visible=np.where(ids>=0,np.clip(visible,0,16),0)
    # Each logical request page maps bijectively onto the physical pool. A page's
    # unique token count is the longest visible prefix among all its query rows.
    seen=np.zeros(tab.shape,dtype=np.uint8);i,j=np.where(visible>0)
    np.maximum.at(seen,(req.cpu().numpy()[i],ids[i,j]),visible[i,j].astype(np.uint8)); tokens=int(seen.sum());pages=np.count_nonzero(seen)
    return {'unique_tokens':tokens,'unique_pages':pages,'read_bytes':tokens*kv.shape[-1]+q.numel()+4*(b.numel()+2*q.shape[0]+pages),'write_bytes':o.numel()*o.element_size()}
