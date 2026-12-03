import numpy as np
from common import COMPS
D = '/raid/kanzhu/ServingStudio/wt-pd-cluster/logs/20261127_13_prefill_cost/'
for run in ['c1024_mbt1024', 'c512_mbt1024', 'c1024_mbt2048', 'c1024_mbt8192']:
    z = np.load(D + f'colo_{run}.npz')
    T = z['T']; FM = z['FM']; CW = z['CW']; pure = z['pure']
    nr = CW.shape[1] - 1
    for lab, m in [('mixed', ~pure), ('pure', pure)]:
        if m.sum() == 0: continue
        n = m.sum()
        rankwork = CW[m, :nr, :].sum(1) + nr * CW[m, nr, :]  # GPU-ms per comp
        print(f'== {run} {lab} rows {n} T {T[m].mean():.2f} ms | GPU-ms/iter {nr*T[m].mean():.1f} | work sum {rankwork.sum(1).mean():.1f}'
              f' | dreq/rank {z["G_decode_request_count"][m].mean():.1f} dq/rank {z["G_decode_query_rows"][m].mean():.0f} ptok/rank {z["G_prefill_tokens"][m].mean():.0f}'
              f' bt/rank {z["G_batch_tokens"][m].mean():.0f} nseg/rank {z["G_nseg"][m].mean():.2f} dkv/req {z["G_decode_kv_total"][m].sum()/max(z["G_decode_request_count"][m].sum(),1):.0f}'
              f' prefix/seg {z["G_prefix_sum"][m].sum()/max(z["G_nseg"][m].sum(),1):.0f}')
        print('   comp       foldmarg*8  work(GPU-ms)  work/max-rank-ratio')
        for k, c in enumerate(COMPS):
            r = CW[m, :nr, k]
            mx = r.max(1).mean(); mn = r.mean(1).mean()
            print(f'   {c:14s} {8*FM[m,k].mean():8.2f} {rankwork[:,k].mean():8.2f}  rank max/mean {mx/max(mn,1e-9):.3f}  coll {nr*CW[m,nr,k].mean():.2f}')
