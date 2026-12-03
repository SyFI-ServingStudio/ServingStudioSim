"""Final tables: prefill marginal per component (twin method, MoE_shared aux-stream step corrected) vs PD P,
and the ranked cause list (GPU-s per 1M prefill tokens). Reads a2_split.json and colo npz."""
import json, numpy as np
from common import COMPS
D = '/raid/kanzhu/ServingStudio/wt-pd-cluster/logs/20261127_13_prefill_cost/'
a2 = json.load(open(D + 'a2_split.json'))
pad16 = lambda x: np.ceil(x / 16) * 16
NR = 8
res = {}
for run in ['c1024_mbt1024', 'c1024_mbt2048', 'c1024_mbt8192']:
    z = np.load(D + f'colo_{run}.npz'); m = ~z['pure']
    bt = z['G_batch_tokens'][m]; dq = z['G_decode_query_rows'][m]; ptok = z['G_prefill_tokens'][m].sum()
    P = pad16(bt.max(1)) * NR; S = bt.sum(1); Pd = pad16(dq.max(1)) * NR; Sd = dq.sum(1)
    twin_shared_on_aux = (pad16(dq.max(1)) <= 256).mean()  # share of decode twins whose padded rows would keep the aux stream
    CW = z['CW'][m]; wk = CW[:, :NR, :].sum(1) + NR * CW[:, NR, :]
    slope = {}
    for c in ['MoE_comm', 'MoE_routed', 'MoE_shared', 'MoE_router', 'DenseFFN', 'mHC_norm_other']:
        k = COMPS.index(c); A = np.stack([np.ones(m.sum()), P], 1); slope[c] = np.linalg.lstsq(A, wk[:, k], rcond=None)[0][1]
    dwaste = ((P - S) - (Pd - Sd)).mean()  # prefill-induced padding rows / iter
    rows = a2[run]['comp']
    corr = 0.0
    if run != 'c1024_mbt8192':  # twin from interpolated fit: decode twin padded rows > 256 -> shared expert on main stream
        corr = rows['MoE_shared']['idle']; rows['MoE_shared']['marg'] -= corr; rows['MoE_shared']['idle'] = 0.0
    tot = sum(v['marg'] for v in rows.values()); pd = a2['pd_total']
    n = m.sum()
    print(f'\n=== {run}: prefill tok/iter {ptok/n:.0f}; GPU-ms/iter actual {sum(v["act"] for v in rows.values()):.1f}, decode twin '
          f'{sum(v["twin"] for v in rows.values()) + corr*ptok/n/1e3:.1f}; prefill marginal {tot:.2f} GPU-s/1M (PD P {pd:.2f}, ratio {tot/pd:.2f}); '
          f'MoE_shared step correction {corr:.2f}; twins keeping aux stream {twin_shared_on_aux:.3f}')
    print(f'   padding: padded rows {P.mean():.0f} vs real {S.mean():.0f}; decode twin {Pd.mean():.0f} vs {Sd.mean():.0f}; prefill-induced padding rows {dwaste:.0f}/iter')
    print(f'   {"comp":14s} {"marg":>6s} {"work":>6s} {"idle":>6s} {"PD":>6s} {"diff":>6s}')
    for c in COMPS:
        v = rows[c]
        if abs(v['marg']) + abs(v['pd']) < 1e-3: continue
        print(f'   {c:14s} {v["marg"]:6.2f} {v["work"]:6.2f} {v["idle"]:6.2f} {v["pd"]:6.2f} {v["marg"]-v["pd"]:6.2f}')
    K = a2[run]['kernel']; PK = a2['pd_kernel']
    kd = lambda k: K.get(k, {'marg': 0})['marg'] - PK.get(k, 0)
    pad_cost = {c: slope[c] * dwaste * n / ptok * 1e3 for c in slope}
    causes = [
        ('EP8 MoE exchange (dispatch all-gather + combine reduce-scatter), excl. padding increment',
         rows['MoE_comm']['marg'] - rows['MoE_comm']['pd'] - pad_cost['MoE_comm']),
        ('DP-rank lockstep idle (Max over DP ranks: DSA)', rows['DSA_attn']['idle']),
        ('DP-rank lockstep idle (KDA)', rows['KDA']['idle']),
        ('DP-rank lockstep idle (DFlash2 + lm_head + mHC + shared)', rows['DFlash2']['idle'] + rows['lm_head']['idle'] + rows['mHC_norm_other']['idle'] + rows['MoE_shared']['idle'] + rows['DenseFFN']['idle'] + rows['MoE_router']['idle']),
        ('EP-rank expert-load skew idle (Max over EP ranks, fused_moe)', rows['MoE_routed']['idle']),
        ('padding to busiest rank, prefill-induced rows (MoE comm/routed/shared/router, dense, mHC)', sum(pad_cost.values())),
        ('KDA chunk_prefill small-chunk work', kd('kda.chunk_prefill')),
        ('KDA state_gather + state_scatter', kd('kda.state_gather') + kd('kda.state_scatter')),
        ('KDA other kernels work', rows['KDA']['work'] - rows['KDA']['pd'] - kd('kda.chunk_prefill') - kd('kda.state_gather') - kd('kda.state_scatter')),
        ('MoE routed fused_moe work excl. padding', rows['MoE_routed']['work'] - rows['MoE_routed']['pd'] - pad_cost['MoE_routed']),
        ('DSA work (all kernels)', rows['DSA_attn']['work'] - rows['DSA_attn']['pd']),
        ('DFlash2 work (context_kv over prefill rows; not run on PD P)', rows['DFlash2']['work'] - rows['DFlash2']['pd']),
        ('MoE shared/router, dense FFN, mHC, lm_head work excl. padding', sum(rows[c]['work'] - rows[c]['pd'] - pad_cost.get(c, 0) for c in ['MoE_shared', 'MoE_router', 'DenseFFN', 'mHC_norm_other', 'lm_head'])),
    ]
    s = sum(x for _, x in causes)
    print(f'   causes (sum {s:.2f} = marg - PD {tot-pd:.2f}):')
    for lab, x in sorted(causes, key=lambda t: -t[1]):
        print(f'     {x:6.2f}  {lab}')
    res[run] = dict(total=tot, pd=pd, comp=rows, causes=causes, pad_cost=pad_cost, slope_us=slope, dwaste=dwaste)
json.dump(res, open(D + 'a6_final.json', 'w'), indent=1, default=float)
