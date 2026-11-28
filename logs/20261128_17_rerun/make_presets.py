"""Full rerun of every deployment on the GLM-5.3-Flash page, run on pakuchi (--remote), 2026-11-28.
Fixes: KV budgets (see logs/20261128_16_kvfix/make_presets.py docstring: EP4+KDA-TP2 decode 93.38, EP4 KDA-DP prefill
88.70, EP8 KDA-TP2 colocated CP 114.80; EP8 KDA-DP 110.12 and PP4 100.18 unchanged) and AgentX steady state
(AgentX: 3 h, rows over 60-180 min, traces agentx_long_c* with 4x recycles; the 1 h / 15-60 min runs were still
ramping at >=128/GPU). v3.1 unchanged: 3.5 h, rows 60-210 min. MegaMoE on everywhere (phase-switched has none).
P:D sweep: EP4 D = 16 GPUs with P 8..32 step 4 (+4:4, 16:20); DP8 D = 16 GPUs with P 8..40 step 4 (+8:8).
Loads: v3.1 16..256/GPU (10), AgentX 16..192/GPU (8). cost_log stride 256. Code: pd-cluster 30b3070c."""
import pathlib, yaml
L = pathlib.Path('logs'); E = L / '20261128_17_rerun'
KV = {'ep4_tp2': 93.38, 'ep4_dp': 88.70, 'ep8_tp2': 114.80}
V31 = [128, 256, 512, 768, 896, 1024, 1152, 1280, 1536, 2048]; AX = [16, 32, 64, 96, 112, 128, 160, 192]
AXDUR = 10800000.0; LP = [12, 11, 11, 11]; traces = set(); n = 0
def y(p): return yaml.safe_load(open(p))
def tr(c): traces.add(c); return f'trace/pd_cluster/agentx_long_c{c}.csv'
def mega(p):
    for pool in p['pools'].values():
        for g in pool['groups']:
            if g['arch']['type'].startswith('glm53_flash_nvfp4_dp_attn'): g['arch']['expert_exchange'] = 'mega_moe'
def io(p, log, ax):
    p['io']['log_dir'] = log; p['io']['cost_log_mode'] = 'stride'; p['io']['cost_log_stride_iterations'] = 256
    if ax: p['workload']['duration_ms'] = AXDUR
    if 'backends_file' in p: p['backends_file']['path'] = '../../presets/tuned_engine/GLM-5.3-Flash-NVFP4/b200_pp4_prefill.backends.yaml'
def out(name, p):
    global n; n += 1
    (E / f'{name}.yaml').write_text(f'# 20261128_17_rerun/{name}: see make_presets.py.\n' + yaml.safe_dump(p, sort_keys=False, width=200))
def shape(pr, dr, ep): return {'prefill_pp': 4, 'layer_partition': LP, 'prefill_hbm_gb': 100.18, 'prefill_replicas': pr, 'decode_replicas': dr, 'ep_size': ep}
def decode(p, kda, kv):
    g = p['pools']['decode']['groups'][0]; g['arch']['kda_tp_gpus'] = kda
    if kv: g['worker']['attn_gpu_memory_gb'] = kv
# PD sweeps
for kind, kda, kv in (('ep4', 2, KV['ep4_tp2']), ('dp8', 1, None)):
    if kind == 'ep4': S = {f'p{P}d16': (P // 4, 4, 4) for P in range(8, 33, 4)}; S.update({'p4d4': (1, 1, 4), 'p16d20': (4, 5, 4)})
    else: S = {f'p{P}d16': (P // 4, 2, 8) for P in range(8, 41, 4)}; S.update({'p8d8': (2, 1, 8)})
    v = y(L / '20261128_5_mega_matrix/v31/v31_pd.yaml'); decode(v, kda, kv); mega(v)
    if kind == 'dp8': assert v['pools']['decode']['groups'][0]['worker']['attn_gpu_memory_gb'] == 110.12
    v['compound']['shape'] = {k: shape(*s) for k, s in S.items()}; v['sweep']['conc_per8'] = V31
    io(v, f'{E}/runs/pd_{kind}/v31/{{shape}}_c{{conc_per8}}', False); out(f'pd_{kind}_v31', v)
    byG = {}
    for k, s in S.items(): byG.setdefault(4 * s[0] + s[2] * s[1], {})[k] = s
    for G, ss in sorted(byG.items()):
        a = y(L / '20261128_11_ax_load_fill/mega_ratio_g40.yaml'); decode(a, kda, kv); mega(a)
        a['compound']['shape'] = {k: shape(*s) for k, s in ss.items()}
        a['compound']['load'] = {f'c{c*8}': {'conc_per8': c * 8, 'trace': tr(c * G)} for c in AX}
        io(a, f'{E}/runs/pd_{kind}/agentx/{{shape}}_c{{conc_per8}}', True); out(f'pd_{kind}_ax_g{G}', a)
# DP-P
for t, src in (('v31', 'v31_dpp.yaml'), ('agentx', 'ax_dpp.yaml')):
    p = y(L / '20261128_6_pd_dpp_mega' / src); mega(p); decode(p, 2, KV['ep4_tp2'])
    pg = p['pools']['prefill']['groups'][0]; pg['worker']['attn_gpu_memory_gb'] = KV['ep4_dp']; pg['arch']['rank_token_budget'] = '${prefill_mbt}'
    if t == 'v31': p['sweep']['conc_per8'] = V31
    else: p['compound']['load'] = {f'c{c*8}': {'conc_per8': c * 8, 'trace': tr(c * 8)} for c in AX}
    io(p, f'{E}/runs/dpp/{t}/mbt{{prefill_mbt}}_c{{conc_per8}}', t == 'agentx'); out(f'dpp_{t}', p)
# colocated (8 GPUs): DP8 lo/hi, 2xDP4, CP lcp/dsacp (KV fix), phase-switched
STEM = {'colo_dp_lo': 'c{conc}_mbt{mbt}', 'colo_dp_hi': 'dp8_c{conc}_mbt{mbt}', 'dp4x2': 'dp4x2_c{conc}_mbt{mbt}',
        'lcp': 'layercp_res05_c{conc}_mbt{mbt}_{policy}', 'dsacp': 'dsacp_c{conc}_mbt{mbt}_{policy}'}
for kind, stem in STEM.items():
    for t in ('v31', 'agentx'):
        p = y(L / f'20261128_5_mega_matrix/{t if t == "v31" else "agentx"}/{"v31" if t == "v31" else "ax"}_{kind}.yaml'); mega(p)
        if kind in ('lcp', 'dsacp'): p['pools']['main']['groups'][0]['worker']['attn_gpu_memory_gb'] = KV['ep8_tp2']
        if t == 'v31': p['sweep']['conc'] = V31
        else: p['compound']['load'] = {f'c{c*8}': {'conc': c * 8, 'trace': tr(c * 8)} for c in AX}
        io(p, f'{E}/runs/colo/{t}/{stem}', t == 'agentx'); out(f'colo_{kind}_{t}', p)
# phase-switched (no MegaMoE): AgentX preset of 20261128_4, v3.1 preset of 20261126_21 (phase_v31 rows' source)
ph = y(L / '20261128_4_agentx_matrix/phase.yaml')
ph['compound']['load'] = {f'c{c*8}': {'conc': c * 8, 'trace': tr(c * 8)} for c in AX}
io(ph, f'{E}/runs/colo/agentx/phase_c{{conc}}_b{{b}}_sb{{budget}}', True); out('colo_phase_agentx', ph)
pv = y(L / '20261126_21_unified_conc/phase_v31.yaml')
pv['sweep']['conc'] = V31
pv['workload']['trace_files'] = ['trace/pd_cluster/v31pd_wait60_r10_spec.csv']  # same trace as every other v3.1 row (the old phase rows used v31pd_wait60_spec)
io(pv, f'{E}/runs/colo/v31/phase_c{{conc}}_b{{b}}_sb{{budget}}', False); out('colo_phase_v31', pv)
need = sorted(c for c in traces if not pathlib.Path(f'trace/pd_cluster/agentx_long_c{c}.csv').exists())
print(n, 'presets; agentx_long traces needed:', len(need)); open(E / 'traces_needed.txt', 'w').write(' '.join(map(str, need)))
