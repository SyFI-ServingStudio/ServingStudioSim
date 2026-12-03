"""KV-budget fix + full P:D sweep (2026-11-28).

attn_gpu_memory_gb = 149.84 GB (vLLM device budget at 0.85, doc/pr/glm53-flash-dflash2/README.md) minus the per-GPU
NVFP4 weights. Weights: non-expert 18.30 GB + routed experts 171.36 GB / EP (42 MoE layers x 288 x 3x4096x2048 at
NVFP4) -> EP8 39.72 (KV 110.12), EP4 61.14 (KV 88.70). KDA projections (34 layers x (in_proj 24896x4096 + o_proj
8192x4096 + f_b/g_b 2x8192x128) bf16 = 9.36 GB) are split by kda_tp_gpus=2 -> -4.68 GB:
  EP4 + KDA TP2 (PD decode DP-TP2.EP4)  93.38   (was 110.12: EP8 budget copied into the EP4 decode)
  EP4 + KDA DP  (DP-P prefill)          88.70   (was 110.12)
  EP8 + KDA TP2 (colocated CP-TP2)     114.80   (was 110.12)
  EP8 + KDA DP  (DP8 decode, colo DP8) 110.12   unchanged;  PP4 prefill 100.18 (measured engine) unchanged.
Groups: pd_ep4 (EP4 D, D=16 fixed, P=8..32 step 4, plus 4:4 and 16:20; MegaMoE on/off), pd_dp8 (DP8 D, D=16, P=8..40
step 4, plus 8:8; on), dpp (DP4 prefill mbt 8192/16384 + EP4 D; on/off), colo_cp (lcp mbt 2048/4096/8192 + dsacp;
on/off). Loads: v3.1 16..256/GPU (10), AgentX 16..192/GPU (8). cost_log stride 256 (disk). Code: pd-cluster 30b3070c."""
import pathlib, yaml, copy
L = pathlib.Path('logs'); E = L / '20261128_16_kvfix'
KV = {'ep4_tp2': 93.38, 'ep4_dp': 88.70, 'ep8_tp2': 114.80, 'ep8_dp': 110.12}
V31 = [128, 256, 512, 768, 896, 1024, 1152, 1280, 1536, 2048]; AX = [16, 32, 64, 96, 112, 128, 160, 192]
LP = [12, 11, 11, 11]; traces = set(); n = 0
def y(p): return yaml.safe_load(open(p))
def mega(p, on):
    for pool in p['pools'].values():
        for g in pool['groups']:
            a = g['arch']
            if a['type'].startswith('glm53_flash_nvfp4_dp_attn'):
                if on: a['expert_exchange'] = 'mega_moe'
                else: a.pop('expert_exchange', None)
def io(p, log):
    p['io']['log_dir'] = log; p['io']['cost_log_mode'] = 'stride'; p['io']['cost_log_stride_iterations'] = 256
    if 'backends_file' in p: p['backends_file']['path'] = '../../presets/tuned_engine/GLM-5.3-Flash-NVFP4/b200_pp4_prefill.backends.yaml'
def out(name, p):
    global n; n += 1
    (E / f'{name}.yaml').write_text(f'# 20261128_16_kvfix/{name}: see make_presets.py.\n' + yaml.safe_dump(p, sort_keys=False, width=200))
def shape(pr, dr, ep): return {'prefill_pp': 4, 'layer_partition': LP, 'prefill_hbm_gb': 100.18, 'prefill_replicas': pr, 'decode_replicas': dr, 'ep_size': ep}
def decode(p, kda, kv):
    g = p['pools']['decode']['groups'][0]; g['arch']['kda_tp_gpus'] = kda; g['worker']['attn_gpu_memory_gb'] = kv
# --- PD sweeps
def pd_shapes(kind):
    if kind == 'ep4': S = {f'p{P}d16': (P // 4, 4, 4) for P in range(8, 33, 4)}; S.update({'p4d4': (1, 1, 4), 'p16d20': (4, 5, 4)})
    else: S = {f'p{P}d16': (P // 4, 2, 8) for P in range(8, 41, 4)}; S.update({'p8d8': (2, 1, 8)})
    return S
for kind, kda, kv, megas in (('ep4', 2, KV['ep4_tp2'], (1, 0)), ('dp8', 1, KV['ep8_dp'], (1,))):
    S = pd_shapes(kind)
    for on in megas:
        tag = f'pd_{kind}_{"mega" if on else "off"}'
        v = y(L / '20261128_5_mega_matrix/v31/v31_pd.yaml'); decode(v, kda, kv); mega(v, on)
        v['compound']['shape'] = {k: shape(*s) for k, s in S.items()}; v['sweep']['conc_per8'] = V31
        io(v, f'{E}/runs/{tag}/v31/{{shape}}_c{{conc_per8}}'); out(f'{tag}_v31', v)
        byG = {}
        for k, s in S.items(): byG.setdefault(4 * s[0] + s[2] * s[1], {})[k] = s
        for G, ss in sorted(byG.items()):
            a = y(L / '20261128_11_ax_load_fill/mega_ratio_g40.yaml'); decode(a, kda, kv); mega(a, on)
            a['compound']['shape'] = {k: shape(*s) for k, s in ss.items()}
            a['compound']['load'] = {f'c{c*8}': {'conc_per8': c * 8, 'trace': f'trace/pd_cluster/agentx_full_c{c*G}.csv'} for c in AX}
            traces.update(c * G for c in AX)
            io(a, f'{E}/runs/{tag}/agentx/{{shape}}_c{{conc_per8}}'); out(f'{tag}_ax_g{G}', a)
# --- DP-P (DP4 EP4 prefill, KDA DP) + EP4 D
for on in (1, 0):
    tag = f'dpp_{"mega" if on else "off"}'
    for tr, src in (('v31', 'v31_dpp.yaml'), ('agentx', 'ax_dpp.yaml')):
        p = y(L / '20261128_6_pd_dpp_mega' / src); mega(p, on); decode(p, 2, KV['ep4_tp2'])
        pg = p['pools']['prefill']['groups'][0]; pg['worker']['attn_gpu_memory_gb'] = KV['ep4_dp']; pg['arch']['rank_token_budget'] = '${prefill_mbt}'
        if tr == 'v31': p['sweep']['conc_per8'] = V31
        else:
            p['compound']['load'] = {f'c{c*8}': {'conc_per8': c * 8, 'trace': f'trace/pd_cluster/agentx_full_c{c*8}.csv'} for c in AX}; traces.update(c * 8 for c in AX)
        io(p, f'{E}/runs/{tag}/{tr}/mbt{{prefill_mbt}}_c{{conc_per8}}'); out(f'{tag}_{tr}', p)
# --- colocated CP-TP2 (lcp, dsacp)
for on in (1, 0):
    tag = f'colo_cp_{"mega" if on else "off"}'
    for kind in ('lcp', 'dsacp'):
        v = y(L / f'20261128_5_mega_matrix/v31/v31_{kind}.yaml'); mega(v, on); v['pools']['main']['groups'][0]['worker']['attn_gpu_memory_gb'] = KV['ep8_tp2']
        v['sweep']['conc'] = [c for c in V31]
        stem = 'layercp_res05_c{conc}_mbt{mbt}_{policy}' if kind == 'lcp' else 'dsacp_c{conc}_mbt{mbt}_{policy}'
        io(v, f'{E}/runs/{tag}/v31/{stem}'); out(f'{tag}_v31_{kind}', v)
        a = y(L / f'20261128_5_mega_matrix/agentx/ax_{kind}.yaml'); mega(a, on); a['pools']['main']['groups'][0]['worker']['attn_gpu_memory_gb'] = KV['ep8_tp2']
        a['compound']['load'] = {f'c{c*8}': {'conc': c * 8, 'trace': f'trace/pd_cluster/agentx_full_c{c*8}.csv'} for c in AX}
        io(a, f'{E}/runs/{tag}/agentx/{stem}'); out(f'{tag}_ax_{kind}', a)
need = sorted(c for c in traces if not pathlib.Path(f'trace/pd_cluster/agentx_full_c{c}.csv').exists())
print(n, 'presets; missing traces:', ' '.join(map(str, need)))
