"""PD with a DP8 decode instance as D: D = 8 GPUs, DP8 attention, KDA DP (kda_tp_gpus 1, like Colocated DP-DP), EP8 MoE,
MegaMoE on; P unchanged (PP4 instances). Compare with the DP-TP2 · EP4 D used by pd1616/pd2416/pd1624.
Shapes: p8d8 (g16), p16d8 (g24), p16d16 (g32), p24d16 (g40), p16d24 (g40). AgentX loads 16..192/GPU, v3.1 16..256/GPU.
Sources: logs/20261128_11_ax_load_fill/mega_ratio_g40.yaml (AgentX), logs/20261128_5_mega_matrix/v31/v31_pd.yaml (v3.1).
Code: pd-cluster 30b3070c."""
import pathlib, yaml, copy
E = pathlib.Path('logs/20261128_12_pd_dp8d')
LP = [12, 11, 11, 11]
SHAPES = {'p8d8': (2, 1), 'p16d8': (4, 1), 'p16d16': (4, 2), 'p24d16': (6, 2), 'p16d24': (4, 3)}  # (P PP4 replicas, D DP8 replicas)
def shape(pr, dr): return {'prefill_pp': 4, 'layer_partition': LP, 'prefill_hbm_gb': 100.18, 'prefill_replicas': pr, 'decode_replicas': dr, 'ep_size': 8}
def dp8(p):
    a = p['pools']['decode']['groups'][0]['arch']; a['kda_tp_gpus'] = 1; a['expert_exchange'] = 'mega_moe'
    if 'backends_file' in p: p['backends_file']['path'] = '../../presets/tuned_engine/GLM-5.3-Flash-NVFP4/b200_pp4_prefill.backends.yaml'
    return p
AX = [16, 32, 64, 96, 112, 128, 160, 192]
base = yaml.safe_load(open('logs/20261128_11_ax_load_fill/mega_ratio_g40.yaml'))
for G in (16, 24, 32, 40):
    p = dp8(copy.deepcopy(base))
    p['compound']['shape'] = {k: shape(*v) for k, v in SHAPES.items() if 4 * v[0] + 8 * v[1] == G}
    p['compound']['load'] = {f'c{c*8}': {'conc_per8': c * 8, 'trace': f'trace/pd_cluster/agentx_full_c{c*G}.csv'} for c in AX}
    p['io']['log_dir'] = f'{E}/runs/agentx/{{shape}}_c{{conc_per8}}'
    (E / f'ax_g{G}.yaml').write_text(f'# 20261128_12_pd_dp8d/ax_g{G}: PD with DP8 (KDA DP, EP8, MegaMoE) decode, AgentX. See make_presets.py.\n' + yaml.safe_dump(p, sort_keys=False, width=200))
v = dp8(yaml.safe_load(open('logs/20261128_5_mega_matrix/v31/v31_pd.yaml')))
v['compound']['shape'] = {k: shape(*s) for k, s in SHAPES.items()}
v['sweep']['conc_per8'] = [128, 256, 512, 768, 1024, 1536, 2048]
v['io']['log_dir'] = f'{E}/runs/v31/{{shape}}_c{{conc_per8}}'
(E / 'v31.yaml').write_text('# 20261128_12_pd_dp8d/v31: PD with DP8 (KDA DP, EP8, MegaMoE) decode, TraceLab v3.1. See make_presets.py.\n' + yaml.safe_dump(v, sort_keys=False, width=200))
need = sorted({c * G for G in (16, 24, 32, 40) for c in AX if not pathlib.Path(f'trace/pd_cluster/agentx_full_c{c*G}.csv').exists()})
print('missing agentx traces:', need)
