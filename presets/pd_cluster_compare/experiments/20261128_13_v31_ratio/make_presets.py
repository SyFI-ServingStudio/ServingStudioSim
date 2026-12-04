"""TraceLab v3.1 P:D ratio sweep (until now only AgentX had one). MegaMoE on, P = PP4 instances.
EP4 D (DP-TP2 · EP4, as pd1616/pd1620): 8:24, 12:20, 12:24, 16:24, 20:16, 20:20 (16:16, 16:20, 4:4 already exist).
DP8 D (DP8 · KDA DP · EP8, as 20261128_12_pd_dp8d): extra D-heavy 8:16, 12:24.
Loads 16..256/GPU. Source: logs/20261128_5_mega_matrix/v31/v31_pd.yaml. Code: pd-cluster 30b3070c."""
import pathlib, yaml, copy
E = pathlib.Path('logs/20261128_13_v31_ratio'); LP = [12, 11, 11, 11]
def shape(pr, dr, ep): return {'prefill_pp': 4, 'layer_partition': LP, 'prefill_hbm_gb': 100.18, 'prefill_replicas': pr, 'decode_replicas': dr, 'ep_size': ep}
base = yaml.safe_load(open('logs/20261128_5_mega_matrix/v31/v31_pd.yaml'))
base['backends_file']['path'] = '../../presets/tuned_engine/GLM-5.3-Flash-NVFP4/b200_pp4_prefill.backends.yaml'
base['sweep']['conc_per8'] = [128, 256, 512, 768, 1024, 1536, 2048]
for name, shapes, kda in (('ep4d', {'p8d24': (2, 6, 4), 'p12d20': (3, 5, 4), 'p12d24': (3, 6, 4), 'p16d24': (4, 6, 4), 'p20d16': (5, 4, 4), 'p20d20': (5, 5, 4)}, 2),
                          ('dp8d', {'p8d16': (2, 2, 8), 'p12d24': (3, 3, 8)}, 1)):
    p = copy.deepcopy(base)
    a = p['pools']['decode']['groups'][0]['arch']; assert a.get('expert_exchange') == 'mega_moe'; a['kda_tp_gpus'] = kda
    p['compound']['shape'] = {k: shape(*v) for k, v in shapes.items()}
    p['io']['log_dir'] = f'{E}/runs/{name}/{{shape}}_c{{conc_per8}}'
    (E / f'v31_{name}.yaml').write_text(f'# 20261128_13_v31_ratio/v31_{name}: see make_presets.py.\n' + yaml.safe_dump(p, sort_keys=False, width=200))
