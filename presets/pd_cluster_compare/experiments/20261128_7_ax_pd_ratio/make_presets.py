"""AgentX (k3, MegaMoE on D) P:D ratio search for the PP4-prefill PD cluster (preset = 20261128_5_mega_matrix/agentx/
ax_pd1616.yaml, i.e. pd_curve_dram + AgentX + k3 + mega). One preset per total GPU count, since the trace follows the
total concurrency: P = prefill_replicas x PP4, D = decode_replicas x EP4. conc_per8 128..1024 as the matrix."""
import pathlib, yaml, copy
SRC = pathlib.Path('/raid/kanzhu/ServingStudio/wt-pd-cluster/logs/20261128_5_mega_matrix/agentx/ax_pd1616.yaml')
OUT = 'logs/20261128_7_ax_pd_ratio/runs'
SHAPES = {32: [(3, 5), (5, 3)], 36: [(5, 4)], 40: [(4, 6), (5, 5), (6, 4)]}  # (prefill_replicas, decode_replicas); 16:16 and 16:20 exist
base = yaml.safe_load(SRC.read_text())
tmpl = base['compound']['shape']['g32_pp4x4_ep4x4']
for G, shapes in SHAPES.items():
    p = copy.deepcopy(base)
    p['compound']['shape'] = {}
    for pr, dr in shapes:
        s = dict(tmpl); s['prefill_replicas'] = pr; s['decode_replicas'] = dr
        p['compound']['shape'][f'p{pr*4}d{dr*4}'] = s
    p['compound']['load'] = {f'c{c}': {'conc_per8': c, 'trace': f'trace/pd_cluster/agentx_full_c{c * G // 8}.csv'} for c in (128, 256, 512, 1024)}
    p['io']['log_dir'] = f'{OUT}/g{G}/{{shape}}_c{{conc_per8}}'
    p['backends_file']['path'] = '../../presets/tuned_engine/GLM-5.3-Flash-NVFP4/b200_pp4_prefill.backends.yaml'
    pathlib.Path(f'ax_ratio_g{G}.yaml').write_text(f'# 20261128_7_ax_pd_ratio/g{G}: AgentX k3 MegaMoE PD P:D ratio search, total {G} GPUs, shapes {shapes} (P,D replicas x4 GPUs). From {SRC}.\n' + yaml.safe_dump(p, sort_keys=False, width=200))
    print(G, list(p['compound']['shape']))
