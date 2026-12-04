"""AgentX: PD with DP8 decode (KDA DP, EP8, MegaMoE), P-heavier ratios than 20261128_12 (which had 2:1 = p16d8 at most):
p20d8 (2.5:1, 28 GPUs), p24d8 (3:1, 32 GPUs). Same preset as 20261128_12_pd_dp8d/ax_g*.yaml. Loads 16..192/GPU."""
import pathlib, yaml
E = pathlib.Path('logs/20261128_14_ax_dp8d_ratio'); LP = [12, 11, 11, 11]; AX = [16, 32, 64, 96, 112, 128, 160, 192]
base = yaml.safe_load(open('logs/20261128_12_pd_dp8d/ax_g24.yaml'))
for name, pr, G in (('p20d8', 5, 28), ('p24d8', 6, 32)):
    base['compound']['shape'] = {name: {'prefill_pp': 4, 'layer_partition': LP, 'prefill_hbm_gb': 100.18, 'prefill_replicas': pr, 'decode_replicas': 1, 'ep_size': 8}}
    base['compound']['load'] = {f'c{c*8}': {'conc_per8': c * 8, 'trace': f'trace/pd_cluster/agentx_full_c{c*G}.csv'} for c in AX}
    base['io']['log_dir'] = f'{E}/runs/{{shape}}_c{{conc_per8}}'
    (E / f'ax_{name}.yaml').write_text(f'# 20261128_14_ax_dp8d_ratio/ax_{name}: see make_presets.py.\n' + yaml.safe_dump(base, sort_keys=False, width=200))
need = sorted({c * G for G in (28, 32) for c in AX if not pathlib.Path(f'trace/pd_cluster/agentx_full_c{c*G}.csv').exists()})
print(' '.join(map(str, need)))
