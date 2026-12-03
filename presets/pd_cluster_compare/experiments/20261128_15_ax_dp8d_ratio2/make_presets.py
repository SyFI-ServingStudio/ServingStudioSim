"""AgentX: PD with DP8 decode (KDA DP, EP8, MegaMoE), P-heavier ratios than 20261128_12 (which had 2:1 = p16d8 at most):
p28d16 (1.75:1, 44 GPUs), p32d16 (2:1 with two DP8 D instances, 48 GPUs; vs single-instance p16d8), p20d16 (1.25:1, 36 GPUs). Same preset as 20261128_12_pd_dp8d/ax_g*.yaml. Loads 16..192/GPU."""
import pathlib, yaml
E = pathlib.Path('logs/20261128_15_ax_dp8d_ratio2'); LP = [12, 11, 11, 11]; AX = [16, 32, 64, 96, 112, 128, 160, 192]
base = yaml.safe_load(open('logs/20261128_12_pd_dp8d/ax_g24.yaml'))
for name, pr, dr, G in (('p28d16', 7, 2, 44), ('p32d16', 8, 2, 48), ('p20d16', 5, 2, 36)):
    base['compound']['shape'] = {name: {'prefill_pp': 4, 'layer_partition': LP, 'prefill_hbm_gb': 100.18, 'prefill_replicas': pr, 'decode_replicas': dr, 'ep_size': 8}}
    base['compound']['load'] = {f'c{c*8}': {'conc_per8': c * 8, 'trace': f'trace/pd_cluster/agentx_full_c{c*G}.csv'} for c in AX}
    base['io']['log_dir'] = f'{E}/runs/{{shape}}_c{{conc_per8}}'
    (E / f'ax_{name}.yaml').write_text(f'# 20261128_15_ax_dp8d_ratio2/ax_{name}: see make_presets.py.\n' + yaml.safe_dump(base, sort_keys=False, width=200))
need = sorted({c * G for G in (44, 48, 36) for c in AX if not pathlib.Path(f'trace/pd_cluster/agentx_full_c{c*G}.csv').exists()})
print(' '.join(map(str, need)))
