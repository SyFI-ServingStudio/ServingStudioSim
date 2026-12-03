"""Validation: one AgentX trace (agentx_turn0.csv, every tree from turn 0) vs the dedicated per-concurrency traces
(agentx_long_c*) of logs/20261128_17_rerun (rows in artifacts/glm53_deploy_compare/results_r17.jsonl). Same presets,
same code family; only the trace changes. Points: colocated DP8 mbt2048 at 32/64/128/192 per GPU, PD EP4-D 24P+16D at
64/96/128, PD DP8-D 28P+16D at 64/96."""
import pathlib, yaml
L = pathlib.Path('logs'); E = L / '20261202_26_agentx_single_trace'; T = 'trace/pd_cluster/agentx_turn0.csv'
def y(p): return yaml.safe_load(open(L / '20261128_17_rerun' / p))
def io(p, log): p['io']['log_dir'] = log
c = y('colo_colo_dp_lo_agentx.yaml'); c['sweep']['mbt'] = [2048]
c['compound']['load'] = {f'c{k*8}': {'conc': k * 8, 'trace': T} for k in (32, 64, 128, 192)}
io(c, f'{E}/runs/colo/c{{conc}}_mbt{{mbt}}'); (E / 'colo.yaml').write_text(yaml.safe_dump(c, sort_keys=False, width=200))
for name, src, shape, loads in (('ep4', 'pd_ep4_ax_g40.yaml', 'p24d16', (64, 96, 128)), ('dp8', 'pd_dp8_ax_g44.yaml', 'p28d16', (64, 96))):
    p = y(src); p['compound']['shape'] = {shape: p['compound']['shape'][shape]}
    p['compound']['load'] = {f'c{k*8}': {'conc_per8': k * 8, 'trace': T} for k in loads}
    io(p, f'{E}/runs/{name}/{{shape}}_c{{conc_per8}}'); (E / f'pd_{name}.yaml').write_text(yaml.safe_dump(p, sort_keys=False, width=200))
print('ok')
