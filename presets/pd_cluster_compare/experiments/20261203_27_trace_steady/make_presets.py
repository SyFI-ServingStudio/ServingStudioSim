"""Steady-state check of AgentX trace choice (2026-12-03). Same 9 points as 20261202_26 (colocated DP8 mbt2048 at
32/64/128/192 per GPU; PD EP4-D 24P+16D at 64/96/128; PD DP8-D 28P+16D at 64/96), 6 h simulated, two traces:
  dedicated: agentx_x16_c{N}.csv (per-concurrency, snapshot lanes, 16x recycles -- no exhaustion)
  single:    agentx_turn0_150k.csv (one trace, every tree from turn 0, 150k trees)
Compare 15-min throughput series and windows 60-180 / 180-360 min."""
import pathlib, yaml
L = pathlib.Path('logs'); E = L / '20261203_27_trace_steady'; DUR = 21600000.0
def y(p): return yaml.safe_load(open(L / '20261128_17_rerun' / p))
pts = [('colo', 'colo_colo_dp_lo_agentx.yaml', None, 8, (32, 64, 128, 192)),
       ('ep4', 'pd_ep4_ax_g40.yaml', 'p24d16', 40, (64, 96, 128)),
       ('dp8', 'pd_dp8_ax_g44.yaml', 'p28d16', 44, (64, 96))]
for kind in ('dedicated', 'single'):
    for name, src, shape, G, loads in pts:
        p = y(src); p['workload']['duration_ms'] = DUR
        tr = lambda k: f'trace/pd_cluster/agentx_x16_c{k*G}.csv' if kind == 'dedicated' else 'trace/pd_cluster/agentx_turn0_150k.csv'
        if shape is None:
            p['sweep']['mbt'] = [2048]
            p['compound']['load'] = {f'c{k*8}': {'conc': k * 8, 'trace': tr(k)} for k in loads}
            p['io']['log_dir'] = f'{E}/runs/{kind}/colo/c{{conc}}_mbt{{mbt}}'
        else:
            p['compound']['shape'] = {shape: p['compound']['shape'][shape]}
            p['compound']['load'] = {f'c{k*8}': {'conc_per8': k * 8, 'trace': tr(k)} for k in loads}
            p['io']['log_dir'] = f'{E}/runs/{kind}/{name}/{{shape}}_c{{conc_per8}}'
        (E / f'{kind}_{name}.yaml').write_text(f'# see make_presets.py\n' + yaml.safe_dump(p, sort_keys=False, width=200))
print('ok')
