"""AgentX (k3) versions of the v3.1 deployment-matrix presets behind artifact VF8jLQhYiNGaRmmHfMb4SH v56.
Only the workload, the KDA kept-state count, the concurrency axis (now a `load` compound carrying the per-concurrency
AgentX trace), the mbt subset and the log dir change. PD is split per shape (the trace follows the total concurrency)."""
import pathlib, yaml
L = pathlib.Path('/raid/kanzhu/ServingStudio/wt-pd-cluster/logs')
LARGE = pathlib.Path('/raid/kanzhu/ServingStudio/old-wt/wt-pd-cluster-large/logs/20261126_19_large_scale')
OUT = 'logs/20261128_4_agentx_matrix/runs'
CONC = [128, 256, 512, 1024]
SRC = {
  'colo_dp_lo': (L/'20261127_04_colo_curve/colo_curve_r10.yaml', 'colo_dp1024/2048', [1024, 2048]),
  'colo_dp_hi': (L/'20261127_05_colo_r10/curve_dp8_hi.yaml', 'colo_dp4096/8192', [4096, 8192]),
  'dp4x2':      (L/'20261127_05_colo_r10/curve_dp4x2.yaml', 'dp4x2_1024/2048/8192', [1024, 2048, 8192]),
  'lcp':        (L/'20261127_07_cp_curve_layer/curve_layercp_res.yaml', 'lcp_2048/4096/8192', [2048, 4096, 8192]),
  'dsacp':      (L/'20261127_08_cp_curve_dsa/curve_dsacp.yaml', 'dsacp_8192', [8192]),
  'phase':      (L/'20261126_21_unified_conc/phase_v31.yaml', 'phase', None),
}
PD_SHAPES = {'g8_pp4x1_ep4x1': ('pd44', 8), 'g32_pp4x4_ep4x4': ('pd1616', 32), 'g36_pp4x4_ep4x5': ('pd1620', 36)}
trace = lambda c: f'trace/pd_cluster/agentx_full_c{c}.csv'
def k3(node):
    if isinstance(node, dict):
        for k, v in node.items():
            if k == 'recurrent_state_checkpoints': node[k] = 3
            else: k3(v)
    elif isinstance(node, list):
        for v in node: k3(v)
def common(p):
    w = p['workload']
    w['trace_files'] = ['${trace}']
    w['input_file_tags'] = ['dependency'] + [t for t in w['input_file_tags'] if t != 'dependency']
    w['duration_ms'] = 3600000.0
    k3(p['pools'])
def write(name, p, src, opts, note):
    hdr = (f'# 20261128_4_agentx_matrix/{name}: AgentX full (k3) version of {src} (artifact opts {opts}).\n'
           f'# Changes: trace agentx_full_c<conc>.csv + dependency tag, 3600 s, recurrent_state_checkpoints 3, {note}.\n'
           f'# Code: pd-cluster >= 3cd296be (colo prompt-end state + PD write-back tier lineage).\n')
    pathlib.Path(f'{name}.yaml').write_text(hdr + yaml.safe_dump(p, sort_keys=False, width=200))
    print(name)
for name, (src, opts, mbt) in SRC.items():
    p = yaml.safe_load(src.read_text()); common(p)
    p['sweep'].pop('conc')
    if mbt: p['sweep']['mbt'] = mbt
    p.setdefault('compound', {})['load'] = {f'c{c}': {'conc': c, 'trace': trace(c)} for c in CONC}
    tail = p['io']['log_dir'].rsplit('/', 1)[1]
    p['io']['log_dir'] = f'{OUT}/{name}/{tail}'
    write(name, p, src, opts, f'conc {CONC}' + (f', mbt {mbt}' if mbt else ''))
src = LARGE/'pd_curve_dram.yaml'
for shape, (name, gpus) in PD_SHAPES.items():
    p = yaml.safe_load(src.read_text()); common(p)
    p['compound']['shape'] = {shape: p['compound']['shape'][shape]}
    p['sweep'].pop('conc_per8')
    if not p['sweep']: p.pop('sweep')
    p['compound']['load'] = {f'c{c}': {'conc_per8': c, 'trace': trace(c * gpus // 8)} for c in CONC}
    p['io']['log_dir'] = f'{OUT}/{name}/{{shape}}_c{{conc_per8}}'
    write(name, p, src, name, f'conc_per8 {CONC} (total x{gpus}/8)')
