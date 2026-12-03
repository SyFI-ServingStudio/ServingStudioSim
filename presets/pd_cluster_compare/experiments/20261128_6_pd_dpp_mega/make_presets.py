"""PD g8 with a DP4/EP4 prefill node (old-wt/wt-pd-cluster-large logs/20261127_04_pd_dp_prefill/dp4.yaml) and MegaMoE
(expert_exchange mega_moe) on both pools, for v3.1 and AgentX (k3). Only these change: expert_exchange, the conc axis,
prefill mbt {8192, 16384}, the log dir; AgentX also swaps the workload (as 20261128_4_agentx_matrix) and k3."""
import pathlib, yaml
SRC = pathlib.Path('/raid/kanzhu/ServingStudio/old-wt/wt-pd-cluster-large/logs/20261127_04_pd_dp_prefill/dp4.yaml')
OUT = 'logs/20261128_6_pd_dpp_mega/runs'
def base():
    p = yaml.safe_load(SRC.read_text())
    for pool in p['pools'].values():
        for g in pool['groups']: g['arch']['expert_exchange'] = 'mega_moe'
    p['sweep']['prefill_mbt'] = [8192, 16384]
    return p
v = base()
v['sweep']['conc_per8'] = [128, 256, 512, 768, 896, 1024, 1152, 1280, 1536, 2048]
v['io']['log_dir'] = f'{OUT}/v31/mbt{{prefill_mbt}}_c{{conc_per8}}'
a = base()
w = a['workload']; w['trace_files'] = ['${trace}']; w['input_file_tags'] = ['dependency', 'speculative']; w['duration_ms'] = 3600000.0
a['pools']['prefill']['groups'][0]['worker']['recurrent_state_checkpoints'] = 3
a['sweep'].pop('conc_per8')
a['compound'] = {'load': {f'c{c}': {'conc_per8': c, 'trace': f'trace/pd_cluster/agentx_full_c{c}.csv'} for c in (128, 256, 512, 1024)}}
a['io']['log_dir'] = f'{OUT}/agentx/mbt{{prefill_mbt}}_c{{conc_per8}}'
hdr = '# 20261128_6_pd_dpp_mega/{n}: {s} with MegaMoE on P and D. {x} Code: pd-cluster >= 3cd296be.\n'
pathlib.Path('v31_dpp.yaml').write_text(hdr.format(n='v31_dpp', s=SRC, x='v3.1 r10 trace, conc_per8 128..2048.') + yaml.safe_dump(v, sort_keys=False, width=200))
pathlib.Path('ax_dpp.yaml').write_text(hdr.format(n='ax_dpp', s=SRC, x='AgentX full traces, 1 h, k3 on P, conc_per8 128..1024.') + yaml.safe_dump(a, sort_keys=False, width=200))
