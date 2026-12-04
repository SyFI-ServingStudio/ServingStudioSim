"""Extra AgentX loads (96/112/160/192 per GPU) for every AgentX deployment of artifact VF8jLQhYiNGaRmmHfMb4SH, MegaMoE on and
off, so the load axis has points between 64 and 128 and past 128. Presets are the ones that produced the existing rows; only the
load compound, the log dir and (DP-P mbt16384) rank_token_budget change. Code: pd-cluster 30b3070c."""
import pathlib, yaml, re
L = pathlib.Path('logs'); E = pathlib.Path('logs/20261128_11_ax_load_fill')
PER8 = [96, 112, 160, 192]
def load8(): return {f'c{c*8}': {'conc': c*8, 'trace': f'trace/pd_cluster/agentx_full_c{c*8}.csv'} for c in PER8}
def loadpd(G): return {f'c{c*8}': {'conc_per8': c*8, 'trace': f'trace/pd_cluster/agentx_full_c{c*G}.csv'} for c in PER8}
def gpus_of(p):
    sh = list(p['compound']['shape'].values())[0]
    return sh['prefill_replicas'] * sh['prefill_pp'] + sh['decode_replicas'] * sh['ep_size']
def out(name, p, src):
    hdr = f'# 20261128_11_ax_load_fill/{name}: {src} with loads {PER8} per GPU (AgentX). Code: pd-cluster 30b3070c.\n'
    if 'backends_file' in p: p['backends_file']['path'] = '../../presets/tuned_engine/GLM-5.3-Flash-NVFP4/b200_pp4_prefill.backends.yaml'
    (E / f'{name}.yaml').write_text(hdr + yaml.safe_dump(p, sort_keys=False, width=200))
jobs = []
for tag, d in (('mega', L/'20261128_5_mega_matrix/agentx'), ('off', L/'20261128_4_agentx_matrix')):
    for f in sorted(d.glob('*.yaml')):
        stem = f.stem.replace('ax_', '')
        p = yaml.safe_load(f.read_text())
        if 'shape' in p.get('compound', {}):
            p['compound']['load'] = loadpd(gpus_of(p))
        else:
            p['compound']['load'] = load8()
        p['io']['log_dir'] = re.sub(r'logs/[^/]+/runs/(agentx/)?', f'{E}/runs/{tag}/', p['io']['log_dir'])
        out(f'{tag}_{stem}', p, f)
# PD ratio shapes (minus 16:16 / 16:20, which pd1616 / pd1620 above cover)
for G in (32, 36, 40):
    for tag in ('mega', 'off'):
        f = L / f'20261128_10_ax_ratio_megaoff/ax_ratio_g{G}_{tag}.yaml'
        p = yaml.safe_load(f.read_text())
        for k in ('p16d16', 'p16d20'): p['compound']['shape'].pop(k, None)
        p['compound']['load'] = loadpd(G)
        p['io']['log_dir'] = f'{E}/runs/{tag}/ratio_g{G}/{{shape}}_c{{conc_per8}}'
        out(f'{tag}_ratio_g{G}', p, f)
# DP-P (both mbt), budget = mbt
for tag, n in (('mega', 'ax_dpp'), ('off', 'ax_dpp_off')):
    f = L / f'20261128_6_pd_dpp_mega/{n}.yaml'
    p = yaml.safe_load(f.read_text())
    p['pools']['prefill']['groups'][0]['arch']['rank_token_budget'] = '${prefill_mbt}'
    p['compound']['load'] = loadpd(8)
    p['io']['log_dir'] = f'{E}/runs/{tag}/dpp/mbt{{prefill_mbt}}_c{{conc_per8}}'
    out(f'{tag}_dpp', p, f)
print(sorted(x.name for x in E.glob('*.yaml')))
