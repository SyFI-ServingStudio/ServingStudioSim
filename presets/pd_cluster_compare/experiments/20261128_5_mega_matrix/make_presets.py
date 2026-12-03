"""MegaMoE-on versions of the deployment matrix behind artifact VF8jLQhYiNGaRmmHfMb4SH, for both traces.
v31: the v3.1 source presets (curve + fill concurrencies merged), unchanged but expert_exchange: mega_moe on every
arch that takes it and the log dir. agentx: the 20261128_4_agentx_matrix presets, same change."""
import pathlib, yaml
L = pathlib.Path('/raid/kanzhu/ServingStudio/wt-pd-cluster/logs')
LARGE = pathlib.Path('/raid/kanzhu/ServingStudio/old-wt/wt-pd-cluster-large/logs/20261126_19_large_scale')
AX = L / '20261128_4_agentx_matrix'
OUT = 'logs/20261128_5_mega_matrix/runs'
C10 = [128, 256, 512, 768, 896, 1024, 1152, 1280, 1536, 2048]
MEGA_ARCH = {'glm53_flash_nvfp4_dp_attn_kda_tp_fused_ep_moe_dflash2'}  # phase-switched arch rejects expert_exchange (2026-11-28): not rerun
V31 = {  # name: (source, mbt subset, conc key, conc list)
  'colo_dp_lo': (L/'20261127_04_colo_curve/colo_curve_r10.yaml', [1024, 2048], 'conc', C10),
  'colo_dp_hi': (L/'20261127_05_colo_r10/curve_dp8_hi.yaml', [4096, 8192], 'conc', C10),
  'dp4x2':      (L/'20261127_05_colo_r10/curve_dp4x2.yaml', [1024, 2048, 8192], 'conc', C10),
  'lcp':        (L/'20261127_07_cp_curve_layer/curve_layercp_res.yaml', [2048, 4096, 8192], 'conc', C10),
  'dsacp':      (L/'20261127_08_cp_curve_dsa/curve_dsacp.yaml', [8192], 'conc', C10),
  'pd':         (LARGE/'pd_curve_dram.yaml', None, 'conc_per8', C10),
}
def mega(node):
    n = 0
    if isinstance(node, dict):
        if node.get('type') in MEGA_ARCH:
            node['expert_exchange'] = 'mega_moe'; n += 1
        for v in node.values(): n += mega(v)
    elif isinstance(node, list):
        for v in node: n += mega(v)
    return n
def write(path, p, hdr):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(hdr + yaml.safe_dump(p, sort_keys=False, width=200)); print(path, 'mega archs:', hdr.count('x'))
for name, (src, mbt, ckey, conc) in V31.items():
    p = yaml.safe_load(src.read_text()); n = mega(p['pools']); assert n >= 1, name
    p['sweep'][ckey] = conc
    if mbt: p['sweep']['mbt'] = mbt
    if name == 'phase': p['compound']['budget'] = {'16384': p['compound']['budget']['16384']}
    tail = p['io']['log_dir'].rsplit('/', 1)[1]
    p['io']['log_dir'] = f'{OUT}/v31/{name}/{tail}'
    write(pathlib.Path(f'v31/v31_{name}.yaml'), p, f'# 20261128_5_mega_matrix/v31/{name}: {src} with expert_exchange mega_moe ({n} arch), {ckey} {conc}' + (f', mbt {mbt}' if mbt else '') + '. Code: pd-cluster >= 3cd296be.\n')
for f in sorted(x for x in AX.glob('*.yaml') if x.stem != 'phase'):
    p = yaml.safe_load(f.read_text()); n = mega(p['pools']); assert n >= 1, f
    p['io']['log_dir'] = p['io']['log_dir'].replace('logs/20261128_4_agentx_matrix/runs/', f'{OUT}/agentx/')
    write(pathlib.Path(f'agentx/ax_{f.name}'), p, f'# 20261128_5_mega_matrix/agentx/{f.stem}: {f} with expert_exchange mega_moe ({n} arch).\n')
