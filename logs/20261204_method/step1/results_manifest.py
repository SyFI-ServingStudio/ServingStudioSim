"""Freeze the successful runs and exact settings, leaving large Parquet logs on disk."""
import csv,hashlib,json
from pathlib import Path
from reduce import D,write
def main():
    rows=[]
    for ok in sorted((D/'runs_verified').glob('*/*/success')):
        r=ok.parent;v=r.parent.name
        if v.startswith(('smoke','pp_probe','cp_probe','age_','ideal_probe')):continue
        p=D/'presets_verified'/f'{v}_{r.name}.yaml';s=json.loads((r/'summary.json').read_text())
        t,l=r.name.split('_',1);l,c=l.rsplit('_c',1)
        actual_preset=(r/'preset.yaml') if (r/'preset.yaml').is_file() else p
        rows.append(dict(campaign=v,trace=t,layout=l,concurrency=int(c),duration_ms=s['sim_ms'],
            sha256_executed_preset=hashlib.sha256(actual_preset.read_bytes()).hexdigest(),
            complete=s['requests_finished'],termination=s['cause'],wall_s=s['wall_s'],
            sha256_preset=hashlib.sha256(p.read_bytes()).hexdigest(),
            sha256_slo=hashlib.sha256((r/'raw/request_slo.parquet').read_bytes()).hexdigest()))
    write('run_manifest.csv',rows)
if __name__=='__main__':main()
