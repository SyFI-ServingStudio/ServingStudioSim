"""Record successful coordinates priced with the final owner EP/projection grids and latest physical anchors."""
import csv,hashlib,json
from pathlib import Path
import yaml
from calibrated_coverage import physical
from reduce import D,write
def main():
    rows=[]
    for p in sorted((D/'runs_verified').glob('*/*/success')):
        r=p.parent
        if not physical(r) or r.parent.name.startswith(('smoke','age_')):continue
        cfg=yaml.safe_load((D/'presets_verified'/f'{r.parent.name}_{r.name}.yaml').read_text())
        g=cfg['pools']['main']['groups'][0]
        chunks=(r/'chunks.csv').is_file()
        rows.append(dict(campaign=r.parent.name,run=r.name,arch=g['arch']['type'],worker_budget=g['worker']['max_batch_tokens'],
                    model_budget=g['arch']['max_batch_tokens'],records_request_chunks=chunks,completed=json.loads((r/'summary.json').read_text())['requests_finished']))
    write('corrected_owner_runs.csv',rows)
    previous=D/'wide_previous_anchors/coordinates.json'
    if previous.exists():
        have={(r['campaign'],r['run']) for r in rows}
        old=set(map(tuple,json.loads(previous.read_text())))
        missing=old-have;assert not missing,missing
        nonreplaced=[(v,n) for v,n in old if not (D/'wide_previous_anchors'/v/n).is_dir()]
        assert not nonreplaced,nonreplaced
if __name__=='__main__':main()
