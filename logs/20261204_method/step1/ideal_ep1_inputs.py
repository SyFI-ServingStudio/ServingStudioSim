"""Read complete cold-B200 EP1 timing samples supplied by the ideal64 owner."""
import csv,json,statistics
from collections import defaultdict
from pathlib import Path
from reduce import D,write
def external():
    p=D/'ideal_ep1_anchors.csv'
    if not p.exists():return {}
    return {int(r['rows']):float(r['median_ms']) for r in csv.DictReader(p.open())}
def collect():
    src=D.parent/'ideal64';groups=defaultdict(dict)
    for f in sorted(src.glob('*moe*measurement*.csv')):
        for r in csv.DictReader(f.open()):
            if not {'rows','repetition','ms','correctness_diff'}<=r.keys():continue
            try:m,i,ms=int(r['rows']),int(r['repetition']),float(r['ms']);diff=float(r['correctness_diff'])
            except (ValueError,TypeError):continue
            assert ms>0 and diff>=0 and int(r['min_expert_rows'])>0,(f,r)
            groups[(m,f.name)][i]=(ms,diff,r.get('min_expert_rows'),r.get('max_expert_rows'))
    out=[]
    for (m,source),rows in sorted(groups.items()):
        if set(rows)!=set(range(10)):continue
        values=[v[0] for v in rows.values()]
        out.append(dict(rows=m,median_ms=statistics.median(values),min_ms=min(values),max_ms=max(values),repetitions=len(rows),
                    correctness_diff=max(v[1] for v in rows.values()),min_expert_rows=rows[0][2],max_expert_rows=rows[0][3],
                    source='ideal64/'+source,route='EP1 uniform random top-4, all 384 experts resident'))
    official=src/'ep1_moe_large.csv'
    byrow={int(r['rows']):r for r in out}
    if official.exists():
        for r in csv.DictReader(official.open()):
            m=int(r['num_tokens']);assert int(r['ep_size'])==1 and int(r['num_experts'])==384 and 'B200' in r['gpu'] and int(r['repetitions'])>=7
            counts=json.loads(r['per_slot_rows']);assert len(counts)==384 and sum(counts)==4*m
            byrow[m]=dict(rows=m,median_ms=float(r['time_ms']),min_ms=r['min_ms'],max_ms=r['max_ms'],repetitions=r['repetitions'],
                correctness_diff=r['max_reference_diff'],min_expert_rows=min(counts),max_expert_rows=max(counts),source='ideal64/'+official.name,
                route='EP1 uniform random top-4, all 384 experts resident',source_commit=r['source_commit'],runner_sha256=r['runner_sha256'])
    out=[byrow[m] for m in sorted(byrow)]
    if out:write('ideal_ep1_anchors.csv',out)
    return out
if __name__=='__main__':print([(r['rows'],r['median_ms']) for r in collect()])
