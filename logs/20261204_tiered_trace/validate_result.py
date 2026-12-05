"""Validate all published coordinates and standalone chart data after reporting."""
from collections import Counter, defaultdict
import csv
import json

from publish_tables import STUDY, TRACES, LAYOUTS, DRAM, SSD, COARSE

def read(name):
    with (STUDY/name).open() as f:
        return list(csv.DictReader(f))

rows=read('metrics.csv')
cells=read('cells.csv')
assert len(cells)==384
ids=['trace','layout','concurrency','dram_GB_gpu','ssd_TB_node']
key=lambda r:tuple(r[k] for k in ids)
main={key(r) for r in rows if r['layout'] in LAYOUTS}
assert main=={key(r) for r in cells if r['status']=='simulated'}
assert len(main)+6==len(rows)
assert len({key(r) for r in cells})==384
assert all(r['prune_reason'] and not r['output_tps'] for r in cells if r['status']=='pruned')
assert sum(r['pass']=='coarse' and r['status']=='simulated' for r in cells)==144
assert len(read('best.csv'))==8
hist=defaultdict(int)
for r in read('decode_batch.csv'):
    hist[key(r)]+=int(r['iterations'])
assert all(hist[key(r)]==int(float(r['decode_iters'])) for r in rows)
for name in ['metrics.csv','cells.csv','frontier.csv','best.csv','round1_equal_load.csv','frontier.html','decode_batch.csv']:
    assert (STUDY/name).stat().st_size>100
html=(STUDY/'frontier.html').read_text()
chart_rows=json.JSONDecoder().raw_decode(html.rsplit('const rows=',1)[1])[0]
assert {(r[0],r[1],str(r[2]),str(r[3]),str(r[4])) for r in chart_rows}==main
for r in rows:
    assert 0 <= float(r['hbm_in_use_pct']) <= float(r['hbm_used_pct']) <= 100.001
print('Verified 384 unique coordinates, 144 simulated coarse cells, eight summaries, and every decode-batch histogram.')
