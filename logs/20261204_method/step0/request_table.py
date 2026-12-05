"""Materialize one row per source request with a single copy of each AgentX tree."""
from pathlib import Path
import csv,subprocess
d=Path(__file__).resolve().parent
with (d/'requests.csv.zst').open('wb') as out:
    proc=subprocess.Popen(['zstd','-T2','-3','-c'],stdin=subprocess.PIPE,stdout=out,text=True)
    w=csv.writer(proc.stdin)
    w.writerow('trace request_id session_id round input_tokens own_prefix_tokens prefix_from cross_prefix_tokens cached_candidate_tokens new_tokens output_tokens tool_wait_after_ms spawned_by spawn_wait_ms depends_on'.split())
    for t in ('agentx','v31'):
        with (d/f'{t}.csv').open() as f:
            for r in csv.DictReader(f):
                if t=='agentx' and int(r['session_id'].split('_',1)[0])>=393:break
                own=int(r['prefix_len']);full=own+int(r['input_len']);cross=int(r.get('prefix_from_len') or 0)
                cache=max(own,cross)
                w.writerow([t,r['request_id'],r['session_id'],r['round_idx'],full,own,r.get('prefix_from',''),cross,cache,full-cache,r['output_len'],r['tool_wait_after_ms'],r.get('spawned_by',''),r.get('spawn_wait_ms',''),r.get('depends_on','')])
    proc.stdin.close()
    assert proc.wait()==0
