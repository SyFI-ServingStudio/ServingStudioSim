"""Verify byte-equivalent decoded event columns and steady statistics under terminal-memory release."""
import json,hashlib,time
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from prepare import D,make
from runpool import run_one
from reduce import reduce_one
from summarize import write

def hash_events(run):
    out={}
    for fn in ['request_slo.parquet','request_state.parquet','cost_log/worker_main_0.parquet']:
        # Hash serialized Arrow batches, including all per-token timestamps.
        path=run/'raw'/fn
        h=hashlib.sha256()
        for b in pq.ParquetFile(path).iter_batches(batch_size=32):
            h.update(b.serialize().to_pybytes())
        out[fn]=h.hexdigest()
    return out

def main():
    rows=[]
    for ep,c in [(16,192),(32,1024),(64,1536)]:
        before,after=[],[]
        for family in ['corrected_mem_keep','corrected_mem_release']:
            if ep>16 and family.endswith('keep'):
                run=D/'corrected'/'agentx'/f'owner_g8_ep{ep}_full_k8_c{c}'
                assert (run/'success').exists(),run
            else:
                run,preset=make('agentx','owner_g8',ep,8,c,family)
                if ep>16:
                    reference=D/'corrected'/'agentx'/run.name/'raw/run_config.yaml'
                    cfg=yaml.safe_load(reference.read_text());cfg['io']['log_dir']=str(run)
                    preset.write_text(yaml.safe_dump(cfg,sort_keys=False))
                while not (run/'success').exists():
                    run_one((run,preset))
                    if (run/'success').exists():break
                    assert (run/'resource_retry').exists(),run
                    time.sleep(10)
            reduce_one(run)
            r=json.loads((run/'metrics.json').read_text())
            mp=run/'host_memory.json'
            memory=json.loads(mp.read_text())['peak_rss_GiB'] if mp.exists() else None
            target=(before if family.endswith('keep') else after)
            target.extend([r,hash_events(run),memory])
        assert before[0]==after[0] and before[1]==after[1]
        rows.append(dict(ep=ep,concurrency=c,results_equal=True,events_sha256=after[1]['request_slo.parquet'],
                         state_sha256=after[1]['request_state.parquet'],cost_log_sha256=after[1]['cost_log/worker_main_0.parquet'],
                         retained_rss_GiB=before[2],released_rss_GiB=after[2]))
        write('memory_check.csv',rows)
        # Once the first whole three hours match, use this host-only switch.
        (D/'compact.valid').write_text('Full three-hour event, cost and metric comparison passed.\n')
if __name__=='__main__':main()
