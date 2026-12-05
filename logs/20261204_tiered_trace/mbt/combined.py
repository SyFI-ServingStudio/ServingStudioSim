"""Select the best measured settings across capacity and scheduling studies."""
import csv
from collections import defaultdict
from pathlib import Path
from schedule import BASE,STUDY,choose
from publish_tables import front,passing,read_rows
from metrics import writecsv

def load():
    rows=read_rows()
    by_run={r['run_dir']:{**r,'mbt':8192,'srpt':0,'row_all_gather_backend':'mnnvl_lamport' if r['layout']=='tp8' else '', 'study':'capacity'} for r in rows}
    for file,study in [('metrics.csv','budget'),('dp8_capacity_metrics.csv','dp8_capacity'),('tp8_backend_control.csv','tp8_control')]:
        for raw in csv.DictReader((BASE/file).open()):
            if raw['run_dir'] in by_run: continue
            row={k:(v if k in ('trace','layout','run_dir','stop_reason','row_all_gather_backend') else float(v)) for k,v in raw.items()}
            for k in ('concurrency','dram_GB_gpu','ssd_TB_node','requests_over_pool_capacity','mbt','srpt'):row[k]=int(row[k])
            backend=row.get('row_all_gather_backend','vllm_pynccl' if row['layout']=='tp8' else '')
            by_run[row['run_dir']]={**row,'row_all_gather_backend':backend,'study':study}
    return list(by_run.values())

def report():
    rows=load();columns=list(rows[0]); extras=set(k for r in rows for k in r)-set(columns)
    assert not extras,extras
    writecsv(STUDY/'all_points.csv',rows)
    grouped=defaultdict(list)
    for r in rows:grouped[(r['trace'],r['concurrency'])].append(r)
    best=[];frontier=[]
    for (t,c),g in sorted(grouped.items()):
        selected=choose(g); best.append({'eligible':passing(selected),**selected})
        for latency in ('ttft_p50_ms','ttft_p90_ms'):
            for r in front([r for r in g if passing(r)],latency):frontier.append({'scope':'load','latency_metric':latency,**r})
    for t in ['agentx','v31']:
        for latency in ('ttft_p50_ms','ttft_p90_ms'):
            for r in front([r for r in rows if r['trace']==t and passing(r)],latency):frontier.append({'scope':'trace','latency_metric':latency,**r})
    writecsv(STUDY/'best_all.csv',best)
    writecsv(STUDY/'frontier_all.csv',frontier)
    return rows
if __name__=='__main__':report()
