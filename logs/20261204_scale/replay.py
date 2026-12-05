"""Freeze or replay the exact run configs used for the published comparisons."""
import argparse,csv,gzip,hashlib,json,os
from pathlib import Path
from prepare import D,S,trace_file,routed
import yaml
from runpool import rolling
from summarize import write

def freeze():
    jobs={};manifest=[]
    def include(family,tr,name,role):
        run=D/family/tr/name
        key=f'{family}/{tr}/{name}'
        if key in jobs:return
        cfg=yaml.safe_load((run/'raw/run_config.yaml').read_text())
        full=(run/'raw/run_config.yaml').read_bytes()
        jobs[key]=cfg;manifest.append(dict(role=role,curve=family,trace=tr,run=name,
            target_KV_GB=cfg['pools']['main']['groups'][0]['worker'].get('attn_gpu_memory_gb'),
            input_file=Path(cfg['workload']['trace_files'][0]).name,config_sha256=hashlib.sha256(full).hexdigest()))
    for table,role in [('points.csv','primary_decode'),('before_points.csv','folded_decode')]:
        for r in csv.DictReader((D/table).open()):
            name=f"{r['layout']}_ep{r['ep']}_full_k{r['k']}_c{r['concurrency']}"
            include(r['raw_family'],r['trace'],name,role)
    for name,role in [('baseline','EP8_baseline'),('fixed_ep8','held_EP8'),('corrected_fit','length_matched')]:
        for p in sorted((D/name).glob('*/*/metrics.json')):include(name,p.parent.parent.name,p.parent.name,role)
    for table,role in [('prefill.csv','primary_prefill'),('before_prefill.csv','folded_prefill')]:
        if (D/table).exists():
            for r in csv.DictReader((D/table).open()):
                include(r['raw_family'],r['trace'],f"{r['layout']}_ep{r['ep']}_full_k0_c{r['c']}",role)
    text=json.dumps(jobs,sort_keys=True,separators=(',',':')).encode()
    (D/'replay_presets.json.gz').write_bytes(gzip.compress(text,compresslevel=9,mtime=0))
    write('run_manifest.csv',manifest)

def replay(args):
    if not os.environ.get('M4_SCALE_RAW_ROOT'):
        raise SystemExit('Set M4_SCALE_RAW_ROOT to a volume for the raw parquet files.')
    configs=json.loads(gzip.decompress((D/'replay_presets.json.gz').read_bytes()))
    tasks=[]
    for row in csv.DictReader((D/'run_manifest.csv').open()):
        if args.role and row['role'] not in args.role:continue
        family,tr,name=row['curve'],row['trace'],row['run']
        if args.run and name not in args.run:continue
        key=f'{family}/{tr}/{name}';cfg=configs[key]
        orig=Path(cfg['workload']['trace_files'][0])
        if 'prefill' in family:
            cfg['workload']['trace_files']=[str(S.parent/'step0'/orig.name)]
        else:
            stem=orig.stem;cohort='fit' if '_fit_' in stem else 'full'
            depth=int(stem.split('_k')[1].split('_')[0])
            count=int(stem.rsplit('_x',1)[1]) if '_x' in stem else 1
            cfg['workload']['trace_files']=[str(trace_file(tr,depth,count,cohort))]
        # Borrowed DSV4.1-Flash routing; the frozen configs carried uniform demand.
        for pool in cfg['pools'].values():
            for group in pool['groups']:routed(group['arch'])
        run=(D if args.in_place else D/'replay')/family/tr/name
        cfg['io']['log_dir']=str(run)
        preset=D/'replay_presets'/family/tr/(name+'.yaml')
        preset.parent.mkdir(parents=True,exist_ok=True)
        preset.write_text(yaml.safe_dump(cfg,sort_keys=False));tasks.append((run,preset))
    if not tasks:raise SystemExit('No matching run in frozen manifest.')
    if args.dry_run:print('validated',len(tasks),'presets')
    else:rolling(tasks)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--freeze',action='store_true');ap.add_argument('--dry-run',action='store_true')
    ap.add_argument('--role',action='append');ap.add_argument('--run',action='append')
    ap.add_argument('--in-place',action='store_true',help='write each run where the reducers read it (<family>/<trace>/<run>)')
    args=ap.parse_args();freeze() if args.freeze else replay(args)
