"""Atomically promote merged physical endpoints, then replace earlier coordinates after successful replay."""
import csv,fcntl,hashlib,json,os,shutil,subprocess,time
from pathlib import Path
import yaml
from wave import D,rolling
from calibrated_coverage import physical
from budget_profiles.import_rows import install
from wide_pricing import main as price
from reduce import write

def prepare():
    dst=D/'wide_previous_anchors';dst.mkdir(exist_ok=True)
    receipt=dst/'coordinates.json'
    if receipt.exists():return json.loads(receipt.read_text())
    install('measured_pp16','runtime_wide')
    install('measured_extra','runtime_wide')
    price(D/'wide_reference/new_analytic_db','wide_pricing_new.csv')
    shutil.copy2(D/'wide_pricing.csv',dst/'pricing.csv')
    # Atomically publish new DB through a path switch. A previous reader
    # already in flight sees coherent prices from its in-memory kernel caches.
    tmp=D/'wide_reference/new_analytic_db'
    (D/'wide_reference/analytic_db').rename(dst/'original_db')
    tmp.rename(D/'wide_reference/analytic_db')
    (D/'wide_pricing_new.csv').replace(D/'wide_pricing.csv')
    selected=[]
    for run in (D/'runs_verified').glob('*/*_c*'):
        if not physical(run) or not (run/'stdout.log').exists():continue
        if run.parent.name.startswith(('age_','smoke')):continue
        selected.append([run.parent.name,run.name])
    receipt.write_text(json.dumps(sorted(selected)))
    return selected

def rerun(selected):
    stage=D/'wide_new_anchors';q=[];cache=[]
    for v,name in selected:
        src=D/'runs_verified'/v/name
        arch=D/'wide_previous_anchors'/v/name
        if (arch/'success').exists():continue
        # Use existing immutable presets. The worker dispatches on v and name.
        cfg=yaml.safe_load((D/'presets_verified'/f'{v}_{name}.yaml').read_text())
        out=stage/v/name;out.mkdir(parents=True,exist_ok=True);cfg['io']['log_dir']=str(out)
        p=out/'preset.yaml';p.write_text(yaml.safe_dump(cfg,sort_keys=False));q.append((out,p));cache.append((src,out,arch))
    # Commit one successful result as soon as it finishes, preserving its predecessor.
    from concurrent.futures import ThreadPoolExecutor
    from wave import priority,run_one
    import concurrent.futures
    def run(entry):
        task,(src,out,arch)=entry
        run_one(task)
        assert (out/'success').exists(),out
        with (src/'coordinate.lock').open('a') as f:
            fcntl.flock(f,fcntl.LOCK_EX)
            arch.parent.mkdir(parents=True,exist_ok=True)
            if arch.exists():return
            src.rename(arch);out.rename(src)
    work=sorted(zip(q,cache),key=lambda x:priority(x[0]),reverse=True)
    print('Replays on refreshed measured endpoints',len(work),flush=True)
    with ThreadPoolExecutor(20) as ex:
        live=set()
        for entry in work:
            if len(live)==20:
                done,live=concurrent.futures.wait(live,return_when=concurrent.futures.FIRST_COMPLETED)
                for f in done:f.result()
            while int(subprocess.check_output(['free','-g'],text=True).splitlines()[1].split()[3])<=210:time.sleep(2)
            live.add(ex.submit(run,entry))
        for f in live:f.result()
if __name__=='__main__':rerun(prepare())
