import json,subprocess,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from wave import D,runtime_for,_build_subprocess_env
l,b=sys.argv[1],int(sys.argv[2])
r=runtime_for(l);p=D/'budget_preflight'/f'{l}_{b}'/f'predict{b}.json'
env=_build_subprocess_env();out=D/'budget_profiles'/f'native_{l}_{b}.json'
env.update(PYTHONPATH=str(r)+':'+env['PYTHONPATH'],VIBESIM_COLLECT_EXPORT=str(out),SERVINGSTUDIO_NO_GPU='1',OPENBLAS_NUM_THREADS='1')
with out.with_suffix('.log').open('w') as f:subprocess.run([r/'target/release/simulator','timing-predict',p],cwd=r,env=env,stdout=f,stderr=f)
if out.is_file():
 data=json.loads(out.read_text());print([(x['kernel_kind'],len(x['specs'])) for x in data['units']])
