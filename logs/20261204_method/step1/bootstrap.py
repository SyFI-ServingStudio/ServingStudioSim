"""Rebuild a frozen, isolated CPU study checkout. Existing working files are protected."""
import argparse,subprocess,tempfile,shutil
from pathlib import Path
D=Path(__file__).resolve().parent;T=D.parents[2]
BASE='bf99a0d6';FRONT='ebe41ac6f960b7a4e20873a881bce0a6ce2b716f'
def git(*args,repo=T):return subprocess.check_output(['git','-C',repo,*args])
def archive(repo,commit,dst):
    dst.mkdir(exist_ok=True,parents=True)
    with subprocess.Popen(['git','-C',repo,'archive',commit],stdout=subprocess.PIPE) as p:
        subprocess.run(['tar','-x','-C',dst],stdin=p.stdout,check=True)
        assert p.wait()==0
def bootstrap(runtime,upstream):
    if (runtime/'Cargo.toml').exists():raise SystemExit(f'Already exists: {runtime}')
    archive(T,BASE,runtime)
    front=Path('alignment/load_generator/req-frontend')
    archive(T.parent/'wt-minimax-m4'/front,FRONT,runtime/front)
    with (D/'runtime.patch').open('rb') as patch:
        subprocess.run(['patch','--batch','-p1'],cwd=runtime,stdin=patch,check=True)
    if upstream:
        for f in git('diff','--name-only',BASE,upstream).decode().splitlines():
            if not f.startswith(('simulator/src/','presets/minimax_m4/','profiling/profile_db/','profiling/runners/')):continue
            path=runtime/f;after=git('show',f'{upstream}:{f}')
            if f=='simulator/src/deployment/unified.rs':
                if upstream.startswith('fff9587d') or b'IterArchSel::MinimaxM4Pp' in after:
                    data=path.read_bytes();anchor=b'            sel @ (IterArchSel::MinimaxM4CpPrefillEpMoe'
                    assert data.count(anchor)==1
                    after=data.replace(anchor,b'            IterArchSel::MinimaxM4Pp { .. } => bail!("use the PP stage pool"),\n'+anchor)
                else:raise ValueError('Inspect overlapping unified deployment changes')
            elif path.exists():
                before=git('show',f'{BASE}:{f}')
                if path.read_bytes()!=before:raise ValueError(f'Overlapping study adapter: {f}')
            path.parent.mkdir(exist_ok=True,parents=True);path.write_bytes(after)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('target');parser.add_argument('--upstream')
    a=parser.parse_args();bootstrap(D/a.target,a.upstream)
