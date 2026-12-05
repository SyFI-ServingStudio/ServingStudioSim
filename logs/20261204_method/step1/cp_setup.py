"""Apply only the CP lane's changes since the common Git ancestor."""
from pathlib import Path
import sys,subprocess,tempfile,shutil,os
from bootstrap import D,T,BASE,bootstrap,git
def provision(commit,previous=None):
    r=D/'runtime_cp'
    if not (r/'Cargo.toml').exists():bootstrap(r,None)
    common=previous or git('merge-base',BASE,commit).decode().strip()
    paths=git('diff','--name-only',common,commit,'--','simulator/src','profiling/runners','profiling/kernels','profiling/profile_db').decode().splitlines()
    with tempfile.TemporaryDirectory(dir=D) as tmp:
        tmp=Path(tmp);incoming=tmp/'incoming';incoming.mkdir()
        for f in paths:
            if f.endswith('.md'):continue
            contents=git('show',f'{commit}:{f}');p=r/f
            if f.startswith('profiling/profile_db/'):
                (incoming/p.name).write_bytes(contents);continue
            if p.exists() and p.read_bytes()!=contents:
                old=git('show',f'{common}:{f}')
                if p.read_bytes()!=old:
                    a,b,c=[tmp/(k+'.rs') for k in ('ours','base','theirs')]
                    a.write_bytes(p.read_bytes());b.write_bytes(old);c.write_bytes(contents)
                    contents=subprocess.check_output(['git','merge-file','-p',a,b,c])
            p.parent.mkdir(exist_ok=True,parents=True);p.write_bytes(contents)
        if any(incoming.iterdir()):
            sys.path.insert(0,str(r));from profiling.db.merge import merge_profile_databases
            db=r/'profiling/profile_db'
            result=merge_profile_databases(db,incoming,tmp/'merged',report_path=D/f'cp-db-{commit[:8]}.json')
            if not (tmp/'merged').is_dir():raise ValueError(f'CP merge conflict in {commit}')
            db.rename(tmp/'previous');(tmp/'merged').rename(db)
if __name__=='__main__':provision(*sys.argv[1:])
