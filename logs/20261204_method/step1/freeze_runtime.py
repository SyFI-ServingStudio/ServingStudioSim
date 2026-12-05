"""Freeze the private simulation adapter against a named repository base."""
from pathlib import Path
import difflib,subprocess,json,hashlib
D=Path(__file__).resolve().parent
R=D/'runtime'
T=D.parents[2]
base='bf99a0d6'
def git(*args,**kwargs):
    return subprocess.check_output(['git','-C',T,*args],**kwargs)
paths={line.split('\t',1)[1]:line.split()[2] for line in git('ls-tree','-r',base,'simulator/src','profiling/profile_db',text=True).splitlines()}
def digest(content,typ='blob'):
    return hashlib.sha1(f'{typ} {len(content)}\0'.encode()+content).hexdigest()
patch=[]
for p in sorted((R/'simulator/src').rglob('*.rs')):
    name=p.relative_to(R).as_posix();data=p.read_bytes()
    if paths.get(name)==digest(data):continue
    if name not in paths and name not in ('simulator/src/sim/frontend/cross_prefix.rs','simulator/src/arch/minimax_m4_ep_moe_dspark/pp.rs'):continue
    before=git('cat-file','blob',paths[name]).decode().splitlines(keepends=True) if name in paths else []
    patch.extend(difflib.unified_diff(before,data.decode().splitlines(keepends=True),'a/'+name if before else '/dev/null','b/'+name))
(D/'runtime.patch').write_text(''.join(patch))
db=[]
for p in sorted((R/'profiling/profile_db').glob('*.db')):
    name=p.relative_to(R).as_posix();blob=digest(p.read_bytes())
    db.append(dict(kind=p.stem,blob=blob,from_base=blob==paths.get(name)))
(D/'db_blobs.json').write_text(json.dumps(db,indent=2)+'\n')
