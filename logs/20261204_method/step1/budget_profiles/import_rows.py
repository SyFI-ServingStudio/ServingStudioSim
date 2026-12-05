"""Merge isolated physical profile shards, retaining unrelated database kind files."""
import shutil,sys,tempfile
from pathlib import Path
d=Path(__file__).resolve().parent
r=d.parent/'runtime_pp'
sys.path.insert(0,str(r))
from profiling.db.merge import merge_profile_databases
def install(name, target="runtime_pp"):
    r=d.parent/target
    incoming=d/name
    with tempfile.TemporaryDirectory(dir=d) as tmp:
        tmp=Path(tmp);left=tmp/'base';left.mkdir()
        db=r/'profiling/profile_db'
        for f in incoming.glob('*.db'):
            if (db/f.name).exists():shutil.copyfile(db/f.name,left/f.name)
        merge_profile_databases(left,incoming,tmp/'merged',report_path=d/((target+'-' if target!='runtime_pp' else '')+name+'-merge.json'))
        for f in (tmp/'merged').glob('*.db'):f.replace(db/f.name)
if __name__=='__main__':install(*sys.argv[1:])
