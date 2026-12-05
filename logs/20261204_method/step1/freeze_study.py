"""Freeze lane identities, compiled executables, and the per-budget model configuration."""
import hashlib,json,subprocess
from pathlib import Path
from reduce import D
def main():
    tree=D.parents[2]
    def git(*args):return subprocess.check_output(['git','-C',tree,*args],text=True).strip()
    def digest(p):
        with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
    lanes={}
    for k,compiled,handoff in [('runtime','bf99a0d6','bf99a0d6'),('runtime_cp','be15009c','c3da6315'),('runtime_pp','32985502','f7256d2b'),('runtime_wide','bf99a0d6','bf99a0d6')]:
        assert not git('diff','--name-only',compiled,handoff,'--','simulator/src','profiling/profile_db','presets/minimax_m4')
        lanes[k]=dict(ancestor=git('rev-parse',compiled),handoff=git('rev-parse',handoff),exe_sha256=digest(D/k/'target/release/simulator'))
    (D/'lane-versions.json').write_text(json.dumps(lanes,indent=2)+'\n')
    receipts={p.parent.name:json.loads(p.read_text()) for p in sorted((D/'budget_preflight').glob('*/selected.json'))}
    (D/'budget_contracts.json').write_text(json.dumps(receipts,indent=2)+'\n')
if __name__=='__main__':main()
