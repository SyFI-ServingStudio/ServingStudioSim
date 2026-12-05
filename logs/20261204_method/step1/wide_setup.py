"""Prepare the larger calibrated timing grids for 16K/rank and 32K/node budget studies."""
import subprocess,shutil,tempfile,sys
from pathlib import Path
from bootstrap import D,T,bootstrap,git
def setup():
    r=D/'runtime_wide';bootstrap(r,None)
    subprocess.run(['patch','-p1','-i',str(D/'owner_grid.patch')],cwd=r,check=True)
    patch=git('diff','062edb09^','062edb09','--','simulator/src')
    subprocess.run(['patch','-p1'],cwd=r,check=True,input=patch)
    rel='simulator/src/arch/minimax_m4_ep_moe_dspark.rs';p=r/rel;s=p.read_text()
    old='parallel.max_step_rows().div_ceil(dp)\n    } else {'
    assert old in s
    p.write_text(s.replace(old,'parallel.max_step_rows().div_ceil(dp)\n    } else if parallel.owner_attention {\n        parallel.max_step_rows().checked_mul(tp).expect("owner projection group exceeds u32")\n    } else {'))
    sys.path.insert(0,str(r))
    from profiling.db.merge import merge_profile_databases
    db=r/'profiling/profile_db'
    for label,src in [('cp_fused',None),('comm_groups',D/'budget_profiles/measured_comm_groups'),('ep8',D/'budget_profiles/measured_ep8')]:
        with tempfile.TemporaryDirectory(dir=D) as tmp:
            tmp=Path(tmp)
            if src is None:
                src=tmp/'incoming';src.mkdir()
                for n in ('cute_gemm_rs','fused_ag_gemm'):(src/(n+'.db')).write_bytes(git('show',f'68e37042:profiling/profile_db/{n}.db'))
            left=tmp/'previous';left.mkdir()
            for f in src.glob('*.db'):
                shutil.copyfile(db/f.name,left/f.name)
            merge_profile_databases(left,src,tmp/'merged',report_path=D/'budget_profiles'/f'wide-{label}-merge.json')
            for f in (tmp/'merged').glob('*.db'):f.replace(db/f.name)
if __name__=='__main__':setup()
