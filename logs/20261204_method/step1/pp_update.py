"""Import the PP lane's committed measurements into its private measurement checkout."""
import subprocess,tempfile,sys
from pathlib import Path
from bootstrap import D,T,git
def main(commit):
    prior='fff9587d';r=D/'runtime_pp'
    changed=git('diff','--name-only',prior,commit,'--','simulator/src','profiling/profile_db','presets/minimax_m4').decode().splitlines()
    for f in changed:
        if f.startswith('simulator/src/') and not f.endswith('.md'):
            p=r/f
            if p.read_bytes()!=git('show',f'{prior}:{f}'):raise ValueError(f'Inspect concurrent adapter: {f}')
            p.write_bytes(git('show',f'{commit}:{f}'))
        if f.startswith('presets/minimax_m4/') and f.endswith('pp8_prefill_b300_budget.yaml'):
            (D/'templates/pp8.yaml').write_bytes(git('show',f'{commit}:{f}'))
        if f.startswith('profiling/profile_db/'):
            p=r/f
            if p.read_bytes() not in (git('show',f'{prior}:{f}'),git('show',f'{commit}:{f}')):raise ValueError(f'Unexpected private DB: {f}')
            p.write_bytes(git('show',f'{commit}:{f}'))
    print('\n'.join(changed))
if __name__=='__main__':main(sys.argv[1])
