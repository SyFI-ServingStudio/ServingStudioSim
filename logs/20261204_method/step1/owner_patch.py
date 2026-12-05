"""Restore per-owner EP batch geometry in the private runtime and publish a portable source patch."""
from pathlib import Path
import difflib
d=Path(__file__).resolve().parent
rel='simulator/src/arch/minimax_m4_ep_moe_dspark.rs'
p=d/'runtime'/rel;src=p.read_text()
old='    let moe_mega = (parallel.moe_path == MoePath::MegaMoe)'
note='''    // Request-owned attention gathers projections across TP ranks, but the
    // expert path receives each owner's local rows before that gather.
    let ep_rank_budget = if owner { parallel.max_step_rows() } else { max_total / tp };
'''
if note not in src:
    assert src.count(old)==1 and src.count('max_tokens_per_rank: max_total / tp,')==2
    changed=src.replace(old,note+old).replace('max_tokens_per_rank: max_total / tp,','max_tokens_per_rank: ep_rank_budget,')
    p.write_text(changed)
    (d/'owner_grid.patch').write_text(''.join(difflib.unified_diff(src.splitlines(True),changed.splitlines(True),'a/'+rel,'b/'+rel)))
