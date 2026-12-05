"""Separate changes of completed cohort from the residual cost gap at the same completed cohort."""
import csv
from ledger import GROUPS
from reduce import D,write

def read(name):return list(csv.DictReader((D/(name+'.csv')).open()))
def main():
    independent={(r['trace'],r['point']=='TTFT 1 s'):r for r in read('ideal_points')}
    completed={(r['trace'],r['layout'],r['point']):r for r in read('ideal_matched')}
    out=[]
    for r in read('decomposition_and_tiers'):
        t,l,p=r['trace'],r['layout'],r['point']
        match=completed[t,l,p];ref=independent[t,p=='TTFT 1 s']
        for k in [*GROUPS,'idle','rank_wait','stage_bubble','pipe_transfer_only','total']:
            reference,packed,actual=map(float,(ref[k],match[k],r[k]))
            change=reference-packed; residual=packed-actual
            assert abs(change+residual-(reference-actual))<.000001
            out.append(dict(trace=t,layout=l,point=p,block=k,ideal_independent=reference,ideal_same_requests=packed,
                            actual=actual,cohort_delta=change,same_request_residual=residual,ideal_minus_actual=reference-actual,
                            original_gpu_s_executed_tokens=r['executed_tokens'],perfect_cache_completed_fresh_tokens=match['executed_tokens'],
                            full_step_token_pct=match['full_token_pct']))
    write('ideal_matched_deltas.csv',out)
if __name__=='__main__':main()
