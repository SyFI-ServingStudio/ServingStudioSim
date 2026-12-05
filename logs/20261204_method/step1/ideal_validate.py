"""Audit the full-batch reference, the closed-loop points, and every reported positive deviation."""
import csv,math
from reduce import D
from ledger import GROUPS
def read(name):return list(csv.DictReader((D/(name+'.csv')).open()))
def main():
    ops=read('ideal_points');details=read('decomposition_and_tiers');checks=read('ideal_sanity')
    exceptions={(r['trace'],r['layout'],r['point']=='TTFT 1 s',r['block']) for r in read('ideal_exceptions')}
    matched=read('ideal_matched_deltas')
    assert len(ops)==4 and len(checks)==len(matched)==len(details)*(len(GROUPS)+5)
    for r in ops:
        assert int(r['max_batch_tokens'])==65536 and float(r['full_token_pct'])>99.
        assert all(float(r[k])==0 for k in ('idle','rank_wait','stage_bubble','pipe_transfer_only','collectives','packed_uncovered_pct'))
        assert abs(sum(float(r[k]) for k in GROUPS)-float(r['total']))<.001
        assert float(r['packed_analytic_pct'])>0 and float(r['packed_service_req_s_gpu'])>0
    for r in checks:
        if r['ideal_above']!='True':continue
        if r['block']=='total':
            parts=[v for v in checks if (v['trace'],v['layout'],v['point'])==(r['trace'],r['layout'],r['point']) and v['block']!='total']
            assert abs(sum(float(v['ideal_minus_actual']) for v in parts)-float(r['ideal_minus_actual']))<.02,r
            continue
        assert (r['trace'],r['layout'],r['point']=='TTFT 1 s',r['block']) in exceptions,r
        assert r['block'] not in ('collectives','idle','rank_wait'),r
    for r in matched:
        assert math.isclose(float(r['ideal_minus_actual']),float(r['cohort_delta'])+float(r['same_request_residual']),abs_tol=1e-5)
    for r in read('profile_holdout'):assert float(r['measured_ms'])>0
    print('65,536-row ideal checked on both traces;',len(checks),'block comparisons,',len(exceptions),'positive deviations traced to L1 kinds')
if __name__=='__main__':main()
