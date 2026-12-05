from pathlib import Path
from collections import Counter
import hashlib,json
import numpy as np
import pyarrow.csv as ac
import pyarrow.parquet as pq
from curves import D,read

def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
rows=read('points.csv'); reserve=read('reserve_points.csv')
loads={1,2,4,8,12,16,24,32,48,64,80,96,128,256}
assert len(rows)==400 and len(reserve)==14
for name in ['agentx','v31']:
    for layout in ['tp8','dp8','owner_g4','owner_g8']:
        for k in (0,8):
            for cohort in ('full','fit'):
                group=[r for r in rows if (r['trace'],r['layout'],r['k'],r['cohort'])==(name,layout,k,cohort)]
                stall=layout=='dp8' and cohort=='full'
                assert {r['concurrency'] for r in group}==({1,64} if stall else loads)
                assert all((r['finish_n']==0)==stall for r in group)
    for suffix in ['request_slo.parquet','request_state.parquet']:
        f=Path(name)/'owner_g8_full_k8_c64/raw'/suffix
        assert digest(D/'runs'/f)==digest(D/'reserve_runs'/f)
assert all(r['samples_uncovered']==0 and r['ssd_read_bytes']==r['dram_read_bytes']==0 for r in rows+reserve)
manifest={}
for name in ['agentx','v31']:
    data=json.loads((D/f'{name}_trace.json').read_text())
    assert digest(Path(data['source']))==data['source_sha256']
    for file,info in data['files'].items():
        assert digest(D/'traces'/f'{file}.csv')==info['sha256']
    # Join one complete run back to its folded trace to verify the logical prompt.
    table=ac.read_csv(D/'traces'/f'{name}_full_k8.csv', convert_options=ac.ConvertOptions(include_columns=['prefix_len','output_len']))
    req=pq.read_table(D/'runs'/name/'owner_g8_full_k8_c64/raw/request_slo.parquet',columns=['request_id','completed','declared_prefix_tokens','num_output_tokens','speculative_progress','arrival_time_ms','finish_decode_time_ms'])
    done=req['completed'].to_numpy()
    idx=req['request_id'].to_numpy()[done]
    np.testing.assert_array_equal(req['declared_prefix_tokens'].to_numpy()[done],table['prefix_len'].to_numpy()[idx])
    np.testing.assert_array_equal(req['num_output_tokens'].to_numpy()[done],table['output_len'].to_numpy()[idx])
    times=req['finish_decode_time_ms'].to_numpy()
    selected=done&(times>=3600000)&(times<10800000)
    counters=Counter()
    for cell in np.array(req['speculative_progress'].to_pylist(),dtype=object)[selected]:
        fields=json.loads(cell)
        assert fields['query_width']==9
        for x in ['decode_rounds','emitted_tokens','query_rows']:counters[x]+=fields[x]
    assert counters['decode_rounds']*9==counters['query_rows']
    manifest[name]=dict(accepted_including_bonus=counters['emitted_tokens']/counters['decode_rounds'],requests_joined=len(idx),**counters)
all_rows=rows+reserve
audit=dict(main_runs=len(rows),extra_runs=len(reserve),stalled_runs=sum(r['finish_n']==0 for r in rows),
    real_work_windows=sum(r['finish_n']>0 for r in all_rows),
    sampled_decode_steps=sum(r['decode_step_samples'] for r in all_rows),max_cost_tree_error_ms=max(r['max_cost_tree_error_ms'] for r in all_rows),
    extrapolated_samples=sum(r['samples_extrapolated'] for r in all_rows),uncovered_samples=sum(r['samples_uncovered'] for r in all_rows),
    max_output_counter_relative_diff=max(abs(r['counter_output_tokens']-r['exact_window_output_tokens'])/max(1,r['exact_window_output_tokens']) for r in all_rows),
    patched_k8_c64_byte_identical=['request_slo.parquet','request_state.parquet'],acceptance_owner_g8_c64=manifest)
(D/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
print(json.dumps(audit,indent=2))
