"""Step-6 external comparison metrics for requests completing in minutes 60–180."""
import numpy as np
import pyarrow.parquet as pq
from metrics import LO, HI, SEC, GPU

def completion_metrics(raw):
    columns=['finish_decode_time_ms','ttft_ms','tpot_mean_ms','num_output_tokens','fresh_prompt_tokens','declared_prefix_tokens']
    table=pq.read_table(raw/'request_slo.parquet',columns=columns)
    finish=table['finish_decode_time_ms'].to_numpy()
    mask=(finish>=LO)&(finish<HI)
    n=int(mask.sum())
    def val(key): return table[key].to_numpy()[mask]
    out=val('num_output_tokens')
    prompts=val('fresh_prompt_tokens').astype('int64')+val('declared_prefix_tokens')
    tpot=val('tpot_mean_ms')
    latency=val('ttft_ms')
    p90=np.percentile(tpot[(out>1)&np.isfinite(tpot)],90)
    return dict(method_finished_requests=n,method_req_s_gpu=n/SEC/GPU,
        method_input_output_tps=(prompts.sum()+out.sum())/SEC/GPU,method_output_tps=out.sum()/SEC/GPU,
        method_tpot_p90_ms=p90,method_user_tps=1000/p90,
        method_ttft_mean_ms=latency.mean(dtype=np.float64),method_ttft_p90_ms=np.percentile(latency,90))
