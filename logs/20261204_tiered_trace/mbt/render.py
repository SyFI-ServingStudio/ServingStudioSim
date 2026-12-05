"""Tables used at the front of the step-6 report."""
import csv,sys
from pathlib import Path
p=Path(__file__).resolve().parent
sys.path.insert(0,str(p.parent))
import importlib.util
spec=importlib.util.spec_from_file_location('tier_tables',p.parent/'render.py');common=importlib.util.module_from_spec(spec);spec.loader.exec_module(common)
table=common.table

def read(name):return list(csv.DictReader((p/name).open()))
def n(r,k):return float(r[k])
def name(r):return 'AgentX' if r['trace']=='agentx' else 'v3.1'
def layout(r):return {'tp8':'TP8','dp8':'DP8','owner_g8':'g8','owner_g4':'g4'}[r['layout']]
def write(name,headers,rows):(p/(name+'.md')).write_text(table(headers,rows))
def eligible(r):return not r['stop_reason'] and not n(r,'requests_over_pool_capacity')
def make():
    rows=read('metrics.csv');best=read('best.csv');groups=read('layout_best.csv')
    def display(r):
        return [name(r),r['concurrency'],layout(r),f"{r['dram_GB_gpu']} / {r['ssd_TB_node']}",
                f"{r['mbt']} / "+('开' if r['srpt']=='1' else '关'),f"{n(r,'output_tps'):.1f}",f"{n(r,'total_processed_tps'):,.0f}",
                f"{n(r,'method_input_output_tps'):,.0f}",f"{n(r,'method_req_s_gpu'):.3f}",f"{n(r,'method_user_tps'):.1f}",
                f"{n(r,'method_ttft_mean_ms')/1000:.2f} / {n(r,'method_ttft_p90_ms')/1000:.2f}",f"{n(r,'token_proxy_mfu_pct'):.1f}"]
    head=['Trace','并发','布局','DRAM GB/卡 / SSD TB/节点','预算 / SRPT','输出 tok/s/卡','计算 tok/s/卡','含缓存 tok/s/卡','req/s/卡','每用户 tok/s','TTFT 均值 / p90（s）','MFU 代理 %']
    write('best_table',head,[display(r) for r in best])
    intervals=[]
    for r in best:
        intervals.append([name(r),r['concurrency'],f"{n(r,'iter_mean_ms'):.1f} / {n(r,'iter_p90_ms'):.1f}",
            f"{n(r,'prefill_iter_share_pct'):.1f}",f"{n(r,'prefill_ranks_mean_when_prefilling'):.2f}",
            f"{n(r,'prefill_max_minus_mean_tokens_mean'):.0f}",f"{n(r,'prefill_max_minus_mean_ms_mean'):.1f} / {n(r,'prefill_max_minus_mean_ms_p90'):.1f}",
            f"{n(r,'rank_barrier_loss_busy_pct'):.1f}",f"{n(r,'decode_batch_p50'):.0f}",f"{n(r,'decode_only_MoE_pct'):.1f}"])
    write('iteration_table',['Trace','并发','迭代均值 / p90（ms）','含 prefill 迭代 %','prefill rank 数','最大减平均 token 数','最慢减平均 ms，均值 / p90','rank 同步损失 %','decode 批量 p50','纯 decode MoE %'],intervals)
    sample=[r for r in rows if r['layout']=='owner_g8' and r['trace']=='agentx' and r['concurrency']=='128']
    write('hypothesis_table',['预算','SRPT','输出 tok/s/卡','迭代均值 / p90（ms）','含 prefill 迭代 %','prefill rank 数','最慢减平均 ms','prefill 块 p90¹','每用户 tok/s','TTFT p90（s）'],
        [[r['mbt'],'开' if r['srpt']=='1' else '关',f"{n(r,'output_tps'):.1f}",f"{n(r,'iter_mean_ms'):.1f} / {n(r,'iter_p90_ms'):.1f}",
          f"{n(r,'prefill_iter_share_pct'):.1f}",f"{n(r,'prefill_ranks_mean_when_prefilling'):.2f}",f"{n(r,'prefill_max_minus_mean_ms_mean'):.1f}",
          f"{n(r,'largest_rank_prefill_tokens_p90'):.0f}",f"{n(r,'method_user_tps'):.1f}",f"{n(r,'method_ttft_p90_ms')/1000:.2f}"]
          for r in sorted(sample,key=lambda r:(int(r['srpt']),-int(r['mbt'])))])
    pairs=read('srpt_pairs.csv')
    write('srpt_table',['Trace','并发','布局','预算','8,192 关 → 最佳预算关 → 开（输出 tok/s/卡）','SRPT 关 / 开 TTFT p90（s，首 token 落窗）','关 / 开 req/s/卡','关 / 开每用户 tok/s'],
        [[name(r),r['concurrency'],layout(r),r['chosen_mbt'],' → '.join(f"{n(r,k):.1f}" for k in ('baseline_out_tps','best_off_out_tps','on_out_tps')),
          ' / '.join(f"{n(r,k):.2f}" for k in ('off_ttft_p90_s','on_ttft_p90_s')),
          ' / '.join(f"{n(r,k):.3f}" for k in ('off_req_s_gpu','on_req_s_gpu')),' / '.join(f"{n(r,k):.1f}" for k in ('off_user_tps','on_user_tps'))] for r in pairs])
    (p/'layout_results.md').write_text('# 各布局的批量预算与 SRPT 对照\n\n每个布局和负载在固定缓存配置下比较所有预算，最后在入选预算上比较 SRPT 开关。超出单池容量或过载的点保留在 CSV。\n\n'+table(head+['符合门槛'],[display(r)+['是' if eligible(r) else '否'] for r in groups])+'\n'+(p/'srpt_table.md').read_text()+'\n[逐点 CSV](metrics.csv) · [SRPT 配对数据](srpt_pairs.csv)\n')
if __name__=='__main__':make()
