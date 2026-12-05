"""Render study tables; narrative is maintained separately after the audit."""
import csv
from collections import Counter
from pathlib import Path
import json
from publish_tables import STUDY, read_rows, summary_tables, passing, order, match, LAYOUTS, TRACES

def table(head, rows):
    return '\n'.join(['| '+' | '.join(head)+' |','|'+'|'.join(['---']*len(head))+'|',
        *['| '+' | '.join(map(str,r))+' |' for r in rows]])+'\n'

def layout(r):
    return {'owner_g8':'DPA-TPW g8','owner_g4':'DPA-TPW g4','tp8':'TP8','dp8':'DP8'}[r['layout']]
def name(r):
    return 'AgentX' if r['trace']=='agentx' else 'v3.1'
def two(r,prefix,scale=1,dec=2):
    return ' / '.join(f"{r[f'{prefix}_p{q}_ms']/scale:.{dec}f}" for q in [50,90])
def group(r,ks,scale=1,dec=1):
    return ' / '.join(f'{r[k]/scale:.{dec}f}' for k in ks)
def write(filename,header,rows):
    (STUDY/(filename+'.md')).write_text(table(header,rows))

def render():
    rows=read_rows()
    best,front=summary_tables(rows)
    header=['Trace','并发','布局','DRAM GB/卡','SSD TB/节点','输出 tok/s/卡','总处理 tok/s/卡','TTFT p50 / p90（s）',
            'TPOT p50 / p90（ms）','交互 tok/s','状态']
    result=[]
    for r in best:
        if not r['layout']:
            result.append([name(r),r['concurrency'],*['—']*8,'低档已过载'])
        else:
            result.append([name(r),r['concurrency'],layout(r),r['dram_GB_gpu'],r['ssd_TB_node'],
                f"{r['output_tps']:.1f}",f"{r['total_processed_tps']:,.0f}",two(r,'ttft',1000,3),two(r,'tpot'),
                f"{r['interactivity_tps']:.1f}",'通过' if r['eligible'] else '已过载'])
    write('best_table',header,result)
    chosen=[r for r in best if r['layout']]
    write('cost_table',['Trace','并发','HBM / DRAM / SSD / miss（%）','DRAM / SSD 回读 GB/s/卡',
        'decode 批量 p10 / p50 / p90','平均迭代 ms','MoE / attention / indexer / 通信 / 其他（%）','纯 decode 的 MoE %'],
        [[name(r),r['concurrency'],group(r,[k+'_prompt_pct' for k in ('hbm','dram','ssd','miss')],dec=2),
          group(r,['dram_read_Bps_gpu','ssd_read_Bps_gpu'],1e9,3),group(r,['decode_batch_p10','decode_batch_p50','decode_batch_p90'],dec=0),
          f"{r['mean_iter_ms']:.1f}",group(r,[k+'_pct' for k in ('MoE','attention','indexer','comm','other')]),
          f"{r['decode_only_MoE_pct']:.1f}"] for r in chosen])
    # At the highest passing concurrency show the capacity response at fixed layout.
    by_coord={(r['trace'],r['concurrency'],r['layout'],r['dram_GB_gpu'],r['ssd_TB_node']):r for r in rows}
    sensitivity=[]
    for t in TRACES:
        leading=max((r for r in best if r['trace']==t and r['eligible']),key=lambda r:r['concurrency'])
        for d in [0,150,300,600]:
            vals=[]
            for s in [0,4,16,64]:
                r=by_coord.get((t,leading['concurrency'],leading['layout'],d,s))
                vals.append('剪枝' if r is None else f"{r['output_tps']:.1f} / {r['ttft_p90_ms']/1000:.2f}"+('†' if not passing(r) else ''))
            sensitivity.append([name(leading),leading['concurrency'],layout(leading),d,*vals])
    write('capacity_table',['Trace','并发','布局','DRAM GB/卡','无 SSD','4 TB/节点','16 TB/节点','64 TB/节点'],sensitivity)
    with (STUDY/'cells.csv').open() as f:
        ledger=list(csv.DictReader(f))
    selection=[]
    for trace,low in TRACES.items():
        for i in range(4):
            c=low*2**i
            cell=[r for r in ledger if (r['trace'],int(r['concurrency']))==(trace,c)]
            done=[r for r in cell if r['status']=='simulated']
            pruned=[r for r in cell if r['status']=='pruned']
            lower=sum(r['prune_reason'].startswith('c') for r in pruned)
            selection.append([name(cell[0]),c,sum(r['pass']=='coarse' for r in done),sum(r['pass']=='fine' for r in done),
                sum(not r['stop_reason'] for r in done),sum(bool(r['stop_reason']) for r in done),lower,len(pruned)-lower])
    write('selection_table',['Trace','并发','粗扫已跑','细扫已跑','通过','过载','因较低负载过载剪枝','因本档粗扫全过载剪枝'],selection)
    # Lossless deduplication of frontier coordinates, keeping the least storage
    # among configurations with exactly the same throughput and p90 TTFT.
    points=[r for r in front if r['scope']=='per_trace_passing' and r['latency_metric']=='ttft_p90_ms']
    uniq={}
    for r in sorted(points,key=order):
        uniq.setdefault((r['trace'],r['output_tps'],r['ttft_p90_ms']),r)
    write('front_table',['Trace','并发','布局','DRAM GB/卡','SSD TB/节点','TTFT p90（s）','输出 tok/s/卡'],
            [[name(r),r['concurrency'],layout(r),r['dram_GB_gpu'],r['ssd_TB_node'],f"{r['ttft_p90_ms']/1000:.3f}",
              f"{r['output_tps']:.2f}"] for r in sorted(uniq.values(),key=lambda x:(x['trace'],x['ttft_p90_ms']))])
    base=list(csv.DictReader((STUDY.parent/'20261204_full_trace/metrics.csv').open()))
    compare=[]
    for t,c in TRACES.items():
        for l in (*LAYOUTS,'dp8'):
            group_rows=[r for r in rows if (r['trace'],r['concurrency'],r['layout'])==(t,c,l)]
            control=next(r for r in group_rows if not(r['dram_GB_gpu'] or r['ssd_TB_node']))
            # Same storage settings across layouts so changes isolate tiering.
            tiers=next(r for r in group_rows if (r['dram_GB_gpu'],r['ssd_TB_node'])==(150,64))
            b=next(x for x in base if (x['trace'],int(x['concurrency']),x['layout'],x['kv_mode'])==(t,c,l,'base'))
            compare.append([name(control),c,layout(control),f"{float(b['output_tps']):.1f}",f"{control['round1_method_output_tps']:.1f}",
                f"{tiers['round1_method_output_tps']:.1f}",f"{tiers['round1_method_output_tps']/float(b['output_tps']):.2f}×",
                f"{float(b['ttft_p90_ms'])/1000:.3f} / {tiers['ttft_p90_ms']/1000:.3f}"])
    write('comparison_table',['Trace','并发','布局','第一轮 HBM','本轮 HBM','本轮 150 GB + 64 TB','相对第一轮',
         'TTFT p90 第一轮 / 分层（s）'],compare)
    dps=[r for r in rows if r['layout']=='dp8' and r['dram_GB_gpu']]
    write('dp8_table',['Trace','并发','输出 / 总处理 tok/s/卡','TTFT p50 / p90（s）','TPOT p50 / p90（ms）',
        '超过单池容量的请求'],[[name(r),r['concurrency'],group(r,['output_tps','total_processed_tps']),two(r,'ttft',1000,3),
         two(r,'tpot'),r['requests_over_pool_capacity']] for r in dps])

if __name__=='__main__':
    render()
