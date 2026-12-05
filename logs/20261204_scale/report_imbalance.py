"""Evidence tables for the two distinct sources of rank imbalance."""
import csv,json
from collections import defaultdict
from prepare import D
def read(n):return list(csv.DictReader((D/n).open()))
def add_imbalance(add,table,f,label):
    add('## 专家接收不均衡：修正前后');add()
    add('真实宽度增加了可能成为最忙卡的 rank 数。下表在相同每卡输入行数 t 下，依次给出原代理的最忙/平均、真实宽度最忙/平均的抽样期望、旧→新八卡实测融合时间（µs）。真实宽度的分母均为 4t。新代理保留最忙卡的专家级行数分布，其他七卡共同补足总路由量。');add()
    hist={(int(r['ep']),int(r['tokens'])):r for r in read('routing.csv')}
    shapes={(int(r['ep']),int(r['tokens'])):r for r in read('busiest_shapes.csv')}
    est={(int(r['ep']),int(r['tokens'])):r for r in read('busiest_curves.csv')}
    rows=[]
    for ep in (8,16,32,64):
        row=['EP8 诊断' if ep==8 else 'ESTIMATED',ep]
        for t in (1,4,16,64,128):
            b=est[ep,t];s=shapes[ep,t];h=hist[ep,t]
            row.append(f"{int(h['proxy_max_routed_rows'])/(4*t):.2f}/{float(s['true_expected_max'])/(4*t):.2f}，{1000*float(b['folded_local_ms']):.1f}→{1000*float(b['local_ms']):.1f}")
        rows.append(row)
    table(['证据','EP','t=1','t=4','t=16','t=64','t=128'],rows)
    add('EP64 在 t=64 时，最忙卡的接收行数增加，而冷缓存时间变化不到 1%；t=1,024 时则由 395.3 增至 406.1 µs。接收行数增加并不等于同幅度的时间变化，活跃专家的数量、每专家的矩阵形状和跨卡通信都会影响融合核。测量未拆出三者各自的因果份额。EP8 另测的新直方图用于诊断，正式单节点对照保持 Step 2 的原始核时间。');add()
    rows=[]
    for ep in [8,16,32,64]:
        t=16;s=shapes[ep,t]
        expected=json.loads(s['expected_ranked_slot_rows']);observed=json.loads(s['proxy_ranked_slot_rows'])
        rows.append(['EP8 诊断' if ep==8 else 'ESTIMATED',ep,384//ep,f(s['true_expected_max'],1),s['proxy_busiest_rows'],f(s['expected_active_slots'],1),s['proxy_active_slots'],' / '.join(f(x,1) for x in expected[:3]),' / '.join(str(x) for x in observed[:3])])
    add('每卡输入 16 行时，最忙卡内部的专家负载如下。前三个专家按接收行数从大到小排序。完整直方图同时保留零负载专家。');add()
    table(['证据','EP','本地专家数','最忙卡期望接收','代理实配行数','期望活跃专家','实配活跃专家','期望前三专家行数','实配前三专家行数'],rows)
    changes=read('crossing_changes.csv')
    load_pairs={(v['trace'],v['layout'],v['ep'],v['k']):v for v in read('load_crossing_changes.csv')} if (D/'load_crossing_changes.csv').exists() else {}
    for tr,title in [('agentx','AgentX'),('v31','TraceLab v3.1')]:
        rs=[r for r in changes if r['trace']==tr and r['k']=='8'];rows=[]
        for r in sorted(rs,key=lambda r:(int(r['ep']),r['layout'])):
            def value(pre):
                x=r[pre+'_out_tok_s_gpu']
                if x:return f(x)
                if r[pre+'_reach']=='all_frontier_above_100':return '≥100 时 '+f(r.get(pre+'_best_ge100_output'))+' @ '+f(r.get(pre+'_best_ge100_user'))
                if r[pre+'_reach']=='below_100':return '未达到'
                return '缺点'
            q=load_pairs.get((tr,r['layout'],r['ep'],r['k']),{})
            alt=(f(q.get('before_out_tok_s_gpu'))+'→'+f(q.get('after_out_tok_s_gpu'))) if q else '—'
            rows.append([r['status'],r['ep'],label(r['layout']),value('before'),value('after'),f(r['change_output_pct'],2),f(r.get('matched_change_pct'),2),alt])
        add(f'**{title}，k8，100 tok/s/user 的输出 tok/s/GPU。** 两种计时分别跑完整三小时并各自在前沿上插值。');add()
        table(['证据','EP','布局','原 EP8 直方图','真实宽度最忙卡直方图','变化 %','限同一组并发点的变化 %','按并发穿越：前→后'],rows)
    add('[逐点四种分片宽度的直方图和抽样误差](busiest_shapes.csv) · [全部 k0/k8 交点、插值区间和成本](crossing_changes.csv) · [两种曲线使用相同并发集合的交点](crossing_common_loads.csv) · [同口径按并发穿越的修正前后](load_crossing_changes.csv)');add()
    add('## Attention、indexer 和草稿的跨卡等待');add()
    rank=read('rank_wait.csv')
    rows=[]
    for ep in (8,16,32,64):
        for layout in ('owner_g8','owner_g4','dp8','tp8'):
            rs=[r for r in rank if r['trace']=='agentx' and int(r['ep'])==ep and int(r['k'])==8 and r['layout']==layout and int(r['concurrency'])==8*ep]
            if not rs:continue
            r=rs[-1]
            rows.append([r['status'],ep,label(layout),r['concurrency'],r['samples'],f(r['slowest_rank_ms'],2),f(r['mean_rank_ms'],2),f(r['slowest_to_mean'],3),f(r['step_ms'],2),f(r['wait_share_step_pct'],2),f(r['between_groups_wait_pct'],2),f(r['within_group_wait_pct'],2)])
    add('完整 AgentX、k8，每张卡分配八个请求。每次采样先在每个 rank 上合计所有目标注意力子层（含 indexer 和投影）及草稿耗时，再取最慢和平均。同步等待按每个阶段最慢卡的耗时求和，减去平均卡的工作时间，再除以整步时间。不同阶段最慢的卡可能不同。表中分组间和组内两项之和即等待占比。');add()
    table(['证据','EP','布局','总并发','样本','最慢 ms','平均 ms','最慢/平均','整步 ms','等待 %','组间 %','组内 %'],rows)
    add('vLLM least-loaded 按已分配请求数放置。请求长度、每步实际 query 行数、KV 准入及草稿状态会造成不同卡的工作时间不同。TP8 的投影组成本由模拟器在组内共享，组内硬件时差不可辨识。EP8 DP 的每卡目标池只有 9 GB，完整 trace 无法维持稳态，因而没有可比较的逐卡等待值。此表计入稳态窗口内同时发生单 token 到达和 decode 的迭代，以覆盖高负载下鲜有纯 decode 步的情形。全部负载、深度、布局和 EP8 对照的逐点数据见 CSV。[逐点慢卡与等待份额](rank_wait.csv) · [从成本树保留各 rank 分支的归约](rank_wait.py) · [100 tok/s/user 处的慢卡/均值和插值端点](at100_rank.csv) · [与原始同步树的独立核对](rank_critical_check.csv)');add()
