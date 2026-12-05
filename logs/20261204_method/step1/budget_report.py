"""Render all budget cells and the most informative operating-point comparisons."""
from collections import defaultdict
from report import T,layouts as main_layouts,names as main_names,fmt,table,read
layouts=[*main_layouts,'pp8_even'];names={**main_names,"pp8_even":"PP8 even","pp8":"PP8 greedy"}
def display(b):
    return '自适应' if b=='adaptive' else '512' if b=='512' else str(int(b)//1024)+'K'
def section():
    points=read('budget_points');best=read('budget_best');coverage=read('budget_coverage')
    if not points:return []
    lines=['## 固定 max-batch-tokens 扫描',
        '本组实验沿用主线的两小时窗口、分层缓存、SRPT 及 10 s 逾期调度。各固定预算关闭负载自适应。TP8 与 CP 的预算以节点为单位，DP8 和 owner 的预算以 rank 为单位。PP8 以每个流水微批为单位。greedy 尽量填满上限，even 把待处理及在途行数除以流水深度 8、再限制在 512 与上限之间。两者的物理阶段层数均为 9/9/9/9/8/8/8/8。PP 自适应对照沿用主线的 even。自适应对照保留 2K–8K ramp。表内每格依次为平均 TTFT 一秒和饱和时的 req/s/GPU。† 标记该操作点存在网格外查询，†† 表示其内核 GPU 时间占比超过 5%；‡ 标记落入含有解析计价端点的形状范围，* 标记观测峰。每个非零外推比例均记录于逐点表，单个形状检查与操作点覆盖分开列出。']
    def cell(r):
        if not r or not r.get('req_s_gpu'):return '—'
        extrap=float(r.get('extrapolated_kernel_gpu_pct') or 0)
        return fmt(r['req_s_gpu'],3)+('††' if extrap>5 else '†' if extrap>0 else '')+('‡' if float(r.get('analytic_candidate_gpu_pct') or 0)>0 else '')+('*' if r['status']=='observed peak' else '')
    lookup={(r['trace'],r['layout'],r['budget'],r['target']):r for r in points}
    for t in T:
        bs=['512','1024','2048','4096','8192','16384','32768','adaptive'];out=[]
        for l in layouts:
            row=[names[l]]
            for b in bs:
                vals=[lookup.get((t,l,b,k)) for k in ('TTFT 1 s','saturation')]
                row.append(' / '.join(map(cell,vals)) if any(vals) else '·')
            out.append(row)
        lines.append(table([T[t]+'，1 s / 饱和']+[display(b) for b in bs],out))
    lines.append('下表选取每种负载和布局中，实测网格上一秒交点或饱和吞吐最高的固定预算。有合格饱和点时优先使用该组。距最高值 2% 内的其他预算可在 CSV 中核对；小于这一幅度的排序对闭环请求构成和窗口漂移较敏感。')
    for t in T:
        leading=[]
        for target in ('TTFT 1 s','saturation'):
            eligible=[r for r in best if r['trace']==t and r['target']==target and r['status']==target]
            if eligible:
                pick=max(eligible,key=lambda r:float(r['req_s_gpu']))
                leading.append(('一秒交点' if target=='TTFT 1 s' else '合格饱和点')+'最高值为 '+names[pick['layout']]+' '+display(pick['best_fixed'])+' 的 '+fmt(pick['req_s_gpu'],3)+' req/s/GPU')
        if leading:lines.append(T[t]+' 固定预算扫描中，'+'，'.join(leading)+'。')
    winners={(r['trace'],r['layout'],r['target']):r for r in best}
    def win(t,l,k):
        r=winners.get((t,l,k))
        if not r:return '—'
        return display(r['best_fixed'])+' ('+fmt(r['req_s_gpu'],3)+')'
    lines.append(table(['布局','AgentX 一秒','AgentX 饱和','TraceLab 一秒','TraceLab 饱和'],[[names[l],*[win(t,l,k) for t in T for k in ('TTFT 1 s','saturation')]] for l in layouts]))
    if any(r.get('short_queue_p90_ms') for r in points):
        lines.append('以下在一秒交点比较最优固定预算和相同布局最小可达预算。MoE、GEMM 和 rank 等待均为 GPU·s/百万实际 prefill token，短请求指声明新输入 <2048 token。首次准入等待取提交到第一次 HBM activate，包含排队和准入前的 tier 读；后续等待可能发生在多轮 chunk 之间。一秒交点处的两端点按同一权重汇总。')
        rows=[]
        for t in T:
            for l in layouts:
                w=winners.get((t,l,'TTFT 1 s'))
                if not w:continue
                rs=[r for r in points if (r['trace'],r['layout'],r['target'])==(t,l,'TTFT 1 s') and r['budget']!='adaptive' and r.get('rank_wait')]
                if not rs:continue
                rs.sort(key=lambda r:int(r['budget']));a=rs[0];b=next(r for r in rs if r['budget']==w['best_fixed'])
                cells=[display(a['budget'])+' → '+display(b['budget'])]
                for k in ['MoE','GEMM','rank_wait','first_stage_iter_p90_ms','short_queue_p90_ms']:cells.append(fmt(a.get(k),1)+' → '+fmt(b.get(k),1))
                rows.append([T[t],names[l],*cells])
        lines.append(table(['负载','布局','预算','MoE','GEMM','rank 等待','首段迭代 p90 (ms)','短请求准入 p90 (ms)'],rows))
        lines.append('同步等待按每层 attention、dense MLP 以及其余并行子树分别积分。PP 分开记录流水气泡，首段迭代 p90 给出一次已开始微批占用首段的时长尺度。吞吐差同时受闭环请求组合、短请求排队和内核成本影响，以上对照支持资源归因，单独一个 p90 无法识别唯一排队原因。')
    absent=[r for r in points if r['target']=='TTFT 1 s' and not r.get('req_s_gpu')]
    if absent:
        lines.append('一秒栏出现空格时，下面列出最低测试并发和扫描得到的最低平均 TTFT。只有出现从低于一秒到高于一秒的实测区间才计算交点。')
        lines.append(table(['负载','布局','预算','最低测试 C','该点平均 TTFT (s)','扫描最低平均 TTFT (s)'],[[T[r['trace']],names[r['layout']],display(r['budget']),r.get('min_load') or '—',fmt(r.get('min_load_mean_s')),fmt(r.get('lowest_observed_mean_s'))] for r in absent]))
    if points and 'short_queue_p90_ms' in points[0]:
        cases=[]
        for t in T:
            for l in ('tp8','cp2','dp8','owner_g8','pp8','pp8_even'):
                rr=sorted((r for r in points if (r['trace'],r['layout'],r['target'])==(t,l,'saturation') and r['budget']!='adaptive' and r.get('MoE')),key=lambda r:int(r['budget']))
                if len(rr)<2:continue
                a,b=rr[0],rr[-1]
                row=[T[t],names[l],display(a['budget'])+' → '+display(b['budget'])]
                for k in ('req_s_gpu','MoE','GEMM','rank_wait','stage_bubble','short_queue_p90_ms'):
                    row.append(fmt(a.get(k),3 if k=='req_s_gpu' else 1)+' → '+fmt(b.get(k),3 if k=='req_s_gpu' else 1))
                cases.append(row)
        lines.append('在饱和端，对照最小与最大固定预算可以观察摊薄权重读取的收益，以及它伴随的同步等待、流水气泡和短任务队列变化。下面的端点均由各预算自己的饱和规则选择，对应的并发可在逐点表中查到。')
        lines.append(table(['负载','布局','预算','req/s/GPU','MoE','GEMM','rank 等待','流水气泡','短请求准入 p90 (ms)'],cases))
    pairs=read('budget_tradeoffs')
    if pairs:
        lines.append('同并发复核只改变固定预算。在下面的一秒交点对照中，取距离最优操作点最近、两种预算都有记录的同一 C。优先与大一档相邻预算比较；最优预算已是最大档时取小一档。差值均为“最优预算运行减对照预算运行”。MoE+GEMM 与等待按 GPU·s/百万实际 token 计，短请求准入按 ms 计。正差表示该项在最优预算上更高。')
        lines.append(table(['负载','布局','最优 / 对照预算','同一 C','平均 TTFT 差 (s)','MoE+GEMM 差','rank 等待差','流水气泡差','短请求准入 p90 差 (ms)'],[
            [T[t],names[l],display(x['best_fixed'])+' / '+display(x['compared_fixed']),x['common_c'],
             fmt(float(x['best_ttft_mean_s'])-float(x['other_ttft_mean_s']),2),
             fmt(sum(float(x['best_'+k])-float(x['other_'+k]) for k in ('MoE','GEMM')),1),
             *[fmt(float(x['best_'+k])-float(x['other_'+k]),1) if x['best_'+k] and x['other_'+k] else '—' for k in ['rank_wait','stage_bubble','short_queue_p90_ms']]]
            for t in T for l in layouts for rr in [[r for r in pairs if (r['trace'],r['layout'],r['target'])==(t,l,'TTFT 1 s')]]
            for x in ([max(rr,key=lambda r:int(r['compared_fixed']))] if rr else [])]))
        lines.append('同一并发下，短请求首次准入反映队列和前缀读取等待；首次迭代时长与准入后的 p90 帮助判断长微批是否拉长了后续请求的等待。三项 rank 等待分别记录 attention、dense MLP 及其余子树。另外以窗口交叠比例计迭代数，分别除以 68 个 attention 层、4 个 dense 层，给出每步每层的平均同步等待（µs）。饱和点也执行相同的同并发配对。[各布局一秒及饱和点的相邻预算配对](budget_tradeoffs.csv)')
    missing=[r for r in coverage if r['usable']!='True']
    if missing:lines.append('未通过完整预算形状资格检查的格子为 '+ '、'.join(names[r['layout']]+' '+display(r['budget']) for r in missing)+'。原始失败原因保存在覆盖表。')
    lines.append('[预算交互图](charts.html#fixed) · [全部并发与方法指标](budget_curves.csv) · [操作点、内核效率、rank 等待和短请求排队](budget_points.csv) · [最优及近似并列预算](budget_best.csv) · [按预算的形状资格与外推](budget_coverage.csv)')
    return lines
