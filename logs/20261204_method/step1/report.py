"""Generate the Chinese report and keep every tabulated value linked to its CSV."""
import csv,json,math,statistics
from collections import defaultdict
from pathlib import Path
D=Path(__file__).resolve().parent
def read(file):
    p=D/(file+'.csv')
    return list(csv.DictReader(p.open())) if p.exists() else []
def fmt(x,n=2):
    if x is None or x=='':return '—'
    return f'{float(x):,.{n}f}'
def table(header,rs):
    return '\n'.join(['| '+' | '.join(header)+' |','| '+' | '.join(['---']*len(header))+' |']+['| '+' | '.join(map(str,r))+' |' for r in rs])+'\n'
layouts=['tp8','dp8','owner_g8','owner_g4','cp8','cp4','cp2','cp1','pp8']
names=dict(tp8='TP8',dp8='DP8',owner_g8='Owner g8',owner_g4='Owner g4',cp8='CP-TP g8',cp4='CP-TP g4',cp2='CP-TP g2',cp1='CP-TP g1',pp8='PP8')
T=dict(agentx='AgentX',v31='TraceLab')
def op(r):return '1 s' if r['point']=='TTFT 1 s' else ('饱和' if r['point']=='saturation' else '观测峰')
def coords(r):return r['c_lo'] if r['c_lo']==r['c_hi'] else r['c_lo']+'–'+r['c_hi']
def rowsort(r):return (list(T).index(r['trace']),layouts.index(r['layout']),int(r['point']!='TTFT 1 s'))
def main():
    points=sorted(read('operating_points'),key=rowsort);det=sorted(read('decomposition_and_tiers'),key=rowsort)
    curves=read('curves');sched=read('scheduling');caps=read('cache_controls');cov=read('coverage_and_geometry');alts=read('alternative_points')
    cp=any(r['layout'].startswith('cp') for r in points);pp=any(r['layout']=='pp8' for r in points)
    line=[];add=line.append
    add('# MiniMax-M4 单节点独立 prefill')
    add('使用完整 AgentX 和 TraceLab v3.1，在同一模拟窗口比较完成请求率、首 token 延迟和实际执行的 prefill 成本。所有数值来自 CPU 事件模拟，采用 B200 内核计时与 B300 显存容量。输入包括命中的前缀。每个请求只在 P 侧产生首个 token，因此每用户速度及 TPOT p90 均为 NA。')
    add('[离线交互图](charts.html) · [逐点主曲线](curves.csv) · [操作点](operating_points.csv) · [逐请求语料与负载说明](../step0/FINAL.md) · [统一指标](../step0/metrics.md)')
    if not cp or not pp:add('**阶段结果**。'+('CP-TP 四档等待架构任务的正式通信测量。' if not cp else '')+('PP8 的 4K 对照已进入独立分析，8K 主线等待实测 NVLink 大消息。' if not pp else ''))
    add('## 相同延迟与饱和吞吐')
    for t in T:
        rr=[r for r in points if r['trace']==t]
        a=max((r for r in rr if r['point']=='TTFT 1 s'),key=lambda r:float(r['req_s_gpu']))
        b=max((r for r in rr if r['point']!='TTFT 1 s'),key=lambda r:float(r['req_s_gpu']))
        add(f"**{T[t]}** 在主线 8K 上限下的最高一秒交点为 {names[a['layout']]} 的 {fmt(a['req_s_gpu'],3)} req/s/GPU，此处 p90 为 {fmt(a['ttft_p90_s'])} s。饱和筛选后最高的是 {names[b['layout']]} 的 {fmt(b['req_s_gpu'],3)} req/s/GPU，其平均 TTFT 已达 {fmt(b['ttft_mean_s'],1)} s。")
    for t in T:
        rl=[r for r in alts if r['trace']==t and r['point']=='TTFT 1 s']
        if rl:
            x=max(rl,key=lambda r:float(r['req_s_gpu']))
            add(f"{T[t]} 的预算对照中，{names[x['layout']]}（{x['campaign']}）在一秒处达到 {fmt(x['req_s_gpu'],3)} req/s/GPU，p90 为 {fmt(x['ttft_p90_s'])} s。各策略的饱和点在预算敏感性表中列出。")
    add('横轴取实际完成率，曲线按闭环并发 C 排序。平均 TTFT 一秒取低负载侧首次向上跨越 1 s 的两个实测点，按均值线性插值，同一权重用于其余指标。饱和候选须同时满足关键计算资源忙碌率 ≥94%、两个一小时子窗完成率的差值绝对值 ≤全窗平均的 25%、终点最老未完成请求 <600 s。在候选中取距最高吞吐 2% 以内的最小 C。PP 的关键资源是最忙的流水段，其他布局使用同步迭代忙碌率。没有候选时单列观测峰。')
    for t in T:
        add('### '+T[t])
        rr=[r for r in points if r['trace']==t]
        add(table(['布局','操作点','并发 C','req/s/GPU','含缓存总 tok/s/GPU','原输出折算 tok/s/GPU','TTFT 均值 / p90 (s)','半窗速率差'],[
            [names[r['layout']],op(r),coords(r),fmt(r['req_s_gpu'],3),fmt(r['physical_total_tok_s_gpu'],0),fmt(r['original_io_equivalent_tok_s_gpu'],0),fmt(r['ttft_mean_s'])+' / '+fmt(r['ttft_p90_s']),fmt(r['half_drift_pct'],1)+'%'] for r in rr]))
    for t in T:
        for l in layouts:
            rr=[r for r in curves if (r['trace'],r['layout'])==(t,l) and r['ttft_mean_s']]
            if rr and not any(r['trace']==t and r['layout']==l and r['point']=='TTFT 1 s' for r in points):
                low=min(float(r['ttft_mean_s']) for r in rr);high=max(float(r['ttft_mean_s']) for r in rr)
                add(f"{T[t]} 的 {names[l]} 在扫描中平均 TTFT 范围为 {low:.2f}–{high:.2f} s，未观察到一秒交点。")
    add('闭环会话在窗口内依次进入长短不同的轮次，窗口选取会改变完成请求的构成。一秒交点没有施加半窗漂移过滤；特别是 TraceLab，各小时负载差异会传递到布局排名。原输出折算列给后续 P:D 配平使用，物理 P 端的吞吐按每请求一个输出 token 计。每 15 分钟的完成率、prompt 均值、实际计算量和 TTFT 可核对这一变化。[窗口分段](quarter_hours.csv)')
    peak=read('peak_sensitivity')
    if peak:
        add(table(['负载','布局','无筛选最高 req/s/GPU','该点 C / 半窗差','稳定门限 15% / 25% / 35% 的 req/s/GPU'],[
          [T[t],names[l],fmt(allr['req_s_gpu'],3),allr['c']+' / '+fmt(allr['half_drift_pct'],1)+'%',
            ' / '.join(next((fmt(p['req_s_gpu'],3) for p in peak if (p['trace'],p['layout'],p['cutoff'])==(t,l,cap)),'—') for cap in ['15','25','35'])]
          for allr in peak if allr['cutoff']=='observed max' for t,l in [(allr['trace'],allr['layout'])]]))
        add('在高并发下，计算资源可持续处于忙碌状态，而不同小时的请求大小和完成率仍有差异。稳定门限变化导致的饱和点跳转是有限 trace 的不确定性。[峰值与稳定性筛选](peak_sensitivity.csv)')
    add('## 调度、容量与未完成请求')
    add('TP8 的八卡协作处理同一批请求。DP8 的每个 rank 持有自己的请求，专家分布在八卡上。Owner g4/g8 同样按请求归属处理 attention，在宽度为 4/8 的组内做投影。CP-TP 把一个请求的新行分给八个 context rank，再在宽度为 g 的组内计算投影。PP8 把全部 68 层分布到八个流水段，逐微批传输激活。单节点比较的分母始终为八张 GPU。')
    add('主线按首个 prefill 的剩余行数短优先，同时对已开始的请求使用 SRPT。等待超过 10 s 的请求进入逾期队列，按到达顺序竞争下一次可执行的预算。轻载预算 2,048 行，积压从 16,384 增至 131,072 行时线性升至 8,192 行。owner 和 DP 按 rank 执行预算，TP/CP 按节点，PP 的预算覆盖一个微批并按流水深度均分，最小微批为 512 行。AgentX 保留父子关系和显式 join；两条 trace 都保留工具等待，树与系统空闲上限分别为 300 s、10 s。')
    add('初版沿用了共置解码的 KV 预算。DP8 每卡 9 GB 时，单个长请求自身就可能装不下，提升优先级也不能完成它。主线按 0.9 × 288 GB 减 16 GB 工作区和目标模型实际驻留权重确定 KV 容量，g8/g4/g2/g1 分别为 50.523/46.114/37.296/19.659 GB。此外，tier 读取期间请求暂时离开调度队列。读取一旦落地，worker 按原到达时间在逾期阶段也检查该请求；落地后再被逐出的请求重新进入逾期队列。旧预算只有 484,809 token 的物理空间。AgentX C4 的三个未完成请求已超过这一容量，最老的已等待 7,896 s。主线在这些条件下重新运行。[旧容量对照](capacity_before.csv) · [容量公式](memory.py) · [模拟器适配补丁](runtime.patch)')
    ctl=[]
    for t,l,c in [('agentx','owner_g8','320'),('v31','owner_g8','640'),('agentx','tp8','320')]:
        for key,label in [('production','主线'),('fifo','FIFO，固定 8K'),('fifo_budget','FIFO，负载预算'),('budget4k','短优先，4K 下限'),('short','短优先，4K 下限、2 s 强制'),('fair_long','短优先，60 s 强制'),('noshare','关闭跨流共享')]:
            r=next((r for r in curves+sched if (r['trace'],r['layout'],r['c'],r['campaign'])==(t,l,c,key)),None)
            if r:ctl.append([T[t],names[l],c,label,fmt(r['req_s_gpu'],3),fmt(r['ttft_mean_s']),fmt(r['oldest_unfinished_s'],1)])
    add(table(['负载','布局','C','策略','req/s/GPU','平均 TTFT (s)','终点最老未完成 (s)'],ctl))
    add('短优先的收益取决于输入、缓存命中和每轮预算。AgentX 的 owner g8 在 C320 把轻载预算提高到 4K 后平均延迟下降；同一设置对已频繁触及 8K 上限的 TP8 影响很小。调度时限触发的是入队优先级，实际 TTFT 还包含前序逾期工作、分层读取和计算。超载点保留在主曲线上。六小时复跑继续跟踪三小时时尚未完成的相同请求 ID。[全部调度对照](scheduling.csv) · [六小时跟踪](fairness_followup.csv)')
    ff=read('fairness_followup');before=read('fairness_before')
    if ff and before:
        add(table(['TP8 压力点','三小时未完成','其中等待已超 60 s','到六小时仍未完成，原实现','到六小时仍未完成，修复后'],[
            [T[r['trace']]+' C'+r['c'],r['at_3h'],r['over_60s_at_3h'],next(b['remaining_6h'] for b in before if (b['trace'],b['c'])==(r['trace'],r['c'])),r['remaining_6h']] for r in ff]))
    if points and 'extra_cross_candidate_tok_per_req' in points[0]:
        add('AgentX 的跨流声明可与命中逐请求核对。下表只计超过本流可复用长度的额外部分。完成集合由实际回放决定，因此关闭共享前后的闭环吞吐变化还包含集合变化。')
        add(table(['布局','点','额外声明 tok/请求','实际额外命中 tok/请求','额外前缀兑现率'],[[names[r['layout']],op(r),fmt(r['extra_cross_candidate_tok_per_req'],0),fmt(r['extra_cross_hit_tok_per_req'],0),fmt(r['extra_cross_recovery_pct'],1)+'%'] for r in points if r['trace']=='agentx']))
    audit=read('owner_moe_reconciliation')
    if audit:
        add('## Owner 专家并行网格的逐步核验')
        add('AgentX C1024 的满步在八个 owner 上各执行 8192 行，节点分母为 65536 行。MegaMoE 接收最忙 owner 的 8192 行，账本按 64 个 MoE 层累计。原建表代码把每个 owner 的上限再次除以投影组宽，g8 只查到 1024 行、g4 只查到 2048 行；g8 在 8192 行处从窄网格外推成 2097.28 µs/层。修正后查得实测 3385.25 µs/层，计算为 3385.25 × 64 / 8192 = 26.447 GPU·s/百万 token。')
        add(table(['AgentX C1024','版本','窗口步数','MoE 外推步数','MegaMoE GPU·s/1M','gate','合计'],[[('g4' if 'g4' in r['run'] else 'g8'),('修复后' if 'corrected' in r['version'] else '修复前'),r['iters'],r['extrapolated_moe_iterations'],fmt(r['moe_kernel_gpu_s_1M'],3),fmt(r['gate_gpu_s_1M'],3),fmt(r['total_moe_gpu_s_1M'],3)] for r in audit]))
        example=read('owner_saturation_example')
        if example:
            e=example[0]
            add(f"最终选择的饱和运行 {e['run']} 在第 {e['iter_id']} 步处理 {int(e['executed_node_tokens']):,} 个节点 token，MegaMoE 收到 {int(e['logged_moe_rows_per_rank']):,} 行/rank。64 层 MegaMoE 耗时 {fmt(e['step_mega_ms'],3)} ms，gate 耗时 {fmt(e['step_gate_ms'],3)} ms，同步整步 {fmt(e['step_total_ms'],3)} ms。窗口全部 {int(e['iters']):,} 步中，MoE 越界步数为 {e['extrapolated_moe_iterations']}，含 gate 的 MoE 为 {fmt(e['total_moe_gpu_s_1M'],3)} GPU·s/1M。")
        add('同一修复同时扩大了投影组的行数上限，八个 owner 各有 8192 行时，g8 投影路径按节点 65536 行计价。独立通信在 128 Ki 前缀的该形状上从 81.6 修正为 336.3 ms，MoE 保持 219.5 ms。Step 2 的 238 份 owner decode 日志共有 1,343,156 个记录步，最大 225 行/rank，越界步数为零。已核查的 cx-scale prefill 和 corrected_prefill 各有 31 和 2 个运行越界；已查的 scale decode 均在网格内。此处统计截至 00:15 PST 的已完成运行。[全部饱和迭代与耗时（压缩 CSV）](owner_saturation_steps.csv.gz) · [逐步样本](owner_moe_steps.csv) · [窗口对账](owner_moe_reconciliation.csv) · [跨任务影响清单](owner_external_impact.csv) · [修复补丁](owner_grid.patch)')
    add('## 每百万实际 prefill token 的八卡时间')
    add('每行以窗口内实际执行的 prefill token 为分母。DP 与 owner 的并行子树取各 rank 时间的平均值，同步迭代时长减该均值计入 rank 等待。MoE 内部的通信及专家不均衡包含在 MoE 内核成本中。PP 逐段积分，同一微批的 token 在八段间平均计数，任一段工作期间其他段空闲的时间计入气泡。所有段都空闲、仅传激活的时间独立列出。')
    add(table(['负载','布局','点','总 GPU·s','空闲','rank 等待','流水气泡 / 仅传输','MoE','GEMM','index logits / select','MSA2','独立集合通信','KV 等'],[
        [T[r['trace']],names[r['layout']],op(r),fmt(r['total'],1),fmt(r['idle'],1),fmt(r['rank_wait'],1),fmt(r.get('stage_bubble',0),1)+' / '+fmt(r.get('pipe_transfer_only',0),1),fmt(r['MoE'],1),fmt(r['GEMM'],1),fmt(r['index logits'],1)+' / '+fmt(r['index select'],1),fmt(r['MSA2 attention'],1),fmt(r['collectives'],1),fmt(r['KV / norm / other'],1)] for r in det]))
    add('AgentX 在同一秒交点，DP8 的八卡同步等待明显高于 TP8。足够多的独立请求填满各 rank 后，DP 的每百万 token 成本下降。TraceLab 的完成请求拥有大量缓存前缀，每卡含缓存 tok/s 可能达数十万；计算效率的分母使用真正执行的 prefill token，二者不可互换。[分解与分层数据](decomposition_and_tiers.csv)')
    if any(r['layout']=='pp8' for r in det):
        rs=[r for r in det if r['trace']=='agentx' and r['layout']=='pp8']
        if rs:add('PP8 内部没有同步 attention rank。用八段独立日志区分流水气泡、全部段一起空闲和仅传激活。AgentX 在'+ '、'.join(f"{op(r)} 点的气泡占八卡时间 {100*float(r['stage_bubble'])/float(r['total']):.1f}%，激活发送 {float(r['pipe_send_GBps_gpu']):.2f} GB/s/GPU" for r in rs)+'。')
    from ideal_report import section as ideal_section
    line.extend(ideal_section())
    add('## 前缀驻留、搬运与主机限制')
    add('主线每卡配置 600 GB DRAM（50 GB/s）和 2 TB SSD（10 GB/s）。HBM 被逐出的前缀进入独占式 DRAM，DRAM 的受害条目进入 SSD。读排队预算为 1 s，超过预算时允许调度器略过该请求。命中比例以完成请求的完整 prompt 为分母。按请求最终使用的 tier、实际从该层加载的 token 以及层间交接记录分配 credit，四类合计 100%。')
    add(table(['负载','布局','点','HBM / DRAM / SSD 命中 (%)','需计算 (%)','HBM 等效复用 / 新 KV 写','DRAM 读 / 写','SSD 读 / 写','PCIe H2D / D2H (%)'],[
        [T[r['trace']],names[r['layout']],op(r),' / '.join(fmt(r[k+'_pct'],1) for k in ['hbm','dram','ssd']),fmt(r['miss_pct'],1),fmt(r['hbm_hit_equiv_GBps_gpu'])+' / '+fmt(r.get('executed_kv_write_GBps_gpu')),fmt(r['dram_read_GBps_gpu'])+' / '+fmt(r['dram_write_GBps_gpu']),fmt(r['ssd_read_GBps_gpu'])+' / '+fmt(r['ssd_write_GBps_gpu']),fmt(r['pcie_h2d_pct'],1)+' / '+fmt(r['pcie_d2h_pct'],1)] for r in det]))
    if cp:add('CP 的活跃请求在八个 rank 上计算，完成后只有一个 owner 保留完整 KV。独立 CP 前端只有一个调度分区。主线为它汇总八个 owner 的主机容量，每次读取按一份 KV 和一个端口计时，然后另计八卡前缀广播。单端口排队是保守假设，八个端口完全并行的敏感性单独计算。')
    add('表中带宽均为每卡十进制 GB/s。HBM 等效复用由命中 token × 缓存副本字节数换算。新 KV 写由实际执行的行数 × 活跃布局的 KV 字节数换算。两列分别描述缓存复用与新 KV 的逻辑写入，稀疏注意力的物理 HBM 事务还取决于缓存行和片上复用。HBM 因缓存 DMA 发出的读等于 DRAM 写，收到的写等于 DRAM 读加 SSD 读。DRAM 到 SSD 的受害写不穿过 GPU。写入字节由 retain 增量计，当前模型未将写通道排队加入执行关键路径。该限制对接近 50 GB/s 的 TP8 尤其重要。')
    add('TraceLab 的 TP8 在饱和点有明显的主机读取负载，SSD 和 DRAM 均有贡献。owner 的 KV 按请求归属留在一张卡上，传输开销明显较小。关闭 host 或缩小 DRAM 后，即使在相同并发，重算、服务时间和实际吞吐都会变化。[HBM-only、32/150/600 GB DRAM 对照](cache_controls.csv)')
    cf=[]
    for t,l,c in [('agentx','tp8','320'),('v31','tp8','640'),('agentx','owner_g8','320')]:
        for v,vname in [('hbm','仅 HBM'),('dram32','32 GB'),('dram150','150 GB'),('production','600 GB')]:
            r=next((k for k in caps if (k['trace'],k['layout'],k['c'],k['campaign'])==(t,l,c,v)),None)
            if r:cf.append([T[t]+' '+names[l],c,vname,fmt(r['req_s_gpu'],3),fmt(r['ttft_mean_s']),fmt(r['miss_pct'],1),fmt(r['ssd_read_GBps_gpu'])])
    add(table(['负载与布局','C','DRAM/GPU','req/s/GPU','平均 TTFT (s)','未命中 (%)','SSD 读 GB/s/GPU'],cf))
    bw=read('host_bandwidth')
    if bw:
        br=[]
        for t,l,c in [('agentx','tp8','256'),('v31','tp8','640'),('agentx','owner_g8','1024')]:
            subset=[z for z in bw if (z['trace'],z['layout'],z['c'])==(t,l,c)]
            br.append([T[t]+' '+names[l],c,*[next((fmt(z['req_s_gpu'],3)+' / '+fmt(z['ttft_mean_s']) for z in subset if z['campaign']==v),'—') for v in ['production','dram_half','ssd_half','tier_double']]])
        add(table(['同容量，每格 req/s/GPU / 平均 TTFT (s)','C','DRAM 50、SSD 10','仅 DRAM 降至 25','仅 SSD 降至 5','两者带宽加倍'],br))
        add('AgentX TP8 对读带宽有可见响应，owner g8 在相同测试中的变化较小。TraceLab TP8 的高通道占用值得关注，但在这一闭环 C640 对照中，同时加倍带宽未提高完成率。完成请求的构成和缓存保留顺序会随 I/O 到达时刻改变，平均占用率本身不足以认定带宽是唯一瓶颈。[只改带宽的对照](host_bandwidth.csv)')
    add('## 长新输入对延迟和算力的贡献')
    add('按原 trace 扣除可共享前缀后的新输入分箱。下表长请求阈值为 32,768 token。计算占比按迭代和实际请求 ID 联结，混合迭代按各类执行的行数分摊内核 GPU 时间。区间下界只计全部行都来自长请求的迭代；上界计所有包含长请求的迭代。等待与空闲不分摊给请求。')
    add(table(['负载','布局','点','请求 (%)','执行 token (%)','TTFT 总和 (%)','内核 GPU·s (%)','算力下界–上界 (%)'],[
        [T[r['trace']],names[r['layout']],op(r),fmt(r['tail_pct_req'],1),fmt(r['tail_pct_processed'],1),fmt(r['tail_pct_sum_ttft'],1),fmt(r['tail_compute_pct'],1),fmt(r['tail_compute_lower_pct'],1)+'–'+fmt(r['tail_compute_upper_pct'],1)] for r in det]))
    tail0=[r for r in read('source_tail') if r['declared_new']=='≥32k']
    if tail0:add('若按各原始请求仅计一次，'+ '，'.join(f"{T[r['trace']]} 的长请求占 {fmt(r['pct_requests'])}%，占声明新输入 {fmt(r['pct_new'])}%" for r in tail0)+'。[原始语料分箱](source_tail.csv)')
    add('在一秒点，长 AgentX 请求仅占约 2%，但在基础布局上占约四分之一到三分之一的内核算力。排队主导饱和 TTFT 时，长请求对 TTFT 总和的贡献会向请求数占比靠近。两条 trace 在不同并发释放的会话轮次也不同，不能把饱和点请求占比的变化全部归因于调度策略。[各并发的四个新输入分箱](tail.csv)')
    add('## 代表形状、计时下界与外推')
    shape=defaultdict(list)
    for f in sorted(D.glob('kernel_shapes*.csv')):
        for r in csv.DictReader(f.open()):shape[(r['layout'],r['prefix'],r['chunk'],r['requests'])].append(r)
    rg=[]
    for l in layouts:
        if not any(k[0]==l for k in shape):continue
        rec=[names[l]]
        for prefix,chunk,n in [(65536,512,1),(131072,2048,1),(262144,8192,1),(458752,512,1),(131072,512,8)]:
            data=shape.get((l,str(prefix),str(chunk),str(n)),[])
            rec.append(fmt(data[0]['iteration_ms'],1) if data else '—')
        rg.append(rec)
    add(table(['布局','512 @ 64 Ki','2,048 @ 128 Ki','8,192 @ 256 Ki','512 @ 448 Ki','8×512 @ 128 Ki'],rg))
    add('上表单位为 ms。TP/DP/CP 取一次同步迭代的关键路径；PP 取单个微批在八段的核时间之和，未加入七次链路传输，其吞吐由流水线中瓶颈段决定。单请求在 owner/DP 中只落一个请求拥有者，8 请求形状均匀分配。CP 首个新块计入缓存前缀广播。')
    breakdown=[]
    for l in layouts:
        rs=shape.get((l,'131072','2048','1'),[])
        if not rs:continue
        parts=defaultdict(lambda:[0.,0.])
        for r in rs:
            kk=r['kernel'];parts[kk][0]+=float(r['critical_ms']);parts[kk][1]+=float(r['reference_floor_ms'] or 0)
        for k,(ms,low) in sorted(parts.items(),key=lambda x:-x[1][0])[:3]:breakdown.append([names[l],k,fmt(ms),fmt(low) if low else '—',fmt(ms-low) if low else '—'])
    add(table(['2K 新行 @ 128 Ki','主耗时内核','关键路径 ms','参考下界 ms','差值 ms'],breakdown))
    add('下界采用 B200 稠密峰值 FP8 4.5 PF/s、BF16 2.25 PF/s、FP4 index logits 的乐观峰值 9 PF/s、HBM 8 TB/s 和 NVLink 单向 900 GB/s。独立 GEMM、MegaMoE 取本地字节与算术时间的较大值。MegaMoE 的权重为 MXFP4，激活为 MXFP8，计算下界采用 FP8 峰值。稀疏 attention 和 index logits 只计算术下界，以免将跨 query 重用的 KV 字节重复作为必读量。集合通信按平均 rank 的必需载荷换算。对每个可计算下界的形状保留带符号差值，便于检查公式和外推。其余缺少独立工作量的槽留空。')
    floors=read('attention_measured_floors')
    if floors:
        f=floors[0]
        add(f"独立 attention lane 已对 {len(floors)} 个实际工作形状记录冷缓存 B200 结果。例如 {f['deployment']} 的 {f['rows']} 行、结束上下文 {f['end_context']}，原始内核 {fmt(f['before_us'],1)} µs、优化后 {fmt(f['after_us'],1)} µs，随机选页 gather 为 {fmt(f['selected_page_gather_us'],1)} µs，连续表面下界 {fmt(f['flat_surface_us'],1)} µs。这组数据来自已有 CUPTI 实验，CPU 部署扫描不产生新的硬件测量。[逐形状测量](attention_measured_floors.csv)")
    add('计时覆盖按已归入 kernel 的 GPU 时间加权。外推标志来自真实执行路径上的 L1 缓存查询，覆盖率为零的占位与网格内插值分开记录。Owner 的 EP 网格按每个 rank 建表，投影及相关集合通信按投影组的总行数建表。部分不均衡形状中，dense MLP 按组内最大 shard 填充，通信查询的行数可能超过请求的实际行数。宽网格中估算的端点在预算表中另行标识。下面给出各布局操作点端点的范围。')
    cr=[]
    for l in layouts:
        rr=[r for r in cov if r['layout']==l]
        if rr:
            x=[float(r['extrapolated_kernel_gpu_pct']) for r in rr];z=max(float(r['uncovered_kernel_gpu_pct']) for r in rr)
            cr.append([names[l],fmt(min(x),2)+'–'+fmt(max(x),2),fmt(z,2)])
    add(table(['布局','网格外推的内核 GPU 时间 (%)','缺少覆盖的占位时间，最大 (%)'],cr))
    if alts:
        add('同一架构保留 8K 的内核配置，把每个 owner 的调度上限收紧到 1K 或 2K，可以观察覆盖和结果对请求分批的依赖。PP8 另列 4K even 微批的扫描。按相同规则提取下表。')
        add(table(['负载','布局','预算对照','一秒 req/s/GPU','饱和或观测峰 req/s/GPU'],[[T[t],names[l],v,*(next((fmt(r['req_s_gpu'],3) for r in alts if (r['trace'],r['layout'],r['campaign'])==(t,l,v) and (r['point']=='TTFT 1 s')==low),'—') for low in (True,False))] for t,l,v in sorted({(r['trace'],r['layout'],r['campaign']) for r in alts})]))
    pp4=read('pp4k_cost_and_tiers')
    if pp4:
        add(table(['PP8，4K 微批','点','GPU·s/1M','流水气泡','全空闲','仅传激活','长请求的请求 / 算力占比','DRAM / SSD 读 GB/s/GPU'],[
          [T[r['trace']],op(r),fmt(r['total'],1),fmt(r['stage_bubble'],1),fmt(r['idle'],1),fmt(r['pipe_transfer_only'],2),
           fmt(r.get('tail_pct_req'),1)+'% / '+fmt(r['tail_compute_pct'],1)+'%',fmt(r['dram_read_GBps_gpu'])+' / '+fmt(r['ssd_read_GBps_gpu'])] for r in pp4]))
        add('[PP8 4K 的完整算力及缓存分解](pp4k_cost_and_tiers.csv)')
    add('[逐内核槽时间和覆盖](kernel_shapes.csv) · [实跑形状和外推归因](coverage_and_geometry.csv) · [预算敏感性](alternative_curves.csv) · [预算对照覆盖](alternative_coverage.csv)')
    from budget_report import section
    line.extend(section())
    add('## 适用范围与复现')
    add('PP4×2 的每台四卡副本必须容纳全部目标权重；即使均匀分配也超过 B300 每卡 288 GB。按 PP 架构的实际四段布局，权重为 305.2/391.1/391.1/393.9 GB，尚未计工作区和 KV，因此不画该布局的曲线。')
    add('后续需补 B300 计时、剩余不均衡 owner 形状的精确通信测点，以及有真实路由分布的 M4 语料。当前专家路由借用 DeepSeek-V4.1-Flash 的路由分布；全部内核由模拟器按定价 DB 及其缓存计价，网格外由内核的 off_grid 模式外推。独立 P 模拟也不含真实 decode 占用及 P:D 网络竞争。对于目标为端到端每用户速度的部署，需与 Step 2 及真实 PD 回放共同验证。')
    add('[复现步骤及冻结版本](REPRODUCE.md) · [全部运行清单](run_manifest.csv) · [操作点选择和聚合](summarize.py) · [逐 rank 与缓存账本](ledger.py)')
    (D/'FINAL.md').write_text('\n\n'.join(line)+'\n')
if __name__=='__main__':main()
