"""Describe the method v6 reference and the observed block-by-block gaps."""
from report import read,table,T,fmt,names,op
def section():
    ideal=read('ideal_points');diff=read('ideal_comparison')
    if not ideal or not diff:return []
    s=['## 无限 HBM 与理想八卡扩展',
       '按方法 v6，在一台虚拟设备上执行 MiniMax-M4 的 68 层单卡完整目标模型，采用 B200 EP1 实测内核。同一微批每个内核的执行用时除以 8，成本乘 8 张卡。单设备拥有 20 PB 逻辑 HBM，同流与显式跨流的前缀均留在本地，阶段间和 rank 间通信为零。用相同的闭环 trace 和窗口，使用 65,536 行的固定节点上限（8 × 8192）和 SRPT 选择一秒及饱和样本。理想服务成本只累计工作期间的内核 GPU 秒，主动等工具或等新请求的时间从参考成本中剔除。',
       table(['理想设备，8 卡计费','点','并发','req/s/GPU','八卡 GPU·s/1M','MoE','GEMM','index logits / select','MSA2','KV 等','L1 网格外 / 解析计价 (%)'],[[T[r['trace']],op(r),r['c_lo']+'–'+r['c_hi'],fmt(r['req_s_gpu'],3),fmt(r['total'],1),fmt(r['MoE'],1),fmt(r['GEMM'],1),fmt(r['index logits'],1)+' / '+fmt(r['index select'],1),fmt(r['MSA2 attention'],1),fmt(r['KV / norm / other'],1),fmt(r.get('packed_native_extrap_pct'),2)+' / '+fmt(r.get('packed_analytic_pct'),2)] for r in ideal])]
    s.append('未实测的大形状使用独立的分析计价库。算量受限时从同形状族最大实测行上增加 ΔFLOPs / 持续吞吐，B200 FP8 采用 2526 TFLOP/s，BF16 采用 1403 TFLOP/s。带宽受限的行同时受锚点有效字节带宽约束。测量库保持只读，独立计价表列出每个形状锚点、字节、FLOP 和外推规则。[逐形状模型](ideal_pricing.csv)')
    holdout=next((r for r in read('profile_holdout') if r['family']=='ideal EP1' and r['kind']=='mega_moe' and r['rows']=='16384'),None)
    if holdout:
        s.append(f"用于检查外推误差的一次独立补测中，8K 锚点对 16,384 行 EP1 MegaMoE 的预测为 {fmt(holdout['previous_estimate_ms'],3)} ms/层，B200 实测 {fmt(holdout['measured_ms'],3)} ms/层，原预测偏低 {fmt(-float(holdout['estimate_minus_measured_pct']),1)}%。最终定价表纳入独立 B200 大批测量；65,536 行的计价类型与前后变化见 [更正记录](IDEAL_CHANGELOG.md)。[新实测对先前预测的检验](profile_holdout.csv)")
    k=next((r for r in read('ideal_pricing') if r['kind']=='mega_moe' and r['rows']=='65536'),None)
    if k:s.append(f"当前 65,536 行 EP1 MegaMoE 为 {fmt(k['time_ms'],3)} ms/层，计价依据为 {k['rule']}，支撑测点为 {k['measured_anchor']} 和 {k['second_measured_shape']} 行。EP1 和真实 EP8 的专家驻留数量及 kernel 布局不同；当实测 EP1 每个 token 的成本较高时，保留这一反例。[实测来源](ideal_ep1_anchors.csv)")
    s.append('闭环轨迹提供 TTFT 和请求率。为区分有限并发形成的小批与内核本身的成本，再取该操作点窗口中实际完成的请求，保留各自的可复用前缀和新行，把新行顺序装入 65,536 行微批。跨微批的请求继续使用已更新的上下文。上述成本表和横向堆叠图使用这个满批参考；对应的闭环实际装批成本保存在 realized_* 列。')
    s.append(table(['负载','点','完美装批的满步 token (%)','满批 / 闭环 MoE','满批 / 闭环总成本','满批服务上限 (req/s/GPU)'],
              [[T[r['trace']],op(r),fmt(r['full_token_pct'],2),fmt(r['MoE'],2)+' / '+fmt(r['realized_MoE'],2),fmt(r['total'],2)+' / '+fmt(r['realized_total'],2),fmt(r.get('packed_service_req_s_gpu'),3)] for r in ideal]))
    for r in ideal:
        if r['point']=='observed peak' and r.get('window_peak_c'):
            s.append(f"{T[r['trace']]} 的理想闭环没有同时满足忙碌度、子窗漂移和等待年龄条件的饱和点。表中列出稳定候选的最高吞吐 {fmt(r['req_s_gpu'],3)}。不筛选时 C{r['window_peak_c']} 的窗口最高值为 {fmt(r['window_peak_req_s_gpu'],3)} req/s/GPU，两半窗漂移 {fmt(r['peak_half_drift_pct'],1)}%。满批服务上限以同一组请求数除以其计算 GPU 秒，不能作为带工具等待的稳态吞吐。")
    real_sat=next((r for r in read('decomposition_and_tiers') if r['trace']=='agentx' and r['layout']=='owner_g8' and r['point']=='saturation'),None)
    ideal_sat=next((r for r in ideal if r['trace']=='agentx' and r['point']=='saturation'),None)
    if real_sat and ideal_sat:
        s.append(f"在 AgentX 饱和窗口，满批 EP1 的 MoE 含 gate 为 {fmt(ideal_sat['MoE'],3)} GPU·s/百万 token，真实 owner g8 的 EP8 为 {fmt(real_sat['MoE'],3)}。两者的有效内核不同：EP1 单卡持有 384 个 routed 专家，EP8 每卡持有 48 个。实测 EP8 在 8192 行/rank 的 MegaMoE 为 3.38525 ms/层；理想单设备的八倍时钟与八卡计费抵消，不会提升其单卡内核每个 token 的效率。")
    groups=['MoE','GEMM','index logits','index select','MSA2 attention','collectives','KV / norm / other','rank_wait','stage_bubble','pipe_transfer_only','idle']
    labels={'rank_wait':'同步等待','idle':'整机空闲','stage_bubble':'流水气泡','pipe_transfer_only':'仅传激活','collectives':'独立集合通信'}
    rows=[]
    for r in diff:
        if r['layout']=='ideal':continue
        largest=sorted(((float(r['delta_'+k]),labels.get(k,k)) for k in groups),reverse=True)[:2]
        rows.append([T[r['trace']],names[r['layout']],op(r),fmt(r['total'],1),fmt(r['delta_total'],1),'，'.join(f'{k} {v:+.1f}' for v,k in largest)])
    s.append(table(['负载','布局','点','实际 GPU·s/1M','相对理想增量','增量最大的两项 (GPU·s/1M)'],rows))
    s.append('分母为各自窗内实际执行的 prefill token。不同布局会改变重算量、微批形状和闭环完成样本，某个内核组的差值可以为负。两种视图分别按内核功能和模型 worklet 归因；融合通信保留在所属内核中。带符号的逐块差值之和等于总差。[横向堆叠图](charts.html#ideal) · [理想操作点](ideal_points.csv) · [逐块差与 worklet 分解](ideal_comparison.csv) · [独立设备运行](ideal_curves.csv)')
    exceptions=read('ideal_exceptions')
    if exceptions:
        by_kind=sorted({r['block'] for r in exceptions})
        sample=[max((r for r in exceptions if r['block']==k),key=lambda r:float(r['delta'])) for k in by_kind]
        s.append('每个布局、负载和操作点都逐块核算。下表取每个内核组中理想值超过实际值最多的一项；完整表保留全部差值。算术工作为 GFLOP/token，字节为 MB/token，吞吐取该组的总算量除以总 GPU 秒。')
        s.append(table(['组','最大正差所在点','理想 / 实际 GPU·s','理想 / 实际 GFLOP','理想 / 实际 MB','理想 / 实际 TFLOP/s','主要贡献内核'],
              [[r['block'],T[r['trace']]+' '+names[r['layout']]+' '+op(r),fmt(r['ideal_gpu_s'],2)+' / '+fmt(r['real_gpu_s'],2),fmt(r['ideal_gflop_per_token'],2)+' / '+fmt(r['real_gflop_per_token'],2),fmt(r['ideal_MB_per_token'],2)+' / '+fmt(r['real_MB_per_token'],2),fmt(r['ideal_effective_tflops'],0)+' / '+fmt(r['real_effective_tflops'],0),r['top_kind']] for r in sample]))
        s.append('GEMM 的行均算量在同一模型下基本一致，差异来自 EP1 未分片矩阵与实跑分片或微批矩阵的有效吞吐。index logits 随实际参与检索的前缀长度增加，index select 还要读写候选；重算较短前缀和闭环样本变化都会改变每个执行 token 的工作量。MSA2 的差值同时包含每行所查 KV 量和 kernel 形状效率。逐点文件给出每种 kernel 的时间、算量和字节，可区分工作量变化与同等算量下的效率差。')
    matched=read('ideal_matched_deltas')
    if exceptions and matched:
        same=[]
        for r in sample:
            x=next((v for v in matched if v['trace']==r['trace'] and v['layout']==r['layout'] and v['block']==r['block'] and (v['point']=='TTFT 1 s')==(r['point']=='TTFT 1 s')),None)
            if x:same.append([r['block'],T[r['trace']]+' '+names[r['layout']],fmt(x['ideal_minus_actual'],2),fmt(x['cohort_delta'],2),fmt(x['same_request_residual'],2)])
        s.append('对同一实际布局完成的请求再做满批回放，总差可以拆成“独立理想样本减同请求理想样本”与“同请求理想成本减实际成本”。后一项仍包含有限缓存重算、跨窗在途工作和形状效率，不能完全归因于 kernel。')
        s.append(table(['组','负载与布局','总差','完成请求集合差','同请求剩余差，GPU·s/1M'],same))
    gemms=read('ideal_gemm_shapes')
    if gemms:
        a=next(r for r in gemms if r['slot']=='QKV and index projection' and int(r['m'])==8192)
        b=next(r for r in gemms if r['slot']==a['slot'] and int(r['m'])==65536)
        s.append(f"单卡 EP1 的四种主投影 GEMM 已有直接测至 65,536 行的 B200 数据。以 (n,k)=({a['n']},{a['k']}) 的 QKV/index 投影为例，8,192 行实测 {fmt(a['time_ms'],3)} ms、{fmt(a['tflops'],0)} TFLOP/s；65,536 行实测 {fmt(b['time_ms'],3)} ms、{fmt(b['tflops'],0)} TFLOP/s。该大批耗时有直接测量。按模型定义，全设备八倍扩展不会改变所用单卡内核自身的 TFLOP/s。[四种 GEMM 的实测形状](ideal_gemm_shapes.csv)")
    s.append('[同一完成请求集合的完美装批对照](ideal_matched.csv) · [请求集合与剩余差](ideal_matched_deltas.csv) · [全量逐块校验](ideal_sanity.csv) · [超过 1% 且超过 0.05 GPU·s 的差值及贡献内核](ideal_exceptions.csv) · [逐内核工作量与有效吞吐](ideal_kernel_evidence.csv) · [闭环装批操作点](ideal_closed_loop_points.csv)')
    budget=read('ideal_budget_sanity')
    if budget:
        negatives=[r for r in budget if r['ideal_above']=='True']
        out=[]
        for k in sorted({r['block'] for r in negatives}):
            x=max((r for r in negatives if r['block']==k),key=lambda r:float(r['delta']))
            out.append([k,T[x['trace']],names.get(x['layout'],'PP8 even'),x['budget'],op(x),fmt(x['ideal_gpu_s'],2),fmt(x['actual_gpu_s'],2),fmt(x['delta'],2)])
        s.append(f"固定预算扫描另有 {len(budget):,} 项逐块比较，下面列出每组理想值高于实际值最多的操作点。其余各点的 GFLOP/token、字节/token 和主要 kernel 见逐项文件。[全部固定预算校验](ideal_budget_sanity.csv) · [固定预算例外的核算](ideal_budget_exceptions.csv)")
        if out:s.append(table(['组','负载','布局','预算','点','理想','实际','差，GPU·s/1M'],out))
    return s
