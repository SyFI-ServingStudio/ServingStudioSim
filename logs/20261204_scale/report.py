"""Generate the Chinese report exclusively from frozen result tables."""
import csv,json
from pathlib import Path
from prepare import D,S
from summarize import summarize
def read(n):return list(csv.DictReader((D/n).open()))
def f(v,n=1):
    return '—' if v is None or v=='' else f'{float(v):,.{n}f}'
def label(l):return {'owner_g8':'owner g8','owner_g4':'owner g4','tp8':'TP8 attention','dp8':'DP attention'}[l]
def main():
    points,cross,knees=summarize()
    ax=lambda r:r['trace']=='agentx' and int(r['k'])==8 and r['reach']=='bracket'
    best=max((r for r in cross if ax(r) and r['ep']>8),key=lambda r:r['out_tok_s_gpu'])
    base=next(r for r in cross if ax(r) and r['ep']==8)
    ratio=best['out_tok_s_gpu']/1589
    permitted=max((r for r in cross if r['trace']=='agentx' and r['k']==8 and 'best_ge100_output' in r),key=lambda r:r['best_ge100_output'])
    lines=['# MiniMax-M4 在 GB300 NVL72 上的解码前沿','']
    def add(v=''):lines.append(v)
    add('> **计价口径（2026-12-05 复跑）。** 全部运行改用借用的 DeepSeek-V4.1-Flash 路由，并由模拟器按定价 DB（本树实测 DB 合并 borrowed-routing 补测）及其缓存计价。EP16/32/64 的 MegaMoE 按真实宽度组直方图折叠到 8 卡实测装置（rig 键）查表，网格外由内核 off_grid 模式外推；原进程内曲线适配器已删除。下文涉及代理曲线、配对照和反事实的表格（kernel_curves、overlap、counterfactual、method.md）是此前的 GPU 证据与旧口径分析，不再进入计价。')
    add()
    if (D/'HANDOFF.md').exists():
        add('> 本次扫描已在交接检查点暂停。下文的前沿和交点仅覆盖已归约的负载。剩余坐标见 [交接记录](HANDOFF.md) 和 [逐项核对](validation.json)。')
        add()
    elif not (D/'campaign.closed').exists():add('> 扫描进行中。本快照只含已完成且通过对应检查的坐标，交点会随补点更新。');add()
    def table(head,rows):
        add('| '+' | '.join(head)+' |');add('| '+' | '.join('---' for _ in head)+' |')
        for row in rows:add('| '+' | '.join(map(str,row))+' |')
        add()
    add(f"完整 AgentX、DSpark k8、每用户 100 tok/s 时，已取得插值交点的布局中以 **EP{best['ep']} {label(best['layout'])}** 的输出吞吐最高，估计为 **{f(best['out_tok_s_gpu'])} 输出 tok/s/GPU**，含缓存输入的总吞吐为 {f(best['logical_tok_s_gpu'],0)} tok/s/GPU，D 端成本为 {f(best['usd_1k_req'],3)} 美元/千请求。对应单节点 EP8 owner g8 的同速插值为 {f(base['out_tok_s_gpu'])}，扩展后为其 {f(best['out_tok_s_gpu']/base['out_tok_s_gpu'],2)} 倍。相对 M4 技术报告图 1 的 1,589 个解码 tok/s/chip，这个 **ESTIMATED** 交点为 {f(ratio,2)} 倍。")
    add();add(f"若部署要求是**每用户至少 100 tok/s**，当前通过核查的实际负载点中，EP{permitted['ep']} {label(permitted['layout'])} 在 c{permitted['best_ge100_c']} 达到 **{f(permitted['best_ge100_output'])} 输出 tok/s/GPU**，用户速度 {f(permitted['best_ge100_user'])}，逻辑总率 {f(permitted['best_ge100_total'],0)} tok/s/GPU，成本 {f(permitted['best_ge100_usd_1k_req'],3)} 美元/千请求。非支配前沿可能在速度仍大于 100 时到达最高吞吐，增大并发后两个指标会同时下降。因此单列等速插值与满足服务门槛的观测点。")
    add();add('所有宽 EP 结果都是 CPU 事件仿真，采用八卡 B200 核计时和 B300 预设的显存。每个 EP 组均在单一 NVL72 域内。报告图 1 给出 Ascend 950DT 的解码吞吐，脚注将 NVIDIA 对照归于 InferenceX；§3.3.3 的 EP16 是 AFD 的 FFN 分组。论文没有给出足以重建图 1 全部负载、分位数和执行配置的细节。这里将输出率和 1,589 并列，逻辑总率另列。比较的证据限于各自的运行条件。[论文图 1 与 §3.3](../../../wt-minimax-m4/tmp/m4.pdf) · [离线交互图](charts.html) · [全部坐标](points.csv)')
    add();add('## 在每用户 100 tok/s 处比较');add()
    for trace,desc in [('agentx','AgentX'),('v31','TraceLab v3.1')]:
        add('**'+desc+'，k8。** 并发列给出插值两端的实跑并发。若整条非支配前沿都高于 100，最后一列给出满足门槛的最高观测输出率和该点速度。');add()
        rows=[]
        for r in sorted((x for x in cross if x['trace']==trace and x['k']==8),key=lambda x:(x['ep'],x['layout'])):
            fallback='—'
            if r['reach']!='bracket' and 'best_ge100_output' in r:
                fallback=f"{f(r['best_ge100_output'])} / {f(r['best_ge100_total'],0)} @ {f(r['best_ge100_user'])}"
            bound=f"{r['c_fast']}–{r['c_slow']}" if r['reach']=='bracket' else ('门槛以上' if r['reach']=='all_frontier_above_100' else '未达到')
            rows.append([r['status']+(' · 外推' if 'EXTRAPOLATED' in (r.get('coverage_fast'),r.get('coverage_slow')) else ''),f"EP{r['ep']} {label(r['layout'])}",bound,f(r.get('out_tok_s_gpu')),f(r.get('logical_tok_s_gpu'),0),f(r.get('req_s_gpu'),3),f(r.get('usd_1k_req'),3),fallback])
        table(['证据','布局','并发区间','输出 tok/s/GPU','总 tok/s/GPU','req/s/GPU','美元/千请求','≥100 观测：输出 / 总 @ 用户速度'],rows)
    if (D/'load_at100.csv').exists():
        load={(r['trace'],r['layout'],int(r['ep']),int(r['k'])):r for r in read('load_at100.csv')}
        fallback=[]
        for r in cross:
            if r['trace']!='agentx' or r['k']!=8 or r['reach']=='bracket':continue
            m=load.get((r['trace'],r['layout'],r['ep'],r['k']))
            if m:fallback.append(['ESTIMATED',r['ep'],label(r['layout']),f"{m['c_fast']}–{m['c_slow']}",f(m['out_tok_s_gpu']),f(m['logical_tok_s_gpu'],0),f(m['usd_1k_req'],3)])
        if fallback:
            add('有些布局在更高并发下跨过 100，但跨过门槛后吞吐也下降。下表另以相邻的实跑并发插值，给出这些布局恰好 100 时可能观察到的运行点。满足门槛的最优值仍见上表。');add()
            table(['证据','EP','AgentX k8 布局','并发区间','输出 tok/s/GPU','总 tok/s/GPU','美元/千请求'],fallback)
            add('[两种负载和两种深度的按并发穿越值](load_at100.csv)');add()
    add('单节点 691.5 输出 tok/s/GPU 是 AgentX owner g8 c64、88.9 tok/s/user 处的结果。将它直接用于 100 tok/s/user 的比较会高估单节点基线。上述同速 EP8 交点位于 c24 和 c32 之间。[插值两端与权重](at100.csv) · [非支配前沿](frontiers.csv)');add()
    add('## 每卡显存和活动请求数');add()
    cap=read('capacity.csv');rr=[]
    for z in [r for r in cap if r['seq_len']=='262144']:
        group=[r for r in cap if r['ep']==z['ep'] and r['layout']==z['layout']]
        counts=' / '.join(r['active_with_draft'] for r in group)
        rr.append([z['status'],f"EP{z['ep']} {label(z['layout'])}",f(z['weights_GB'],2),f(z['draft_GB'],2),f(z['target_KV_GB'],2),f(z['target_tokens_per_pool'],0),z['pools'],counts])
    table(['证据','布局','目标+草稿权重 GB/卡','草稿 KV GB/卡','目标 KV GB/卡','每池目标 token','独立目标池','全组可驻留请求，128/256/512/1024 Ki token'],rr)
    add('容量表采用各布局的固定预算；若单个扫描点为满足峰值而增配草稿，逐点 CSV 的 target_KV_GB 与 draft_slots_per_group 记录实际预算。复制 KV 的 TP8 每八卡共用一个逻辑请求池，owner 则每卡各有一个池，因而二者权重相同仍可出现不同的排队和吞吐。容量数字采用十进制 GB，序列长度采用 1 Ki = 1,024 token。');add()
    add('## 权重读取、活动 batch 和通信');add()
    add('下表固定每张卡平均供应八个请求。单节点使用 Step 2 的 c64，宽 EP 按卡数等比例增加总并发。每步数据均为完整 AgentX、owner g8、k8 的纯解码步均值，单位为 ms。');add()
    b=json.loads((D/'baseline/agentx/owner_g8_ep8_full_k8_c64/metrics.json').read_text())
    rows=[b]+sorted([r for r in points if r['layout']=='owner_g8' and r['trace']=='agentx' and r['k']==8 and r['concurrency']==8*r['ep']],key=lambda r:r['ep'])
    table(['证据','EP / c','活动请求/步','整步','MoE','目标 GEMM','attention','indexer','草稿','显式通信','其他','用户 tok/s'],[[r['status'],f"{r['ep']} / {r['concurrency']}",f(r['avg_batch']),*[f(r[k],2) for k in ['avg_step_ms','avg_moe_ms','avg_dense_gemm_ms','avg_attention_ms','avg_indexer_ms','avg_draft_ms','avg_comm_ms','avg_other_ms']],f(r['user_tok_s'])] for r in rows])
    add('EP8 每卡持有 48 个路由专家，EP16、32、64 分别持有 24、12、6 个。原 EP8 直方图在 64 行/卡时，四种几何的 B200 融合核分别为 465.2、258.8、156.8、104.4 µs。权重驻留减少与 MoE 加速一致；这项实验没有单独计时每次 DRAM 读取。随着 batch 增长，attention、indexer、草稿和投影通信仍消耗时间，融合核本身也会从读权重转向更多矩阵乘法。单卡增加请求的上限取决于完整长上下文能否留在各自的目标池。');add()
    floor=[z for z in read('kernel_roofline.csv') if z['tokens']=='64']
    add('同为每卡 64 个输入行，下表从最忙接收卡的实配专家数计算最低权重载荷。每个 routed 专家有三块 MXFP4 权重，共 3×7,168×5,120×0.5 字节；每张卡另有一个 FP8 共享专家。按 B200 标称 8 TB/s 依次流过一次得到理想冷读时间。量化尺度、激活和额外访存未计入，GPU 上也没有单独计时 DRAM。');add()
    table(['证据','EP','活跃 routed 专家','权重载荷 MB','理想冷读 µs','融合核实测 µs','8,192 行锚点实达 PF/s'],[[z['status'],z['ep'],z['active_routed'],f(z['weight_payload_MB']),f(z['ideal_cold_weight_us']),f(z['measured_local_us']),f(z['anchor_effective_PF_s'],2)] for z in floor])
    add('8,192 行的实达速率使用该卡 routed 和 shared 三个线性变换的有用 FLOP 数。低 batch 的时间来自冷缓存测量，高 batch 的比较以最大实测形状为锚，表中计算与字节时间均未作为额外串行阶段计入仿真。[逐尺寸工作量与权重字节](kernel_roofline.csv)');add()
    pair={(int(a['ep']),int(a['tokens'])):a for a in read('overlap.csv')}
    kr=[]
    for a in read('kernel_curves.csv'):
        ep,t=int(a['ep']),int(a['tokens'])
        if ep==8 or t not in (64,1024):continue
        v=pair[ep,t]
        kr.append(['ESTIMATED',ep,t,f(1000*float(v['local_ms']),2),f(1000*float(v['fabric_ms']),2),
            f(100*float(v['exposure_fraction']),2),f(1000*float(a['local_ms']),2),f(1000*float(a['nvlink_increment_ms']),2)])
    add('下表的局部与跨卡路由使用相同的平衡专家直方图，本表的生产代理列为原测点折叠后的直方图；正式解码曲线使用下节修正后的最忙卡直方图。配对照只估计融合时间中会随 NVLink 字节增加的份额。单位为每层 µs。');add()
    table(['证据','目标 EP','行/卡','同卡路由','7/8 跨卡路由','估计暴露份额 %','生产代理融合核','宽 EP 增量'],kr)
    cf=read('counterfactual.csv')
    table(['AgentX owner g8 k8 · ESTIMATED','并发','宽 EP 的 MoE ms','保持 EP8 核时间的 MoE ms','宽 EP 输出 tok/s/GPU','保持 EP8 核时间的输出 tok/s/GPU'],
          [[f"EP{z['ep']}",z['concurrency'],f(z['scaled_avg_moe_ms'],2),f(z['held_ep8_avg_moe_ms'],2),f(z['scaled_out_tok_s_gpu']),f(z['held_ep8_out_tok_s_gpu'])] for z in cf if int(z['concurrency'])==8*int(z['ep'])])
    add('该对照固定宽 EP 的布局、显存和输入，只将融合核替换回原 EP8 的按行数计时。两种仿真仍按各自的步时间推进闭环。它检验权重分片所带来的核时间缩短对吞吐的贡献。[九个并发配对](counterfactual.csv) · [按实际活动 batch 分组的完整分解](step_by_batch.csv)');add()
    from report_imbalance import add_imbalance
    add_imbalance(add,table,f,label)
    add('## k0 对照与成本拐点');add()
    krows=[]
    for t in ['agentx','v31']:
        for ep in [16,32,64]:
            for k in [0,8]:
                rs=[r for r in knees if r['trace']==t and r['ep']==ep and r['k']==k]
                if not rs:continue
                r=min(rs,key=lambda r:r['usd_1k_req'])
                ps=[v for v in points if v['trace']==t and v['ep']==ep and v['k']==k and v['supply_ok'] and v['draft_fits']]
                krows.append(['ESTIMATED',t,ep,k,label(r['layout']),r['concurrency'],f(r['user_tok_s']),f(r['out_tok_s_gpu']),f(r['usd_1k_req'],3),f(max(p['user_tok_s'] for p in ps))])
    table(['证据','负载','EP','k','布局','拐点 c','用户 tok/s','输出 tok/s/GPU','美元/千请求','本档最快用户 tok/s'],krows)
    add('每条布局曲线取成本距本曲线最低值 10% 以内、每用户速度最高的观测点。表中在同一宽度和深度的布局拐点之间选成本最低者。k0 控制沿用同样的目标显存、关闭草稿计算，只生成一个 token/步。每输出 token 的 GPU·ms 为每卡输出率的倒数乘以 1,000。[逐布局拐点](knees.csv) · [k0 和 k8 的 100 门槛](at100.csv)');add()
    if (D/'prefill_at1s.csv').exists():
        add('## 独立 prefill 与 PD 配平输入');add()
        pr=read('prefill_at1s.csv')
        table(['证据','负载','布局','平均 TTFT=1 s 并发区间','req/s/GPU','对应 TTFT p90 (s)','观测 TTFT≤1 s 最佳 req/s/GPU'],[['ESTIMATED',z['trace'],f"EP{z['ep']} {label(z['layout'])}",f"{z['c_low']}–{z['c_high']}" if z.get('c_low') else '未包围',f(z.get('req_s_gpu'),3),f(z.get('ttft_p90_s'),2),f(z.get('best_le1_req_s_gpu'),3)] for z in pr])
        add('P 侧沿用 Step 1 的独立 prefill 可执行快照、会话 trace、调度器与 host 层设置。纯目标权重计入预算，不预留 DSpark。每请求在 P 端只生成首 token，按首 token 落入 1–3 h 窗口归约。表内按首次平均 TTFT 从 1 s 以下升至以上的两个负载插值。各点另列第 2、第 3 小时的请求率。两小时差异较大时，短窗均值不能单独证明长期可持续。计算 PD 理论界时，可在相同 trace 上与选定每用户速度的 D 端请求率做调和配平。[各并发均值、p90、分小时速率](prefill.csv) · [插值端点](prefill_at1s.csv)');add()
    if (D/'fit_points.csv').exists():
        fit=read('fit_points.csv')
        add(f'Step 2 另定义了一个能放入 EP8 DP 单卡 KV 池的长度子集。附表单独列出该子集的 {len(fit)} 个宽 EP 坐标，用于与单节点按相同长度筛选比较。正文的 100 tok/s/user 结果始终采用完整负载。[长度匹配对照](fit_points.csv) · [对应的 rank 等待](fit_rank_wait.csv)');add()
    add((D/'method.md').read_text().strip());add()
    audit=json.loads((D/'audit.json').read_text())
    add('## 核对与未验证项');add()
    from report_grid import add_grid
    add_grid(add,table,f)
    add(f"本次归约 {audit['reduced']} 个正式解码坐标，其中 {audit['admissible']} 个通过源供给和草稿槽检查。累计采样 {audit['samples']:,} 个纯 decode 步，分项与关键路径总时间最大差 {audit['max_cost_sum_error_ms']:.6f} ms。含至少一个外推叶子的步数为 {audit['extrapolated_samples']:,}，含未覆盖叶子的步数为 {audit['uncovered_samples']:,}。逐 token 输出与累计计数器的最大相对差为 {100*audit['max_output_counter_relative_discrepancy']:.4f}%。[覆盖与计数核对](audit.json) · [可复现构建与运行](reproduce.md)")
    add();add('- 尚未测量 GB300/B300 核、真实 NVL72 上 EP16/32/64 融合核、peer 信令和 NVSwitch 拥塞。这些结果不能给出部署实测速度或 Ascend 与 NVIDIA 硬件优劣的因果结论。')
    add('- 专家路由借用 DeepSeek-V4.1-Flash 的路由分布，接受率为固定条件值。M4 自身的路由热点、请求间接受长度相关性、最长序列的外推核及真实框架调度都可能移动前沿。')
    add('- 成本使用固定单价和实际分配卡数。decode-only 假定前缀已在目标端；没有测量 PD 的 KV 移交、跨池排队或端到端 TTFT。AFD、MFlashKV、HiSparse 均在本研究范围外。')
    (D/'FINAL.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
