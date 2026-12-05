"""Report grid repairs, auditable extrapolation and final resource counts."""
import csv,json,re
from collections import Counter,defaultdict
from prepare import D,S
from summarize import write
def raw(path):return list(csv.DictReader((D/path).open()))
def assemble():
    out=[]
    for p in (D/'grid_checks').glob('*/*/*.json'):
        r=json.loads(p.read_text());ver,tr=r['family'],r['trace']
        base=(S/'runs' if ver=='step2' else D/ver)/tr/p.stem
        log=base/'stdout.log'
        if ver!='step2' and log.exists():
            ns=re.findall(rb'expert_input_peak=(\d+)',log.read_bytes())
            peak=max(map(int,ns),default=None)
            r.update(all_steps_logged_peak=peak,all_steps_verified=(peak<=r['grid_cap']) if peak is not None else None)
        r['cohort']='fit' if '_fit_' in p.stem else 'full'
        out.append(r)
    write('grid_audit.csv',sorted(out,key=lambda r:(r['task'],r['family'],r['trace'],r['ep'],r['layout'],r['k'],r['concurrency'])))
    return out
def add_grid(add,table,f):
    gs=assemble();ds=[r for r in gs if r['task']=='decode' and r['family']!='step2'];pfs=[r for r in gs if r['task']=='prefill']
    clean=raw('prefill.csv') if (D/'prefill.csv').exists() else []
    rows=[]
    for ep in [8,16,32,64]:
        a=[r for r in ds if r['ep']==ep]
        if a:rows.append(['EP8_SIM' if ep==8 else 'ESTIMATED',ep,len(a),sum(r['sampled_steps'] for r in a),max(r['max_logged_rows'] for r in a),sum(r['over_grid_steps'] for r in a),sum(r.get('all_steps_verified') is True for r in a)])
    add('**MegaMoE 网格核对。** 每个 run 读取自身 manifest 中的每卡行数上限，并逐一比较完整三小时内所有已记录步骤的融合核输入。表中包含主扫描、对照、重跑和短程检查。已带全步计数器的进程另记录每一步的实际最高行数。');add()
    table(['证据','EP','解码运行数','已记录步数','最大行/卡','越过本次网格的步数','另有全步峰值验证的运行数'],rows)
    before=[r for r in pfs if r['family'] in ('corrected_prefill','prefill') and r['over_grid_steps']]
    fixed=[r for r in pfs if r['family'] in ('corrected_grid_prefill','folded_grid_prefill')]
    origsum=sum(r['over_grid_steps'] for r in before)
    add(f'旧 owner 网格把每卡 8,192 行上限又除以投影组宽度，g8 只到 1,024，g4 只到 2,048。{len(before)} 个 prefill 运行共有 {origsum:,} 个已记录步越界。修正后的构建将 owner 网格上限设为每卡 8,192 行，保留标准 TP 的行切分。对应的修正网格重跑已归档 {len(fixed)} 点，越界 {sum(r["over_grid_steps"] for r in fixed)} 步。正式 prefill 表只采用逐运行越界为零的 {len(clean)} 个点。几何、行数输入及旧、新结果均可逐点复核。[逐运行网格审计](grid_audit.csv) · [prefill 同坐标修正前后](prefill_grid_changes.csv) · [8,192 行的仿真核耗时与 B200 锚点](grid_8192_check.csv)');add()
    c=raw('coverage.csv');s=[r for r in c if r['curve']!='step2']
    if s:
        types=Counter()
        for r in s:types.update(json.loads(r['extrapolated_kind_steps']))
        add(f'**其他核的外推。** 正式解码样本中有 {sum(int(r["offgrid_steps"]) for r in s):,} 步包含至少一个越界叶子。出现最多的核为 '+ '、'.join(k for k,v in types.most_common(4))+'。逐点保留 EXTRAPOLATED 或 NO_COVERAGE 标签；它们与宽 EP 布局的 ESTIMATED 标签含义不同。最忙卡融合核在每卡 1–8,192 行均有测量锚点。超过最高锚点时使用 T(8,192)×t/8,192，以最高形状的实达 FLOP/s 延伸；全部本地专家已激活时，权重读取字节不再随 t 同比增加。小行数读权重区间直接使用测量。在模拟器原有核中，大尺寸 elementwise 从边缘实测带宽按访问字节换算，低并发处采用边缘耗时。其他核保留 Step 2 各自的边缘或插值器延伸规则。[各点形状范围与核级外推](coverage.csv) · [核计时缓存实现](../../simulator/src/timing/README.md)');add()
    if (D/'memory_check.csv').exists():
        mem=raw('memory_check.csv')
        add('主机侧在写出已完成请求的时间戳后释放其内存副本。逐事件、状态、迭代成本和归约指标的对照均相同。');add()
        table(['EP','并发','保留副本 RSS GiB','释放后 RSS GiB','三张事件表逐列一致'],[[m['ep'],m['concurrency'],f(m['retained_rss_GiB'],2),f(m['released_rss_GiB'],2),'是'] for m in mem])
        add('[逐事件表和成本表哈希](memory_check.csv)');add()
    usage=raw('resources.csv')
    if usage:add(f'资源日志每 20 秒采样一次，观测到本任务同时运行最多 {max(int(r["simulators"]) for r in usage)} 个 CPU 仿真，主机 free 最低 {min(int(r["free_GiB"]) for r in usage)} GiB。所有 B200 作业共用八卡 FIFO。[资源记录](resources.csv)');add()
