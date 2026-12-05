"""Publish the old and new operating points together with their trace and pricing provenance."""
import csv,hashlib,sys
from pathlib import Path
from reduce import D,write

def rows(p):return list(csv.DictReader(p.open()))
def main(archive):
    folder=D/'ideal_reference'/archive
    prices=rows(D/'ideal_pricing.csv')
    moe=next(r for r in prices if r['kind']=='mega_moe' and r['rows']=='65536')
    before=next(r for r in rows(folder/'ideal_pricing.csv') if r['kind']=='mega_moe' and r['rows']=='65536')
    baseline=D/'early_ideal_prices.csv'
    first=next(r for r in rows(baseline) if r['kind']=='mega_moe' and r['rows']=='65536')
    records=[];current=rows(D/'ideal_points.csv');old=rows(folder/'ideal_points.csv')
    for r in current:
        previous=next(v for v in old if v['trace']==r['trace'] and (v['point']=='TTFT 1 s')==(r['point']=='TTFT 1 s'))
        out=dict(trace=r['trace'],old_point=previous['point'],new_point=r['point'],old_c=previous['c_lo']+'–'+previous['c_hi'],new_c=r['c_lo']+'–'+r['c_hi'],
                 early_8k_anchor_65536_ms=first['time_ms'],superseded_65536_ms=before['time_ms'],new_65536_ms=moe['time_ms'],pricing=moe['rule'],
                 lower_measured_rows=moe['measured_anchor'],upper_or_previous_measured_rows=moe['second_measured_shape'])
        for k in ('MoE','GEMM','total','req_s_gpu','ttft_mean_s','ttft_p90_s','realized_MoE'):
            out['old_'+k]=previous[k];out['new_'+k]=r[k];out['delta_'+k]=float(r[k])-float(previous[k])
        records.append(out)
    write('ideal_changes.csv',records)
    md=['# Prefill 理想设备计价更正','节点预算为 65,536 行，八卡计费。前一版的同坐标表与计价快照保存在 ideal_reference/'+archive+'。旧版先以 8K 锚点给出 %.3f ms/层，随后改用 16K 锚点给出 %.3f ms/层。两版均使用了硬件峰值约束。新表 65,536 行的 EP1 MegaMoE 为 %.3f ms/层（%s）。'%(float(first['time_ms']),float(before['time_ms']),float(moe['time_ms']),moe['rule']),
        '每个新闭环点按变更后的服务时间重跑。完整实测 EP1 优先，物理测点之间插值。超出最大 M 时，从实测点增加 ΔF / 2,526 TFLOP/s；BF16 gate 的增量上限为 1,403 TFLOP/s。完整 GEMM 在实际形状有测点时直接使用实测结果。',
        '| 负载 | 点 | 旧 → 新 MoE GPU·s/1M | 旧 → 新总 GPU·s/1M | 旧 → 新 req/s/GPU |','| --- | --- | ---: | ---: | ---: |']
    for r in records:md.append('| %s | %s | %.3f → %.3f | %.3f → %.3f | %.3f → %.3f |'%(r['trace'],r['new_point'],*[float(r[x]) for x in ('old_MoE','new_MoE','old_total','new_total','old_req_s_gpu','new_req_s_gpu')]))
    md.append('\n[每个操作点的延迟、吞吐与成本差](ideal_changes.csv) · [实测 EP1 行](ideal_ep1_anchors.csv) · [逐形状计价](ideal_pricing.csv)')
    (D/'IDEAL_CHANGELOG.md').write_text('\n\n'.join(md[:3])+'\n\n'+'\n'.join(md[3:])+'\n')
if __name__=='__main__':main(sys.argv[1])
