"""Append the authorized handoff to the combined ideal study's STATUS after publishing the tables."""
import csv,datetime,hashlib
from pathlib import Path
from reduce import D
def main():
    points=D/'ideal_points.csv';key=hashlib.sha256(points.read_bytes()).hexdigest()
    rs=list(csv.DictReader(points.open()))
    a=next(r for r in rs if r['trace']=='agentx' and r['point']=='saturation')
    status=D.parent/'ideal/STATUS.md'
    if key in status.read_text():return
    msg=('\n- '+datetime.datetime.now().astimezone().strftime('%Y-%m-%d %H:%M %Z')+' · cx-step01 交接。请重新读取 [prefill 理想操作点](../step1/ideal_points.csv)，SHA-256 '+key+
         '。65,536 行 EP1 MegaMoE 为 '+format(float(a['ep1_65536_layer_ms']),'.3f')+' ms/层（'+a['ep1_65536_price_class']+'），AgentX 饱和 MoE 含 gate 为 '+format(float(a['MoE']),'.3f')+
         ' GPU·s/1M。逐项变更见 [计价更正](../step1/IDEAL_CHANGELOG.md)。新计价表的 price_class 标明 measured / interpolated / extrapolated，外推的边际速率已限制为 B200 持续值。\n')
    with status.open('a') as f:f.write(msg)
if __name__=='__main__':main()
