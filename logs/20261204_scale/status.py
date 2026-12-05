"""Update the live count without overwriting study decisions or final status."""
import json,os,subprocess,time
from pathlib import Path
from datetime import datetime
D=Path(__file__).resolve().parent
while not (D/'monitor.stop').exists():
    done=sum(1 for _ in (D/'corrected').glob('*/*/success'))
    failure=sum(1 for _ in (D/'corrected').glob('*/*/failure'))
    reduced=sum(1 for _ in (D/'corrected').glob('*/*/metrics.json'))
    prefill=sum(1 for _ in (D/'corrected_prefill').glob('*/*/success'))
    other=sum(1 for _ in (D/'corrected').glob('*/*/reduce_error.txt'))
    repaired=sum(1 for family in ('corrected_grid_prefill','folded_grid_prefill') for _ in (D/family).glob('*/*/success'))
    fit=sum(1 for _ in (D/'corrected_fit').glob('*/*/success'))
    count=0
    for p in Path('/proc').glob('[0-9]*/cmdline'):
        try:a=p.read_bytes().split(b'\0')
        except OSError:continue
        if len(a)>2 and a[0].endswith(b'/simulator') and a[1]==b'run' and str(D).encode() in a[2]:count+=1
    free=int(subprocess.check_output(['free','-g'],text=True).splitlines()[1].split()[3])
    stamp=datetime.now().astimezone().isoformat(timespec='seconds')
    live=f'- 实时 {stamp}。最忙 rank 修正扫描完成 {done} 个 3 h 点，已归约 {reduced}，需检查运行 {failure}、归约 {other}。独立 prefill 已完成 {prefill} 点。另有 {repaired} 个 prefill 网格修正重跑，EP8 可容纳子集的对照已完成 {fit} 点。本任务正在运行 {count} 个模拟，主机 free {free} GiB。'
    status=D/'STATUS.md';lines=[l for l in status.read_text().splitlines() if not l.startswith('- 实时')]
    tmp=D/'STATUS.tmp';tmp.write_text('\n'.join([lines[0],live,*lines[1:]])+'\n');tmp.replace(status)
    with (D/'resources.csv').open('a') as f:
        if f.tell()==0:f.write('time,simulators,free_GiB,decode_complete,prefill_complete\n')
        f.write(f'{stamp},{count},{free},{done},{prefill}\n')
    time.sleep(20)
