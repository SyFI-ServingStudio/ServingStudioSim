"""Materialize presets from the frozen successful coordinate list."""
import csv
from pathlib import Path
from wave import D,make,rolling
def main():
    rows=list(csv.DictReader((D/'run_manifest.csv').open()))
    for t in ('agentx','v31'):
        make(t,'pp8',128,'production',D.parent/'step0'/('agentx_long.csv' if t=='agentx' else 'v31.csv'),10800000)
    tasks=[]
    for row in rows:
        t,v=row['trace'],row['campaign']
        if row['layout']=='virtual':
            from ideal import preset
            tasks.append(preset(t,int(row['concurrency']),v,int(float(row['duration_ms']))));continue
        src=D.parent/'step0'/(('agentx.csv' if v=='main' else 'agentx_long.csv') if t=='agentx' else 'v31.csv')
        if v=='noshare':
            src=D/'agentx_no_cross.csv'
            if not src.exists():
                with (D.parent/'step0/agentx_long.csv').open() as fin,src.open('w') as out:
                    for line in fin:out.write(line.rstrip('\r\n').rsplit(',',2)[0]+'\n')
        tasks.append(make(t,row['layout'],int(row['concurrency']),v,src,int(float(row['duration_ms']))))
    rolling(tasks)
if __name__=='__main__':main()
