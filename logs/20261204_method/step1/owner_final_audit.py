"""Publish individual rows from the final selected saturation run, keeping the legacy C1024 bridge."""
import csv,gzip
from owner_audit import D,audit,write

def main():
    fixed='agentx_owner_g8_c1024'
    ops=list(csv.DictReader((D/'operating_points.csv').open()))
    r=next(v for v in ops if v['trace']=='agentx' and v['layout']=='owner_g8' and v['point']!='TTFT 1 s')
    target=f"agentx_owner_g8_c{r['c_lo']}"
    samples=[];totals=[]
    for name in (fixed,fixed.replace('g8','g4')):
        for label,root in [('prior',D/'owner_before_grid_fix/production'),('corrected_EP',D/'before_projection_grid/runs/production'),('corrected_EP_projection',D/'runs_verified/production')]:
            if not (root/name/'raw').is_dir():
                with (D/'owner_moe_steps.csv').open() as f:samples.extend(v for v in csv.DictReader(f) if v['run']==name and v['version']==label)
                with (D/'owner_moe_reconciliation.csv').open() as f:totals.extend(v for v in csv.DictReader(f) if v['run']==name and v['version']==label)
                continue
            small,whole=audit(root/name,label);samples+=small;totals.append(whole)
    output=D/'owner_saturation_steps.csv.gz';tmp=output.with_suffix('.partial')
    with gzip.open(tmp,'wt',compresslevel=6,newline='') as out:
        writer=None
        def store(row):
            nonlocal writer
            if writer is None:
                writer=csv.DictWriter(out,fieldnames=row,lineterminator='\n');writer.writeheader()
            writer.writerow(row)
        small,whole=audit(D/'runs_verified/production'/target,'corrected_saturation',store)
    tmp.replace(output);samples+=small;totals.append(whole)
    full=next(v for v in small if v['executed_node_tokens']==65536 and v['window_overlap']>.99999)
    write('owner_saturation_example.csv',[{**full,**{k:v for k,v in whole.items() if k!='executed_node_tokens'},'window_executed_node_tokens':whole['executed_node_tokens']}])
    write('owner_moe_steps.csv',samples);write('owner_moe_reconciliation.csv',totals)
if __name__=='__main__':main()
