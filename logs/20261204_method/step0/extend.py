"""Repeat complete AgentX trees with disjoint IDs for high tree concurrency."""
import re
from pathlib import Path
d=Path(__file__).resolve().parent
key=re.compile(rb'(?:(?<=session_)|(?<=,))([0-9]+)_(?=[a-z])')
with (d/'agentx.csv').open('rb') as f,(d/'agentx_long.csv').open('wb') as out:
    out.write(next(f));start=f.tell()
    for block in range(4):
        f.seek(start)
        if block==0:
            import shutil
            shutil.copyfileobj(f,out)
        else:
            shift=block*1572
            for row in f: out.write(key.sub(lambda m: str(int(m[1])+shift).encode()+b'_',row))
