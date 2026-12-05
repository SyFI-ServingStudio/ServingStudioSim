"""Fill three EP widths in rolling pools under one global CPU and memory admission lock."""
from concurrent.futures import ThreadPoolExecutor
from corrected import generate
from runpool import rolling
if __name__=='__main__':
    tasks={r:(r,p) for r,p in generate(True)+generate(False)}
    with ThreadPoolExecutor(3) as pool:
        work=[pool.submit(rolling,[t for t in tasks.values() if f'_ep{ep}_' in t[0].name]) for ep in [16,32,64]]
        for f in work:f.result()
