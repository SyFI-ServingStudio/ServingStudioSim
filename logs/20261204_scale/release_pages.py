"""Return clean file-cache pages for this study's closed raw outputs when memory is tight."""
import os,time
from pathlib import Path
D=Path(__file__).resolve().parent
while not (D/'monitor.stop').exists():
    mem=next(s for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemFree:'))
    if int(mem.split()[1])<320*1024**2:
        for marker in D.glob('*/*/*/summary.json'):
            for p in (marker.parent/'raw').rglob('*.parquet'):
                try:
                    with p.open('rb') as f:os.posix_fadvise(f.fileno(),0,0,os.POSIX_FADV_DONTNEED)
                except FileNotFoundError:pass
    time.sleep(25)
