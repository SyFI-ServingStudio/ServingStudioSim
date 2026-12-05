"""Defer and safely retry one study process if other tenants rapidly consume headroom."""
import json,os,signal,time
from admission import free_gib,processes
from prepare import D
while not (D/'monitor.stop').exists():
    free=free_gib()
    if free<224:
        jobs,_=processes()
        if jobs:
            pid,p,rss=max(jobs,key=lambda a:a[2])
            if rss>2:
                name=p.parent.parent.name.removeprefix('presets_');run=D/name/p.parent.name/p.stem
                (run/'resource_retry').write_text(f'{time.time()} {free:.1f} GiB free')
                print(time.strftime('%H:%M:%S'),round(free,1),'GiB; deferred',p.name,round(rss,1),flush=True)
                try:os.kill(pid,signal.SIGTERM)
                except ProcessLookupError:pass
                time.sleep(4)
    time.sleep(1)
