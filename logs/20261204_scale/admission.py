"""Use a rolling, memory-reserved start decision shared by every study process."""
import json,os,re,time
from pathlib import Path
from prepare import D

def free_gib():
    line=next(s for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:'))
    return int(line.split()[1])/1024**2

def budget_gib(preset,compact=False):
    ep,k,c=map(int,re.search(r'_ep(\d+)_(?:full|fit)_k(\d+)_c(\d+)',preset.name).groups())
    if 'prefill' in str(preset.parent.parent):
        return 3 if preset.parent.name=='v31' else 6
    # Peak resident memory is dominated by the trace plus the three-hour
    # request/timestamp history. This reserve only schedules real CPU jobs.
    if compact:
        return 2.3+ep/30+min(c,ep*24)/600+(1.0 if preset.parent.name=='v31' else 0)
    if ep==8:return 3
    size=2+min(ep,64)/16+min(c,ep*24)/80
    return min(25,max(3,size)) * (1.05 if preset.parent.name=='v31' else 1)

def processes():
    jobs=[];host=0
    for p in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            a=p.read_bytes().split(b'\0')
            if len(a)<3 or not a[0].endswith(b'/simulator') or a[1]!=b'run':continue
            host+=1
            if str(D).encode() not in a[2]:continue
            rssline=next(s for s in (p.parent/'status').read_text().splitlines() if s.startswith('VmRSS:'))
            jobs.append((int(p.parent.name),Path(os.fsdecode(a[2])),int(rssline.split()[1])/1024**2))
        except (OSError,StopIteration):continue
    return jobs,host

def snapshot():
    file=D/'admission_snapshot.json'
    try:
        if time.time()-file.stat().st_mtime<3:
            snap=json.loads(file.read_text())
            return [(pid,Path(p),rss) for pid,p,rss in snap['jobs']],snap['host']
    except (FileNotFoundError,ValueError):pass
    return processes()

def permits(preset,jobs,host):
    if len(jobs)>=int(os.environ.get('M4_POOL','20')) or host>=int(os.environ.get('M4_HOST_POOL','60')):return False
    ready=(D/'compact.valid').exists()
    def releasing(pid):
        try:return b'SERVINGSTUDIO_RELEASE_TERMINAL_TIMES=1' in Path(f'/proc/{pid}/environ').read_bytes().split(b'\0')
        except OSError:return False
    future=sum(max(.75,budget_gib(p,releasing(pid))-rss) for pid,p,rss in jobs)
    this_compact='corrected_mem_release' in preset.parent.parent.name or (ready and 'mem_keep' not in preset.parent.parent.name)
    if free_gib()<211+future+budget_gib(preset,this_compact):return False
    return True

def can_start(preset):
    stamp=D/'last_launch'
    if stamp.exists() and time.time()-stamp.stat().st_mtime<1.2:return False
    if not permits(preset,*snapshot()):return False
    # Revalidate immediately before the serialized spawn, including total host
    # processes started by other jobs since the last lightweight sample.
    if not permits(preset,*processes()):return False
    stamp.touch()
    return True
