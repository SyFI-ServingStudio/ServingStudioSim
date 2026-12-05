"""Share a one-second candidate filter; launches still check the live process list."""
import json,time
from admission import processes,D
while not (D/'monitor.stop').exists():
    jobs,host=processes()
    obj={'jobs':[(p,str(path),rss) for p,path,rss in jobs],'host':host}
    temp=D/'admission_snapshot.new';temp.write_text(json.dumps(obj));temp.replace(D/'admission_snapshot.json')
    time.sleep(.5)
