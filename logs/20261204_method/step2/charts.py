import json
from curves import D,read
lib=D/'chart.umd.js'
if not lib.exists():
    import urllib.request
    urllib.request.urlretrieve('https://cdn.jsdelivr.net/npm/chart.js@4.4.8/dist/chart.umd.js',lib)
import hashlib
assert hashlib.sha256(lib.read_bytes()).hexdigest()=='e4cf4d144b222634f2e64ff707cd57b953f8de4b65b231cd5ac6bde114648e4d'
payload={s:read(s+'.csv') for s in ['points','experts','knees','capacity']}
payload['points']+=read('reserve_points.csv')
template=(D/'chart.template.html').read_text().replace('</html>', '<!--\n'+(D/'Chart.js-LICENSE.md').read_text()+'\n-->\n</html>')
(D/'charts.html').write_text(template.replace('/* CHARTJS */',lib.read_text().split('//# sourceMappingURL=')[0]).replace('/* PAYLOAD */',json.dumps(payload,allow_nan=False,separators=(',',':'))))
