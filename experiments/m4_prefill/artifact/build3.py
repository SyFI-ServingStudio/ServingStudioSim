"""Build the v3 tabbed page: v3/head.css.html + v3/tabs.css + v3/body.html + v3/app.js + data.json -> index.html."""
import json, subprocess
from pathlib import Path
H = Path(__file__).resolve().parent
D = json.load(open(H / "data.json"))
upd = subprocess.run(["date", "+%Y-%m-%d %H:%M"], capture_output=True, text=True, env={"TZ": "Asia/Singapore"}).stdout.strip()
head = (H / "v3/head.css.html").read_text() + (H / "v3/tabs.css").read_text() + "</style>\n</head>\n<body>\n<main>\n"
body = (H / "v3/body.html").read_text().replace("__UPDATED__", upd)
js = (H / "v3/app.js").read_text().replace("/*DATA*/null", json.dumps(D, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/"))
out = head + body + '\n</main>\n<script src="https://cdnjs.cloudflare.com/ajax/libs/echarts/5.5.0/echarts.min.js"></script>\n<script>\n' + js + "\n</script>\n</body>\n</html>\n"
(H / "index.html").write_text(out)
print("index.html", len(out), "bytes; updated", upd)
