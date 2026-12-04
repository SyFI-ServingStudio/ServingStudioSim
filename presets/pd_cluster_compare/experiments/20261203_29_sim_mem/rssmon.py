"""Sample every `simulator` process each second; on exit print per-pid peaks
(RssAnon, RssFile, VmHWM in MiB), start-to-exit seconds and its config."""
import json, os, sys, time
out = sys.argv[1]
peaks = {}
def kb(status, key):
    for line in status.splitlines():
        if line.startswith(key + ":"):
            return int(line.split()[1])
    return 0
while True:
    seen = set()
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            if open(f"/proc/{pid}/comm").read().strip() != "simulator":
                continue
            st = open(f"/proc/{pid}/status").read()
            cmd = open(f"/proc/{pid}/cmdline").read().replace("\0", " ")
        except OSError:
            continue
        seen.add(pid)
        p = peaks.setdefault(pid, {"cmd": cmd[-200:], "start": time.time(), "anon": 0, "file": 0, "hwm": 0, "samples": []})
        a, f, h = kb(st, "RssAnon"), kb(st, "RssFile"), kb(st, "VmHWM")
        p["anon"], p["file"], p["hwm"] = max(p["anon"], a), max(p["file"], f), max(p["hwm"], h)
        p["last"] = time.time()
        p["samples"].append((round(time.time() - p["start"], 1), a // 1024))
    with open(out, "w") as fh:
        json.dump({pid: {k: (v // 1024 if k in ("anon", "file", "hwm") else v) for k, v in p.items()} for pid, p in peaks.items()}, fh)
    time.sleep(1)
