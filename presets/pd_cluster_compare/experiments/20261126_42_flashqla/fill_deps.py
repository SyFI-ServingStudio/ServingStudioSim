# Install requirements that pip check reports missing, except torch (kept from the base image). Repeat until stable.
import re, subprocess, sys
py = sys.executable
for _ in range(4):
    out = subprocess.run([py, "-m", "pip", "check"], capture_output=True, text=True).stdout
    missing = sorted({m.group(1) for m in re.finditer(r"requires ([A-Za-z0-9_.\-\[\]]+), which is not installed", out)} - {"torch"})
    print("pip check:\n" + out, flush=True)
    if not missing: break
    subprocess.run([py, "-m", "pip", "install", "--no-cache-dir", *missing], check=True)
