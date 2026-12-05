"""Build a pricing DB in which refreshed rows replace older rows with the same key.

usage: python replace_merge.py <base profile_db dir> <out dir> <fill db dir>...

merge-db refuses conflicting keys, so a refresh of existing keys cannot go in through it.
This copies <base> to <out>, deletes from <out> every (gpu_name, backend, args_hash) present in
a fill DB, then runs the standard `launcher kernel-profile merge-db` for each fill. <base> is not
modified. Run from a ServingStudioSim checkout (for `uv run python -m launcher`).
"""
import os, shutil, sqlite3, subprocess, sys

base, out, fills = sys.argv[1], sys.argv[2], sys.argv[3:]
assert not os.path.exists(out), f"{out} exists"
work = out + ".replaced"
shutil.copytree(base, work)
for fill in fills:
    for name in sorted(os.listdir(fill)):
        if not name.endswith(".db"):
            continue
        table = name[:-3]
        target = os.path.join(work, name)
        if not os.path.exists(target):
            continue
        src = sqlite3.connect(f"file:{os.path.join(fill, name)}?mode=ro", uri=True)
        keys = src.execute(f"select gpu_name, backend, args_hash from {table}").fetchall()
        dst = sqlite3.connect(target)
        n = 0
        for k in keys:
            n += dst.execute(
                f"delete from {table} where gpu_name=? and backend=? and args_hash=?", k
            ).rowcount
        dst.commit()
        dst.close()
        print(f"{fill}/{name}: {len(keys)} fill rows, replaced {n}")
cur = work
for i, fill in enumerate(fills, 1):
    nxt = out if i == len(fills) else f"{out}.tmp{i}"
    subprocess.run(
        ["uv", "run", "--frozen", "python", "-m", "launcher", "kernel-profile", "merge-db",
         cur, fill, "--output", nxt, "--json"],
        check=True, stdout=open(nxt + ".log", "w"),
    )
    if cur != work:
        shutil.rmtree(cur)
    cur = nxt
shutil.rmtree(work)
print(f"{out} <- {base} with {len(fills)} replacing fill DB(s)")
