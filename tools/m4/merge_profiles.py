"""Fold one Git lane's changed kind files, or a fill directory, into profile_db."""
import argparse
from contextlib import closing
from functools import lru_cache
import json
from pathlib import Path
import shutil
import sqlite3
import subprocess
import tempfile

DB = Path("profiling/profile_db")


def git(*args):
    return subprocess.check_output(["git", *args])


def extract(rev, path, target):
    blob = f"{rev}:{path}"
    if subprocess.run(["git", "cat-file", "-e", blob], stderr=subprocess.DEVNULL).returncode == 0:
        target.write_bytes(git("show", blob))


def snapshot(source, target):
    # A fill may still have a writer, with committed pages in its WAL.
    with closing(sqlite3.connect(f"file:{source.resolve()}?mode=ro", uri=True)) as src:
        with closing(sqlite3.connect(target)) as dst:
            src.backup(dst)


def upgrade_if_needed(directory):
    from profiling.db.migrate import SCHEMA_VERSION

    for path in directory.glob("*.db"):
        with closing(sqlite3.connect(path)) as conn:
            metadata = conn.execute("select 1 from sqlite_master where name='_db_metadata'").fetchone()
            version = metadata and conn.execute(
                "select value from _db_metadata where key='schema_version'"
            ).fetchone()
        if not version or int(version[0]) != SCHEMA_VERSION:
            subprocess.run(["uv", "run", "python", "-m", "launcher", "kernel-profile",
                            "migrate-db", str(directory)], check=True)
            return


def sql_value(value):
    return bytes.fromhex(value["bytes_hex"]) if isinstance(value, dict) else value


def lane_history(ancestor, lane, tmp):
    """Find exact measurements published between a common base and a later refresh."""
    @lru_cache
    def versions(filename):
        commits = git("rev-list", "--ancestry-path", "--first-parent", "--reverse",
                      f"{ancestor}..{lane}^", "--", DB / filename).decode().splitlines()
        paths = []
        for commit in commits:
            path = tmp / f"{commit}-{filename}"
            extract(commit, DB / filename, path)
            if path.is_file():
                paths.append(path)
        return paths
    return versions


def matches_earlier_release(paths, conflict, query, key):
    # The integrator can have a complete registrar grid before its data commit
    # lands. Accept a later revision only when the lane published that exact row.
    table = conflict["table"]
    record = conflict["left"]
    fields = ", ".join(f'"{column}"' for column in record)
    expected = tuple(sql_value(value) for value in record.values())
    for path in paths:
        with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True)) as conn:
            names = {r[1] for r in conn.execute(f'PRAGMA table_info("{table}")')}
            if set(record) <= names:
                row = conn.execute(f'SELECT {fields} FROM "{table}" WHERE {query}', key).fetchone()
                if row == expected:
                    return True
    return False


def base_refresh(report, base, left, right, history=None):
    """Retain independent measurements. Accept a refresh only against its exact ancestor."""
    for conflict in report["conflicts"]:
        table = conflict["table"]
        if table.startswith("_"):
            raise ValueError(f"Conflicting provenance in {table}")
        filename = f"{table}.db"
        query = " AND ".join(f'"{k}" IS ?' for k in conflict["key"])
        key = tuple(sql_value(v) for v in conflict["key"].values())
        columns = conflict["differing_columns"]
        with closing(sqlite3.connect(f"file:{base / filename}?mode=ro", uri=True)) as conn:
            fields = ", ".join(f'"{col}"' for col in columns)
            old = conn.execute(f'SELECT {fields} FROM "{table}" WHERE {query}', key).fetchone()
        for side, directory in [("left", left), ("right", right)]:
            if old == tuple(sql_value(conflict[side][col]) for col in columns):
                with closing(sqlite3.connect(directory / filename)) as conn:
                    conn.execute(f'DELETE FROM "{table}" WHERE {query}', key)
                    conn.commit()
                break
        else:
            if not history or not matches_earlier_release(history(filename), conflict, query, key):
                raise ValueError(f"Independent edits to {table} {key}. See {report['output']['path']}")
            with closing(sqlite3.connect(left / filename)) as conn:
                conn.execute(f'DELETE FROM "{table}" WHERE {query}', key)
                conn.commit()


def fold(args, temp):
    left, right, base, out = [temp / n for n in ("left", "right", "base", "union")]
    for directory in (left, right, base):
        directory.mkdir()
    if args.lane:
        ancestor = git("merge-base", "HEAD", args.lane).decode().strip()
        paths = git("diff", "--name-only", "--no-renames", "--diff-filter=AM", ancestor, args.lane, "--", DB).decode().splitlines()
        for path in map(Path, paths):
            extract(args.lane, path, right / path.name)
            extract(ancestor, path, base / path.name)
    else:
        for path in args.fill.glob("*.db"):
            snapshot(path, right / path.name)
            if args.refresh_from:
                extract(args.refresh_from, DB / path.name, base / path.name)
        if not list(right.iterdir()):
            raise ValueError(f"No kind databases in {args.fill}")
    if not list(right.iterdir()):
        return
    for path in right.iterdir():
        dest = DB / path.name
        if dest.exists():
            snapshot(dest, left / path.name)
    for directory in (left, right, base):
        upgrade_if_needed(directory)
    cmd = ["uv", "run", "python", "-m", "launcher", "kernel-profile", "merge-db",
           str(left), str(right), "--output", str(out), "--report", str(args.report)]
    result = subprocess.run(cmd)
    report = json.loads(args.report.read_text())
    if not report["output"]["published"]:
        if not report["conflicts"]:
            result.check_returncode()
            raise ValueError("Merge did not publish output")
        shutil.copy2(args.report, args.report.with_suffix(".three-way.json"))
        if args.lane or args.refresh_from:
            base_refresh(report, base, left, right,
                         lane_history(ancestor, args.lane, temp) if args.lane else None)
        else:
            repeats = json.loads(Path(__file__).with_name("parallel_comm_repeats.json").read_text())
            for conflict in report["conflicts"]:
                if conflict not in repeats:
                    raise ValueError(f"Unreviewed fill conflict: {conflict['key']}")
                # These exact repeats have been reviewed, including both run keys.
                key = conflict["key"]
                with closing(sqlite3.connect(left / "row_all_gather.db")) as db:
                    db.execute("DELETE FROM row_all_gather WHERE args_hash=? AND backend=? AND gpu_name=?",
                               (sql_value(key["args_hash"]), key["backend"], key["gpu_name"]))
                    db.commit()
        subprocess.run(cmd, check=True)
    else:
        result.check_returncode()
    for path in out.glob("*.db"):
        dest = DB / path.name
        # SQLite's backup API rewrites header counters even for identical contents.
        if dest.exists():
            with closing(sqlite3.connect(dest)) as a, closing(sqlite3.connect(path)) as b:
                if a.serialize()[100:] == b.serialize()[100:]:
                    continue
                if list(a.iterdump()) == list(b.iterdump()):
                    continue
        shutil.copy2(path, dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--lane")
    source.add_argument("--fill", type=Path)
    parser.add_argument("--refresh-from", help="Exact Git ancestor of rows remeasured in this fill")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.refresh_from:
        if not args.fill:
            parser.error("--refresh-from requires a fill directory")
        subprocess.run(["git", "merge-base", "--is-ancestor", args.refresh_from, "HEAD"], check=True)
    with tempfile.TemporaryDirectory() as temp:
        fold(args, Path(temp))
