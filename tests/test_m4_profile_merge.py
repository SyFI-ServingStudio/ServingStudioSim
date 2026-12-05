import sqlite3
import subprocess

import pytest

from tools.m4.merge_profiles import base_refresh, lane_history


def test_staged_row_requires_exact_lane_history(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    subprocess.run(["git", "init", "-q"], check=True)
    path = tmp_path / "profiling/profile_db/attention.db"
    path.parent.mkdir(parents=True)

    def write(directory, value, run):
        directory.mkdir(exist_ok=True)
        with sqlite3.connect(directory / path.name) as db:
            db.execute("create table if not exists attention (key primary key, time_ms, run_key)")
            db.execute("insert or replace into attention values (1, ?, ?)", (value, run))

    def commit(value, run):
        write(path.parent, value, run)
        subprocess.run(["git", "add", str(path)], check=True)
        subprocess.run(["git", "-c", "user.name=Test", "-c", "user.email=test@example.com",
                        "commit", "-qm", run], check=True)
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()

    base = commit(10.0, "base")
    commit(8.0, "staged")
    tip = commit(7.0, "later")
    history = lane_history(base, tip, tmp_path)
    a, b, c = (tmp_path / side for side in ("base", "left", "right"))
    write(a, 10.0, "base")
    write(c, 7.0, "later")
    for run_key in ("independent", "staged"):
        write(b, 8.0, run_key)
        report = {"output": {"path": "union"}, "conflicts": [{
            "table": "attention", "key": {"key": 1}, "differing_columns": ["time_ms", "run_key"],
            "left": {"key": 1, "time_ms": 8.0, "run_key": run_key},
            "right": {"key": 1, "time_ms": 7.0, "run_key": "later"},
        }]}
        if run_key == "independent":
            with pytest.raises(ValueError, match="Independent edits"):
                base_refresh(report, a, b, c, history)
        else:
            base_refresh(report, a, b, c, history)
        with sqlite3.connect(b / path.name) as db:
            assert db.execute("select count(*) from attention").fetchone()[0] == (run_key != "staged")
