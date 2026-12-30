"""`launcher analyzer view`: path -> catalog id lookup and UI deep-link building.

The hash grammar is ServingStudioUI/app/src/location/format.ts
(`#/result/<kind-slug>/<encodeURIComponent(id)>?w=<workspace>`); the catalog
`display_name` is the path relative to the served root
(analyzer/rust/src/ui_service/discovery.rs::display_name).
"""

from __future__ import annotations

import http.server
import json
import os
import threading
import urllib.error
import urllib.request

import pytest

from launcher import analyzer_view as view
from launcher.cli import SUBCOMMANDS


def _catalogs() -> dict:
    return {
        "sweeps": {
            "sweeps": [{"workspace_id": "w_root_0", "sweep_id": "s_1", "display_name": "x"}]
        },
        "predictions": {
            "predictions": [
                {
                    "workspace_id": "w_root_0",
                    "prediction_id": "p_ab/c+d",
                    "display_name": "prefill_pp8",
                }
            ]
        },
        "runs": {
            "runs": [
                {"workspace_id": "w_root_0", "run_id": "r_x", "display_name": "x"},
                {"workspace_id": "w_root_0", "run_id": "r_1", "display_name": "runs/c64"},
            ]
        },
    }


def test_experiment_root_is_the_child_of_logs(tmp_path):
    run = tmp_path / "logs" / "20261129_0_exp" / "runs" / "c64"
    run.mkdir(parents=True)
    assert view.experiment_root(run) == (tmp_path / "logs" / "20261129_0_exp").resolve()
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    assert view.experiment_root(outside) == outside.resolve()


def test_symlinked_runs_dir_serves_the_link_target(tmp_path):
    # The Analyzer does not walk symlinked directories, so the root moves to the target.
    target = tmp_path / "scratch" / "runs"
    (target / "c64").mkdir(parents=True)
    experiment = tmp_path / "logs" / "exp"
    experiment.mkdir(parents=True)
    (experiment / "runs").symlink_to(target)
    run = experiment / "runs" / "c64"
    assert view.experiment_root(run) == target.resolve()
    assert view.display_name_for(view.experiment_root(run), view.served_path(run)) == "c64"
    assert view.experiment_root(experiment) == experiment


def test_single_run_sweep_yields_to_the_run():
    catalogs = {
        "sweeps": {
            "sweeps": [
                {"workspace_id": "w", "sweep_id": "s", "display_name": "c64", "num_runs": 1},
                {"workspace_id": "w", "sweep_id": "s_only", "display_name": "solo", "num_runs": 1},
            ]
        },
        "runs": {"runs": [{"workspace_id": "w", "run_id": "r", "display_name": "c64"}]},
    }
    assert view.find_result(catalogs, "c64").slug == "run"
    assert view.find_result(catalogs, "solo").slug == "sweep"


def test_display_name_matches_the_analyzer(tmp_path):
    root = tmp_path / "logs" / "exp"
    (root / "runs" / "c64").mkdir(parents=True)
    assert view.display_name_for(root, root / "runs" / "c64") == "runs/c64"
    assert view.display_name_for(root, root) == "exp"


def test_find_result_prefers_a_sweep_and_falls_back_to_an_ancestor():
    catalogs = _catalogs()
    assert view.find_result(catalogs, "x").slug == "sweep"
    assert view.find_result(catalogs, "prefill_pp8").id == "p_ab/c+d"
    nested = view.find_result(catalogs, "runs/c64/raw")
    assert (nested.slug, nested.id) == ("run", "r_1")
    assert view.find_result(catalogs, "nothing") is None


def test_result_hash_follows_the_ui_grammar():
    ref = view.ResultRef("prediction", "p_ab/c+d", "w_root_0", "prefill_pp8")
    assert view.result_hash(ref) == "#/result/prediction/p_ab%2Fc%2Bd?w=w_root_0"
    ref = view.ResultRef("kernel-profile", "kp_1~x", "w_root_1", "k")
    assert view.result_hash(ref) == "#/result/kernel-profile/kp_1~x?w=w_root_1"
    assert view.catalog_hash("w_root_0") == "#/results?w=w_root_0"


def test_port_base_reads_env(monkeypatch):
    monkeypatch.setenv("VIBESIM_PORT_BASE", "63042")
    assert view.port_base() == 63042


def test_pick_port_returns_a_free_pair():
    port = view.pick_port("127.0.0.1", 40000)
    assert view.port_free("127.0.0.1", port) and view.port_free("127.0.0.1", port + 1)


def test_stop_never_signals_a_process_that_reused_the_pid():
    pid = os.getpid()
    started = view.process_start_time(pid)
    assert view.running_pids({"processes": [{"pid": pid, "start_time": started}]}) == [pid]
    assert view.running_pids({"processes": [{"pid": pid, "start_time": started - 1}]}) == []


def test_background_does_not_report_a_dead_view_on_the_same_port(tmp_path, monkeypatch):
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    port = view.pick_port("127.0.0.1", 40000)
    stale = view.state_dir() / f"{port}.json"
    stale.write_text(json.dumps({"ready": True, "banner": "links of the dead view\n"}))
    argv = [str(tmp_path / "missing"), "--background", "--port", str(port)]
    # The new view fails (its result does not exist); the old links must not show.
    assert view.main(argv) == 1
    assert not stale.exists()


def test_subcommand_is_registered():
    assert "analyzer" in SUBCOMMANDS


def test_proxy_forwards_analyzer_and_404s_agent(tmp_path):
    (tmp_path / "index.html").write_text("<html>ui</html>")

    class FakeAnalyzer(http.server.BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            body = json.dumps({"path": self.path}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    api = http.server.HTTPServer(("127.0.0.1", 0), FakeAnalyzer)
    ui = view._Server(
        ("127.0.0.1", 0), view.make_handler(tmp_path, "127.0.0.1", api.server_address[1])
    )
    for server in (api, ui):
        threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{ui.server_address[1]}"
    try:
        with urllib.request.urlopen(f"{base}/api/analyzer/v1/runs") as response:
            assert json.loads(response.read()) == {"path": "/api/analyzer/v1/runs"}
        with pytest.raises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(f"{base}/api/agent/v1/workspaces")
        assert error.value.code == 404
        assert json.loads(error.value.read())["error"].startswith("not available")
        with urllib.request.urlopen(f"{base}/some/deep/route") as response:
            assert b"ui" in response.read()
    finally:
        ui.shutdown()
        api.shutdown()
