"""`python -m launcher analyzer view PATH`: one command from a result to a browser tab.

The full ServingStudio stack (Agent backend + Analyzer + Vite dev UI, see the
workspace `reproduce.md`) is the way to *work* in the UI. Looking at one finished
result does not need any of it: the UI's result views only read the Analyzer's
read-only `/api/analyzer/v1/` API. This command starts exactly that:

1. ``target/release/analyze serve --logs-root ROOT`` on ``HOST:PORT+1``, where
   ROOT is the experiment directory that holds PATH (the child of ``logs/``), so
   the catalog scan stays small;
2. a small static server on ``HOST:PORT`` for the built UI bundle, which proxies
   ``/api/analyzer/v1/`` and ``/api/dev/`` to the Analyzer and answers every
   ``/api/agent/v1/`` request with a JSON 404 (there is no Agent backend; the UI
   then shows no conversations and no workspace files, and its result views are
   unaffected);
3. it looks PATH up in the Analyzer catalog (sweeps, predictions, alignments,
   runs, kernel profiles, kernel measurements — the catalog `display_name` is the
   path relative to its root) and prints the UI deep link in the hash-route
   grammar of ``ServingStudioUI/app/src/location/format.ts``:
   ``#/result/<kind-slug>/<percent-encoded id>?w=<workspace>``.

Ctrl-C stops both servers. ``--background`` detaches them, records the pids in a
state file under ``$TMPDIR``, and ``analyzer view --stop`` stops them again.

The UI bundle is ``ServingStudioUI/app/dist`` beside this checkout (override:
``--ui-dir`` or ``SERVINGSTUDIO_VIEW_UI_DIR``). When that bundle is missing or
older than the UI repository's last commit, the committed UI HEAD is exported to
``$TMPDIR/analyzer-view-ui/<sha>`` and built there with Vite, so the UI checkout
(and any uncommitted work in it) is never written to.
"""

from __future__ import annotations

import argparse
import contextlib
import http.client
import http.server
import json
import os
import signal
import socket
import socketserver
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = REPO_ROOT.parent

ANALYZER_PREFIXES = ("/api/analyzer/v1/", "/api/dev/")
AGENT_PREFIX = "/api/agent/v1/"

# `KIND_SLUG` of ServingStudioUI/app/src/location/grammar.ts, keyed by the
# Analyzer catalog list that serves the kind: (list route, list key, id field).
CATALOG_KINDS: tuple[tuple[str, str, str, str], ...] = (
    # slug, route, list key, id field. A sweep is tried first: an experiment
    # directory that is a sweep should open the sweep view, not one of its runs.
    ("sweep", "sweeps", "sweeps", "sweep_id"),
    ("prediction", "predictions", "predictions", "prediction_id"),
    ("alignment", "alignments", "alignments", "alignment_id"),
    ("run", "runs", "runs", "run_id"),
    ("kernel-profile", "kernel-profiles", "kernel_profiles", "profile_id"),
    ("kernel-measurement", "kernel-measurements", "kernel_measurements", "measurement_id"),
)

# Clear of the three ports the full stack takes at VIBESIM_PORT_BASE.
DEFAULT_PORT_OFFSET = 10


class ViewError(RuntimeError):
    """A user-facing failure; printed without a traceback."""


# ---------------------------------------------------------------------------
# Pure helpers (unit-tested in tests/test_analyzer_view.py)
# ---------------------------------------------------------------------------


def _logical(path: Path) -> Path:
    """Absolute and normalized, but with symlinks kept (unlike `resolve`)."""
    path = Path(os.path.normpath(os.path.abspath(path)))
    return path.parent if path.is_file() else path


def experiment_root(path: Path) -> Path:
    """The directory to serve for `path`: its ancestor directly under `logs/`.

    `logs/20261129_0_x/runs/a/b` -> `logs/20261129_0_x`. A path outside any
    `logs/` directory is served as is (a file is served by its directory).

    The Analyzer's discovery does not follow symlinked directories, so when the
    way from that ancestor down to `path` crosses one (e.g. `runs -> /scratch/..`),
    the root is the symlink's target instead, which the Analyzer can walk.
    """
    path = _logical(path)
    root = path
    for candidate in (path, *path.parents):
        if candidate.parent.name == "logs":
            root = candidate
            break
    crossed = None
    for candidate in (path, *path.parents):
        if candidate == root:
            break
        if candidate.is_symlink():
            crossed = candidate  # keep going: the topmost one wins
    return crossed.resolve() if crossed is not None else root


def served_path(path: Path) -> Path:
    """`path` as seen from its `experiment_root` (symlinks resolved only when
    the root is a symlink target)."""
    logical = _logical(path)
    root = experiment_root(path)
    try:
        logical.relative_to(root)
        return logical
    except ValueError:
        return logical.resolve()


def display_name_for(root: Path, path: Path) -> str:
    """The Analyzer catalog `display_name` of `path` under `root`
    (`ui_service/discovery.rs::display_name`): the relative path joined with
    `/`, or the root's own name when they are the same directory."""
    root = _logical(root)
    path = _logical(path)
    relative = path.relative_to(root)
    parts = relative.parts
    return "/".join(parts) if parts else root.name


@dataclass(frozen=True)
class ResultRef:
    slug: str
    id: str
    workspace: str
    display_name: str


def find_result(catalogs: dict[str, dict], display_name: str) -> ResultRef | None:
    """Look `display_name` up in the fetched catalog lists (keyed by route).

    Exact match first, in `CATALOG_KINDS` order (so a sweep directory links
    the sweep). Failing that, the nearest catalogued ancestor of the path is
    returned, so pointing at e.g. `.../runs/x/raw` still opens run `x`.
    """
    entries: list[tuple[str, str, str, str]] = []
    single_run_sweeps: list[tuple[str, str, str, str]] = []
    for slug, route, key, id_field in CATALOG_KINDS:
        for entry in (catalogs.get(route) or {}).get(key, []) or []:
            name = entry.get("display_name")
            ident = entry.get(id_field)
            if not (isinstance(name, str) and isinstance(ident, str)):
                continue
            row = (slug, ident, str(entry.get("workspace_id", "")), name)
            # A single run's directory is also a one-member "sweep"; the run
            # view is the richer page for it, so such a sweep matches last.
            if slug == "sweep" and entry.get("num_runs") == 1:
                single_run_sweeps.append(row)
            else:
                entries.append(row)
    entries += single_run_sweeps
    for slug, ident, workspace, name in entries:
        if name == display_name:
            return ResultRef(slug, ident, workspace, name)
    best: tuple[str, str, str, str] | None = None
    for entry in entries:
        name = entry[3]
        if display_name.startswith(name + "/") and (best is None or len(name) > len(best[3])):
            best = entry
    return ResultRef(best[0], best[1], best[2], best[3]) if best else None


def result_hash(ref: ResultRef) -> str:
    """`formatLocation` of a result view (ServingStudioUI location/format.ts):
    `#/result/<kind-slug>/<encodeURIComponent(id)>?w=<encodeURIComponent(ws)>`."""
    route = f"#/result/{ref.slug}/{urllib.parse.quote(ref.id, safe=_URI_COMPONENT_SAFE)}"
    if ref.workspace:
        route += f"?w={urllib.parse.quote(ref.workspace, safe=_URI_COMPONENT_SAFE)}"
    return route


# encodeURIComponent leaves A-Z a-z 0-9 - _ . ! ~ * ' ( ) unescaped.
_URI_COMPONENT_SAFE = "-_.!~*'()"


def catalog_hash(workspace: str) -> str:
    """The catalog view (`#/results?w=...`) filtered to one workspace root."""
    return f"#/results?w={urllib.parse.quote(workspace, safe=_URI_COMPONENT_SAFE)}"


def port_base() -> int:
    """`VIBESIM_PORT_BASE` from the environment, then the workspace `.env`,
    then the per-user default `60030 + 3 x UID` (scripts/service-env.sh)."""
    value = os.environ.get("VIBESIM_PORT_BASE")
    if not value:
        env_file = WORKSPACE_ROOT / ".env"
        if env_file.is_file():
            for line in env_file.read_text().splitlines():
                line = line.strip().removeprefix("export ").strip()
                if line.startswith("VIBESIM_PORT_BASE="):
                    value = line.split("=", 1)[1].strip().strip("'\"")
    if value:
        return int(value)
    return 60030 + 3 * os.getuid()


def port_free(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((host, port))
        except OSError:
            return False
    return True


def pick_port(host: str, start: int, attempts: int = 200) -> int:
    """The first `port` >= `start` with both `port` and `port + 1` free."""
    for port in range(start, start + 2 * attempts, 2):
        if port + 1 < 65536 and port_free(host, port) and port_free(host, port + 1):
            return port
    raise ViewError(f"no free port pair in {start}..{start + 2 * attempts}")


def require_free_ports(host: str, port: int) -> None:
    for candidate in (port, port + 1):
        if not port_free(host, candidate):
            raise ViewError(f"port {candidate} on {host} is in use; pass another --port")


def tunnel_line(port: int, server: str) -> str:
    """The tunnel for a loopback view. One port: the browser only talks to the UI
    server, whose proxy reaches the Analyzer."""
    return f"ssh -N -L {port}:localhost:{port} {server}"


# ---------------------------------------------------------------------------
# UI bundle
# ---------------------------------------------------------------------------


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True
    ).stdout.strip()


def resolve_ui_dir(explicit: Path | None, allow_build: bool) -> tuple[Path, str]:
    """The bundle directory to serve and a one-line note on where it came from."""
    override = explicit or (
        Path(os.environ["SERVINGSTUDIO_VIEW_UI_DIR"])
        if os.environ.get("SERVINGSTUDIO_VIEW_UI_DIR")
        else None
    )
    if override is not None:
        if not (override / "index.html").is_file():
            raise ViewError(f"UI dir {override} has no index.html")
        return override.resolve(), f"UI bundle {override} (explicit)"

    app = WORKSPACE_ROOT / "ServingStudioUI" / "app"
    dist = app / "dist"
    if not app.is_dir():
        raise ViewError(f"no ServingStudioUI checkout at {app}; pass --ui-dir")
    head = _git(app, "rev-parse", "HEAD")
    head_time = int(_git(app, "log", "-1", "--format=%ct", "HEAD", "--", "."))
    index = dist / "index.html"
    if index.is_file() and index.stat().st_mtime >= head_time:
        return dist, f"UI bundle {dist} (newer than UI HEAD {head[:8]})"
    reason = "missing" if not index.is_file() else "older than UI HEAD"

    cache = Path(os.environ.get("TMPDIR", "/tmp")) / "analyzer-view-ui" / head[:12]
    built = cache / "dist"
    if (built / "index.html").is_file():
        return built, f"UI bundle {built} (built earlier from UI HEAD {head[:8]}; {dist} {reason})"
    if not allow_build:
        raise ViewError(f"{dist} is {reason}; rerun without --no-build or pass --ui-dir")
    if not (app / "node_modules").is_dir():
        raise ViewError(f"{dist} is {reason} and {app}/node_modules is absent; run npm ci there")
    print(
        f"[view] {dist} is {reason}; building UI HEAD {head[:8]} into {built} "
        "(npm/vite, ~1 min; the UI checkout is not touched)",
        file=sys.stderr,
    )
    source = cache / "src"
    if source.exists():
        subprocess.run(["rm", "-rf", str(source)], check=True)
    source.mkdir(parents=True)
    archive = subprocess.Popen(
        ["git", "-C", str(app), "archive", "HEAD", "."], stdout=subprocess.PIPE
    )
    subprocess.run(["tar", "-x", "-C", str(source)], stdin=archive.stdout, check=True)
    if archive.wait() != 0:
        raise ViewError("git archive of the UI failed")
    (source / "node_modules").symlink_to(app / "node_modules")
    result = subprocess.run(
        ["npx", "vite", "build", "--outDir", str(built), "--emptyOutDir"],
        cwd=source,
        stdout=sys.stderr,
        stderr=sys.stderr,
    )
    if result.returncode != 0 or not (built / "index.html").is_file():
        raise ViewError(f"UI build failed (exit {result.returncode}) in {source}")
    return built, f"UI bundle {built} (built now from UI HEAD {head[:8]}; {dist} {reason})"


# ---------------------------------------------------------------------------
# Static server + API proxy
# ---------------------------------------------------------------------------


def make_handler(ui_dir: Path, api_host: str, api_port: int):
    class Handler(http.server.SimpleHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(ui_dir), **kwargs)

        def log_message(self, format, *args):  # noqa: A002 - stdlib signature
            if os.environ.get("ANALYZER_VIEW_ACCESS_LOG"):
                super().log_message(format, *args)

        def _route(self) -> str:
            return urllib.parse.urlsplit(self.path).path

        def _json(self, status: int, body: dict) -> None:
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(data)

        def _proxy(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(length) if length else None
            headers = {
                key: value
                for key, value in self.headers.items()
                if key.lower() not in ("host", "connection", "accept-encoding")
            }
            connection = http.client.HTTPConnection(api_host, api_port, timeout=600)
            try:
                connection.request(self.command, self.path, body=body, headers=headers)
                response = connection.getresponse()
                data = response.read()
            except OSError as error:
                self._json(502, {"error": f"analyzer unreachable: {error}"})
                return
            finally:
                connection.close()
            self.send_response(response.status)
            for key, value in response.getheaders():
                if key.lower() not in ("transfer-encoding", "connection", "content-length"):
                    self.send_header(key, value)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(data)

        def _dispatch(self, static: bool) -> None:
            route = self._route()
            if route.startswith(ANALYZER_PREFIXES):
                self._proxy()
            elif route.startswith(AGENT_PREFIX) or route.startswith("/api/"):
                self._json(
                    404,
                    {"error": "not available: analyzer view serves no Agent backend"},
                )
            elif static:
                if not (ui_dir / route.lstrip("/")).exists():
                    self.path = "/index.html"
                if self.command == "HEAD":
                    super().do_HEAD()
                else:
                    super().do_GET()
            else:
                self._json(405, {"error": "method not allowed"})

        def do_GET(self):  # noqa: N802 - stdlib naming
            self._dispatch(static=True)

        def do_HEAD(self):  # noqa: N802
            self._dispatch(static=True)

        def do_POST(self):  # noqa: N802
            self._dispatch(static=False)

        def do_PUT(self):  # noqa: N802
            self._dispatch(static=False)

        def do_DELETE(self):  # noqa: N802
            self._dispatch(static=False)

    return Handler


class _Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


# ---------------------------------------------------------------------------
# Analyzer process + catalog lookup
# ---------------------------------------------------------------------------


def analyzer_binary() -> Path:
    from .exec import analyzer_binary_path, cargo_build_analyzer

    binary = analyzer_binary_path("release")
    if not binary.is_file():
        print("[view] building the release analyzer ...", file=sys.stderr)
        if not cargo_build_analyzer("release") or not binary.is_file():
            raise ViewError(f"analyzer build failed; expected {binary}")
    return binary


def fetch_json(base: str, route: str, timeout: float = 600) -> dict:
    with urllib.request.urlopen(f"{base}/api/analyzer/v1/{route}", timeout=timeout) as response:
        return json.loads(response.read())


def wait_ready(base: str, process: subprocess.Popen, timeout: float = 60) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise ViewError(f"analyzer exited with code {process.returncode}")
        try:
            # Any HTTP answer means the listener is up; this route needs a
            # query and answers 400 without one, which is fine here.
            fetch_json(base, "hardware/gpus", timeout=2)
            return
        except urllib.error.HTTPError:
            return
        except (urllib.error.URLError, OSError, ValueError):
            time.sleep(0.3)
    raise ViewError(f"analyzer at {base} not ready after {timeout:.0f} s")


def fetch_catalogs(base: str) -> dict[str, dict]:
    catalogs = {}
    for _slug, route, _key, _id in CATALOG_KINDS:
        try:
            catalogs[route] = fetch_json(base, route)
        except (urllib.error.URLError, OSError, ValueError) as error:
            print(f"[view] warn: catalog {route} unavailable: {error}", file=sys.stderr)
    return catalogs


# ---------------------------------------------------------------------------
# State file (--background / --stop)
# ---------------------------------------------------------------------------


def state_dir() -> Path:
    directory = Path(os.environ.get("TMPDIR", "/tmp")) / f"analyzer-view-{os.getuid()}"
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def process_start_time(pid: int) -> int | None:
    """Kernel start time of `pid` in clock ticks since boot, None if it is gone."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except (FileNotFoundError, ProcessLookupError):
        return None
    # Field 22; the command name (field 2) may itself hold spaces and parentheses.
    state, *fields = stat.rpartition(")")[2].split()
    return None if state == "Z" else int(fields[18])


def running_pids(state: dict) -> list[int]:
    """The view's own processes that still run. The recorded start time tells them
    from a later process that got the same pid, which `--stop` must not signal."""
    return [
        entry["pid"]
        for entry in state["processes"]
        if process_start_time(entry["pid"]) == entry["start_time"]
    ]


def stop_views(port: int | None) -> int:
    files = sorted(state_dir().glob("*.json"))
    if port is not None:
        files = [path for path in files if path.stem == str(port)]
    if not files:
        print("[view] no running analyzer view" + (f" on port {port}" if port else ""))
        return 0
    for path in files:
        state = json.loads(path.read_text())
        for pid in running_pids(state):
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGTERM)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and running_pids(state):
            time.sleep(0.1)
        for pid in running_pids(state):
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)
        path.unlink(missing_ok=True)
        print(f"[view] stopped analyzer view on port {state.get('port')} ({state.get('roots')})")
    return 0


def list_views() -> int:
    files = sorted(state_dir().glob("*.json"))
    for path in files:
        state = json.loads(path.read_text())
        alive = running_pids(state)
        print(f"port {state['port']}  {'running' if alive else 'dead'}  {state.get('log')}")
        for link in state.get("links", []):
            print(f"  {link}")
    if not files:
        print("[view] no running analyzer view")
    return 0


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m launcher analyzer view",
        description=(
            "Serve the Analyzer + built ServingStudio UI for one or more result "
            "directories and print deep links (no Agent backend needed)."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            "  python -m launcher analyzer view logs/20261129_0_predict_x\n"
            "  python -m launcher analyzer view logs/A logs/B --background\n"
            "  python -m launcher analyzer view --list\n"
            "  python -m launcher analyzer view --stop [--port N]\n"
            "\n"
            "Ports: --port (UI) and --port+1 (Analyzer API). Default: the first free\n"
            "pair from VIBESIM_PORT_BASE+10 (VIBESIM_PORT_BASE from the env or the\n"
            "workspace .env). UI bundle: --ui-dir, SERVINGSTUDIO_VIEW_UI_DIR, or\n"
            "ServingStudioUI/app/dist (rebuilt from UI HEAD into $TMPDIR when stale)."
        ),
    )
    parser.add_argument("paths", nargs="*", type=Path, help="Result or experiment directories.")
    parser.add_argument("--port", type=int, default=None, help="UI port (API = port+1).")
    parser.add_argument(
        "--host", default="127.0.0.1", help="Bind address for both servers (default 127.0.0.1)."
    )
    parser.add_argument("--ui-dir", type=Path, default=None, help="Built UI bundle to serve.")
    parser.add_argument(
        "--no-build", action="store_true", help="Fail instead of building a stale UI bundle."
    )
    parser.add_argument(
        "--open", action="store_true", help="Also open the first link in a local browser."
    )
    parser.add_argument(
        "--background", action="store_true", help="Detach; write pids to a state file."
    )
    parser.add_argument("--stop", action="store_true", help="Stop background views (--port: one).")
    parser.add_argument("--list", action="store_true", help="List background views.")
    parser.add_argument(
        "--public-host",
        default=None,
        help="Host name printed in links (default: this machine's short hostname).",
    )
    parser.add_argument("--_child", action="store_true", help=argparse.SUPPRESS)
    return parser


def main(argv: list[str]) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.stop:
            return stop_views(args.port)
        if args.list:
            return list_views()
        if not args.paths:
            raise ViewError("give at least one result directory (or --stop / --list)")
        if args.background and not args._child:
            return _spawn_background(argv, args)
        return _serve(args)
    except ViewError as error:
        print(f"[view] error: {error}", file=sys.stderr)
        return 1


def _spawn_background(argv: list[str], args: argparse.Namespace) -> int:
    port = (
        args.port
        if args.port is not None
        else pick_port(args.host, port_base() + DEFAULT_PORT_OFFSET)
    )
    require_free_ports(args.host, port)
    # A view that died without cleaning up leaves its state file; with both ports
    # free it is stale, and reading it below would print the dead view's links.
    state_file = state_dir() / f"{port}.json"
    state_file.unlink(missing_ok=True)
    child_argv = [a for a in argv if a != "--background"]
    if args.port is None:
        child_argv += ["--port", str(port)]
    log = state_dir() / f"{port}.log"
    with open(log, "w") as stream:
        process = subprocess.Popen(
            [sys.executable, "-m", "launcher", "analyzer", "view", *child_argv, "--_child"],
            cwd=Path.cwd(),
            stdout=stream,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
    deadline = time.monotonic() + 900
    while time.monotonic() < deadline:
        if process.poll() is not None:
            sys.stdout.write(log.read_text())
            raise ViewError(f"background view exited with code {process.returncode}; log {log}")
        if state_file.is_file():
            state = json.loads(state_file.read_text())
            if state.get("ready"):
                sys.stdout.write(state["banner"])
                print(f"background: pids in {state_file}, log {log}")
                print("stop with:  python -m launcher analyzer view --stop" + f" --port {port}")
                return 0
        time.sleep(0.3)
    raise ViewError(f"background view not ready; log {log}")


def _serve(args: argparse.Namespace) -> int:
    paths = [_logical(p) for p in args.paths]
    for path in paths:
        if not path.exists():
            raise ViewError(f"{path} does not exist")
    roots: list[Path] = []
    for path in paths:
        root = experiment_root(path)
        if root not in roots:
            roots.append(root)

    ui_dir, ui_note = resolve_ui_dir(args.ui_dir, allow_build=not args.no_build)
    port = (
        args.port
        if args.port is not None
        else pick_port(args.host, port_base() + DEFAULT_PORT_OFFSET)
    )
    api_port = port + 1
    require_free_ports(args.host, port)

    binary = analyzer_binary()
    command = [str(binary), "serve", "--bind", f"{args.host}:{api_port}"]
    for root in roots:
        command += ["--logs-root", str(root)]
    analyzer = subprocess.Popen(command, stdin=subprocess.DEVNULL, start_new_session=True)
    server = None
    state_file = state_dir() / f"{port}.json"

    def shutdown(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, shutdown)
    try:
        api_host = "127.0.0.1" if args.host in ("0.0.0.0", "") else args.host
        api_base = f"http://{api_host}:{api_port}"
        wait_ready(api_base, analyzer)
        catalogs = fetch_catalogs(api_base)

        public = args.public_host or socket.gethostname().split(".")[0]
        link_host = public if args.host != "127.0.0.1" else "localhost"
        lines = []
        links = []
        for path in paths:
            root = experiment_root(path)
            workspace = f"w_root_{roots.index(root)}"
            ref = find_result(catalogs, display_name_for(root, served_path(path)))
            if ref is None:
                url = f"http://{link_host}:{port}/{catalog_hash(workspace)}"
                lines.append(f"  {path}\n    (not in the catalog; showing the result list) {url}")
            else:
                url = f"http://{link_host}:{port}/{result_hash(ref)}"
                lines.append(f"  {path}\n    {ref.slug} {ref.display_name}\n    {url}")
            links.append(url)

        server = _Server((args.host, port), make_handler(ui_dir, api_host, api_port))
        banner = (
            f"[view] {ui_note}\n"
            f"[view] analyzer {binary} on {args.host}:{api_port}, roots: "
            + ", ".join(str(r) for r in roots)
            + f"\n[view] UI on http://{args.host}:{port}/\n"
            + "\n".join(lines)
            + "\n"
        )
        if args.host in ("127.0.0.1", "localhost"):
            banner += (
                "from your laptop:\n  "
                + tunnel_line(port, public)
                + f"\n  then open the links above (localhost:{port})\n"
            )
        state = {
            "port": port,
            "api_port": api_port,
            "host": args.host,
            "processes": [
                {"pid": pid, "start_time": process_start_time(pid)}
                for pid in (os.getpid(), analyzer.pid)
            ],
            "roots": [str(r) for r in roots],
            "links": links,
            "log": str(state_dir() / f"{port}.log") if args._child else None,
            "banner": banner,
            "ready": True,
        }
        state_file.write_text(json.dumps(state, indent=2))
        sys.stdout.write(banner)
        if not args._child:
            print("Ctrl-C stops both servers.")
        sys.stdout.flush()
        if args.open and links:
            import webbrowser

            webbrowser.open(links[0])
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if server is not None:
            server.server_close()
        if analyzer.poll() is None:
            analyzer.terminate()
            try:
                analyzer.wait(5)
            except subprocess.TimeoutExpired:
                analyzer.kill()
        if state_file.is_file():
            with contextlib.suppress(ValueError, KeyError, OSError):
                if json.loads(state_file.read_text())["processes"][0]["pid"] == os.getpid():
                    state_file.unlink()
        print("[view] stopped", file=sys.stderr)
    return 0
