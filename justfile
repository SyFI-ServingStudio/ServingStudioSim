# ServingStudioSim test-tier runner. One recipe per capability tier (see tests/conftest.py
# + skill `dev-run-tests`). Install just: `cargo install just` (or your package mgr).
#
#   just              # = test-cpu (the fast default gate)
#   just test-presets # every public preset built through the simulator
#   just test-gpu     # GPU tier (throughput regression etc.)
#   just test-all     # cpu + presets + gpu
#   just test-bench # separate perf step; run after test-all for full validation

# libpython dir — the Rust test binary embeds PyO3 and crashes on
# `libpython3.12.so` without it on LD_LIBRARY_PATH (uv pins the 3.12 interp).
libdir := `uv run --no-sync python -c "import sysconfig; print(sysconfig.get_config_var('LIBDIR'))"`

# Default: the cpu gate.
default: test-cpu

# Sync the uv env. DeepGEMM is not in it: only the profiler images run it
# (pyproject.toml's `deepgemm` group), so a host compiles nothing here.
sync:
    uv sync

# The image each L1 profile env runs in (profiling/container/README.md):
# `just profile-container-build default`, or every image with no argument.
profile-container-build *images:
    uv run python -m profiling.container.images build {{images}}

# The reference engines (reference_engines/README.md): `just ref materialize vllm`,
# `export-patches`, `bump-base`, `build-image`.
ref verb engine *args:
    uv run python -m reference_engines {{verb}} {{engine}} {{args}}

# The Rust tests run beside pytest; their log prints after it, in full on failure.
# `workers` is the xdist worker count. Not `auto`: that means one worker per core,
# and each worker pays ~9 s importing torch + flashinfer, so a big host spends
# more on startup than it saves. 16 is the measured knee here (17 s, against 19 s
# at 8 and 24); override on a smaller machine with `just test-cpu 4`.
# cpu tier — Rust unit tests + deterministic mocked pytest. No GPU.
test-cpu workers="16": sync
    #!/usr/bin/env bash
    set -uo pipefail
    rust_log="$(mktemp "${TMPDIR:-/tmp}/test-cpu-rust.XXXXXX")"
    LD_LIBRARY_PATH="{{libdir}}:${LD_LIBRARY_PATH:-}" uv run --no-sync cargo test -p common -p kernel -p contract -p ledger -p language -p op -p 'model-*' -p simulator --lib --test compiler >"$rust_log" 2>&1 &
    rust_pid=$!
    uv run --no-sync pytest -m "not gpu and not agent and not bench and not presets" -n {{workers}}
    pytest_rc=$?
    wait "$rust_pid"
    rust_rc=$?
    if [ "$rust_rc" -ne 0 ]; then cat "$rust_log"; else grep -E "^test result:" "$rust_log"; fi
    rm -f "$rust_log"
    [ "$pytest_rc" -eq 0 ] && [ "$rust_rc" -eq 0 ]

# The release simulator and analyzer the gpu and bench tiers run; `-m presets` builds them itself.
build-release: sync
    uv run --no-sync python -c "from launcher.exec import cargo_build; raise SystemExit(not cargo_build('release'))"

# Builds every public predict and sim preset member through the release
# simulator (cost trees, then a dry-run per capture) and checks profile.db covers
# it. Run it after touching presets, the public API or the catalog.
# presets tier — every public preset member built and measured.
test-presets workers="32": sync
    uv run --no-sync pytest -m presets -n {{workers}} --dist loadgroup

# gpu tier — needs a CUDA device. Auto-includes needs_binary/needs_db tests when
# present; the perf_api bridge / launcher set their own subprocess env.
test-gpu: build-release
    uv run --no-sync pytest -m gpu

# agent tier — Codex runner+judge skill cases (expensive; opt-in).
test-agent: sync
    uv run --no-sync python tests/skill_tests/run_codex_skill_tests.py

# bench tier — separate perf step: sim-speed (warn-only) + Rust release microbenches (ignored).
test-bench: build-release
    uv run --no-sync pytest -m bench
    LD_LIBRARY_PATH="{{libdir}}:${LD_LIBRARY_PATH:-}" uv run --no-sync cargo test -p common -p kernel -p contract -p ledger -p language -p op -p 'model-*' -p simulator --release -- --ignored --nocapture

# Main correctness gate (cpu + presets + gpu). Full validation also runs `just test-bench`.
test-all: test-cpu test-presets test-gpu

# (Re)record per-GPU goldens for throughput + sim-speed on this device.
update-golden: sync
    uv run --no-sync pytest -m "gpu or bench" --update-golden

# Arch goldens (tests/golden/arch/README.md): frozen kernels, Inputs and costs the model programs are
# held to. The priced ones need profile.db; no GPU. `filter` is part of a test's path.
test-arch-golden filter="" workers="16": sync
    LD_LIBRARY_PATH="{{libdir}}:${LD_LIBRARY_PATH:-}" uv run --no-sync python tests/golden/arch/run.py --filter "{{filter}}" --workers {{workers}}

# Re-record them and print what changed. Read that before committing: this is the only writer.
update-arch-golden filter="" workers="16": sync
    LD_LIBRARY_PATH="{{libdir}}:${LD_LIBRARY_PATH:-}" uv run --no-sync python tests/golden/arch/run.py --record --filter "{{filter}}" --workers {{workers}}

# ── alignment campaigns (skill: operate-run-alignment) ───────────────────────
# The campaign layer drives the five alignment phases across a whole case matrix.
# `check` is pure CPU and is also what `just test-cpu` runs; the rest are the
# daily commands. `run` is deliberately absent here: it takes a --phase and a
# --out-root that only the operator knows, and there is no --all.

# Validate every pack under presets/alignment/ (no GPU, no build). Pass extra
# flags through, e.g. `just alignment-check --pack presets/alignment/<name>`.
alignment-check *flags:
    uv run --no-sync python -m launcher alignment-campaign check {{flags}}

# Read a completed campaign's Analyzer reports into a metrics document, then
# judge it against the pack's tolerances. `runs` is colon-separated.
alignment-compare pack runs out="/tmp/alignment_metrics.json":
    uv run --no-sync python -m launcher alignment-campaign extract --pack {{pack}} --runs {{runs}} --out {{out}}
    uv run --no-sync python -m launcher alignment-campaign compare --pack {{pack}} --measured {{out}}

# Accept the current numbers as the new baseline. Review the compare output
# first: this is the only writer of tests/golden/alignment_<pack>/.
alignment-record pack out="/tmp/alignment_metrics.json" *flags:
    uv run --no-sync python -m launcher alignment-campaign compare --pack {{pack}} --measured {{out}} --record {{flags}}
