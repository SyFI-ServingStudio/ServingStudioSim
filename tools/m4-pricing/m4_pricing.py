"""One pricing method for every MiniMax-M4 study run: the simulator prices each
kernel from a profile DB through its own cache (KernelSpec off_grid past the
grid), and MoE demand comes from the borrowed DeepSeek-V4.1-Flash routing.

Nothing here prices a kernel. A shape the DB lacks is a missing spec: export it
with ``launcher ... --export-missing`` (or ``timing-predict --dry-run``) and
fill it with ``profiling fill``. A shape past a config's grid bound is answered
by the kernel's off_grid mode; raise the bound (for example the arch's
max_batch_tokens, which sets MegaMoE's max_tokens_per_rank) to bring it on
grid instead.

The DB is chosen per frozen runtime: ``$M4_PRICING_DB/<db_name(runtime)>``,
built by ``build_db.sh`` (the runtime's own DB with the borrowed-routing fill
DBs merged in).
"""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
POPULARITY = REPO / "tools/m4-routing/minimax_m4_borrowed_dsv41flash_dspark_k5.popularity.json"


def routed(arch, uniform_control=False):
    """Set an M4 arch block's MoE demand: borrowed routing, or uniform only
    for a run labeled as the uniform control."""
    arch.pop("expert_popularity_file", None)
    if uniform_control:
        arch["routing"] = "uniform"
    else:
        arch.update(routing="popularity", expert_popularity_file=str(POPULARITY))
    return arch


def db_name(runtime):
    """A checkout keeps its own name; a frozen runtime is <study step>_<dir>."""
    path = Path(runtime).resolve()
    return path.name if (path / ".git").exists() else f"{path.parent.name}_{path.name}"


def profile_db(runtime):
    """The pricing DB for a frozen runtime directory (or the m4-pricing tree)."""
    root = os.environ.get("M4_PRICING_DB")
    if not root:
        raise SystemExit("set M4_PRICING_DB to the directory build_db.sh wrote")
    db = Path(root) / db_name(runtime)
    if not (db / ".done").exists():
        raise SystemExit(f"no pricing DB for {runtime}: run tools/m4-pricing/build_db.sh")
    return str(db)


def pricing_env(env, runtime):
    """Point a simulator subprocess at the pricing DB. Process-local pricing
    hooks are refused, not ignored."""
    for hook in ("M4_SCALE_CURVES", "IDEAL_ANCHORS"):
        if hook in env:
            raise SystemExit(f"{hook} is an ad-hoc pricing hook; remove it")
    env["VIBESIM_PROFILE_DB"] = profile_db(runtime)
    return env


def profile_db_key(runtime):
    """Bytes that change whenever the runtime's pricing DB changes (cache keys)."""
    db = Path(profile_db(runtime))
    parts = [str(db).encode(), (db / ".fills").read_bytes() if (db / ".fills").exists() else b""]
    for f in sorted(db.glob("*.db")):
        st = f.stat()
        parts.append(f"{f.name}:{st.st_size}:{st.st_mtime_ns}".encode())
    return b"\n".join(parts)

