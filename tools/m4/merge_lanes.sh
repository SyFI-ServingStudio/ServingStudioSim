#!/usr/bin/env bash
# Integrate snapshots of the live lanes. Resolve any novel code conflicts and
# commit the pending merge, then rerun. Previously merged lane tips are skipped.
# Optional: --through LANE REV freezes a registrar at a measured release.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
if [[ -f ../.env ]]; then source ../.env; fi
[[ "$(git branch --show-current)" == minimax-m4 ]]
lanes=(m4-arch m4-indexer m4-attn m4-attn-decode m4-parallel m4-workload)
declare -A tips
for lane in "${lanes[@]}"; do tips[$lane]=$(git rev-parse "$lane"); done
while (( $# )); do
    if [[ $# -lt 3 || $1 != --through || ! " ${lanes[*]} " =~ " $2 " ]]; then
        echo "Usage: tools/m4/merge_lanes.sh [--through LANE REV ...]" >&2
        exit 2
    fi
    rev=$(git rev-parse --verify "$3^{commit}")
    git merge-base --is-ancestor "$rev" "${tips[$2]}" || { echo "$rev is outside $2" >&2; exit 2; }
    tips[$2]=$rev
    shift 3
done
# Serialize only integrators in this worktree. Lane checkouts remain independent.
exec 9>"$(git rev-parse --git-path m4-integration.lock)"
flock -n 9 || { echo "Another integration is running in this worktree" >&2; exit 1; }
git diff --quiet && git diff --cached --quiet || { echo "Commit tracked edits before integration" >&2; exit 1; }
[[ ! -e "$(git rev-parse --git-path MERGE_HEAD)" ]]
reports=logs/20261204_integrate/merges
mkdir -p "$reports"
db=profiling/profile_db
flags() { git ls-files -z -- "$db" | xargs -0 -r git update-index "$1"; }
flags --no-skip-worktree
trap 'flags --skip-worktree' EXIT
save_db() {
    git add -- "$db"
    if ! git diff --cached --quiet -- "$db"; then
        git commit -m "data(profiling): $1" -- "$db"
    fi
}
# Preserve any local measurement before Git touches the directory.
save_db "preserve local profile rows before lane integration"
for lane in "${lanes[@]}"; do
    tip=${tips[$lane]}
    git merge-base --is-ancestor "$tip" HEAD && continue
    uv run python -m tools.m4.merge_profiles --lane "$tip" --report "$reports/$lane-${tip:0:8}.json"
    save_db "fold measured rows from $lane ${tip:0:8}"
    git -c merge.conflictStyle=merge merge --no-commit --no-ff "$tip" || git rev-parse --verify -q MERGE_HEAD >/dev/null
    # HEAD now contains the verified semantic union, including any row refresh.
    git restore --source=HEAD --staged --worktree -- "$db"
    # Registrars may publish root-level progress/final reports. Keep their text
    # with the relevant lane without replacing the integrator's reports.
    notes=(STATUS.md FINAL.md HANDOFF.md)
    case "$lane" in
        m4-attn-decode) note_dir=tools/msa2-attn/decode ;;
        m4-attn) note_dir=tools/msa2-attn; notes=(STATUS.md FINAL.md) ;;
        m4-indexer|m4-workload) note_dir="tools/$lane" ;;
        *) note_dir="tools/m4/lane-notes/$lane" ;;
    esac
    for note in "${notes[@]}"; do
        if git cat-file -e "$tip:$note" 2>/dev/null; then
            mkdir -p "$note_dir"
            git show "$tip:$note" | python3 tools/m4/archive_lane_note.py "$note_dir/$note"
            git add -- "$note_dir/$note"
            if git cat-file -e "HEAD:$note" 2>/dev/null; then
                git restore --source=HEAD --staged --worktree -- "$note"
            else
                git rm -f --ignore-unmatch -- "$note"
            fi
        fi
    done
    uv run python tools/m4/merge_modules.py
    if [[ -n "$(git diff --name-only --diff-filter=U)" ]]; then
        git diff --name-only --diff-filter=U
        echo "Resolve remaining code conflicts, commit the merge, and rerun." >&2
        exit 1
    fi
    git commit -m "Merge $lane at ${tip:0:8}"
done
parallel_fill=../wt-m4-parallel/logs/20261204_parallel/fill
mega_fill=../m4-explore/x-megamoe/results/b200/db
for source in "$parallel_fill/db" "$parallel_fill/db_gemm_a" "$parallel_fill/db_gemm_b" "$mega_fill"; do
    label=$(basename "$(dirname "$source")")-$(basename "$source")
    uv run python -m tools.m4.merge_profiles --fill "$source" --report "$reports/$label-$(git rev-parse --short HEAD).json"
    save_db "fold $source"
done
uv run python -m tools.m4.attention_backends
arch=simulator/src/arch/minimax_m4_ep_moe_dspark.rs
if ! git diff --quiet -- "$arch"; then
    git commit -m "arch: select all registered phase-compatible attention backends" -- "$arch"
fi
git submodule update --init -- alignment/load_generator/req-frontend
export PYO3_PYTHON="$(uv run python -c 'from launcher.exec import _launcher_python; print(_launcher_python())')"
uv run cargo build --workspace --release
uv run cargo build -p analyzer --bin analyze
just test-cpu
