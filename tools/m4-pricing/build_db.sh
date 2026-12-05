#!/bin/bash
# Build one pricing DB per frozen runtime: the runtime's own profile DB with every
# borrowed-routing fill DB merged in (standard kernel-profile merge-db; on a
# conflicting spec the runtime's row is kept). No synthetic rows.
# usage: M4_PRICING_DB=<out root> build_db.sh <runtime dir>... [-- <fill db>...]
# Default fills: every wt-m4-routing fill/*/db present now.
set -eu
: "${M4_PRICING_DB:?set M4_PRICING_DB}"
runtimes=(); fills=()
while (( $# )); do [[ $1 == -- ]] && { shift; fills=("$@"); break; }; runtimes+=("$1"); shift; done
if (( ${#fills[@]} == 0 )); then
  for d in /raid/kanzhu/ServingStudio/wt-m4-routing/logs/20261205_0_m4_borrowed_routing/fill/*/db; do
    [ -d "$d" ] && fills+=("$d")
  done
fi
mkdir -p "$M4_PRICING_DB"
for rt in "${runtimes[@]}"; do
  rt=$(realpath "$rt")
  if [ -e "$rt/.git" ]; then name=$(basename "$rt"); else name="$(basename "$(dirname "$rt")")_$(basename "$rt")"; fi
  out="$M4_PRICING_DB/$name"
  rm -rf "$out" "$out".tmp*; cur="$rt/profiling/profile_db"; i=0
  for f in "${fills[@]}"; do
    i=$((i+1))
    (cd "$rt" && uv run --frozen python -m launcher kernel-profile merge-db "$cur" "$f" --output "$out.tmp$i" --json > "$out.tmp$i.log")
    cur="$out.tmp$i"
  done
  if (( i == 0 )); then cp -a "$cur" "$out"; else mv "$cur" "$out"; fi
  printf '%s\n' "${fills[@]}" > "$out/.fills"; touch "$out/.done"
  echo "$out <- $rt + ${#fills[@]} fill DB(s)"
done
