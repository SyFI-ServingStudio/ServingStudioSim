#!/usr/bin/env bash
# Regenerate the AgentX and TraceLab v3.1 study workloads into trace/pd_cluster/ (the CSVs are ignored; the
# .manifest.json beside each is tracked and pins its inputs and output hash). Run from the repo root after
# `source <workspace>/.env`. See trace/pd_cluster/README.md.
#
#   bash trace/pd_cluster/make_all.sh [NAME...]
#
# NAME is an output without `.csv`, e.g. `agentx_full_turn0_150k_xprefix`; none means all of them. A name builds only
# itself: a decode fold needs its source trace made first. The run fails if an output's sha256 is not the one in the
# committed manifest. A manifest's `graph_sha256` does change: the stage-1 gzip stores its time and the corpus path.
#
# Inputs (environment):
#   AGENTX_PY  python of a venv with agentx-harness 1.0.7 (PyPI; stage 1 runs AIPerf's own loader). Required by the
#              agentx_*turn0* traces.
#   V31        the TraceLab v3.1 PD directory holding v31pd_preserving.csv and v31pd_d150.csv. Required by v31pd_*.
#   WEKA, WEKA_FULL  the two AgentX corpora; default: their pinned revisions in the Hugging Face hub cache
#              (`hf download --repo-type dataset <repo> traces.jsonl --revision <rev>` fetches them).
set -euo pipefail
OUT=trace/pd_cluster
HUB=${HF_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}
WEKA=${WEKA:-$HUB/datasets--semianalysisai--cc-traces-weka-062126-256k/snapshots/8fecd2fc56694469f758f0afbbb6335ad3043740/traces.jsonl}
# Uncapped corpus (InferenceX's AgentX corpus for GLM-5.3 and every model outside its 256k list; infx/bench/agentic/traces.py)
WEKA_FULL=${WEKA_FULL:-$HUB/datasets--semianalysisai--cc-traces-weka-062126/snapshots/23f152f6f0f9399a85901b89a6458def0ef16729/traces.jsonl}
# GLM-5.3 DFlash2 per-position acceptance chain (presets/glm53_dflash2_smoke.csv)
ACCEPT='[0.753741, 0.689062, 0.702976, 0.761511, 0.822258, 0.863517, 0.909175]'

NAMES=(agentx_turn0_150k agentx_full_turn0_150k agentx_turn0_150k_xprefix agentx_full_turn0_150k_xprefix
  agentx_decode_k7 agentx_full_decode_k7
  v31pd_preserving_spec v31pd_wait60_spec v31pd_wait60_r10_spec v31pd_d150_prefill_spec)
[ $# -gt 0 ] || set -- "${NAMES[@]}"

# AgentX, stage 1: AIPerf's replay graph of the corpus (agentx-venv python).
# Stage 2: one trace for every load, 150k trees from turn 0 (no snapshot lanes); the load is the preset's
# max_concurrency. 5-10 min each. `full` is the uncapped corpus: mean decode context 230k vs 100k, max 990k.
# `xprefix`: a stream head (subagent / flattened agent) declares the prompt it shares with an earlier stream
# (prefix_from / prefix_from_len), plus prefix breaks on later rounds; same rows, request ids and sidecar as the plain
# file. Published zstd-compressed to UW-SyFI/servingstudio-workload traces/agentx_pd.
agentx() { # name corpus graph [flag]
  "${AGENTX_PY:?set AGENTX_PY to the python of an agentx-harness 1.0.7 venv}" -I trace/agentx/aiperf_graph.py "$2" "$OUT/$3"
  uv run python trace/agentx/agentx_to_sessions.py "$OUT/$3" "$2" "$OUT/$1.csv" --concurrency 0 --mode full \
    --warmup-per-lane 0 --recycles 150000 --accept-rate "$ACCEPT" "${@:4}"
}
# Pure-decode fold: 300k requests sampled from a plain study trace.
fold() { python3 trace/pd_cluster/fold_decode.py "$OUT/$2.csv" "$OUT/$1.csv" --k 7 --sample 300000 --seed 0; }
# TraceLab v3.1: a user-verified file with the accept_rate column.
v31() { # name source flags
  uv run python trace/pd_cluster/v31_for_sim.py \
    "${V31:?set V31 to the TraceLab v3.1 PD directory (v31pd_preserving.csv, v31pd_d150.csv)}/$2.csv" "$OUT/$1.csv" \
    --accept-rate "$ACCEPT" "${@:3}"
}

# Output hashes of a manifest, read from stdin.
hashes() { grep -E '"(requests_)?sha256"'; }

for name in "$@"; do
  case $name in
    agentx_turn0_150k) agentx "$name" "$WEKA" agentx_graph_062126_256k.json.gz --no-cross-stream-prefix ;;
    agentx_full_turn0_150k) agentx "$name" "$WEKA_FULL" agentx_graph_062126_full.json.gz --no-cross-stream-prefix ;;
    agentx_turn0_150k_xprefix) agentx "$name" "$WEKA" agentx_graph_062126_256k.json.gz ;;
    agentx_full_turn0_150k_xprefix) agentx "$name" "$WEKA_FULL" agentx_graph_062126_full.json.gz ;;
    agentx_decode_k7) fold "$name" agentx_turn0_150k ;;
    agentx_full_decode_k7) fold "$name" agentx_full_turn0_150k ;;
    v31pd_preserving_spec) v31 "$name" v31pd_preserving ;;
    v31pd_wait60_spec) v31 "$name" v31pd_preserving --max-tool-wait-ms 60000 ;;
    # wait60 x10 sessions (87,230), interleaved: an 8-GPU c2048 PD run starts <= 14k sessions in 3.5 h, so 32 GPUs <= ~56k.
    v31pd_wait60_r10_spec) v31 "$name" v31pd_preserving --max-tool-wait-ms 60000 --repeat 10 --seed 0 ;;
    v31pd_d150_prefill_spec) v31 "$name" v31pd_d150 --prefill-only ;;
    *) echo "unknown trace $name; one of: ${NAMES[*]}" >&2; exit 2 ;;
  esac
  diff <(git show "HEAD:$OUT/$name.manifest.json" | hashes) <(hashes < "$OUT/$name.manifest.json")
  echo "$name: sha256 as pinned"
done
