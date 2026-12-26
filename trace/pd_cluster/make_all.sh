#!/usr/bin/env bash
# Regenerate the AgentX and TraceLab v3.1 study workloads into trace/pd_cluster/ (the CSVs are ignored; the
# .manifest.json beside each is tracked and pins its inputs and output hash). Run from the repo root after
# `source <workspace>/.env`. See trace/pd_cluster/README.md.
#
# Inputs (environment):
#   AGENTX_PY  python of a venv with agentx-harness 1.0.7 (stage 1 runs AIPerf's own loader). Required.
#   V31        the TraceLab v3.1 PD directory holding v31pd_preserving.csv and v31pd_d150.csv. Required.
#   WEKA, WEKA_FULL  the two AgentX corpora; default: their pinned revisions in the Hugging Face hub cache
#              (`hf download --repo-type dataset <repo> traces.jsonl --revision <rev>` fetches them).
set -euo pipefail
OUT=trace/pd_cluster
AGENTX_PY=${AGENTX_PY:?set AGENTX_PY to the python of an agentx-harness 1.0.7 venv}
V31=${V31:?set V31 to the TraceLab v3.1 PD directory (v31pd_preserving.csv, v31pd_d150.csv)}
HUB=${HF_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}
WEKA=${WEKA:-$HUB/datasets--semianalysisai--cc-traces-weka-062126-256k/snapshots/8fecd2fc56694469f758f0afbbb6335ad3043740/traces.jsonl}
# Uncapped corpus (InferenceX's AgentX corpus for GLM-5.3 and every model outside its 256k list; infx/bench/agentic/traces.py)
WEKA_FULL=${WEKA_FULL:-$HUB/datasets--semianalysisai--cc-traces-weka-062126/snapshots/23f152f6f0f9399a85901b89a6458def0ef16729/traces.jsonl}
# GLM-5.3 DFlash2 per-position acceptance chain (presets/glm53_dflash2_smoke.csv)
ACCEPT='[0.753741, 0.689062, 0.702976, 0.761511, 0.822258, 0.863517, 0.909175]'

# AgentX stage 1: AIPerf's replay graph of each corpus (agentx-venv python).
"$AGENTX_PY" -I trace/agentx/aiperf_graph.py "$WEKA" "$OUT/agentx_graph_062126_256k.json.gz"
"$AGENTX_PY" -I trace/agentx/aiperf_graph.py "$WEKA_FULL" "$OUT/agentx_graph_062126_full.json.gz"

# Study trace: one AgentX trace for every load, 150k trees from turn 0 (no snapshot lanes); the load is the preset's
# max_concurrency. ~5 min. Published zstd-compressed to UW-SyFI/servingstudio-workload traces/agentx_pd.
uv run python trace/agentx/agentx_to_sessions.py "$OUT/agentx_graph_062126_256k.json.gz" "$WEKA" \
  "$OUT/agentx_turn0_150k.csv" --concurrency 0 --mode full --warmup-per-lane 0 --recycles 150000 --accept-rate "$ACCEPT" \
  --no-cross-stream-prefix
# The same on the uncapped corpus: mean decode context 230k vs 100k, max 990k. ~9 min.
uv run python trace/agentx/agentx_to_sessions.py "$OUT/agentx_graph_062126_full.json.gz" "$WEKA_FULL" \
  "$OUT/agentx_full_turn0_150k.csv" --concurrency 0 --mode full --warmup-per-lane 0 --recycles 150000 --accept-rate "$ACCEPT" \
  --no-cross-stream-prefix
# Cross-stream-prefix versions of both study traces: a stream head (subagent / flattened agent) declares the prompt it
# shares with an earlier stream (prefix_from / prefix_from_len), plus prefix breaks on later rounds. Same rows, request
# ids and sidecar as the plain files; ~10 min each.
uv run python trace/agentx/agentx_to_sessions.py "$OUT/agentx_graph_062126_256k.json.gz" "$WEKA" \
  "$OUT/agentx_turn0_150k_xprefix.csv" --concurrency 0 --mode full --warmup-per-lane 0 --recycles 150000 --accept-rate "$ACCEPT"
uv run python trace/agentx/agentx_to_sessions.py "$OUT/agentx_graph_062126_full.json.gz" "$WEKA_FULL" \
  "$OUT/agentx_full_turn0_150k_xprefix.csv" --concurrency 0 --mode full --warmup-per-lane 0 --recycles 150000 --accept-rate "$ACCEPT"
# Pure-decode folds: 300k requests sampled from each study trace.
python3 trace/pd_cluster/fold_decode.py "$OUT/agentx_turn0_150k.csv" "$OUT/agentx_decode_k7.csv" --k 7 --sample 300000 --seed 0
python3 trace/pd_cluster/fold_decode.py "$OUT/agentx_full_turn0_150k.csv" "$OUT/agentx_full_decode_k7.csv" --k 7 --sample 300000 --seed 0

# TraceLab v3.1: the two user-verified files with the accept_rate column (and the prefill-only transform for d150).
uv run python trace/pd_cluster/v31_for_sim.py "$V31/v31pd_preserving.csv" "$OUT/v31pd_preserving_spec.csv" \
  --accept-rate "$ACCEPT"
uv run python trace/pd_cluster/v31_for_sim.py "$V31/v31pd_preserving.csv" "$OUT/v31pd_wait60_spec.csv" \
  --accept-rate "$ACCEPT" --max-tool-wait-ms 60000
# wait60 x10 sessions (87,230), interleaved: an 8-GPU c2048 PD run starts <= 14k sessions in 3.5 h, so 32 GPUs <= ~56k.
uv run python trace/pd_cluster/v31_for_sim.py "$V31/v31pd_preserving.csv" "$OUT/v31pd_wait60_r10_spec.csv" \
  --accept-rate "$ACCEPT" --max-tool-wait-ms 60000 --repeat 10 --seed 0
uv run python trace/pd_cluster/v31_for_sim.py "$V31/v31pd_d150.csv" "$OUT/v31pd_d150_prefill_spec.csv" \
  --accept-rate "$ACCEPT" --prefill-only
