#!/usr/bin/env bash
# Regenerate every workload of presets/pd_cluster_compare/ into trace/pd_cluster/ (the CSVs are ignored; the
# .manifest.json beside each is tracked and pins its inputs and output hash). Run from the repo root after
# `source <workspace>/.env`. See trace/pd_cluster/README.md.
set -euo pipefail
OUT=trace/pd_cluster
AGENTX_PY=${AGENTX_PY:-/raid/kanzhu/ServingStudio/pp-impl/third_party/agentx-venv/bin/python}   # agentx-harness 1.0.7
WEKA=${WEKA:-/raid/hf/hub/datasets--semianalysisai--cc-traces-weka-062126-256k/snapshots/8fecd2fc56694469f758f0afbbb6335ad3043740/traces.jsonl}
# Uncapped corpus (InferenceX's AgentX corpus for GLM-5.3 and every model outside its 256k list; infx/bench/agentic/traces.py)
WEKA_FULL=${WEKA_FULL:-/raid/hf/hub/datasets--semianalysisai--cc-traces-weka-062126/snapshots/23f152f6f0f9399a85901b89a6458def0ef16729/traces.jsonl}
V31=${V31:-/raid/kanzhu/ServingStudio/data/tracelab-v3.1-pd}
# GLM-5.3 DFlash2 per-position acceptance chain (presets/glm53_dflash2_smoke.csv)
ACCEPT='[0.753741, 0.689062, 0.702976, 0.761511, 0.822258, 0.863517, 0.909175]'

# AgentX: AIPerf's replay graph (agentx-venv python), then one closed-loop trace per (mode, concurrency).
"$AGENTX_PY" -I trace/agentx/aiperf_graph.py "$WEKA" "$OUT/agentx_graph_062126_256k.json.gz"
for c in 128 256 512; do
  w=$([ "$c" -le 128 ] && echo 10 || echo 1)   # release runs: --warmup-per-lane 10 at c<=128, 1 above
  for mode in prefill-only full; do
    uv run python trace/agentx/agentx_to_sessions.py "$OUT/agentx_graph_062126_256k.json.gz" "$WEKA" \
      "$OUT/agentx_${mode}_c${c}.csv" --concurrency "$c" --mode "$mode" --warmup-per-lane "$w" \
      --accept-rate "$ACCEPT" --no-cross-stream-prefix
  done
done

# Study trace (2026-12-03): one AgentX trace for every load, 150k trees from turn 0 (no snapshot lanes); the load is the
# preset's max_concurrency. ~5 min. Published zstd-compressed to UW-SyFI/servingstudio-workload traces/agentx_pd.
uv run python trace/agentx/agentx_to_sessions.py "$OUT/agentx_graph_062126_256k.json.gz" "$WEKA" \
  "$OUT/agentx_turn0_150k.csv" --concurrency 0 --mode full --warmup-per-lane 0 --recycles 150000 --accept-rate "$ACCEPT" \
  --no-cross-stream-prefix
# The same on the uncapped corpus (2026-12-04): mean decode context 230k vs 100k, max 990k. ~9 min.
"$AGENTX_PY" -I trace/agentx/aiperf_graph.py "$WEKA_FULL" "$OUT/agentx_graph_062126_full.json.gz"
uv run python trace/agentx/agentx_to_sessions.py "$OUT/agentx_graph_062126_full.json.gz" "$WEKA_FULL" \
  "$OUT/agentx_full_turn0_150k.csv" --concurrency 0 --mode full --warmup-per-lane 0 --recycles 150000 --accept-rate "$ACCEPT" \
  --no-cross-stream-prefix
# Cross-stream-prefix versions of both study traces (the GLM-5.3 non-Flash presets, presets/glm53_deploy): a stream head
# (subagent / flattened agent) declares the prompt it shares with an earlier stream (prefix_from / prefix_from_len), plus
# prefix breaks on later rounds. Same rows, request ids and sidecar as the plain files; ~10 min each.
uv run python trace/agentx/agentx_to_sessions.py "$OUT/agentx_graph_062126_256k.json.gz" "$WEKA" \
  "$OUT/agentx_turn0_150k_xprefix.csv" --concurrency 0 --mode full --warmup-per-lane 0 --recycles 150000 --accept-rate "$ACCEPT"
uv run python trace/agentx/agentx_to_sessions.py "$OUT/agentx_graph_062126_full.json.gz" "$WEKA_FULL" \
  "$OUT/agentx_full_turn0_150k_xprefix.csv" --concurrency 0 --mode full --warmup-per-lane 0 --recycles 150000 --accept-rate "$ACCEPT"
# Pure-decode folds for presets/glm53_deploy/decode_*.yaml: 300k requests sampled from each study trace.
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
