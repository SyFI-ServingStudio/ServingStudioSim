#!/usr/bin/env bash
# Regenerate the MiniMax-M4 study workloads into trace/m4/ (the CSVs are ignored; the .manifest.json beside each is
# tracked and pins its inputs and output hash; SHA256SUMS lists every output). CPU only, ~15 min. Run from the repo
# root after `source <workspace>/.env`. See trace/m4/README.md.
#
# Inputs (environment):
#   GRAPH      AgentX stage-1 graph of the uncapped corpus, agentx_graph_062126_full.json.gz (sha256 dd7f4e1b...,
#              built by trace/pd_cluster/make_all.sh with trace/agentx/aiperf_graph.py). Default: trace/pd_cluster/.
#   WEKA_FULL  that corpus, semianalysisai/cc-traces-weka-062126 traces.jsonl at its pinned revision; default: the
#              Hugging Face hub cache.
#   V31        the TraceLab v3.1 PD directory holding v31pd_preserving.csv; default data/tracelab-v3.1-pd.
set -euo pipefail
OUT=trace/m4
DEC=$OUT/decode
HUB=${HF_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}
GRAPH=${GRAPH:-trace/pd_cluster/agentx_graph_062126_full.json.gz}
WEKA_FULL=${WEKA_FULL:-$HUB/datasets--semianalysisai--cc-traces-weka-062126/snapshots/23f152f6f0f9399a85901b89a6458def0ef16729/traces.jsonl}
V31=${V31:-data/tracelab-v3.1-pd}
# Scalar per-position DSpark acceptance: (1 - p^8) / (1 - p) = 4.50 at 7 drafts.
P=0.825871

# Sources. AgentX: 393 root trees x 4 from turn 0 (1,572 trees, 395,308 requests), raw waits. TraceLab v3.1
# preserving (994,110 rounds) with float columns spelled as the study read them.
uv run python $OUT/agentx_source/prepare.py "$GRAPH" "$WEKA_FULL" $OUT/agentx.csv --copies 4
uv run python $OUT/v31_source.py "$V31/v31pd_preserving.csv" $OUT/v31.csv

# Prefill (and PD prefill) traces. AgentX x4 again (6,288 trees, 1,581,232 requests).
uv run python $OUT/agentx_source/extend.py $OUT/agentx.csv $OUT/agentx_long.csv --copies 4
# TraceLab v3.1 x10 with waits clipped at 300 s; v31_for_sim.py always writes accept_rate, which these runs drop.
uv run python trace/pd_cluster/v31_for_sim.py $OUT/v31.csv $OUT/v31w300r10_spec.csv --accept-rate 0 \
  --max-tool-wait-ms 300000 --repeat 10 --seed 0
uv run python $OUT/accept_column.py $OUT/v31w300r10_spec.csv $OUT/v31w300r10.csv --drop --crlf

# Colocated traces: the prefill traces plus the decode acceptance.
uv run python $OUT/accept_column.py $OUT/agentx_long.csv $OUT/agentx_long_k7.csv --add $P
uv run python $OUT/accept_column.py $OUT/v31w300r10.csv $OUT/v31w300r10_k7.csv --add $P

# Decode traces: every round as a pinned-KV request (k0 no speculation, k7 scalar acceptance), the fitted chain at
# depths 1..7, and tiled copies (x16 AgentX, x8 TraceLab v3.1) for the 64-GPU ideal and EP64 runs.
for t in agentx v31; do
  uv run python $DEC/fold.py $OUT/$t.csv $DEC/${t}_full_k0.csv --k 0
  uv run python $DEC/fold.py $OUT/$t.csv $DEC/${t}_full_k7.csv --k 7 --p $P
  uv run python $DEC/chain_fit.py $DEC/${t}_full_k7.csv --k 7
done
for name in full_k0 full_k7 full_chain_k1 full_chain_k2 full_chain_k3 full_chain_k4 full_chain_k5 full_chain_k6 \
  full_chain_k7; do
  uv run python $DEC/tile.py $DEC/agentx_$name.csv 16
  uv run python $DEC/tile.py $DEC/v31_$name.csv 8
done

# PD trace: AgentX x20 (31,440 trees, enough for 25 prefill nodes over 3 h) with the depth-7 chain on every row.
CHAIN=$(uv run python -c "import json; print(json.load(open('$DEC/agentx_full_chain_k7.manifest.json'))['accept_rate'])")
uv run python $OUT/agentx_source/extend.py $OUT/agentx.csv $OUT/agentx_x20.csv --copies 20
uv run python $OUT/accept_column.py $OUT/agentx_x20.csv $OUT/agentx_pd_k7.csv --add "$CHAIN"

(cd $OUT && sha256sum -c SHA256SUMS)
