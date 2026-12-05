#!/bin/bash
# Rebuild the lane's traces (untracked, under trace/m4_workload/) from the pd-cluster traces: same rows, accept_rate
# replaced by MiniMax-M4's scalar 0.811808 (AL 4.5 incl. bonus at draft 8), plus a DP8 variant of v3.1 without the
# rounds no 9 GB/GPU DP8 rank can hold (context > 484,800 tokens), rounds renumbered per session.
# Run from the worktree root: bash tools/m4-workload/make_traces.sh
set -euo pipefail
SRC=/raid/kanzhu/ServingStudio/wt-pd-cluster/trace/pd_cluster
OUT=trace/m4_workload
mkdir -p $OUT
CHAIN='"\[0.753741, 0.689062, 0.702976, 0.761511, 0.822258, 0.863517, 0.909175\]"'
# AgentX has CRLF line endings.
sed -e "s/${CHAIN}\r$/0.811808\r/" $SRC/agentx_turn0_150k.csv > $OUT/agentx_turn0_150k_m4al45.csv
sed -e "s/${CHAIN}$/0.811808/" $SRC/v31pd_preserving_spec.csv > $OUT/v31pd_preserving_m4al45.csv
! grep -q '\[' $OUT/agentx_turn0_150k_m4al45.csv
! grep -q '\[' $OUT/v31pd_preserving_m4al45.csv
uv run --no-sync python - <<'EOF'
import duckdb
src = "trace/m4_workload/v31pd_preserving_m4al45.csv"
con = duckdb.connect()
con.sql(f"create table t as select row_number() over () as rn, * from read_csv('{src}', header=true, all_varchar=true)")
con.sql("""create table k as select * from t
           where cast(prefix_len as bigint) + cast(input_len as bigint) + cast(output_len as bigint) <= 484800""")
con.sql("""create table k2 as select * replace (
             cast(row_number() over (partition by session_id order by rn) - 1 as varchar) as round_idx) from k""")
con.sql("create table k3 as select * replace ('session_' || session_id || '_round_' || lpad(round_idx, 6, '0') as request_id) from k2")
con.sql("""copy (select * exclude (rn) from k3 order by rn)
           to 'trace/m4_workload/v31pd_preserving_m4al45_dp8cap.csv' (header, quote '"')""")
EOF
