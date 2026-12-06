set -e
cd /raid/kanzhu/ServingStudio/wt-m4-pricing; source /raid/kanzhu/ServingStudio/.env
A=/raid/kanzhu/ServingStudio
F="$A/wt-m4-attn/logs/20261205_2_fa4_crossrow_refill/fill_db $A/wt-m4-attn/logs/20261205_1_prefill_h16_umma_rows/fill_db $A/wt-m4-attn-decode/logs/20261205_0_decode_release_rows/fill_db $A/wt-m4-indexer/logs/20261205_0_persistent_tiles_rows/fill_db"
mkdir -p logs/20261205_0_m4_pricing/db7
for n in step1_runtime step1_runtime_pp step1_runtime_cp step1_runtime_wide step2_runtime wt-m4-pricing; do
  ( python3 tools/m4-pricing/replace_merge.py logs/20261205_0_m4_pricing/db5/$n logs/20261205_0_m4_pricing/db7/$n $F > logs/20261205_0_m4_pricing/db7/$n.build.log 2>&1 \
    && { cat logs/20261205_0_m4_pricing/db5/$n/.fills; for f in $F; do echo "replace: $f"; done; } > logs/20261205_0_m4_pricing/db7/$n/.fills \
    && touch logs/20261205_0_m4_pricing/db7/$n/.done && echo "db7 $n ok" || echo "db7 $n FAIL" ) &
done; wait; echo ALLDONE
