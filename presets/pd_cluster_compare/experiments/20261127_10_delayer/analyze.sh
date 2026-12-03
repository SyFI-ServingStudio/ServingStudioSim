#!/bin/bash
cd /raid/kanzhu/ServingStudio/wt-pd-cluster
source ../.env
ls -d logs/20261127_10_delayer/runs/*/c* | xargs -P 8 -I{} sh -c './target/release/analyze run {} phase-breakdown slo-general --window-start-min 60 --window-end-min 210 > {}/analyze_lite.log 2>&1; echo "{} rc=$?"'
echo DONE > logs/20261127_10_delayer/analyze.done
