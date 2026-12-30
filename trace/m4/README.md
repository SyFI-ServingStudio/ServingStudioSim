# MiniMax-M4 study workloads

The traces the MiniMax-M4 report runs replay. The CSVs here are generated and git-ignored; each is pinned by the
tracked `*.manifest.json` beside it (inputs, parameters, output sha256), and `SHA256SUMS` lists the hash of every
file as the report runs used it. Regenerate everything from the repo root, after `source <workspace>/.env`, and
check the hashes (the script's header lists its inputs and their defaults):

```bash
GRAPH=<agentx_graph_062126_full.json.gz> bash trace/m4/make_all.sh   # CPU only, ~15 min; ends with sha256sum -c
```

`GRAPH` is the AgentX stage-1 graph of the uncapped corpus that `trace/pd_cluster/make_all.sh` builds
(`trace/agentx/aiperf_graph.py`, sha256 `dd7f4e1b…edab8536`); the corpus itself is
`hf://datasets/semianalysisai/cc-traces-weka-062126@23f152f6…/traces.jsonl`, and TraceLab v3.1 is
`data/tracelab-v3.1-pd/v31pd_preserving.csv` (README there).

## Sources

- `agentx.csv` (`agentx_source/prepare.py`): every one of the 393 root trees of the uncapped AgentX corpus from turn
  0, four passes in sampler order (1,572 trees, 395,308 requests), through `trace/agentx/agentx_to_sessions.py`'s
  converter with no snapshot lanes, recorded output lengths, cross-stream prefix (`prefix_from`/`prefix_from_len`)
  and prefix breaks. Waits are not capped in the file: the runs cap a tree's idle time at 300 s and the system's at
  10 s at run time (`tree_idle_cap_s`, `system_idle_cap_s`), with the `dependency` tag.
- `v31.csv` (`v31_source.py`): TraceLab v3.1 preserving, 994,110 rounds, float columns respelled only.

## Prefill (`arrival_mode: saturated`, `max_concurrency` swept)

- `agentx_long.csv` (`agentx_source/extend.py`): `agentx.csv` x4 with disjoint tree ids (6,288 trees, 1,581,232
  requests), so a saturated run at high tree concurrency does not run out of trees.
- `v31w300r10.csv`: `trace/pd_cluster/v31_for_sim.py` with waits clipped at 300 s, x10 sessions interleaved
  (`--repeat 10 --seed 0`, 87,230 sessions), then its `accept_rate` column dropped (`accept_column.py --drop
  --crlf`). The intermediate `v31w300r10_spec.csv` is what `v31_for_sim.py`'s own manifest describes; the replayed
  file is the dropped one, whose rows end in CRLF as the study wrote it.

## Colocated (`input_file_tags: [dependency, speculative]`)

`agentx_long_k7.csv`, `v31w300r10_k7.csv` (`accept_column.py --add 0.825871`): the prefill traces plus the decode
traces' DSpark acceptance on every row.

## PD (`input_file_tags: [dependency, speculative]`)

`agentx_pd_k7.csv` (`presets/minimax_m4_pd_b300.yaml`): `agentx.csv` x20 with disjoint tree ids (`agentx_x20.csv`,
31,440 trees, 7,906,160 requests) plus the decode traces' depth-7 acceptance chain on every row. With `agentx.csv`
and `decode/agentx_full_chain_k7.manifest.json` in place, the last two commands of `make_all.sh` make it alone.

## Decode (`decode/`, `text-generation-independent`)

- `decode/fold.py`: every round of a source becomes one request with its whole prompt cached (prefix = prompt - 1,
  input 1, recorded output), shuffled once (seed 0). `<trace>_full_k7.csv` carries the scalar per-position
  acceptance 0.825871, for which 7 drafts give MiniMax-M4's reported mean acceptance length 4.50;
  `<trace>_full_k0.csv` has no acceptance (target-only runs).
- `decode/chain_fit.py`: `<trace>_full_chain_k1..k7.csv`, the same rows with a per-position chain instead: the
  Ergo DSpark AgentX chain with every rejection scaled by one factor so that depth 7 averages 4.50; depth d keeps
  its first d positions (the speculative-depth runs).
- `decode/tile.py`: `_x16` (AgentX) and `_x8` (TraceLab v3.1) copies, each reshuffled, for the 64-GPU ideal and
  EP64 runs that would otherwise drain one copy before the run ends.
