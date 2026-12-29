# Select MoE routing for simulation and timing prediction

Prefer a matching measured routing artifact over synthetic uniform demand — a
token corpus first, an expert-popularity marginal otherwise. Apply this to every
MoE arch that costs routed experts, including TP-only models.

Every MoE arch requires `routing`: a config without it is refused, and the error
lists the choices of that arch. A dense arch has no such field. The choice moves
the price (`uniform` against a capture is often 10–40% on a prefill), so never
write `uniform` only to make a config parse.

1. Honor an explicit user routing choice. For uniform demand, set `routing:
   uniform` and remove corpus/popularity-file fields from the copied config. An
   `uniform` inherited from a preset is not an explicit user request.
2. Otherwise inspect any configured `token_corpus_file` or
   `expert_popularity_file`, then look for a published capture: the dataset
   repo `UW-SyFI/servingstudio-workload` (its `README.md` lists every capture)
   and the `workload` rows of `presets/public/<checkpoint>/`. Then search
   relevant existing experiments under `logs/` (including ignored artifacts)
   with `rg --files --hidden --no-ignore <directories>` for corpus manifests and
   popularity JSON files. Check supplied artifact locations too; do not launch a
   new profiling campaign just to search.
3. Match the checkpoint and workload where recorded, and verify expert count,
   MoE layer count and top-k against the selected arch. The EP size need not
   match: a capture counts logical experts, and the run partitions them by its
   own `ep_size`. For a corpus
   also check that its `group_size` equals the deployment's verify width
   (`draft_tokens + 1`), and that it records one MTP slot past the body when
   the arch prices an MTP layer. Prefer the same workload/campaign when several files
   match; record any workload difference. Do not alter metadata to make an
   incompatible file pass.
4. Set `routing: corpus` with `token_corpus_file`, or `routing: popularity` with
   `expert_popularity_file`, on each applicable arch. Either file serves the
   whole model: a marginal has no layer axis left, so a speculative model's MTP
   layer folds the same one, while a corpus keeps the layer axis and the MTP
   layer is a slice of it. Resolve paths for the actual launcher invocation after
   copying configs; absolute paths avoid ambiguity.
5. Use uniform only when the user requests it or no matching file is found
   after searching. Record the searched locations and missing-file reason, and
   remove stale file fields from the copied config. A malformed/unreadable file,
   validation failure, or arch lacking profile support is not a missing file:
   report that issue rather than silently substituting uniform. If the user
   explicitly requires a file/measured routing, a missing file is an error too.

`popularity` requires a valid file; `uniform` and `random` reject popularity
files. `corpus` reads recorded per-token routes from `token_corpus_file`, on
archs that have that field: prefer it over `popularity` when the deployment drafts
(`draft_tokens > 0`), because a marginal cannot express which experts a verify
block's tokens jointly select. At verify width 1 the two agree and either is
fine. A corpus is also the only source that measures the MTP layer's own
routing, because it keeps the layer axis a marginal has summed away.

Captures are not in the repository. Both fields accept either a local path —
what a fresh capture writes, e.g. `<log_dir>/token_corpus/manifest.json` — or a
reference into the public dataset repo `UW-SyFI/servingstudio-workload`, which
the launcher fetches during expansion:

```yaml
routing: corpus
token_corpus_file: hf://datasets/UW-SyFI/servingstudio-workload@c3f5ecaab0bbff757c64864bf2ec24f5e1f76b5c/glm52_nvfp4/vllm_mtp_k5/quadrant_c48/capture/20260923/manifest.json
```

Only dataset-repo references (`hf://datasets/...`) are accepted, and the
revision must be a commit sha; a branch or tag is refused. Record which capture
was used — two captures of the same model are different recordings.

The repo is laid out `<model>/<engine>[_<proposer>_k<k>]/<workload>/capture/<date>/`,
one directory per capture with its `provenance.json` (checkpoint, engine,
workload, the deployment it ran on) and the `trace.csv` it replayed; its
`README.md` tables every capture. Publish a new capture as a new directory
(a second measurement of the same key is a new date beside the first), and
reference it by the upload's commit.

Both artifacts come from one capture: `profile_kind: token_corpus` in
`operate-run-alignment`, which writes the corpus and, when the expert topology
is declared, the marginal as well. Do not launch one just to satisfy this rule;
that is a GPU campaign, not a config step.

The runtime never falls back from a measured source to uniform. The agent chooses any
permitted fallback while preparing the config and reports it with the result.
`uv run python -m launcher list-params` shows which fields an arch has;
`simulator/models/shared/routing.rs` validates the files. The AFD FFN selectors have no
popularity-file field and take only `uniform` or `random`. The two
`minimax_m4_official_*` archs take `uniform` or `request_blocks`, which reads
`request_block_popularity_file`.
