---
name: skill-of-skills
description: >-
  Add, rename, organize, or select repo-local ServingStudio Sim skills. Defines naming
  levels, workflow routing, and writing quality.
---

# Skill Of Skills

This is the map for repo-local skills. Keep these skills in `ServingStudioSim/skills/`; the
workspace `.codex/skills` path should point here rather than becoming a separate
source of truth.

## Naming Levels

- `top-*`: top-level entry points for major user requests. A top skill may
  complete the request by sequencing lower-level skills, but should stay concise
  and route work rather than duplicate implementation details.
- `orchestrator-*`: planning and verification roles. An orchestrator skill
  classifies intent, defines the steps and their completion evidence, and
  verifies the result. Its reader owns that piece of work: a coordinator
  briefing an implementer, or the agent the whole piece was handed to. It
  should not contain detailed implementation contracts that belong in an
  implement skill.
- `impl-*`: leaf implementation roles. An implement skill owns a concrete write
  scope or investigation scope, states the files/contracts to follow, and lists
  the tests or smoke commands that prove completion.
- `operate-*`: operating roles for existing systems. An operate skill may query,
  run, profile, validate, or update existing data/artifacts, but should not add a
  new implementation contract.
- `dev-*`: developer-workflow roles. A dev skill supports repository work such
  as worktrees, tests, file review, or presenting diffs for human review.

Folder name and frontmatter `name` must match exactly.

## Writing Quality

Every skill must be **clear, concise, readable, and actionable**:

- **Clear:** state the task, decision, or rule directly. Define project terms
  that a capable engineer may not know.
- **Concise:** keep only information that changes what the agent does. Do not
  repeat a rule across the description, introduction, and checklist.
- **Readable:** use short sentences, concrete nouns and verbs, and one purpose
  per section. Put the plain-language instruction before implementation detail.
- **Actionable:** tell the agent what to inspect or run, what success looks like,
  and what to do when the check fails.

Keep the frontmatter description to one or two sentences covering the trigger,
scope, and nearest exclusion. It is routing metadata, not a table of contents.

Avoid abstract words such as `contract`, `provenance`, `gate`, `handoff`, or
`boundary` when they merely rename a concrete action. When one is useful, say
exactly what must be recorded, checked, transferred, or rejected. After editing,
reread the skill as someone without the author's history: the next action and
completion condition should be obvious.

## Current Tree

```text
top-add-new-arch - add a whole model architecture end to end (capture → split → kernels → ops → program → wiring and goldens → work label → alignment)
├── dev-parallelize-arch-addition - single-agent mode only: run the phases as parallel lanes: capture beside the build, one lane per kernel family and per mechanism, one serial program and wiring lane
├── operate-run-alignment - first step: capture the real vLLM/SGLang kernel sequence that drives the split (profile step only; needs no simulator model)
├── top-split-model-into-kernels - explore + break the forward into the kernel/op sequence
├── top-add-kernel - create each missing L1 kernel (L1-Python impl-register-kernel + L1-Rust impl-wire-kernel-to-rust)
├── impl-compose-op - write an L2 op over existing kernels, when no op fits
├── impl-compose-arch - write the model program: blocks, partition, batch rule, backends, KV layout
├── impl-wire-new-arch - selector, worker pairing, timing-predict proof, catalogs, goldens
├── impl-add-model-work-label - add the independent model.work label and semantic location maps for R6/R7
├── top-align-with-framework - last step: compare with the same capture; ranks which placeholder to promote next
└── dev-finalize-model-addition - after alignment: check results, publish presets and captures, merge main, review, open the PR

top-add-kernel - add an L1 kernel end to end; one kernel is one delegated task (several at once: fan out one subagent per kernel, 3 at a time)
├── orchestrator-add-kernel-to-python-profile - plan and verify Python profiling
│   ├── dev-explore-kernel - search vLLM/SGLang/FlashInfer for a source to wrap (shared)
│   └── impl-register-kernel - register a Python profiler kind or backend
└── orchestrator-wire-kernel-to-rust - plan and verify Rust timing/cache wiring
    ├── impl-wire-kernel-to-rust - implement KernelSpec and cache wiring
    └── impl-validate-kernel-cache - measure Rust cache fidelity

top-explore-models - understand a model or checkpoint from HF/public sources
├── dev-calculate-kv-cache-capacity - KV capacity: read it from the simulator for a model it has, derive the layout for one it lacks
└── dev-lookup-transformers-model - inspect local Transformers/Torch semantics

top-split-model-into-kernels - break a model forward into the ServingStudioSim kernel sequence, ordered by measured share
├── top-explore-models - step 1: establish the architecture (entry above)
├── operate-run-alignment - measured launch granularity, when no capture was supplied (profile step only)
├── dev-lookup-transformers-model - what math each op computes (shared)
└── dev-explore-kernel - which callable to wrap; and, with no capture, whether a real fused kernel exists (shared)

top-align-with-framework - consume the Align ServingStudioSim to framework side of shared evidence to evaluate simulator fidelity (kernel-only deviation + missing-chunk coverage, GPU duty cycle, TTFT/TPOT)
├── operate-run-alignment - produce the shared labeled evidence (Step 0, below)
├── operate-align-moe-kernel - diagnose one fused MoE kernel from exact input through full-run popularity
├── impl-validate-kernel-cache - fix a wrong-shape kernel cost surfaced by Check 1
├── top-add-kernel - add/repair a kernel whose backend the sim mismodels
└── top-split-model-into-kernels - re-decide the home of an op the split missed or wrongly folded

top-compose-real-framework-from-sim - actively build a real serving framework from ServingStudioSim evidence in a Tick (sim) / Tock (one measured trial) / Probe (attribute and decide) loop; the orchestrator owns the workflow and delegates only actual code writing
├── top-explore-models - establish exact checkpoint architecture and support requirements
├── top-add-new-arch - add missing simulator support for the model before selecting a real-code trial
├── top-add-kernel - add missing measured kernel/backend support
├── operate-run-simulation - produce the comparable serving-workload target and analyzer artifacts
├── operate-run-alignment - consume the Align framework to ServingStudioSim side of the same shared labeled evidence
├── operate-run-timing-predict - compare user-supplied explicit building-block inputs through the existing offline predictor
├── operate-profile-serving-run - capture and attribute a real serving profile (the Probe step)
├── dev-build-serving-repetitive-unit - investigate kernels with a complete reduced model on the production execution path
├── dev-compose-kernel - find, build, integrate, and promote a real serving kernel or communication boundary
├── dev-llm-serving - implement the frozen trial in the real framework using the routed serving reference library
└── operate-compare-serving-performance - compare overall performance against a second real engine, then aggregate coarse device-time regions

operate-run-simulation - run deployment simulations from presets (DES, workload trace)
operate-run-timing-predict - offline per-building-block cost prediction (no DES; iter=PD, attn+ffn=AFD)
add-analyzer-subject - add an Analyzer subject
operate-use-analyzer - select, read, interpret, and cite Analyzer-owned simulation, prediction, profile, and measurement results
operate-run-alignment - produce one shared ServingStudioSim↔framework comparison for vLLM or SGLang; Align ServingStudioSim to framework through top-align-with-framework, or Align framework to ServingStudioSim through top-compose-real-framework-from-sim
operate-run-remote-profile - run the GPU half of a campaign (nsys capture, missing-kernel fill) on a remote GPU host over ssh+docker; everything else stays here
operate-align-moe-kernel - diagnose one existing fused MoE kernel with exact-input, iteration-popularity, and full-run comparisons
operate-gpu-spec - query or update the GPU spec catalog
operate-manage-jit-and-autotune-caches - reuse JIT/autotune work across engine restarts and profiling worker processes instead of rebuilding it every time
operate-profile-sim-speed - profile simulator wallclock speed
operate-profile-serving-run - capture a comparable bounded profile of a real serving process and attribute its wall time to named engine phases (NVTX readiness + instrumentation contract, node-level CUDA-graph tracing, nsys SQLite aggregation)
operate-profile-existing-kernel - query or fill registered profiler rows
operate-compare-serving-performance - compare two real serving engines under one request/numeric contract, overall metrics first and coarse device-region totals second

dev-create-worktree - create a ServingStudioSim development worktree
dev-orchestrate-parallel-subagents - isolate concurrent writing subagents
dev-run-tests - select and run ServingStudioSim test tiers
dev-compose-worker - plan, estimate, implement, compose, and review production L5 workers against the four-axis ownership rules
dev-file-design-review - review one file against docs and contracts
dev-present-changes-for-review - organize a diff for human review
dev-finalize-model-addition - land an aligned model on main: result checks, public presets, HF captures, profiling, merge, review worktree, PR
dev-clean-reimplement-for-merge - rebuild accepted but unmergeably iterative branch work cleanly from main, preserving behavior
dev-build-serving-repetitive-unit - kernel/layer-timing development with reduced depth but production model, loader, engine, API, and profiler paths
dev-compose-kernel - compose a real serving kernel, fused boundary, or collective change through six practical steps
dev-llm-serving - implement or review real LLM/multimodal serving framework code using the copied models/algorithms/backends/frameworks/hardware/engines/tooling reference library
```

## Updating The Tree

When adding or renaming a skill:

- put the skill under `ServingStudioSim/skills/<skill-name>/SKILL.md`;
- choose the prefix by role, not by implementation language;
- update this tree if the skill becomes part of a routed workflow;
- update parent skill descriptions so agents can discover the relationship from
  metadata alone;
- run `uv run pytest tests/test_doc_references.py`: every file, `just` recipe and Rust symbol a skill names must exist;
- search for stale names with `rg "<old-skill-name>" ServingStudioSim/skills`.

If a lower-level skill starts duplicating a parent, move the duplicated details
down to the leaf and let the parent point to it. If a top skill grows into a
checklist, split it into orchestrator and implement skills.
