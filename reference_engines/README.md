# Reference engines

The serving engines alignment captures measure and whose kernels L1 profiles,
kept as an official base plus our patches. One directory per engine:

| Path | Holds |
| --- | --- |
| `<engine>/BASE.yaml` | the upstream repository and commit the patches apply to, the official image built from that commit, and that image's digest per platform |
| `<engine>/patches/` | the instrumentation, one `git format-patch` file per commit: the source of truth |
| `<engine>/Dockerfile` | the engine's one image, for both L1 kernels and alignment captures |
| `<engine>/src/` | a materialized source tree (git-ignored) |
| `capture-requirements.txt` | the capture runner's interpreter in both images |

| Engine | Upstream base | Official image |
| --- | --- | --- |
| `vllm` | release v0.36.0, `770a0d5` (2026-12-24) | `docker.io/vllm/vllm-openai:v0.36.0` |
| `vllm-nightly` | main `c314ea5e` (2026-12-31) | `docker.io/vllm/vllm-openai:nightly-c314ea5e...` |
| `sglang` | main `9d547e19` (2026-11-08) | `lmsysorg/sglang:nightly-dev-cu13-20261108-9d547e19` |
| `sglang-ergo` | `f27c133c` (2026-12-01) | `lmsysorg/sglang:ergo` (amd64 only) |
| `sglang-hy41` | `c7bde1f2` (2026-12-23) | `lmsysorg/sglang:hy4.1-flash` (amd64 pinned) |
| `deepinfer` | main `a679bb8` | none; built from source on `nvidia/cuda:13.3.1-devel-ubuntu24.04` |

Both tags are multi-platform indexes; BASE.yaml pins both platforms' manifests.
The vLLM arm64 image is not built or run yet on this base; the SGLang arm64
image is build-verified only.

`vllm-nightly` is a second vLLM engine for models no release serves yet: vLLM merged GLM-5.4 on
2026-12-30, after v0.36.0. A capture selects it with `engine: vllm` and `engine_build:
vllm-nightly`, and its kernels run in `vllm_nightly_env`. The registry deletes nightly images after
some weeks, so keep the built image; move to the first release that serves the model.

`sglang-ergo` is a second SGLang engine, not a newer base for `sglang`: SGLang serves Amazon
Ergo only from this later build, while the other SGLang kernels and captures were measured on
the nightly. Its source is a private build close to `f27c133c` (BASE.yaml has the details), and
its one patch is the alignment instrumentation that the B300 captures of 2026-12-02 ran.

`sglang-hy41` is the same arrangement for Tencent Hy4.1-flash, whose Engram, IndexPool and iHC
kernels and DFly drafter no earlier SGLang image has. Its image is ahead of `c7bde1f2` in the model's
own files, so read the source in the image (or in `c7bde1f2` only for the shared parts). Its second
patch is an open upstream change (sgl-project/sglang#61207) that can keep the Engram tables in host
memory; drop it when the base contains it.

DeepInfer publishes no image (its README builds from source with
`scripts/build.sh`), so its BASE.yaml pins the CUDA devel image its Dockerfile
builds on, and records under `submodules` the commits `a679bb8` pins the four
NVIDIA vendor operators at (DeepEP, DeepGEMM, DeepSelect, FlashMLA). The
Dockerfile fetches the upstream commit and those submodules, checks them
against BASE.yaml, applies the patches (any path: the whole tree is built),
builds the vendor wheels and the engine as `build.sh` does, and adds the guard,
the Sim code and the manifest. It has no capture interpreter or req-frontend
and serves no profile env yet; it runs DeepInfer's own `examples/benchmark.py`
(patches: `--profiler nsys` for nsys captures; CPU binding within the
cores a Slurm job grants). `materialize` checks the pins but does
not fetch the submodules. Only the amd64 image has been built.

vLLM is pinned to a release because a registry keeps release tags; CI and
nightly images are deleted after some weeks, and the engine image can then not
be built again. SGLang is still on a nightly; its next bump should move to a
release too.

## Commands

```bash
just ref materialize vllm                  # BASE.yaml + patches -> reference_engines/vllm/src
just ref export-patches vllm               # src (or --from CHECKOUT --ref REF) -> patches/
just ref bump-base vllm --commit SHA --image REPO:TAG
just ref build-image vllm                  # this host's platform
just ref warm-caches vllm PROFILE.yaml     # compile + tune a capture's deployment, record it
```

(`just ref VERB ENGINE` is `uv run python -m reference_engines VERB ENGINE`.)

A warm-up compiles and tunes everything its captures then find cached, so it
reaches ready much later than they do (SGLang's GLM-5.3-Flash smoke: ~1050 s).
`warm-caches --startup-timeout SECONDS` raises the readiness deadline for that
pass only; the manifest key leaves the field out, so captures still match.

**materialize** fetches BASE.yaml's commit once into a bare object cache
(`~/.cache/vibesim-reference-engines`, or `VIBESIM_REFERENCE_CACHE`), checks it
out, and applies the patches with `git am`. Every commit gets a fixed committer
and its author date as committer date, so a BASE.yaml and a patch series give the
same commit ids on every host, on branch `reference/<engine>`. It refuses to
replace an existing tree without `--force`, and even then a tree holding
anything `patches/` does not: uncommitted, untracked or ignored files, commits
(on any local branch) not yet exported, a stash, or an unfinished `git am`.

**export-patches** rewrites `patches/` from the commits a checkout has over
BASE.yaml's commit. A file depends only on its own commit (no `n/m` numbering in the
subject, full blob ids, no source commit id or signature), so an unchanged
commit gives an unchanged file wherever it is exported from. The checkout is the materialized tree unless `--from` names a
fork. The series must be linear. A fork's own `ALIGNMENT_BASE` is not
exported: BASE.yaml replaces it.

Editing the patches: commit in `src/` (amend, rebase, add commits), then
`export-patches`, and review the diff of `patches/`.

**bump-base** points BASE.yaml at a new upstream commit and official image. It reads
each platform's image-manifest digest from the registry, so nothing in BASE.yaml is a
moving tag; `--platform-image linux/arm64=REPO:TAG` adds a platform published
under another tag, `--platform-commit linux/arm64=SHA` the upstream commit
that image was built from when it is not `--commit`, and `--platform-note
linux/arm64=TEXT` why. It rewrites BASE.yaml whole (old notes are dropped: they
explained the old pins) and then materializes on the new base. A patch that no longer
applies stops `git am` in `src/`: resolve it there (`git am --continue`), then
`export-patches`.

**build-image** builds the image for this host's platform
(`profiling/container/images.py`, which names its tag). The tag is a hash of the
Dockerfile, BASE.yaml, every patch, the capture requirements, the req-frontend
gitlink and the pinned base image, so a host that has the tag has that image.

**warm-caches** starts the engine of a capture config in its image, on the
config's GPUs, with autotuning allowed; it lets the engine finish JIT, compile,
autotune and CUDA-graph capture, stops it at ready (no requests, no capture;
logs in `<log_dir>.warm-caches/`), and writes the manifest a capture needs
(next section). Run it on the GPU type the captures will use, inside the
GPU job as any capture.

## Autotuning

A measurement runs the tactics a deliberate warm-up chose; it never tunes.
`VIBESIM_AUTOTUNE=allow|forbid` carries the decision, set only by the parent:

| Run | Policy |
| --- | --- |
| capture (`launcher alignment profile --runtime image`) | forbid |
| capture with `--allow-autotune`, or `warm-caches` | allow |
| L1 jit-fill (rows missing from the DB) | allow, and each tune is logged per kernel |
| L1 `--force` / `--fresh` (rows already there) | forbid, unless `--allow-autotune` |

Two layers enforce it. The preflight runs in the parent before any container
starts: a capture needs a warm-caches manifest whose key (engine, base and GPU
architecture, model, GPU count, server config and runtime environment;
`alignment/warm_caches.py`) matches, and an L1 refresh needs each spec's
persisted tactic file (`profiling/runners/tactic_labels.py`); a miss fails at
once and says what to run. The backstop is `autotune_guard.py`, which the
images load at interpreter start (a `.pth`) and L1 workers install: it raises at
every cache-miss tactic measurement (FlashInfer's autotuner, Triton
`@autotune`, inductor max-autotune and coordinate descent) and stops the
process; the parent reports it, and keeps no row of that chunk. If the
preflight said warm, the error says "manifest/actual mismatch": either the
warm-up never reached that kernel and shape (warm-caches sends no requests, so
a tune keyed on request shapes first happens under load; run that capture once
with `--allow-autotune`) or the key misses an input of the tuning and must be
completed.

One kind of tune is small enough to let through: inductor's runtime pick among
the few heuristic launch configs of one generated kernel
(`CachingAutotuner.benchmark_all_configs`), milliseconds, the first time that
kernel runs, which can be a request shape no warm-up reached. The guard logs it
once per kernel (`[autotune_guard] small tune allowed …`) instead of stopping.

What the preflight cannot see, the guard still stops: a Triton `@autotune`
key never warmed (the engine reaches it only under load), and configs with a
`pre_hook`, which Triton never writes to disk. The KDA rows that pin Triton
selections (`AutotunePin`) re-tune in every worker by design, so they refresh
only with `--allow-autotune`.

## Persistent caches

A container's `/cache` (JIT, compile, autotune caches and the warm-caches
manifests) is `~/.cache/vibesim-profiler/<engine>-<base digest[:12]>-sm<cc>`:
the image's `ai.vibesim.cache-key` label plus the GPUs' architecture
(`profiling/exec/local.py:image_cache_key`). A rebuild on the same official
base keeps its caches; the caches that patches could affect are content-addressed
(the reasoning is beside the key function). Images without the label keep one
directory per tag.

## The image

`FROM` the official image at this platform's digest, then, from what changes
least to most:

1. system tools: Nsight Systems 2025.5.2 (the hosts' version, at
   `/opt/nvidia/nsight-systems/2025.5.2`), gdb, git, procps;
2. the capture runner's venv (`/opt/vibesim-capture/.venv`) with py-spy;
3. what the engine's interpreter lacks (SGLang: `nvtx`, and FlashInfer's
   `tinygemm2` in the sm100a/sm103a jit-cache providers: the 0.7.3 wheel does
   not ship this nvcc module; `complete_flashinfer_aot.py` compiles it without
   a GPU and registers it in each provider's manifest). Small first-use JIT
   (shape-specialized CuTe-DSL kernels, under a second each) is allowed and lands
   in the per-key cache; only autotuning is refused;
4. the autotune guard, in the engine interpreter's site-packages with a `.pth`
   that installs it at interpreter start;
5. the req-frontend `session_runner`, built in a stage on the same base;
6. the patches, applied to the engine as the official image installed it:
   vLLM's wheel in the system Python's dist-packages
   (`/usr/local/lib/python3.14/dist-packages`; only `vllm/` paths), SGLang's editable checkout at `/sgl-workspace/sglang`. A patch that
   does not apply means the image is not BASE.yaml's commit, and the build fails;
7. this checkout's `profiling/`, `launcher/`, `gpu/` and the guard for the build's self-check
   (workers and captures overlay the checkout's own at run time);
8. the manifest (`/etc/vibesim-profiler-image.json`) and labels.

A patch-only or Sim-only change rebuilds only the last layers. FlashInfer's
cubins and AOT JIT cache come with the official images.

The image has no entrypoint. An L1 worker runs `python -m
profiling.exec.local_worker` on the engine's interpreter (`/usr/bin/python3`,
`/opt/sglang/bin/python`); a capture runs `python -m launcher alignment profile`
on the capture interpreter (`alignment/image_runtime.py`).

Pull the official image before a build on a new host. The digest is what the build uses, so a re-pushed
tag cannot change the image.
