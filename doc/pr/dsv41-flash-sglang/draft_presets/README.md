# Draft presets: DeepSeek-V4.1-Flash with DSpark on SGLang, four RTX PRO 6000

These files are not public. The public site and `just test-presets` read `presets/public/` and
`presets/public_sim/`; the files stay here until the `profile.db` rows of this deployment are merged. Until
then, only `--dry-run`, `--kv-report` and `--export-missing` make sense: a run would start to measure the
missing rows on the local GPU.

| File | Becomes |
| --- | --- |
| `DeepSeek-V4.1-Flash-1017/deepseek_v41_sglang_dspark.yaml` | `presets/public/` arch preset |
| `DeepSeek-V4.1-Flash-1017/deepseek_v41_sglang_dspark_speculative.yaml` | `presets/public_sim/` deployment preset |
| `rtxpro6000_sglang_tp4_ep4_dspark.yaml` and its `.backends.yaml` | the same deployment for `python -m launcher`, with every kernel's backend stated |
| `diverse_100_k6_acceptance.csv` | the workload of that run: `presets/deepseek_v41_dspark_diverse_100.csv` with six acceptance values per request |

## The deployment

SGLang 9d547e19 with this repository's patches, one server on four "NVIDIA RTX PRO 6000 Blackwell Server
Edition" cards without NVLink: TP4 attention, EP4 experts, DSpark with 6 draft tokens
(`--speculative-dspark-block-size 6`), 16 running requests, prefill chunks of 2048 tokens, greedy sampling.

`fabric` has two values because PR #128 ran both kinds of host: `pcie_p2p` where the GPUs read each other's
memory (its later captures, one of which is compared in the alignment report), and `pcie` where NCCL goes
through host memory (its first host).

Host requirement: the Engram tables (190 GB) are one copy in shared memory for the four ranks, and need huge
pages there. `/sys/kernel/mm/transparent_hugepage/shmem_enabled` must be `advise`, `within_size` or `always`.
With `never` the engine starts and warns of lookups about ten times slower. PR #128's captured server printed
that warning. No price here covers that case.

## What each number rests on

Measured:
- kernel times, once the rows are merged (one card for single-GPU kernels, four cards for communication);
- the target's expert routing: tokens captured on vLLM with 5 draft tokens, 2026-11-06. The routes belong to
  the model and the text, but the capture's verify width is one row narrower than here;
- `attn_gpu_memory_gb` 6.0: it gives the 2,908,672 tokens, to one page, that a v0.5.23 server printed on this
  hardware at `--mem-fraction-static 0.86`. SGLang 9d547e19 sizes the pool the same way in its source; no log of
  it exists;
- the acceptance of the six draft positions in `diverse_100_k6_acceptance.csv`, 2.49 tokens per verification.
  `../compare_with_v0523.py` reads it from PR #128's pass without the profiler: 3871 verifications over 64
  requests of enwik9 text on v0.5.23, whose own log says 2.50. It is one average for every request, of prompts
  up to 4096 tokens; a case with prompts of 32K tokens and more gave 3.42. PR #128's simulations assume 4.27,
  from synthetic prompts.

Approximations:
- **Engram lookup** (`sglang_triton_anonymous_table`): one GPU reads the whole table from its own process's
  anonymous huge pages. The four ranks' contention for host memory is not in these rows. The engine's own
  placement, `sglang_triton`, needs a host with huge pages in shared memory;
- the draft's expert routing is borrowed from the target's layers 37 to 39; no capture of the draft exists;
- launches that only prepare indices or positions are left out.

Free parameters:
- arrival times, `max_concurrency` and `replicas`.

## Before these become public

1. The rows are merged and `--export-missing` lists nothing for either fabric.
2. A decision on the Engram lookup. The public formats have no field for backends, so a public preset would
   price `sglang_triton`, whose rows need the host above. Either those rows are measured, or the formats learn
   to select a backend and to show that it is an approximation.
3. A published workload with the acceptance of 6 draft tokens: the published diverse_100 trace has five values
   per request and cannot run with six. Until then users give `accept_rate` themselves.
4. `tests/golden/arch` is recorded, and the arch presets pass `just test-presets`.
