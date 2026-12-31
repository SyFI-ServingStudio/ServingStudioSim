# Draft presets: DeepSeek-V4.1-Flash with DSpark on SGLang, four RTX PRO 6000

`rtxpro6000_sglang_tp4_ep4_dspark.yaml` runs, with an **approximate** Engram lookup that it names itself. From a
checkout of this repository, without a GPU:

```bash
P=doc/pr/dsv41-flash-sglang/draft_presets/rtxpro6000_sglang_tp4_ep4_dspark.yaml
python -m launcher --no-gpu $P --export-missing missing.json   # 0 specs
python -m launcher --no-gpu $P --dry-run
python -m launcher --no-gpu $P                                  # logs/dsv41_flash_sglang_rtxpro6000/pcie
```

`--no-gpu` makes a missing row an error. Without it the launcher would measure that row on the local GPU.

The two files in `DeepSeek-V4.1-Flash-1017/` are drafts in the formats of `presets/public/` and
`presets/public_sim/`. They are not published and do not run: they price the engine's real shared table, whose 36
rows are missing.

Not measured, and not in any number here: the engine's shared Engram table (36 rows), `pcie_p2p` (61 rows), how much
the borrowed draft routing moves the result (214 rows for the other choices), and SGLang v0.5.23's two cases at their
context length of 16,384 (72 rows).

| File | Becomes |
| --- | --- |
| `DeepSeek-V4.1-Flash-1017/deepseek_v41_sglang_dspark.yaml` | `presets/public/` arch preset |
| `DeepSeek-V4.1-Flash-1017/deepseek_v41_sglang_dspark_speculative.yaml` | `presets/public_sim/` deployment preset |
| `rtxpro6000_sglang_tp4_ep4_dspark.yaml` and its `.backends.yaml` | the same deployment for `python -m launcher`, with every kernel's backend stated |
| `diverse_100_k6_assumed_acceptance.csv` | the workload of that run: the requests of `presets/deepseek_v41_dspark_diverse_100.csv`, each with the same six **assumed** acceptance values. Nothing in it was measured on diverse_100 with 6 draft tokens |

## The deployment

SGLang 9d547e19 with this repository's patches, one server on four "NVIDIA RTX PRO 6000 Blackwell Server
Edition" cards without NVLink: TP4 attention, EP4 experts, DSpark with 6 draft tokens
(`--speculative-dspark-block-size 6`), 16 running requests, prefill chunks of 2048 tokens, greedy sampling.

**The Engram lookup is priced only by an explicit approximation**, `sglang_triton_anonymous_table`, which
`rtxpro6000_sglang_tp4_ep4_dspark.yaml` names for its two Engram roles. The engine's own placement, one table in
shared memory (190 GB) for the four ranks, needs `/sys/kernel/mm/transparent_hugepage/shmem_enabled` at `advise`,
`within_size` or `always`, and `sglang_triton` has not been measured on such a host. It stays the arch's default: a
preset that names no backend fails for its 36 rows.

`fabric` has two values. The prices of each rest on their own collective rows. What PR #128's two hosts can check:

| | `pcie`: Massed Compute, NCCL through host memory | `pcie_p2p`: RunPod, GPUs read each other's memory |
| --- | --- | --- |
| Case | `07_balanced_anchor_c16` | `20_balanced_anchor_c16_p2p` |
| Kernels, under the profiler | yes | yes |
| Requests, without the profiler | yes | no: the only pass waited 49 s for the profiler |
| Pages of the shared Engram table | huge (100%) | 4 KiB (`shmem_enabled` is `never`) |

- Both hosts ran v0.5.23 with patches, not 9d547e19. The comparison is history and accepts nothing.
- Both cases ran with `--context-length 16384`; the presets here have the model's 1,048,576. The decode index selection
  works on a table as wide as that length, so the script prices our side at the capture's length. That needs 72 more
  `dense_indexer_select_decode` rows.
- For `pcie_p2p` there is no measured TTFT or TPOT.
- The two hosts differ in more than the fabric, so the difference between them is not the effect of P2P alone.
- On the 4 KiB host the engine warns of lookups about ten times slower. The capture does not show that: 370 us in a
  decode step of 14 requests against 357 us on huge pages, and 4.1 against 4.2 ms in a prefill of 2048 tokens. No
  price here covers 4 KiB pages.

## What each number rests on

Measured:
- kernel times, once the rows are merged (one card for single-GPU kernels, four cards for communication);
- the target's expert routing: tokens captured on vLLM with 5 draft tokens, 2026-11-06. The routes belong to
  the model and the text, but the capture's verify width is one row narrower than here;
- `attn_gpu_memory_gb` 6.0: it gives the 2,908,672 tokens, to one page, that a v0.5.23 server printed on this
  hardware at `--mem-fraction-static 0.86`. SGLang 9d547e19 sizes the pool the same way in its source; no log of
  it exists;
- the acceptance of 6 draft tokens **on enwik9 text with prompts up to 4096 tokens**: 2.49 tokens per
  verification, over 3871 verifications of 64 requests in PR #128's pass without the profiler (v0.5.23, whose own
  log says 2.50). `../compare_with_v0523.py` reads it.

Assumptions:
- **the same acceptance for diverse_100.** `diverse_100_k6_assumed_acceptance.csv` gives every request that one
  average. 54 of its 100 requests have more than 4096 input tokens and 19 have 32,768 or more, which the measured
  run did not cover. The one case with prompts of 32K tokens and more gave 3.42. PR #128's simulations assume 4.27,
  from synthetic prompts.

Approximations:
- **Engram lookup** (`sglang_triton_anonymous_table`): one GPU reads the whole table from its own process's
  anonymous huge pages. The four ranks' contention for host memory is not in these rows;
- the draft's expert routing is borrowed from the target's layers 37 to 39; no capture of the draft exists;
- launches that only prepare indices or positions are left out.

Free parameters:
- arrival times, `max_concurrency` and `replicas`.

## Before these become public

1. The rows are merged and `--export-missing` lists nothing for either fabric.
2. `sglang_triton` is measured on a four-card host with huge pages in shared memory. The approximation is not
   registered for public use.
3. A published workload with the acceptance of 6 draft tokens: the published diverse_100 trace has five values
   per request and cannot run with six. Until then users give `accept_rate` themselves.
4. `tests/golden/arch` is recorded, and the arch presets pass `just test-presets`.
