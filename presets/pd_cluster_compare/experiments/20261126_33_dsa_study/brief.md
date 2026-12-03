# DSA partitioning study — brief (2026-11-26)

Goal (user): a controlled-variable study of **only the DSA layers** of GLM-5.3-Flash colocated serving on 8 B200
(attention DP8, EP8 MoE, KDA TP groups; DFlash2 speculative decode, 8 query rows per decode request).
Questions: CP vs DP crossover; mix CP prefill with decode in one iteration or not; mix small and large prefills;
find the best way to split DSA work. Final answer must come from **Sim runs**, reporting the DSA part of the cost
(plus TTFT/TPOT so a scheme cannot win by starving one side). Communication is **not** overlapped with compute
(serialize it; overlap modeling is out of scope).

Controlled variables: same trace (TraceLab v3.1), same deployment (colo DP8, ladder top arch
`glm53_flash_nvfp4_dp_attn_kda_tp_fused_ep_moe_dflash2`), same KDA/MoE execution, same KV/tier config,
same max_num_batched_tokens per comparison. Only how the 11 DSA layers' prefill work is placed/timed changes.

## Model facts (DSA)
- 11 DSA layers (+ KDA layers, MoE). Per token per DSA layer KV: MLA latent 512 B + indexer 33 B = 545 B.
- Prefill sparse MLA is bandwidth-bound; indexer mqa_logits_prefill is per-key-bound for short chunks (64 and
  256 query tokens at 160k prefix both ~0.87 ms over 11 layers); fixed per-iteration projection GEMMs ~1.3 ms
  for a 64-token chunk.
- Sim structure: per iteration each DP rank has a `RankBatch { kda, dsa }`
  (`simulator/src/arch/glm53_flash_vllm_fp8_dp_attn_ep_moe.rs:1544-1566`); each layer costs
  Max over DP ranks (rank-local attention + local FFN) then MoE expert sections over all ranks' tokens
  (`:565-590`). Lockstep is per layer. `Glm53DsaAttnLocalWorkletInput { prefill_chunk_pairs, decode_kv_lens }`
  (`worklet/glm53_dsa_attn_local.rs:424`) is the DSA work of one rank.
- Measured comm primitives in profile.db: row_all_gather (per-rank row counts, push/pull/lamport, 2/4/8 GPU),
  moe_ep_reduce_scatter, p2p_intra (nccl), copy_engine_batch. No NCCL broadcast kernel yet (4-GPU measurement:
  8/64/256 MiB = 30/117/418 us, ~640 GB/s per receiver; 8-GPU job 25698 pending).

## Offline results so far (logs/20261126_30_dsa_schemes, timing-predict, DSA only)
- Fine grid dsa_fine.json: chunk 64-32k x prefix 0-1M; per-rank DP cost f(s, q) = one rank computes s new tokens
  at prefix q; CP8 contiguous rank r = f(C/8, P + rC/8).
- Small chunk vs DP incl. broadcast of the whole prefix (small_vs_dp.json): <=128 tokens DP always fastest;
  256-512 CP8 slightly faster only for short prefixes; >=1k CP8 always faster (1k: 1.5-2.5x, 4k: 4.3-5.3x).
  TP8+broadcast never fastest.
- Mix-weighted per 1M prefill tokens (colo DP8 runs, window 1-3.5 h, wall s): c512 mbt8192 DP 7.57, TP8 6.56,
  CP8 1.82, CP8+per-request broadcast 2.82, per-chunk broadcast 2.92, hybrid(<=512 at DP wall) 2.40,
  ideal DP/8 0.95. mbt1024: DP 9.63, CP8 5.50, CP8+bcast 6.48, hybrid 7.80, ideal 1.20.
- Broadcast once per request (copies kept to prefill end) = 0.84-1.03 s / 1M new tokens; ~70% of it from
  requests with <=1k new tokens (cache hit median ~190k, new tokens tens-hundreds).
- Chunk mix (c512 mbt8192): <=1k chunks are 54% of chunks, 8.6% of tokens, 15% of DP DSA time, 40% of CP8.
- Overlap in colo DP8 c512 mbt8192 (no delay): iteration 90.5 ms; prefill on some rank in 72% of iterations,
  2.1 ranks on average; small (<=512) prefill events 0.55/iteration, 66% land in iterations where another rank
  runs a big (>512) prefill, 34% alone. With big prefills moved to CP (balanced) that hiding disappears.
- Per-rank decode batch (c512 mbt8192): ~44-47 requests x 8 query rows, kv 30k-560k.

## Open design space (not limited to)
- DP vs CPk (k = 2,4,8; which ranks), threshold on new tokens / chunk size / prefix length.
- Contiguous vs zigzag vs load-aware uneven CP split (balance per-rank DSA cost incl. decode and DP smalls).
- Prefix broadcast once per request vs per chunk; who holds copies; or keep prefix KV sequence-sharded (DCP-style:
  move queries/partials instead of KV).
- CP iterations mixed with decode vs dedicated prefill iterations (decode waits).
- Small prefills: DP on owner immediately; delay to piggyback on CP iterations; batch.
- Chunk budget interaction (mbt 1024/2048/8192).
