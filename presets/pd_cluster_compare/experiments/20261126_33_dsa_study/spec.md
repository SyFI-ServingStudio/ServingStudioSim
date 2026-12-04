# DSA placement in Sim — implementation spec (2026-11-26)

Read brief.md (same dir) first. Proposer reports are summarized in the main progress.md (2026-11-26 11:2x-11:5x);
their scripts are in proposer_A/ (timing-predict sampled replay, comm model ev.py, water-fill gen2.py) and
proposer_B/ (decode DSA fit from cost_log slots, static replay).

## What the study must answer (in Sim, colo DP8, everything but DSA held fixed)
1. DP vs CP8 crossover: threshold T on a chunk's append length (and whether a prefix-aware rule helps).
2. Mix decode: CP prefill in the same iteration as decode (mixed) vs dedicated prefill iterations (decode waits).
3. Mix small and large: small chunks (append <= T) immediately on their owner vs delayed until the next CP iteration.
4. Split: even contiguous vs load-aware (water-fill on per-rank DSA load: decode + DP small chunks).
5. Prefix broadcast once per request (copies kept on CP ranks until prefill end, KV charged) vs per chunk.
Report: DSA cost per iteration and per 1M prefill tokens (marginal DSA wall), DSA GPU-ms, TTFT/TPOT, throughput.
Communication is serialized with compute (no overlap modeling).

## Mechanism (follow dev-compose-worker axis ownership; read L5.md/L6.md/invariants.md first)
- Placement decision in admission: after per-partition prefill selection in ChunkedPrefillAdmission::form_batch
  (chunked_prefill_admission.rs ~:1496-1612) a `DsaPlacement` rule classifies each chunk (DP | CP8) and computes
  segments; result goes into IterBatchPlan (types.rs:47) like decode_participation. Dedicated-iteration mode uses
  the existing decode-participation switch (decode waits in iterations that carry CP chunks). Small-chunk delay
  reuses/extends worker/admission/prefill_delayer.rs (release at the next CP iteration or after N iterations).
- Execution lowers the plan into the arch input (SpeculativeIterExecution::build_input) as per-chunk
  CP descriptors {owner, prefix, append, segments [(rank, seg_prefix, seg_len)], broadcast_prefix_tokens}.
- Arch (glm53_flash_vllm_fp8_dp_attn_ep_moe.rs normalize_input ~:1474-1620): owner's rank.dsa loses the chunk,
  each CP rank's rank.dsa gets (seg_prefix, seg_len). KDA input, rows, logits rows and MoE tokens stay on the owner
  (controlled). Worklet unchanged.
- Cost tree per DSA layer when the iteration has CP chunks: Max_r(boundary) -> hidden scatter (owner -> ranks,
  bf16 hidden rows of the CP segments) -> Max_r(DSA_r) -> new-KV all-gather (MLA latent + indexer key widths)
  -> output gather (ranks -> owner) -> Max_r(local FFN) + MoE. Without CP chunks the tree is the current one
  (bit-identical goldens). Slot count fixed: compile both shapes, zero the inactive one per iteration (the
  phase-switched arch does this).
- Prefix broadcast leaf (per request at its first CP chunk, and after a retraction re-prefill; per-chunk variant
  as an option): needs request identity -> a needs_prefix_broadcast / broadcast_tokens field on the CP descriptor.
- Water-fill: per-rank base = DSA cost of the rank's decode + DP small chunks (price with the worklet itself);
  slope from the worklet's marginal cost at the chunk prefix; contiguous segments in rank order. No tuned
  constants: everything derived from the worklet costs.
- KV: CrossCharge::CpPrefixCopy (DSA layout only: MLA + indexer + kpool tail) on non-owner CP ranks, grows with
  each chunk's all-gather, released at prefill end; CP only if every CP rank fits (else that chunk stays DP).
  Option to disable the charge, for sensitivity.

## Communication kernels (L1, measured; no analytic pricing, no proxies)
- NCCL broadcast, 8 B200 (new L1 kernel; ad hoc 8-GPU measurement exists: logs/20261126_31_nvls_probe/25698.out,
  1/8/64/256 MiB = 15.2/31.6/117.3/422.6 us, ALGO auto = Ring; NVLS has no broadcast).
- Hidden scatter owner->7 ranks and gather 7 ranks->owner with unequal per-rank rows (new L1 kernel(s), e.g.
  NCCL grouped send/recv or a one-to-many copy; measure the real pattern).
- New-KV all-gather: existing row_all_gather kernel at the KV row widths (profile new shapes; latent and indexer
  key as two launches, or one fused row if that is what a real implementation does).
- Profiling runs on GPUs only through Slurm (run-gpu-job skill). Persist rows to the worktree profile.db.

## Knobs (preset fields; defaults = off = current behavior)
dsa_cp: { mode: off | cp8_even | cp8_waterfill, threshold_append: T, decode: mixed | dedicated,
          small: immediate | delay_to_cp (max_iterations N), broadcast: per_request | per_chunk,
          charge_copies: true | false }

## Reporting
- DSA cost from cost_log: marginal DSA wall per iteration = fold(full tree) - fold(tree with DSA + CP comm leaves
  zeroed) (analyzer BalancedFold / CostTree::aggregate); also sum over layers of max_r(DSA_r) + comm, and DSA GPU-ms.
- Sweep (v3.1 trace, colo DP8, c512 and c1024, mbt 8192 and 1024): off; cp8_even T512; cp8_waterfill T in
  {256, 512, 1024, 2048}; best T with decode=dedicated; best T with small=delay_to_cp N in {1, 4}; best T with
  broadcast=per_chunk; best T with charge_copies=false.
