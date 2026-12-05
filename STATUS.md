# MiniMax-M4 integration

2026-12-04 19:23 PT. The merged tree prices DSpark verification, mixed batches and prefill on TP8, DP8 and owner g8. Owner g4 still needs single-GPU draft/GEMM data and 29 small-message MNNVL all-reduces. The latter are queued through run8. A measured four-rank NCCL implementation is available as an explicit comparison. The first single-GPU pool pass filled the target-only compression grid. The CPU gate and the remaining fills are running.

The combined profile DB includes 55 patched MegaMoE rows, 93 owner communication rows and 272 owner GEMM rows. Three communication keys were repeat measurements. Both measurements and both run keys are recorded in tools/m4/parallel_comm_repeats.json. All published semantic merges report zero unresolved conflicts.
