# Host row cache kernels

CUDA source of `host_row_cache_admit` and `host_row_cache_copy`: our own kernels, the frozen candidate `astra-dual-widetile512` of branch
`hs-astra`, commit c68c34e9e. The files are byte-identical to that candidate's; `SHA256SUMS` holds their hashes.

| File | Used for |
| --- | --- |
| `cluster.cu` | admission, `run(op=3)`: one 8-CTA cluster per request (`cluster_leader`) |
| `core.cu` | included by `cluster.cu`: the state, helpers, and an older three-launch path that the runner does not call |
| `altfollow.cu`, `wide.cuh` | the copy into another layer's buffer (`af_ex`): `wide_tile` for 576-byte rows, `flat` for 656-byte rows |
| `row.cuh` | the two row widths a build can have |

What the admission does for each request: look every selected position up in a direct position-to-slot map, claim each absent one once,
take slots for them from a ring, and load their rows from pinned host memory while the slots are being chosen. The ring hand moves
forward and skips only the slots this step selected; a hit does not move a row back in the order. The replacement is therefore
first-in first-out, not least-recently-used, and `tools/dsa-topk-capture/replay.py` replays it.
