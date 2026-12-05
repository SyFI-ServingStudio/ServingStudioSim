# B200 fixed-work decode measurements

The [issue directory](issue) contains the measurements for the registered H128 kernel at 361ec483. Both DP8 CSVs contain the same 16 captured rank steps, with bounded or unit-normal KV as indicated. Each kernel has three cold measurements per step. The JSONL archives retain every qualification and diagnostic case. The numeric fields in the qualification table count elementwise or headwise failures. The final column of the simulator table records the Rust cache coverage flag, where zero denotes interpolation within the measured grid.

In the per-warp CSV, `issue` denotes the registered implementation and `rowcredit` denotes its prototype. The two recordings used the same schedule. The NCU files retain their profiler duration and counter units. The 32-byte store and one-plane pipeline measurements at the top level correspond to ca92e9b8.

The paired DP8 replay uses the same captured request lengths, seed 3945, independently allocated physical KV pools and 256 MiB L2 displacement for both backends. The `previous` column uses the H128 stream from ced41dc0. The `cute` column uses ca92e9b8. All rows passed the FP32 gate before timing. The median tables summarize three CUPTI measurements per backend and shape. The TP8 replay compares the registered CuTe and Gluon paths on the same 18 rank steps.

The cumulative S4 ladder uses 128 requests, nine rows each and a uniform 131,072-token context. Each stage keeps its predecessors. The ring consumer checks a word from each tile against the physical page table. The full measurement includes the output and any split merge. The earlier two-plane ladder is in [stream-final](../stream-final/h128-stream-ledger.csv).

The IKET table contains one record per instrumented range and warp in CTA zero. `sum_us` accumulates over that warp's visits. The associated Perfetto files retain the original concurrency. Instrumented durations include tracing overhead. `experiments.csv` records cold measurements from variants that passed the bounded-input oracle at that shape. Qualification for registration also uses normalized inputs, graph mutation, signed fixtures and the pinned vLLM image.

The host and image JSONL files hold the per-case FP32 comparisons for ca92e9b8. `domain-small` records the investigation of the frozen H16 medium path, `domain-online` is its registered replacement, and `domain-large` compares the H128 release with a provisional packed-score kernel. A channel at +8 is measured after unit-RMS normalization. The shared-offset fixture sets the first 64 coordinates of Q and KV to +8. Saturation at +448 and the signed zero witness are diagnostic.

To reproduce the isolated one-plane control, apply [one-plane.patch](../../experiments/one-plane.patch) to ced41dc0. Its kernel, template and dispatch match the measured source byte for byte. All 76 FP32 fixture comparisons are in [one-plane-qualification.jsonl.gz](one-plane-qualification.jsonl.gz).
