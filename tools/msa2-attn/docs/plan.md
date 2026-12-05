1. Build deterministic synthetic logical selections and shuffled physical pages, real causal tails and padding. Validate against independent Torch indexing, including all-padding and masked future blocks.
2. Measure small, same-method copy/gather and TileLang timings. Vary sharing (distinct request per row vs 9 per request vs chunk) at fixed row count to decide the key.
3. If baseline far above floor, implement split-page attention; validate both head counts and pathological inputs. Benchmark and record winners; profile counters on B200 where available.
4. Register Python backend(s), L1 Rust spec/cache/grid and atomic op. Test API, CLI and representative DB rows, produce B300 replay instructions.
