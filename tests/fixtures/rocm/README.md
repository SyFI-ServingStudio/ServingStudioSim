# ROCm capture fixtures

- `kineto_mi250_rocm6.2.json.gz` is the only real capture: a PyTorch profiler
  trace of a small training step on an MI250 with ROCm 6.2, unmodified. Source:
  `tests/data/amd_trace/mi250_minitoy_train_ROCm6_2_kineto.json.gz` in
  [facebookresearch/HolisticTraceAnalysis](https://github.com/facebookresearch/HolisticTraceAnalysis)
  at `f9a648b4ac9b962d2572354b4539ef476bd00824`. MIT License, in
  `LICENSE.HolisticTraceAnalysis`.
- `rocpd_schema_3.0.0.sql` is AMD's definition of the tables and views the reader
  uses, so constructed databases have the real layout. The statements are copied
  verbatim from `rocpd_tables.sql` and `rocpd_views.sql` under
  `projects/rocprofiler-sdk/source/share/rocprofiler-sdk-rocpd/versions/3.0.0/` in
  [ROCm/rocm-systems](https://github.com/ROCm/rocm-systems) at
  `12c58fb94e624370b91ad79b48c08b7f702c6a42`. MIT License, in
  `LICENSE.rocprofiler-sdk`.

Every rocpd row, iteration marker and multi-rank case in the tests is constructed,
and so are the broken files. Those tests are named `constructed`.

## Real rocpd captures the reader was run on

These were checked by hand and are not copied here, because no licence was found
for them. They are rocprofv3 databases from an AMD Instinct MI300X in
`experimental/python/perfxpert/tests/fixtures/` of ROCm/rocm-systems at
`8508fd9b5e9a42a39929eabfc5d4b5e12c90f92a`. Each has one GPU and one stream, and
none has iteration markers or is a serving run.

| File | Dispatches | With a launch call | Launch to kernel start, min / median / max (us) |
| --- | ---: | ---: | --- |
| `latency_bound.db` | 6,002 | 6,002 | 28.1 / 31.0 / 409.9 |
| `baseline.db` | 20 | 20 | 44.2 / 46.3 / 369.5 |
| `proven_optimizations/fast_math_compiler_flag.baseline.db` | 11 | 11 | 8.6 / 84.7 / 187.6 |
| `compute_bound.db` | 32 | 0 (host API not traced) | |

- Launch order was start order in all four.
- In `baseline.db` all 20 kernels started after the launching call had returned.
  This is why a kernel belongs to the iteration that launched it, not to the one
  during which it starts.
- A dispatch shares its `stack_id` with a launch region inside the
  `hipLaunchKernel` region, not with `hipLaunchKernel` itself.
  `test_constructed_kernel_that_starts_after_its_launch_returned_is_owned_by_the_launch`
  constructs this structure.
