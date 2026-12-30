import sqlite3
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from profiling.db.args import DType, canonical_args
from profiling.db.batch import args_to_spec
from profiling.db.registry import find_kernel_profiler_spec
from profiling.db.table import Table
from profiling.kernels.paged_attn_batch_decode import PagedAttnBatchDecodeArgs
from profiling.kernels.paged_attn_batch_prefill import PagedAttnBatchPrefillArgs
from profiling.runners.attention import paged_attn_batch_trtllm_gen as runner
from profiling.runners.attention.fa4_varlen_attention_reference import varlen_attention_reference
from profiling.runners.exceptions import KernelLaunchFailed, ProfilerNotImplemented

_GEOMETRY = dict(
    num_qo_heads=6,
    num_kv_heads=2,
    head_dim=64,
    q_dtype="fp8_e4m3",
    kv_dtype="fp8_e4m3",
    o_dtype="bf16",
)


def _decode(**overrides):
    args = dict(_GEOMETRY, batch_size=4, max_kv_len=100, total_kv_len=250)
    args.update(overrides)
    return runner.validate_decode_args(**args)


def _prefill(**overrides):
    args = dict(_GEOMETRY, requests=((40, 4), (0, 3), (7, 3)))
    args.update(overrides)
    return runner.validate_prefill_args(**args)


def test_both_kinds_register_the_trtllm_gen_backend_on_vllm_env():
    # Defect caught: a kind missing from the barrel, or run on an env without
    # FlashInfer's trtllm-gen cubins.
    for kind in ("paged_attn_batch_decode", "paged_attn_batch_prefill"):
        spec = find_kernel_profiler_spec(kind, "flashinfer_trtllm_gen")
        assert spec.backend == "flashinfer_trtllm_gen"
        assert spec.subprocess_env == "vllm_env"
        assert {str(d) for d in spec.supports.compute} == {"fp8_e4m3", "bf16"}
        assert {str(d) for d in spec.supports.kv} == {"fp8_e4m3", "bf16"}


@pytest.mark.parametrize("window, left", [(0, -1), (512, 511)])
def test_sglang_context_call_uses_separate_p64_pools_and_token_offsets(monkeypatch, window, left):
    # A vLLM runner in another image would still use packed P32 pages and count
    # pages in cu_seqlens_k. Hold the actual FlashInfer kwargs to SGLang's layout.
    spec = find_kernel_profiler_spec("paged_attn_batch_prefill", "sglang_trtllm_gen")
    assert spec.subprocess_env == "sglang_env"
    assert spec.supports.compute == spec.supports.kv == {DType.FP8_E4M3}
    call = SimpleNamespace(trtllm_batch_context_with_kv_cache=lambda **kwargs: kwargs)
    monkeypatch.setattr(runner, "_import_flashinfer", lambda _kind: (None, call))
    monkeypatch.setattr(runner, "_workspace", lambda _torch, _device, size: size)
    shape = _prefill(
        num_qo_heads=8,
        num_kv_heads=1,
        head_dim=128,
        requests=((100, 4), (0, 64)),
        sliding_window=window,
    )
    work, run = runner.build_prefill(torch, shape, torch.device("cpu"), sglang=True)
    args = run()
    key, value = args["kv_cache"]
    assert key.shape == value.shape == (4, 1, 64, 128)
    assert key.untyped_storage().data_ptr() != value.untyped_storage().data_ptr()
    assert key.dtype == value.dtype == args["query"].dtype == torch.float8_e4m3fn
    assert args["out"].dtype == torch.bfloat16
    assert args["window_left"] == left
    assert args["cum_seq_lens_q"].tolist() == [0, 4, 68]
    assert args["cum_seq_lens_kv"].tolist() == [0, 104, 168]
    assert args["seq_lens"].tolist() == [104, 64]
    assert args["workspace_buffer"] == 512 << 20
    assert args["block_tables"].shape == (2, (1 << 20) // 64)
    assert work.page_counts == [2, 1]


def test_sglang_context_refuses_bf16_as_an_fp8_measurement():
    with pytest.raises(ProfilerNotImplemented, match="requires FP8"):
        runner.profile_sglang_paged_attn_batch_prefill(
            **{**_GEOMETRY, "q_dtype": "bf16", "kv_dtype": "bf16", "requests": ((0, 128),)}
        )


def test_canonical_decode_batch_holds_the_key():
    # Defect caught: a canonical batch whose longest or total context drifts
    # from the row's key.
    for batch, longest, total in [(1, 7, 7), (4, 100, 250), (5, 1000, 1004), (3, 9, 27)]:
        lengths = _decode(batch_size=batch, max_kv_len=longest, total_kv_len=total).lengths
        assert len(lengths) == batch
        assert lengths[0] == longest == max(lengths)
        assert sum(lengths) == total
        assert max(lengths[1:], default=0) - min(lengths[1:], default=0) <= 1


def test_prefill_batch_reads_each_request_after_its_prefix():
    # Defect caught: a context length or query-key count that ignores one
    # request's own prefix.
    shape = _prefill()
    assert shape.appends == [4, 3, 3]
    assert shape.lengths == [44, 3, 10]
    assert shape.interactions == (40 * 4 + 10) + 6 + (7 * 3 + 6)


@pytest.mark.parametrize(
    "overrides, error",
    [
        (dict(total_kv_len=102), ValueError),
        (dict(total_kv_len=401), ValueError),
        (dict(q_dtype="fp16"), ProfilerNotImplemented),
        (dict(q_dtype="fp8_e4m3", kv_dtype="bf16"), ProfilerNotImplemented),
        (dict(num_qo_heads=5), ValueError),
        (dict(sliding_window=-1), ValueError),
        (dict(q_len=0), ValueError),
        (dict(batch_size=2, max_kv_len=8, total_kv_len=16, q_len=9), ValueError),
        (dict(batch_size=3, max_kv_len=20, total_kv_len=37, q_len=9), ValueError),
        (
            dict(batch_size=4, max_kv_len=1 << 30, total_kv_len=(1 << 30) + 3),
            ProfilerNotImplemented,
        ),
    ],
)
def test_decode_validation_rejects_unprofilable_args(overrides, error):
    with pytest.raises(error):
        _decode(**overrides)


@pytest.mark.parametrize(
    "overrides, error",
    [
        (dict(q_dtype="bf16", kv_dtype="fp8_e4m3"), ProfilerNotImplemented),
        (dict(q_dtype="fp16"), ProfilerNotImplemented),
        (dict(sliding_window=-1), ValueError),
    ],
)
def test_prefill_validation_rejects_unsupported_dtypes_and_window(overrides, error):
    with pytest.raises(error):
        _prefill(**overrides)


@pytest.mark.parametrize(
    "requests, error",
    [((), ValueError), (((3, 0),), ValueError), (((-1, 4),), ValueError), (([0, 4],), TypeError)],
)
def test_prefill_validation_needs_new_tokens_per_request(requests, error):
    with pytest.raises(error):
        _prefill(requests=requests)


def _workload(lengths, tokens, geometry=None):
    geometry = geometry or _decode().geometry
    return geometry, runner._build_workload(torch, geometry, lengths, tokens, torch.device("cpu"))


def _reference_out(geometry, work, lengths, positions_per_request, row_starts, window=0):
    """Fill ``work.out`` from a direct read of the HND cache through the page table."""
    page = runner._PAGE_SIZE
    for request, (positions, start) in enumerate(zip(positions_per_request, row_starts)):
        context = lengths[request]
        pages = work.block_table[request].long()[torch.arange(context) // page]
        offsets = torch.arange(context) % page
        dim = geometry.head_dim
        keys = work.raw_cache[pages, :, offsets, :dim].float()
        values = work.raw_cache[pages, :, offsets, dim:].float()
        rows = torch.arange(start, start + len(positions))
        out = varlen_attention_reference(
            work.q[rows].float(),
            torch.tensor(positions),
            keys,
            values,
            softmax_scale=dim**-0.5,
            window=window,
        )
        work.out[rows] = out.to(work.out.dtype)


def test_decode_check_reads_the_hnd_cache_through_the_page_table():
    # Defect caught: the check reading K/V with the wrong layout (HND pages
    # viewed as NHD) or the wrong page, which would pass a broken kernel or
    # fail a correct one.
    shape = _decode(batch_size=3, max_kv_len=70, total_kv_len=110)
    geometry, work = _workload(shape.lengths, shape.batch_size)
    positions = [[length - 1] for length in shape.lengths]
    _reference_out(geometry, work, shape.lengths, positions, range(shape.batch_size))
    report = runner.check_decode(torch, shape, work)
    assert report["rows_checked"] == 3 and report["max_rel_l2"] < 0.01
    work.out[1] = work.out[1].flip(-1)
    with pytest.raises(KernelLaunchFailed):
        runner.check_decode(torch, shape, work)


def test_prefill_check_places_rows_after_the_prefix():
    # Defect caught: query rows checked at positions that ignore the cached
    # prefix or the request's start in the packed query.
    shape = _prefill(requests=((33, 5), (2, 4)))
    geometry, work = _workload(shape.lengths, shape.query_tokens)
    positions = [list(range(p, p + a)) for p, a in shape.requests]
    _reference_out(geometry, work, shape.lengths, positions, [0, shape.appends[0]])
    report = runner.check_prefill(torch, shape, work)
    assert report["rows_checked"] == 9 and report["max_rel_l2"] < 0.01
    work.out[shape.appends[0] + 1] = 0
    with pytest.raises(KernelLaunchFailed):
        runner.check_prefill(torch, shape, work)


def test_decode_bf16_q_fp8_kv_q_len_9_and_swa_bf16():
    # Global decode: BF16 Q over FP8 KV with speculative verify width q_len=9.
    global_shape = runner.validate_decode_args(
        num_qo_heads=8,
        num_kv_heads=1,
        head_dim=128,
        q_dtype="bf16",
        kv_dtype="fp8_e4m3",
        o_dtype="bf16",
        batch_size=3,
        max_kv_len=100,
        total_kv_len=180,
        sliding_window=0,
        q_len=9,
    )
    assert global_shape.window_left == -1
    assert global_shape.query_tokens == 27
    assert global_shape.geometry.kv_bytes_per_token == 256
    assert global_shape.lengths == [100, 40, 40]
    assert global_shape.interactions == sum(
        sum(range(length - 9 + 1, length + 1)) for length in global_shape.lengths
    )

    _, work = _workload(global_shape.lengths, global_shape.query_tokens, global_shape.geometry)
    assert work.q.dtype == torch.bfloat16
    assert work.raw_cache.dtype == torch.float8_e4m3fn
    assert work.out.dtype == torch.bfloat16
    positions = [list(range(length - 9, length)) for length in global_shape.lengths]
    starts = [r * 9 for r in range(global_shape.batch_size)]
    _reference_out(global_shape.geometry, work, global_shape.lengths, positions, starts, window=0)
    report = runner.check_decode(torch, global_shape, work)
    assert report["rows_checked"] == 3 * runner._CHECK_ROWS_PER_REQUEST
    assert report["max_rel_l2"] < 0.01

    # SWA decode: BF16 Q over BF16 KV with sliding_window=16 (window_left=15), q_len=9.
    swa_shape = runner.validate_decode_args(
        num_qo_heads=8,
        num_kv_heads=1,
        head_dim=128,
        q_dtype="bf16",
        kv_dtype="bf16",
        o_dtype="bf16",
        batch_size=2,
        max_kv_len=64,
        total_kv_len=100,
        sliding_window=16,
        q_len=9,
    )
    assert swa_shape.window_left == 15
    assert swa_shape.geometry.kv_bytes_per_token == 512
    assert swa_shape.interactions == 2 * 9 * 16
    _, swa_work = _workload(swa_shape.lengths, swa_shape.query_tokens, swa_shape.geometry)
    assert swa_work.q.dtype == torch.bfloat16
    assert swa_work.raw_cache.dtype == torch.bfloat16
    swa_positions = [list(range(length - 9, length)) for length in swa_shape.lengths]
    swa_starts = [r * 9 for r in range(swa_shape.batch_size)]
    _reference_out(
        swa_shape.geometry, swa_work, swa_shape.lengths, swa_positions, swa_starts, window=16
    )
    swa_report = runner.check_decode(torch, swa_shape, swa_work)
    assert swa_report["max_rel_l2"] < 0.01
    # Filling with full-causal output must fail the SWA check.
    _reference_out(
        swa_shape.geometry, swa_work, swa_shape.lengths, swa_positions, swa_starts, window=0
    )
    with pytest.raises(KernelLaunchFailed):
        runner.check_decode(torch, swa_shape, swa_work)


def test_prefill_bf16_and_sliding_window():
    shape = runner.validate_prefill_args(
        num_qo_heads=8,
        num_kv_heads=1,
        head_dim=128,
        q_dtype="bf16",
        kv_dtype="bf16",
        o_dtype="bf16",
        requests=((30, 6), (0, 20)),
        sliding_window=12,
    )
    assert shape.window_left == 11
    assert shape.geometry.kv_bytes_per_token == 512
    expected_interactions = sum(min(30 + i + 1, 12) for i in range(6)) + sum(
        min(i + 1, 12) for i in range(20)
    )
    assert shape.interactions == expected_interactions

    _, work = _workload(shape.lengths, shape.query_tokens, shape.geometry)
    assert work.q.dtype == torch.bfloat16
    assert work.raw_cache.dtype == torch.bfloat16
    positions = [list(range(p, p + a)) for p, a in shape.requests]
    _reference_out(shape.geometry, work, shape.lengths, positions, [0, shape.appends[0]], window=12)
    report = runner.check_prefill(torch, shape, work)
    assert report["max_rel_l2"] < 0.01
    # Filling with full-causal output must fail the SWA check.
    _reference_out(shape.geometry, work, shape.lengths, positions, [0, shape.appends[0]], window=0)
    with pytest.raises(KernelLaunchFailed):
        runner.check_prefill(torch, shape, work)


def test_optional_args_preserve_existing_fp8_canonical_keys_and_db_rows():
    # Unset and explicit-default optional args canonicalize identically, keeping
    # pre-existing FP8 profile_db row hashes unchanged.
    decode_spec = find_kernel_profiler_spec("paged_attn_batch_decode", "flashinfer_trtllm_gen")
    decode_table = Table(decode_spec, Path("profiling/profile_db"))
    base_decode = PagedAttnBatchDecodeArgs(
        num_qo_heads=24,
        num_kv_heads=4,
        head_dim=256,
        q_dtype=DType.FP8_E4M3,
        kv_dtype=DType.FP8_E4M3,
        o_dtype=DType.BF16,
        batch_size=4,
        max_kv_len=1024,
        total_kv_len=4096,
    )
    explicit_default_decode = PagedAttnBatchDecodeArgs(
        num_qo_heads=24,
        num_kv_heads=4,
        head_dim=256,
        q_dtype=DType.FP8_E4M3,
        kv_dtype=DType.FP8_E4M3,
        o_dtype=DType.BF16,
        batch_size=4,
        max_kv_len=1024,
        total_kv_len=4096,
        sliding_window=0,
        q_len=1,
    )
    assert canonical_args(explicit_default_decode).sliding_window is None
    assert canonical_args(explicit_default_decode).q_len is None
    assert decode_table.db_key(base_decode) == decode_table.db_key(explicit_default_decode)
    assert decode_table.args_hash(decode_table.db_key(base_decode)) == decode_table.args_hash(
        decode_table.db_key(explicit_default_decode)
    )
    assert "sliding_window" not in args_to_spec(canonical_args(base_decode))
    assert "q_len" not in args_to_spec(canonical_args(base_decode))

    swa_decode = PagedAttnBatchDecodeArgs(
        num_qo_heads=8,
        num_kv_heads=1,
        head_dim=128,
        q_dtype=DType.BF16,
        kv_dtype=DType.BF16,
        o_dtype=DType.BF16,
        batch_size=4,
        max_kv_len=1024,
        total_kv_len=4096,
        sliding_window=512,
        q_len=9,
    )
    assert args_to_spec(canonical_args(swa_decode))["sliding_window"] == 512
    assert args_to_spec(canonical_args(swa_decode))["q_len"] == 9
    assert decode_table.args_hash(decode_table.db_key(swa_decode)) != decode_table.args_hash(
        decode_table.db_key(base_decode)
    )

    prefill_spec = find_kernel_profiler_spec("paged_attn_batch_prefill", "flashinfer_trtllm_gen")
    prefill_table = Table(prefill_spec, Path("profiling/profile_db"))
    base_prefill = PagedAttnBatchPrefillArgs(
        num_qo_heads=24,
        num_kv_heads=4,
        head_dim=256,
        q_dtype=DType.FP8_E4M3,
        kv_dtype=DType.FP8_E4M3,
        o_dtype=DType.BF16,
        requests=((0, 128),),
    )
    explicit_default_prefill = PagedAttnBatchPrefillArgs(
        num_qo_heads=24,
        num_kv_heads=4,
        head_dim=256,
        q_dtype=DType.FP8_E4M3,
        kv_dtype=DType.FP8_E4M3,
        o_dtype=DType.BF16,
        requests=((0, 128),),
        sliding_window=0,
    )
    assert canonical_args(explicit_default_prefill).sliding_window is None
    assert prefill_table.db_key(base_prefill) == prefill_table.db_key(explicit_default_prefill)
    assert prefill_table.args_hash(prefill_table.db_key(base_prefill)) == prefill_table.args_hash(
        prefill_table.db_key(explicit_default_prefill)
    )
    assert "sliding_window" not in args_to_spec(canonical_args(base_prefill))

    # Verify real existing FP8 rows in profiling/profile_db hash-match and load cleanly.
    db_dir = Path("profiling/profile_db")
    decode_db = db_dir / "paged_attn_batch_decode.db"
    if decode_db.exists():
        with closing(sqlite3.connect(decode_db)) as conn:
            row = conn.execute(
                "SELECT num_qo_heads, num_kv_heads, head_dim, q_dtype, kv_dtype, o_dtype, "
                "batch_size, max_kv_len, total_kv_len, backend, gpu_name "
                "FROM paged_attn_batch_decode LIMIT 1"
            ).fetchone()
        assert row is not None
        args = PagedAttnBatchDecodeArgs(
            num_qo_heads=row[0],
            num_kv_heads=row[1],
            head_dim=row[2],
            q_dtype=DType(row[3]),
            kv_dtype=DType(row[4]),
            o_dtype=DType(row[5]),
            batch_size=row[6],
            max_kv_len=row[7],
            total_kv_len=row[8],
        )
        found = decode_table.query([args], backend=row[9], gpu_name=row[10])
        assert found[0] is not None and found[0].time_ms > 0

    prefill_db = db_dir / "paged_attn_batch_prefill.db"
    if prefill_db.exists():
        import json

        with closing(sqlite3.connect(prefill_db)) as conn:
            row = conn.execute(
                "SELECT num_qo_heads, num_kv_heads, head_dim, q_dtype, kv_dtype, o_dtype, "
                "requests, backend, gpu_name "
                "FROM paged_attn_batch_prefill LIMIT 1"
            ).fetchone()
        assert row is not None
        reqs = tuple((int(p), int(a)) for p, a in json.loads(row[6]))
        args = PagedAttnBatchPrefillArgs(
            num_qo_heads=row[0],
            num_kv_heads=row[1],
            head_dim=row[2],
            q_dtype=DType(row[3]),
            kv_dtype=DType(row[4]),
            o_dtype=DType(row[5]),
            requests=reqs,
        )
        found = prefill_table.query([args], backend=row[7], gpu_name=row[8])
        assert found[0] is not None and found[0].time_ms > 0


@pytest.mark.parametrize("q_len", [1, 9])
@pytest.mark.parametrize(
    "backend, window, expected_sms",
    [
        ("sglang_trtllm_gen_kv_splits32", 0, 256),
        ("sglang_trtllm_gen_kv_splits32", 512, 148),
        ("sglang_trtllm_gen_kv_splits_auto", 0, 148),
        ("sglang_trtllm_gen_kv_splits_auto", 512, 148),
    ],
)
def test_sglang_decode_uses_persistent_counters_and_scopes_splits(
    monkeypatch, q_len, backend, window, expected_sms
):
    import sys

    spec = find_kernel_profiler_spec("paged_attn_batch_decode", backend)
    assert spec.subprocess_env == "sglang_env"
    assert spec.supports.compute == spec.supports.kv == {DType.FP8_E4M3}
    call = SimpleNamespace(get_device_sm_count=lambda device: 148)
    counters_size = SimpleNamespace(
        get_trtllm_gen_multi_ctas_kv_counter_bytes=lambda rows, heads, sms: 32768
    )
    monkeypatch.setitem(sys.modules, "flashinfer.utils", counters_size)
    monkeypatch.setattr(runner, "_import_flashinfer", lambda _kind: (call, None))
    monkeypatch.setattr(
        runner, "_workspace", lambda _torch, _device, size: SimpleNamespace(numel=lambda: size)
    )

    def decode(**kwargs):
        assert call.get_device_sm_count(None) == expected_sms
        return kwargs

    call.trtllm_batch_decode_with_kv_cache = decode
    shape = _decode(
        num_qo_heads=8,
        num_kv_heads=1,
        head_dim=128,
        batch_size=8,
        max_kv_len=1024,
        total_kv_len=8192,
        q_len=q_len,
        sliding_window=window,
    )
    # The build the backend's registered entry point times.
    builds = []
    monkeypatch.setattr(runner, "_profile_decode", lambda build, _shape: builds.append(build))
    geometry = dict(num_qo_heads=8, num_kv_heads=1, head_dim=128)
    dtypes = dict(q_dtype="fp8_e4m3", kv_dtype="fp8_e4m3", o_dtype="bf16")
    getattr(runner, spec.runner_ref.function_name)(
        **geometry, **dtypes, batch_size=8, max_kv_len=1024, total_kv_len=8192
    )
    _, run = builds[0](torch, shape, torch.device("cpu"))
    args = run()
    key, value = args["kv_cache"]
    assert key.shape == value.shape == (129, 1, 64, 128)
    assert key.untyped_storage().data_ptr() != value.untyped_storage().data_ptr()
    assert key.dtype == value.dtype == args["query"].dtype == torch.float8_e4m3fn
    assert args["query"].shape[0] == q_len * 8
    assert args["out"].dtype == torch.bfloat16
    assert args.get("q_len_per_req", 1) == q_len
    assert args["window_left"] == window - 1
    assert args["seq_lens"].tolist() == [1024] * 8
    assert args["max_seq_len"] == 1 << 20
    counter = args["multi_ctas_kv_counter_buffer"]
    assert counter.dtype == torch.uint8
    assert counter is run()["multi_ctas_kv_counter_buffer"]
    assert call.get_device_sm_count(None) == 148

    def fail(**kwargs):
        raise RuntimeError("launch failed")

    call.trtllm_batch_decode_with_kv_cache = fail
    with pytest.raises(RuntimeError, match="launch failed"):
        run()
    assert call.get_device_sm_count(None) == 148


def test_sglang_global_splits_respect_native_splits_and_counter_capacity():
    assert runner._sglang_decode_sm_count(_decode(num_kv_heads=1), 148, 512 << 20, 4096) == 148
    large = _decode(num_kv_heads=1, batch_size=64, total_kv_len=6400)
    assert runner._sglang_decode_sm_count(large, 148, 512 << 20, 4096) == 1024
    assert runner._sglang_decode_sm_count(large, 148, 512 << 20, 256) == 148
