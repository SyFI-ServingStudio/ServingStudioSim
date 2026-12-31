"""CPU checks of the SGLang backends for a compressed-KV model's small launches."""

import sqlite3
from pathlib import Path

import pytest

from profiling.db.registry import iter_kernel_profiler_specs
from profiling.db.table import Table
from profiling.runners.attention import dsa_index_cache_append_fp4_sglang as index_store
from profiling.runners.attention import kv_compress_store_sglang as compress
from profiling.runners.embedding import embedding_row_gather as gather
from profiling.runners.exceptions import ProfilerNotImplemented
from profiling.runners.ple import ple_ngram_ids_sglang as ngram

_DB = Path(__file__).parents[1] / "profiling" / "profile_db"


@pytest.mark.parametrize(
    ("kind", "optional"),
    [("layered_kv_norm_rope_cache_write", "rope_dim"), ("embedding_row_gather", "id_rows")],
)
def test_the_new_optional_arg_keeps_the_key_of_every_stored_row(kind: str, optional: str) -> None:
    # Defect caught: an argument added to a shared kind that orphans the rows of other models.
    spec = next(iter(iter_kernel_profiler_specs(kind)))
    table = Table(spec, _DB)
    columns = table.args_columns
    with sqlite3.connect(f"file:{table.db_file}?mode=ro", uri=True) as conn:
        rows = conn.execute(f"SELECT args_hash, {', '.join(columns)} FROM {kind}").fetchall()

    def key(args: dict[str, object]) -> bytes:
        return table.args_hash(table.db_key(spec.args_schema(**args)))

    unset = 0
    for stored, *values in rows:
        args = dict(zip(columns, values, strict=True))
        assert key(args) == stored
        if args.pop(optional) is None:
            assert key(args) == stored
            unset += 1
    assert unset  # rows of before the argument


@pytest.mark.parametrize(
    ("positions", "requests", "rows_each"),
    [((0,), (0,), 1), ((0, 1, 2, 3), (0, 0, 0, 0), 4), ((0, 1, 0, 1), (0, 0, 1, 1), 2)],
)
def test_a_low_ratio_store_takes_whole_requests(positions, requests, rows_each) -> None:
    assert compress._rows_per_request("store", positions, requests) == rows_each


@pytest.mark.parametrize(
    ("positions", "requests"),
    [
        ((), ()),
        ((0, 1), (0,)),
        ((1, 2), (0, 0)),  # does not start a request
        ((0, 1, 0), (0, 0, 1)),  # requests of different length
        ((0, 0, 1, 1), (0, 1, 0, 1)),  # rows of two requests mixed
    ],
)
def test_a_low_ratio_store_refuses_rows_it_would_not_measure(positions, requests) -> None:
    # Defect caught: storing the time of one topology under the key of another.
    with pytest.raises(ValueError):
        compress._rows_per_request("store", positions, requests)


def _store_args(**changed) -> dict:
    return {
        "row_positions": tuple(range(8)),
        "row_request_ids": (0,) * 8,
        "state_block_table_width": 1,
        "compress_ratio": 2,
        "num_kv_heads": 1,
        "head_dim": 512,
        "rope_head_dim": 64,
        "logical_block_size": 256,
        "rms_eps": 1e-6,
        "state_dtype": "fp32",
        "norm_dtype": "bf16",
        "cache_dtype": "fp8_ds_mla",
        "cache_layout": "block_segregated_data_then_scales",
        "scale_format": "ue8m0",
        **changed,
    }


@pytest.mark.parametrize(
    "changed",
    [
        {"compress_ratio": 4},
        {"compress_ratio": 1},  # its rows are bf16
        {"state_dtype": "bf16"},
        {"head_dim": 128},
        {"scale_format": "fp32_per_token"},
    ],
)
def test_a_low_ratio_store_refuses_other_caches(changed: dict) -> None:
    with pytest.raises(ProfilerNotImplemented):
        compress.profile_kv_compress_store_sglang_decode(**_store_args(**changed))


def test_a_decode_store_refuses_more_rows_than_its_ring() -> None:
    rows = {"row_positions": tuple(range(16)), "row_request_ids": (0,) * 16}
    with pytest.raises(ValueError, match="ring"):
        compress.profile_kv_compress_store_sglang_decode(**_store_args(**rows))


@pytest.mark.parametrize(
    "changed",
    [
        {"block_size": 64},
        {"cache_dtype": "fp8_e4m3"},
        {"index_dim": 256},
        {"cache_format": "page_planar"},
    ],
)
def test_the_fp4_index_store_refuses_other_caches(changed: dict) -> None:
    args = {
        "num_tokens": 8,
        "index_dim": 128,
        "block_size": 128,
        "quant_block_size": 32,
        "input_dtype": "bf16",
        "cache_dtype": "mxfp4_e2m1",
        "scale_format": "ue8m0",
        "cache_format": "page_planar_fp4_ue8m0_scale",
    }
    with pytest.raises(ProfilerNotImplemented):
        index_store.profile_dsa_index_cache_append_sglang_norm_rope_fp4_store(**{**args, **changed})


@pytest.mark.parametrize(
    ("backend", "id_rows", "error"),
    [
        ("sglang_triton", 100, ValueError),  # not wider than the table
        ("torch_sglang", 400, ProfilerNotImplemented),
        ("torch", 400, ProfilerNotImplemented),
    ],
)
def test_only_a_shard_lookup_takes_ids_outside_the_table(backend, id_rows, error) -> None:
    with pytest.raises(error):
        gather.validate_args(backend, 8, 1, 64, 100, "device", "bf16", id_rows)
    gather.validate_args("sglang_triton", 8, 1, 64, 100, "device", "bf16", 400)


@pytest.mark.parametrize(
    ("tokens", "requests", "context", "heads"), [(8, 3, 3, 16), (8, 2, 2, 16), (8, 2, 3, 12)]
)
def test_a_verify_hash_refuses_shapes_the_engine_does_not_launch(
    tokens: int, requests: int, context: int, heads: int
) -> None:
    with pytest.raises((ValueError, ProfilerNotImplemented)):
        ngram.profile_ple_ngram_ids_sglang_triton_verify(tokens, requests, context, heads)
