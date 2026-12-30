"""The valid key range of each query of a prefill indexer launch (``single_causal_tail``)."""

from __future__ import annotations


def check_causal_tail(num_queries: int, num_keys: int, queries_per_key: int | None) -> int:
    """Validate the span and return queries per key (1 when absent).

    A pooled indexer (GLM-5.3-Flash's ``index_kpool``) completes one key every
    ``queries_per_key`` positions, so a launch may hold more queries than keys.
    """
    per_key = 1 if queries_per_key is None else int(queries_per_key)
    if num_queries <= 0 or num_keys <= 0:
        raise ValueError(f"num_queries and num_keys must be > 0, got {num_queries} and {num_keys}")
    if per_key <= 0:
        raise ValueError(f"queries_per_key must be > 0, got {queries_per_key}")
    if num_queries > num_keys * per_key + per_key - 1:
        raise ValueError(
            "num_queries must be <= num_keys (times queries_per_key), got "
            f"{num_queries} and {num_keys} at queries_per_key={per_key}"
        )
    return per_key


def causal_ends(num_queries: int, num_keys: int, queries_per_key: int = 1) -> list[int]:
    """Keys each query sees: the last one sees all ``num_keys``, and every
    ``queries_per_key`` queries before it see one fewer (never below 0)."""
    return [
        max(0, num_keys - (num_queries - 1 - row + queries_per_key - 1) // queries_per_key)
        for row in range(num_queries)
    ]


def reject_queries_per_key(backend: str, queries_per_key: int | None) -> None:
    """Refuse a pooled span on a backend measured with one key per query."""
    if queries_per_key not in (None, 1):
        raise ValueError(f"{backend} requires queries_per_key=1, got {queries_per_key}")
