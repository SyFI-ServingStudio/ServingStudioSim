"""SGLang's dense-matrix indexer selection -- ``dense_indexer_select_{decode,prefill}``.

The timed call is the engine's own backend method, as
``DeepseekV4AttnBackend._low_ratio_index_topk`` calls it:

- ``all_keys``: ``FullTopKIndexer.topk_{decode,prefill}``;
- ``publish_blocks``: ``DenseBlocksBackend.publish_{decode,prefill}``;
- ``within_blocks``: ``DenseBlocksBackend.consume_{decode,prefill}`` on blocks a publishing
  call wrote.

Decode scores every row in one Triton launch. Prefill goes request by request: it
dequantizes the request's keys, then scores as many rows at a time as fit 1 GiB of BF16
products, in torch.

Both classes are built with DeepGEMM and DeepSelect off, which is how the engine's
factories (``srt/layers/attention/dsv4/v41_indexer/__init__.py``) build them on compute
capability 12.x. On SM90 the scoring takes a paged kernel whatever the flags say, so the
runner refuses that device.

The operands are the engine's: a ``DeepSeekV4IndexerPool`` written with its own FP4
store, and a ``DeepseekV41Indexer``. Its two projections are replaced by modules that
return prepared tensors, because those GEMMs are separate kinds; everything after them
(the rotary gather, RoPE with FP4 rounding, the head-weight scale) stays in the call.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

from profiling.db.args import DType
from profiling.profilers.copies import COUNT_COPIES
from profiling.profilers.energy import Energy
from profiling.profilers.timer import Timer
from profiling.runners.attention import dense_indexer_select_reference as reference
from profiling.runners.exceptions import KernelLaunchFailed, OOMError, ProfilerNotImplemented
from profiling.runners.metrics import ComputeMetrics

SELECTIONS = ("all_keys", "publish_blocks", "within_blocks")
# The paged allocator's page: the engine asserts page_size == 256 (deepseek_v4_backend.py).
_TOKEN_PAGE = 256
# One packed key: 64 bytes of e2m1 pairs and four ue8m0 scales.
_KEY_BYTES = 68
_HEAD_DIM = 128
_ROPE_DIM = 64
_CHECKED_ROWS = 3


@dataclass(frozen=True)
class IndexShape:
    """The part of a spec that decode and prefill share."""

    requests: int
    rows_per_request: int
    context_len: int
    context_capacity: int
    num_heads: int
    compress_ratio: int
    top_k: int
    candidate_blocks: int
    block_size: int
    selection: str

    @property
    def rows(self) -> int:
        return self.requests * self.rows_per_request

    @property
    def num_keys(self) -> int:
        return self.context_len // self.compress_ratio

    def visible_keys(self, row: int) -> int:
        """Keys query row ``row`` sees; rows of a request are its last tokens."""
        position = self.context_len - self.rows_per_request + row % self.rows_per_request
        return (position + 1) // self.compress_ratio


def validate(shape: IndexShape, head_dim: int, dtype: DType | str) -> None:
    if DType.from_value(dtype) is not DType.MXFP4_E2M1:
        raise ValueError(f"the index keys are stored as mxfp4_e2m1, got {dtype!r}")
    if head_dim != _HEAD_DIM:
        raise ValueError(f"the packed index key holds {_HEAD_DIM} elements, got {head_dim}")
    if shape.selection not in SELECTIONS:
        raise ValueError(f"selection must be one of {SELECTIONS}, got {shape.selection!r}")
    sizes = {name: value for name, value in vars(shape).items() if name != "selection"}
    if min(sizes.values()) < 1:
        raise ValueError(f"every size must be positive, got {sizes}")
    if shape.compress_ratio not in (1, 2):
        raise ValueError(f"the engine compresses 1 or 2 tokens per key, got {shape.compress_ratio}")
    if shape.rows_per_request > shape.context_len:
        raise ValueError(
            f"{shape.rows_per_request} query rows do not fit a context of {shape.context_len}"
        )
    if shape.context_len > shape.context_capacity:
        raise ValueError(
            f"context_len {shape.context_len} exceeds the capacity {shape.context_capacity}"
        )


@dataclass(frozen=True)
class _Engine:
    torch: Any
    full_topk: Any
    dense_blocks: Any
    indexer: Any
    pool: Any
    page_size: int
    fake_quant: Any
    rope_tail: Any


def _load_engine() -> _Engine:
    try:
        import torch
        from sglang.kernels.ops.quantization.fp4_fake_quant import fake_quant_fp4
        from sglang.srt.layers.attention.dsv4.dsv41_sparse import DeepseekV41Indexer, rope_tail
        from sglang.srt.layers.attention.dsv4.v41_indexer.dense_blocks import DenseBlocksBackend
        from sglang.srt.layers.attention.dsv4.v41_indexer.full_topk import FullTopKIndexer
        from sglang.srt.mem_cache.deepseek_v4_memory_pool import (
            DSV41_INDEX_PAGE_SIZE,
            DeepSeekV4IndexerPool,
        )
    except ImportError as exc:
        raise ProfilerNotImplemented("the dense indexer needs SGLang (sglang_env)") from exc
    return _Engine(
        torch=torch,
        full_topk=FullTopKIndexer,
        dense_blocks=DenseBlocksBackend,
        indexer=DeepseekV41Indexer,
        pool=DeepSeekV4IndexerPool,
        page_size=DSV41_INDEX_PAGE_SIZE,
        fake_quant=fake_quant_fp4,
        rope_tail=rope_tail,
    )


@dataclass(frozen=True)
class _LayerPool:
    """The two reads the selection makes of the engine's token pool, for one layer."""

    keys: Any

    def get_index_k_with_scale_buffer(self, layer_id: int) -> Any:
        return self.keys.get_index_k_with_scale_buffer(layer_id)

    def get_low_ratio_index_k_dequant(self, layer_id: int, slots: Any) -> Any:
        return self.keys.get_index_k_dequant(layer_id, slots)


class _Operands:
    """One layer's selection operands, laid out as the engine's allocator lays them out."""

    def __init__(self, engine: _Engine, shape: IndexShape, device: str) -> None:
        torch = engine.torch
        self.engine, self.shape, self.device = engine, shape, device
        generator = torch.Generator(device=device).manual_seed(0)
        ratio = shape.compress_ratio

        # Token pages of all requests in random order; page 0 is the allocator's padding.
        token_pages = -(-shape.context_len // _TOKEN_PAGE)
        pages = torch.randperm(shape.requests * token_pages, device=device, generator=generator)
        pages = (pages + 1).view(shape.requests, token_pages, 1)
        tokens = pages * _TOKEN_PAGE + torch.arange(_TOKEN_PAGE, device=device)
        self.table = torch.zeros(
            shape.requests, shape.context_capacity, dtype=torch.int32, device=device
        )
        self.table[:, : shape.context_len] = tokens.flatten(1)[:, : shape.context_len]

        # The size and flags of `_init_compressed_pools` for a low-ratio pool.
        size = (shape.requests * token_pages + 1) * _TOKEN_PAGE // ratio
        keys = engine.pool(
            size,
            engine.page_size,
            torch.bfloat16,
            _HEAD_DIM,
            1,
            device,
            False,
            use_fp4_indexer=True,
        )
        keys.index_k_rne = True
        for request in range(shape.requests):
            slots = self.slots(request, shape.num_keys)
            for part in slots.split(1 << 18):
                key = torch.randn(
                    part.numel(),
                    _HEAD_DIM,
                    dtype=torch.bfloat16,
                    device=device,
                    generator=generator,
                )
                keys.set_index_fp4(0, part, key)
        self.pool = _LayerPool(keys)

        self.queries = torch.randn(
            shape.rows,
            shape.num_heads * _HEAD_DIM,
            dtype=torch.bfloat16,
            device=device,
            generator=generator,
        )
        self.head_weights = torch.rand(
            shape.rows, shape.num_heads, device=device, generator=generator
        ).to(torch.bfloat16)
        self.positions = torch.arange(
            shape.context_len - shape.rows_per_request, shape.context_len, device=device
        ).repeat(shape.requests)
        self.requests = torch.arange(shape.requests, device=device).repeat_interleave(
            shape.rows_per_request
        )
        rates = 10000.0 ** (-torch.arange(0, _ROPE_DIM, 2, device=device) / _ROPE_DIM)
        angles = torch.arange(shape.context_len, device=device)[:, None] * rates
        self.rotary = torch.polar(torch.ones_like(angles), angles)
        # Read only by the projections, which are not part of the call.
        self.unprojected = torch.zeros(shape.rows, 1, dtype=torch.bfloat16, device=device)
        self.indexer = self._indexer()

    def slots(self, request: int, count: int) -> Any:
        """Pool slots of a request's first ``count`` compressed keys."""
        ratio = self.shape.compress_ratio
        return (self.table[request, : count * ratio : ratio] // ratio).long()

    def _indexer(self) -> Any:
        torch, shape = self.engine.torch, self.shape

        class Projected(torch.nn.Module):
            def __init__(self, output: Any) -> None:
                super().__init__()
                self.output = output

            def forward(self, _: Any) -> tuple[Any, None]:
                return self.output, None

        config = SimpleNamespace(
            index_n_heads=shape.num_heads,
            index_head_dim=_HEAD_DIM,
            qk_rope_head_dim=_ROPE_DIM,
            index_topk=shape.top_k,
            kv_source_layer_ids=(),
            candidate_source_layer_id=-1,
            candidate_topk_blocks=shape.candidate_blocks,
            candidate_block_size=shape.block_size,
            q_lora_rank=1,
            hidden_size=1,
        )
        indexer = self.engine.indexer(
            config, layer_id=0, head_dim=512, quant_config=None, prefix=""
        )
        indexer.wq_b = Projected(self.queries)
        indexer.weights_proj = Projected(self.head_weights)
        # No small-batch GEMV in place of the projection module.
        indexer.weights_proj_small_max_m = -1
        return indexer

    def full_topk(self) -> Any:
        backend = self.engine.full_topk(
            token_to_kv_pool=self.pool,
            req_to_token=self.table,
            use_deep_gemm_prefill=False,
            use_deep_gemm_decode=False,
        )
        backend.use_deep_select_decode = False
        return backend

    def candidates(self) -> Any:
        return self.engine.dense_blocks(
            token_to_kv_pool=self.pool,
            req_to_token=self.table,
            candidate_topk_blocks=self.shape.candidate_blocks,
            candidate_block_size=self.shape.block_size,
            use_deep_gemm_prefill=False,
        )

    def row_scores(self, row: int) -> Any:
        """Reference scores of one row over its visible keys."""
        torch, shape = self.engine.torch, self.shape
        slots = self.slots(row // shape.rows_per_request, shape.visible_keys(row))
        keys = reference.index_keys(
            torch,
            self.pool.get_index_k_with_scale_buffer(0),
            slots,
            self.engine.page_size,
        )
        query = self.queries[row].view(shape.num_heads, 1, _HEAD_DIM)
        rotary = self.rotary[self.positions[row]].expand(shape.num_heads, -1)
        query = self.engine.fake_quant(self.engine.rope_tail(query, rotary, _ROPE_DIM))
        return reference.row_scores(
            torch,
            query.squeeze(1),
            self.head_weights[row] * self.indexer.head_weight_scale,
            keys,
        )

    def checked_rows(self) -> list[int]:
        last = self.shape.rows - 1
        return sorted({last * i // max(1, _CHECKED_ROWS - 1) for i in range(_CHECKED_ROWS)})

    def check(self, selected_slots: Any, blocks: Any | None) -> None:
        """Every sampled row holds its best keys, written as the slots they live in."""
        torch, shape = self.engine.torch, self.shape
        for row in self.checked_rows():
            scores = self.row_scores(row)
            row_blocks = None if blocks is None else blocks[row]
            if row_blocks is not None and scores.numel():
                reference.check_blocks(
                    torch, scores, row_blocks, shape.candidate_blocks, shape.block_size
                )
            slots = self.slots(row // shape.rows_per_request, scores.numel())
            written = selected_slots[row][selected_slots[row] >= 0].long()
            if not bool(torch.isin(written, slots).all()):
                raise KernelLaunchFailed(f"row {row} selected a slot its request does not own")
            keys = written
            if written.numel():
                order = slots.argsort()
                keys = order[torch.searchsorted(slots[order], written)]
            reference.check_selection(
                torch,
                scores,
                keys,
                shape.top_k,
                shape.block_size,
                row_blocks if shape.selection == "within_blocks" else None,
            )


def _decode_call(operands: _Operands) -> tuple[Callable[[], Any], Any, Any | None]:
    """``(call, slots it writes, blocks its rows chose or read)``."""
    from sglang.srt.layers.attention.dsv4.v41_indexer import DecodeInputs

    torch, shape = operands.engine.torch, operands.shape
    slots = torch.empty(shape.rows, shape.top_k, dtype=torch.int32, device=operands.device)
    # `decode_scores` takes the smaller of this and the request table's width; the engine's
    # is its page table (whole 256-token pages), which is never the smaller one.
    table_tokens = -(-shape.context_capacity // _TOKEN_PAGE) * _TOKEN_PAGE
    inputs = DecodeInputs(
        indexer=operands.indexer,
        layer_id=0,
        compress_ratio=shape.compress_ratio,
        freqs_cis=operands.rotary,
        x=operands.unprojected,
        q_lora=operands.unprojected,
        positions=operands.positions,
        req_rows=operands.requests,
        paged_metadata=SimpleNamespace(max_compressed_seq_len=table_tokens // shape.compress_ratio),
        is_verify=shape.rows_per_request > 1,
        out_page_indices=slots,
    )
    if shape.selection == "all_keys":
        full = operands.full_topk()
        return lambda: full.topk_decode(inputs), slots, None
    candidates = operands.candidates()
    published = candidates.publish_decode(inputs)
    if shape.selection == "publish_blocks":
        return lambda: candidates.publish_decode(inputs), slots, published.blocks
    return lambda: candidates.consume_decode(inputs, published), slots, published.blocks


def _prefill_call(operands: _Operands) -> tuple[Callable[[], Any], Any, Any | None]:
    """``(call, slots it writes, blocks its rows chose or read)``."""
    from sglang.srt.layers.attention.dsv4.v41_indexer import PrefillInputs

    torch, shape = operands.engine.torch, operands.shape
    slots, positions_in_request = torch.empty(
        2, shape.rows, shape.top_k, dtype=torch.int32, device=operands.device
    )
    inputs = PrefillInputs(
        indexer=operands.indexer,
        layer_id=0,
        compress_ratio=shape.compress_ratio,
        freqs_cis=operands.rotary,
        x=operands.unprojected,
        q_lora=operands.unprojected,
        positions=operands.positions,
        req_rows=operands.requests,
        req_pool_indices=torch.zeros(1, dtype=torch.int64, device=operands.device),
        # The engine gathers this once per batch, with the forward's metadata.
        k_slots=operands.slots(0, shape.num_keys),
        index_plans=None,
        # Read only by the sparse-table backend.
        kv_page_table=operands.table,
        seq_lens_cpu=[shape.context_len],
        rows_per_request=[shape.rows],
        rows_per_request_device=None,
        out_raw_indices=positions_in_request,
        out_page_indices=slots,
    )
    if shape.selection == "all_keys":
        full = operands.full_topk()
        return lambda: full.topk_prefill(inputs), slots, None
    candidates = operands.candidates()
    published = candidates.publish_prefill(inputs)
    if shape.selection == "publish_blocks":
        return lambda: candidates.publish_prefill(inputs), slots, published.blocks
    return lambda: candidates.consume_prefill(inputs, published), slots, published.blocks


def _measure(call: Callable[[], Any], shape: IndexShape, score_columns: int) -> ComputeMetrics:
    # The fills torch.topk makes of its buffers are part of the call.
    time_ms = Timer.cupti(call, warmup=3, copies=COUNT_COPIES)
    energy_j = Energy.perf(call, per_iter_time_ms=time_ms)
    seconds = time_ms / 1000.0
    keys_seen = sum(shape.visible_keys(row) for row in range(shape.rows_per_request))
    flops = 2 * shape.num_heads * _HEAD_DIM * shape.requests * keys_seen
    moved = _KEY_BYTES * shape.requests * shape.num_keys + 4 * shape.rows * score_columns
    return ComputeMetrics(
        time_ms=float(time_ms),
        tflops=flops / seconds / 1e12,
        memory_bandwidth_gbps=moved / seconds / 1e9,
        energy_j=float(energy_j),
    )


def _translated(run: Callable[[], ComputeMetrics]) -> ComputeMetrics:
    try:
        return run()
    except (ProfilerNotImplemented, KernelLaunchFailed):
        raise
    except Exception as exc:
        if exc.__class__.__name__ == "OutOfMemoryError":
            raise OOMError("the dense indexer ran out of memory") from exc
        raise KernelLaunchFailed(f"the dense indexer failed: {exc}") from exc


def _profile(
    shape: IndexShape,
    make_call: Callable[[_Operands], tuple[Callable[[], Any], Any, Any | None]],
    score_columns: int,
) -> ComputeMetrics:
    engine = _load_engine()
    if engine.torch.cuda.get_device_capability()[0] == 9:
        raise ProfilerNotImplemented("SGLang scores with its paged kernel on SM90")

    def run() -> ComputeMetrics:
        with engine.torch.inference_mode():
            operands = _Operands(engine, shape, "cuda")
            call, slots, blocks = make_call(operands)
            call()
            operands.check(slots, blocks)
            return _measure(call, shape, score_columns)

    return _translated(run)


def profile_dense_indexer_select_decode_sglang_torch_topk(
    batch_size: int,
    next_n: int,
    context_len: int,
    context_capacity: int,
    num_heads: int,
    head_dim: int,
    compress_ratio: int,
    top_k: int,
    candidate_blocks: int,
    block_size: int,
    selection: str,
    dtype: DType | str,
) -> ComputeMetrics:
    shape = IndexShape(
        requests=batch_size,
        rows_per_request=next_n,
        context_len=context_len,
        context_capacity=context_capacity,
        num_heads=num_heads,
        compress_ratio=compress_ratio,
        top_k=top_k,
        candidate_blocks=candidate_blocks,
        block_size=block_size,
        selection=selection,
    )
    validate(shape, head_dim, dtype)
    return _profile(shape, _decode_call, context_capacity // compress_ratio)


def profile_dense_indexer_select_prefill_sglang_torch_topk(
    num_queries: int,
    context_len: int,
    num_heads: int,
    head_dim: int,
    compress_ratio: int,
    top_k: int,
    candidate_blocks: int,
    block_size: int,
    selection: str,
    dtype: DType | str,
) -> ComputeMetrics:
    shape = IndexShape(
        requests=1,
        rows_per_request=num_queries,
        context_len=context_len,
        context_capacity=context_len,
        num_heads=num_heads,
        compress_ratio=compress_ratio,
        top_k=top_k,
        candidate_blocks=candidate_blocks,
        block_size=block_size,
        selection=selection,
    )
    validate(shape, head_dim, dtype)
    if shape.num_keys == 0:
        raise ValueError("the engine skips a request with no compressed key to select")
    return _profile(shape, _prefill_call, shape.num_keys)
