"""DSA (sparse MLA) attention: indexer, top-k, index expansion and the sparse attention.

The indexer's pool cache and tail ring and the MLA cache are request state in the IR; the first
adapter that reads one builds it. Page tables are not in the IR: they are computed here per batch.
Indexer writes and scoring share a pool cache and page table (:class:`_IndexPages`); its pools hold
random keys until written.
"""

from __future__ import annotations

import dataclasses
import functools
import inspect
import math

from profiling.db.args import DType
from profiling.program_exec.adapters.base import (
    BF16,
    FP8,
    FP32,
    Adapter,
    Launch,
    Value,
    check_shapes,
    only_launch,
    output_address,
    output_buffer,
    register,
    workspace_buffer,
)
from profiling.program_exec.ir import ProgramError

DECODE_ONLY = "decode rows only"
PREFILL_ONLY = "prefill rows only"


class _IndexPages:
    """Pool cache pages of each request: as many as the longest one needs, every other page used."""

    def __init__(self, torch, batch, pool_size, pools_per_page):
        rows = batch.requests_and_positions()
        requests = len(batch.decode_contexts) + len(batch.prefill_chunks)
        longest = max(position for _, position in rows) + 1
        pages = math.ceil(math.ceil(longest / pool_size) / pools_per_page)
        self.count = max(256, 2 * requests * pages + 1)
        self.table = (
            2 * torch.arange(requests * pages, dtype=torch.int32, device="cuda") + 1
        ).reshape(requests, pages)
        self.pools_per_page = pools_per_page
        where = torch.tensor(rows, device="cuda")
        request, self.position = where[:, 0], where[:, 1]
        pool = self.position // pool_size
        slot = self.table[request, pool // pools_per_page].long() * pools_per_page
        ends_pool = self.position % pool_size == pool_size - 1
        #: Where to write the pool that ends at this row; -1 when no pool ends here.
        self.slot = torch.where(ends_pool, slot + pool % pools_per_page, -1)
        #: Each row's place in the tail ring, which is exactly one pool long.
        self.tail_slot = (request * pool_size + self.position % pool_size).to(torch.int32)

    def pool_cache(self, torch, dim):
        from profiling.runners.attention import dsa_paged_mqa_logits_decode as runner
        from profiling.runners.attention.dsa_mqa_logits_prefill import ue8m0_x4

        page = {"block_size": self.pools_per_page, "head_dim": dim}
        shape = (self.count, self.pools_per_page, dim + 4)
        cache = torch.empty(shape, dtype=torch.uint8, device="cuda")
        keys, scales = runner._page_views(torch, cache, **page)
        generator = torch.Generator(device="cuda").manual_seed(0)
        runner._fill_random_pages(torch, keys, scales, generator=generator)
        # The SM100 kernel wants 4 identical UE8M0 bytes.
        scales.view(torch.int32).copy_(ue8m0_x4(torch, scales))
        return Value(
            cache.view(torch.float8_e4m3fn),
            aux={"page_table": self.table},
            partial="only the pages the batch uses, random keys",
            checked=keys,
        )


def _check_pool_cache(operands, batch, dim):
    """[requests, most pools, key ‖ 4 scale bytes]; the deployment sets dim 1, not checked here."""
    requests = len(batch.decode_contexts) + len(batch.prefill_chunks)
    cache = operands["pool_cache"]
    if (cache.shape[0], cache.shape[2], cache.dtype) != (requests, dim + 4, FP8):
        raise ProgramError(f"pool_cache is {cache.shape} {cache.dtype}")


def _tail_shape(batch, pool_size, dim):
    return (len(batch.decode_contexts) + len(batch.prefill_chunks), 2, pool_size, dim)


def _tail_cache(torch, batch, pool_size, dim):
    shape = _tail_shape(batch, pool_size, dim)
    generator = torch.Generator(device="cuda").manual_seed(0)
    return Value(torch.randn(shape, generator=generator, device="cuda", dtype=torch.bfloat16))


def _position_bias(torch, pool_size, dim):
    return Value(torch.zeros((pool_size, dim), dtype=torch.float32, device="cuda"))


def _split_heads(tensor, heads):
    """[rows, heads·width] → [rows, heads, width]."""
    return tensor.reshape(tensor.shape[0], heads, -1)


def _launch_args(call, kind):
    """Args of one slot of a composite op, which must launch only once."""
    (slot,) = (slot for slot in call.slots if slot.kind == kind)
    if len(slot.launches) != 1 or slot.repeat != 1:
        raise ProgramError(f"{kind} has {len(slot.launches)} launches, the adapter supports one")
    return slot.launches[0]


# ───── Projections and quantization ─────


@register
class QKvRmsNorm(Adapter):
    kind, backend = "q_kv_rms_norm", "vllm_triton"
    supplies = ("values of the q and kv RMSNorm weights (all 1)",)
    notes = ("the kernel writes q and kv as two tensors; the IR records two parts of one",)

    def shapes(self, args):
        shape = (args["num_tokens"], args["q_dim"] + args["kv_dim"])
        return {
            "input": (shape, args["dtype"]),
            "q_norm": ((args["q_dim"],), args["dtype"]),
            "kv_norm": ((args["kv_dim"],), args["dtype"]),
            "output": (shape, args["dtype"]),
        }

    def prepare(self, torch, args):
        from vllm.models.common.ops import fused_q_kv_rmsnorm

        from profiling.runners.attention.q_kv_rms_norm_vllm_triton import _validate_args

        _validate_args(**args)
        widths = [args["q_dim"], args["kv_dim"]]
        q_norm, kv_norm = (torch.ones(n, dtype=torch.bfloat16, device="cuda") for n in widths)

        def run(inputs, segment):
            parts = inputs["input"].tensor.split(widths, dim=-1)
            weights = [inputs[name].tensor for name in ("q_norm", "kv_norm")]
            outputs = segment("", lambda: fused_q_kv_rmsnorm(*parts, *weights, args["rms_eps"]))
            return {"output": Value(outputs[0], pieces=tuple(outputs))}

        return Launch(run, owned={"q_norm": Value(q_norm), "kv_norm": Value(kv_norm)})


class _MlaBmm(Adapter):
    """Per-head projection: one torch.bmm."""

    kind = "batched_gemm"

    def shapes(self, args):
        heads, rows, n, k = (args[name] for name in ("num_batches", "m", "n", "k"))
        return {
            "input": ((rows, heads * k), args["dtype"]),
            "weight": ((heads, n, k), args["dtype"]),
            "output": ((rows, heads * n), args["dtype"]),
        }

    def operands(self, torch, **shape):
        raise NotImplementedError

    def prepare(self, torch, args):
        own = self.operands(
            torch,
            num_batches=args["num_batches"],
            m=args["m"],
            torch_dtype=DType.from_value(args["dtype"]).torch(),
            device="cuda",
        )
        own.packed_weight.mul_(args["k"] ** -0.5)
        heads, rows, n = args["num_batches"], args["m"], args["n"]

        def run(inputs, segment):
            lhs = _split_heads(inputs["input"].tensor, heads).transpose(0, 1)
            output = torch.empty((rows, heads, n), dtype=own.out.dtype, device="cuda")
            output = output_buffer("output", output)
            segment("", lambda: torch.bmm(lhs, inputs["weight"].tensor, out=output.transpose(0, 1)))
            return {"output": Value(output.reshape(rows, heads * n))}

        weight = Value(own.rhs, ir_shape=self.shapes(args)["weight"][0])
        return Launch(run, owned={"weight": weight})


@register
class QAbsorb(_MlaBmm):
    backend = "torch_mla_q_absorb_no_rope"
    notes = (
        "writes [rows, heads, latent] directly, as vLLM 5629b2614 does (forward_mqa in "
        "mla_attention.py); the registered runner writes [heads, rows, latent], so the isolated "
        "and serial output layouts differ",
    )

    def operands(self, torch, **shape):
        from profiling.runners.gemm import batched_gemm as runner

        layout = runner._NO_ROPE_UNPADDED_LAYOUT
        return runner._build_layout_q_absorb_operands(torch, layout, **shape)


@register
class VUp(_MlaBmm):
    backend = "torch_mla_v_up_unpadded"

    def operands(self, torch, **shape):
        from profiling.runners.gemm import batched_gemm as runner

        layout = runner._NO_ROPE_UNPADDED_LAYOUT
        return runner._build_layout_v_up_operands(torch, layout, **shape)


@register
class StaticFp8Quant(Adapter):
    kind, backend = "static_fp8_quant", "vllm_cuda"
    supplies = ("the quantization scale (a constant)",)

    def shapes(self, args):
        if args["gated"]:
            raise ProgramError("vllm_cuda has no gated version")
        shape = (args["num_tokens"], args["hidden_dim"])
        return {"input": (shape, args["dtype"]), "output": (shape, FP8)}

    def prepare(self, torch, args):
        from vllm import _custom_ops as vops

        from profiling.runners.elementwise.static_fp8_quant_vllm_cuda import _FP8_SCALE

        scale = torch.tensor([_FP8_SCALE], dtype=torch.float32, device="cuda")

        def run(inputs, segment):
            source = inputs["input"].tensor
            out = output_address("output", source.shape, torch.float8_e4m3fn)
            output, _ = segment("", lambda: vops.scaled_fp8_quant(source, scale, output=out))
            return {"output": Value(output)}

        return Launch(run)


# ───── Indexer: query, key, head weights ─────


@register
class HadamardFp8Quant(Adapter):
    kind, backend = "hadamard_fp8_quant", "vllm_triton"

    def check(self, args, operands):
        rows, dim = args["num_rows"], args["head_dim"]
        sizes = {"input": (rows * dim, BF16), "output": (rows * dim, FP8), "scale": (rows, FP32)}
        actual = {name: (tensor.elements, tensor.dtype) for name, tensor in operands.items()}
        if actual != sizes:
            raise ProgramError(f"the operands are {actual}, needed {sizes}")

    def prepare(self, torch, args):
        import importlib

        from profiling.runners.elementwise import hadamard_fp8_quant_vllm_triton as runner

        runner._validate_args(**args)
        callable_ = importlib.import_module(runner._MODULE).fwht128_quant_fp8

        def run(inputs, segment):
            source = inputs["input"].tensor
            launch = runner._Launch(callable_, source.reshape(-1, args["head_dim"]))
            output, scale = segment("", launch.run)
            return {
                "output": Value(output.reshape(source.shape)),
                "scale": Value(scale.reshape(source.shape[0], -1)),
            }

        return Launch(run)


class _TorchOp(Adapter):
    """A real operation without an L1 kind that replaces a placeholder; no isolated time."""

    registered = False

    def derive_args(self, operands, given):
        return {name: value for name, value in given.items() if name != "op"}


@register
class IndexerKeyNorm(_TorchOp):
    kind, backend = "indexer_key_norm", "vllm_glm5next"
    supplies = ("values of LayerNorm's weight and bias",)

    def derive_args(self, operands, given):
        return {"dim": operands["weight"].elements, "eps": given["eps"]}

    def check(self, args, operands):
        shape = operands["key"].shape
        rows = dict.fromkeys(("key", "output"), (shape, BF16))
        weights = dict.fromkeys(("weight", "bias"), ((args["dim"],), FP32))
        check_shapes({**rows, **weights}, operands)

    def prepare(self, torch, args):
        from vllm.models.glm5next.common.attention import _fused_indexer_k_norm

        dim = args["dim"]
        # Without Parameter, inductor compiles a different reduction kernel from the engine's.
        weight = torch.nn.Parameter(torch.ones(dim, device="cuda"), requires_grad=False)
        bias = torch.nn.Parameter(torch.zeros(dim, device="cuda"), requires_grad=False)

        def run(inputs, segment):
            key, weight, bias = (inputs[name].tensor for name in ("key", "weight", "bias"))
            output = segment("", lambda: _fused_indexer_k_norm(key, weight, bias, dim, args["eps"]))
            return {"output": Value(output)}

        return Launch(run, owned={"weight": Value(weight), "bias": Value(bias)})


@register
class IndexerWeightScale(_TorchOp):
    kind, backend = "indexer_weight_scale", "vllm_glm5next"

    def check(self, args, operands):
        shape = operands["output"].shape
        check_shapes(
            dict.fromkeys(("head_weights", "query_scale", "output"), (shape, FP32)), operands
        )

    def prepare(self, torch, args):
        from vllm.models.glm5next.common.attention import _fused_indexer_weight_scale

        def run(inputs, segment):
            weights, scale = inputs["head_weights"].tensor, inputs["query_scale"].tensor
            output = segment(
                "", lambda: _fused_indexer_weight_scale(weights, scale.unsqueeze(-1), args["scale"])
            )
            return {"output": Value(output)}

        return Launch(run)


# ───── Indexer: pool keys into the cache ─────


@register
class PooledIndexCacheUpdate(Adapter):
    kind, backend = "dsa_pooled_index_cache_update", "vllm_fork_triton"
    supplies = ("slot mapping, token positions; values of position_bias (all 0)",)
    notes = ("reads only the decode rows of key / gate_score",)

    def check_call(self, call, operands, batch):
        args = _launch_args(call, self.kind)
        if args["next_n"] != 1 or args["num_requests"] != batch.decode_rows:
            raise ProgramError("supports only 1 token per request, one request per decode row")
        pool, dim = args["pool_size"], args["index_dim"]
        if args["tail_ring"] != pool:
            raise ProgramError("supports only a tail ring exactly one pool long")
        rows = ((batch.tokens, dim), args["input_dtype"])
        expected = {
            "key": rows,
            "gate_score": rows,
            "position_bias": ((pool, dim), FP32),
            "tail_cache": (_tail_shape(batch, pool, dim), BF16),
        }
        _check_pool_cache(operands, batch, dim)
        check_shapes(expected, {name: operands[name] for name in operands if name != "pool_cache"})

    def prepare_call(self, torch, call, batch):
        from vllm.models.glm5next.nvidia.ops.kpool_compress import (
            kpool_decode_update_and_maybe_write_cache_batched as op,
        )

        from profiling.runners.attention import dsa_pooled_index_cache_update as runner

        args = _launch_args(call, self.kind)
        shape = runner.validate_args(**args)
        pool, dim, rows = shape.pool_size, shape.index_dim, batch.decode_rows
        pages = _IndexPages(torch, batch, pool, shape.block_size)
        slot = pages.slot[:rows, None].to(torch.int32)
        tail_slot = pages.tail_slot[:rows, None].contiguous()
        positions = pages.position[:rows, None].to(torch.int32)

        def run(inputs, segment):
            key, score = (inputs[name].tensor[:rows].unsqueeze(1) for name in ("key", "gate_score"))
            bound = runner._Operands(
                kv_cache=inputs["pool_cache"].tensor.view(torch.uint8),
                tail=inputs["tail_cache"].tensor,
                tail_initial=None,
                tail_slot_mapping=tail_slot,
                key=key,
                slot_score=score,
                ape=inputs["position_bias"].tensor,
                slot_mapping=slot,
                positions=positions,
            )
            segment("", lambda: runner._launch(op, bound, shape))
            return {name: inputs[name] for name in ("tail_cache", "pool_cache")}

        owned = {
            "pool_cache": pages.pool_cache(torch, dim),
            "tail_cache": _tail_cache(torch, batch, pool, dim),
            "position_bias": _position_bias(torch, pool, dim),
        }
        return Launch(run, owned=owned)


@register
class PrefillPoolGather(_TorchOp):
    """For each prefill token, gather the pool of keys and gate scores that ends at it."""

    kind, backend = "prefill_pool_gather", "torch_index"
    supplies = ("the gather indices",)

    def check_call(self, call, operands, batch):
        pool = only_launch(call)["tokens_per_pool"]
        shape = operands["key"].shape
        pools = ((batch.prefill_rows, pool, shape[1]), BF16)
        rows = (shape, BF16)
        expected = dict(key=rows, gate_score=rows, key_pools=pools, gate_score_pools=pools)
        check_shapes(expected, operands)

    def prepare_call(self, torch, call, batch):
        pool = only_launch(call)["tokens_per_pool"]
        rows = torch.arange(batch.prefill_rows, device="cuda")
        first = (rows - (pool - 1)).clamp_min(0)
        index = first[:, None] + torch.arange(pool, device="cuda")[None, :]

        def run(inputs, segment):
            key, score = (
                inputs[name].tensor[batch.decode_rows :] for name in ("key", "gate_score")
            )
            pools = segment("", lambda: (key[index], score[index]))
            return {"key_pools": Value(pools[0]), "gate_score_pools": Value(pools[1])}

        return Launch(run)


@register
class KpoolPrefillWrite(_TorchOp):
    kind, backend = "kpool_prefill_write", "vllm_glm5next"
    supplies = ("slot mapping, write mask; values of position_bias (all 0)",)

    def check_call(self, call, operands, batch):
        pool, dim = operands["position_bias"].shape
        if pool != only_launch(call)["tokens_per_pool"]:
            raise ProgramError(f"position_bias has {pool} rows")
        pools = ((batch.prefill_rows, pool, dim), BF16)
        expected = {
            "key_pools": pools,
            "gate_score_pools": pools,
            "position_bias": ((pool, dim), FP32),
        }
        _check_pool_cache(operands, batch, dim)
        check_shapes(expected, {name: operands[name] for name in operands if name != "pool_cache"})

    def derive_args(self, operands, given):
        return {
            **super().derive_args(operands, given),
            "head_dim": operands["position_bias"].shape[1],
        }

    def prepare_call(self, torch, call, batch):
        from vllm.models.glm5next.nvidia.ops.kpool_compress import kpool_compress_and_write_cache

        args = only_launch(call)
        pool, dim = args["tokens_per_pool"], args["head_dim"]
        pages = _IndexPages(torch, batch, pool, args["pools_per_page"])
        slot = pages.slot[batch.decode_rows :].contiguous()
        mask = (slot >= 0) & (torch.arange(batch.prefill_rows, device="cuda") >= pool - 1)

        def run(inputs, segment):
            cache = inputs["pool_cache"].tensor.view(torch.uint8)
            pools = [inputs[name].tensor for name in ("key_pools", "gate_score_pools")]
            bias = inputs["position_bias"].tensor
            segment(
                "",
                lambda: kpool_compress_and_write_cache(
                    cache, *pools, bias, slot, pool_size=pool, head_dim=dim, write_mask=mask
                ),
            )
            return {"pool_cache": inputs["pool_cache"]}

        owned = {
            "pool_cache": pages.pool_cache(torch, dim),
            "position_bias": _position_bias(torch, pool, dim),
        }
        return Launch(run, owned=owned)


@register
class KpoolTailSeed(_TorchOp):
    kind, backend = "kpool_tail_seed", "vllm_glm5next"
    supplies = ("slot mapping",)

    def check_call(self, call, operands, batch):
        pool, rows = only_launch(call)["tokens_per_pool"], operands["key"].shape
        expected = {
            "key": (rows, BF16),
            "gate_score": (rows, BF16),
            "tail_cache": (_tail_shape(batch, pool, rows[1]), BF16),
        }
        check_shapes(expected, operands)

    def derive_args(self, operands, given):
        return {**super().derive_args(operands, given), "head_dim": operands["key"].shape[1]}

    def prepare_call(self, torch, call, batch):
        from vllm.models.glm5next.nvidia.ops.kpool_compress import kpool_seed_tail_cache

        args = only_launch(call)
        pool, dim = args["tokens_per_pool"], args["head_dim"]
        rows = batch.requests_and_positions()[batch.decode_rows :]
        slot = torch.tensor(
            [request * pool + position % pool for request, position in rows],
            dtype=torch.int32,
            device="cuda",
        )

        def run(inputs, segment):
            tail = inputs["tail_cache"].tensor
            key, score = (
                inputs[name].tensor[batch.decode_rows :] for name in ("key", "gate_score")
            )
            segment("", lambda: kpool_seed_tail_cache(tail, key, score, slot, pool, dim))
            return {"tail_cache": inputs["tail_cache"]}

        return Launch(run, owned={"tail_cache": _tail_cache(torch, batch, pool, dim)})


# ───── Indexer: score and top-k ─────


def _pool_columns(call, args):
    """Columns in the scoring output: the pools in the longest context."""
    return args["max_model_len"] // call.math["tokens_per_pool"]


@register
class PagedMqaLogitsDecode(Adapter):
    kind, backend = "dsa_paged_mqa_logits_decode", "deepgemm_fp8"
    supplies = ("page table and schedule metadata",)
    notes = (
        "reads only the decode rows of query / weights",
        "logits have one column per pool, as wide as in the IR and vLLM; max_model_len in the "
        "simulator's args is only a key of the L1 profile",
    )

    def check_call(self, call, operands, batch):
        args = _launch_args(call, self.kind)
        if args["next_n"] != 1 or args["batch_size"] != batch.decode_rows:
            raise ProgramError("supports only 1 token per request, one request per decode row")
        heads, rows = args["num_heads"], batch.tokens
        expected = {
            "query": ((rows, heads * args["head_dim"]), args["q_dtype"]),
            "weights": ((rows, heads), args["weight_dtype"]),
            "logits": ((rows, _pool_columns(call, args)), args["output_dtype"]),
        }
        _check_pool_cache(operands, batch, args["head_dim"])
        check_shapes(expected, {name: operands[name] for name in operands if name != "pool_cache"})

    def prepare_call(self, torch, call, batch):
        from profiling.runners.attention import dsa_paged_mqa_logits_decode as runner

        args = _launch_args(call, self.kind)
        runner._validate_args(**args)
        _, deep_gemm = runner._load_deepgemm_backend()
        entry_point = runner._paged_mqa_logits_entry_point(deep_gemm)
        if "indices" not in inspect.signature(entry_point).parameters:
            raise ProgramError("supports only SM100's varlen MX form")
        shape = {name: args[name] for name in ("num_heads", "head_dim", "block_size", "next_n")}
        sms = runner._check_deepgemm_launch_bounds(torch, **shape)
        requests, limit = args["batch_size"], _pool_columns(call, args)
        lengths = torch.full((requests, 1), args["context_len"], dtype=torch.int32, device="cuda")
        owners = torch.arange(requests, dtype=torch.int32, device="cuda")
        metadata = deep_gemm.get_paged_mqa_logits_metadata(
            lengths, block_size=args["block_size"], num_sms=sms, indices=owners
        )

        def run(inputs, segment):
            query = inputs["query"].tensor[:requests].reshape(requests, 1, args["num_heads"], -1)
            weights = inputs["weights"].tensor[:requests]
            cache = inputs["pool_cache"]
            table = cache.aux["page_table"][:requests]
            scale, weights = segment(
                "mx_inputs",
                lambda: deep_gemm.mqa_logits_mx_inputs(query, None, weights, torch.float32),
            )
            logits = segment(
                "",
                lambda: entry_point(
                    (query, scale),
                    cache.tensor.view(torch.uint8).unsqueeze(2),
                    weights,
                    lengths,
                    table,
                    metadata,
                    limit,
                    logits_dtype=torch.float32,
                    indices=owners,
                ),
            )
            partial = DECODE_ONLY if batch.prefill_rows else None
            return {"logits": Value(logits, ir_shape=(batch.tokens, limit), partial=partial)}

        return Launch(run)


@register
class PersistentTopkDecode(Adapter):
    kind, backend = "dsa_persistent_topk_decode", "vllm_cuda"
    supplies = ("row lengths and a 1 MiB workspace",)

    def check_call(self, call, operands, batch):
        args = _launch_args(call, self.kind)
        if args["next_n"] != 1 or args["batch_size"] != batch.decode_rows:
            raise ProgramError("supports only 1 token per request, one request per decode row")
        expected = {
            "logits": ((batch.tokens, operands["logits"].shape[1]), args["logits_dtype"]),
            "indices": ((batch.tokens, args["top_k"]), FP32),
        }
        check_shapes(expected, operands)

    def prepare_call(self, torch, call, batch):
        from profiling.runners.attention import dsa_persistent_topk_decode as runner

        args = _launch_args(call, self.kind)
        runner.validate_args(**args)
        op = runner._load_native_op(torch)
        names = ("batch_size", "context_len", "next_n", "max_model_len", "top_k")
        shape = {name: args[name] for name in (*names, "logits_row_stride", "context_mode")}
        own = runner.build_native_operands(torch, device="cuda", **shape)
        own = dataclasses.replace(own, logits_backing=None, logits=None)

        def run(inputs, segment):
            bound = dataclasses.replace(
                own,
                logits=inputs["logits"].tensor,
                out=output_buffer("indices", torch.empty_like(own.out)),
                workspace=workspace_buffer("vllm_scratch", own.workspace),
            )
            length = args["context_len"]
            segment(
                "", lambda: runner.native_call(op, bound, top_k=args["top_k"], max_seq_len=length)
            )
            partial = DECODE_ONLY if batch.prefill_rows else None
            shape = (batch.tokens, args["top_k"])
            return {"indices": Value(bound.out, ir_shape=shape, partial=partial)}

        return Launch(run)


@register
class PrefillIndexer(Adapter):
    slots = (("dsa_mqa_logits_prefill", "deepgemm_fp8"), ("dsa_topk_prefill", "vllm_cuda"))
    supplies = ("the pools each row can see",)
    notes = (
        "when a request does not end on a pool boundary, the simulator rounds num_keys to the same "
        "number of (row, pool) pairs, which can be 1 off the real pool count",
    )

    def check_call(self, call, operands, batch):
        logits, topk = (_launch_args(call, kind) for kind, _ in self.slots)
        if len(batch.prefill_chunks) != 1 or logits["num_queries"] != batch.prefill_rows:
            raise ProgramError("supports only one prefill request and one scoring launch")
        rows, heads = batch.tokens, logits["num_heads"]
        expected = {
            "query": ((rows, heads * logits["head_dim"]), logits["q_dtype"]),
            "weights": ((rows, heads), logits["weight_dtype"]),
            "indices": ((rows, topk["top_k"]), FP32),
        }
        check_shapes(expected, {name: operands[name] for name in operands if name != "pool_keys"})

    def prepare_call(self, torch, call, batch):
        from profiling.runners.attention import dsa_mqa_logits_prefill as logits_runner
        from profiling.runners.attention import dsa_topk_prefill as topk_runner

        logits_args, topk_args = (_launch_args(call, kind) for kind, _ in self.slots)
        _, deep_gemm = logits_runner._load_deepgemm_backend()
        _, topk = topk_runner._load_vllm_cuda_backend()
        ((prefix, rows),) = batch.prefill_chunks
        heads, top_k = logits_args["num_heads"], topk_args["top_k"]
        pool = call.math["tokens_per_pool"]
        starts = torch.zeros(rows, dtype=torch.int32, device="cuda")
        ends = (prefix + 1 + torch.arange(rows, device="cuda")) // pool
        ends = ends.to(torch.int32)
        keys = (prefix + rows) // pool
        entry_point = logits_runner._mqa_logits_entry_point(deep_gemm)

        def run(inputs, segment):
            query = _split_heads(inputs["query"].tensor[batch.decode_rows :], heads)
            weights = inputs["weights"].tensor[batch.decode_rows :]
            key, key_scale = inputs["pool_keys"].tensor, inputs["pool_keys"].aux["scale"]
            scale, weights = segment(
                "mx_inputs",
                lambda: deep_gemm.mqa_logits_mx_inputs(query, None, weights, torch.float32),
            )
            logits = segment(
                self.slots[0][0],
                lambda: entry_point(
                    (query, scale),
                    (key, key_scale.view(torch.int32).squeeze(-1)),
                    weights,
                    starts,
                    ends,
                    keys,
                ),
            )
            out = torch.empty((rows, top_k), dtype=torch.int32, device="cuda")
            segment(
                self.slots[1][0],
                lambda: topk(
                    logits,
                    starts,
                    ends,
                    out,
                    logits.shape[0],
                    logits.stride(0),
                    logits.stride(1),
                    top_k,
                ),
            )
            partial = PREFILL_ONLY if batch.decode_rows else None
            return {"indices": Value(out, ir_shape=(batch.tokens, top_k), partial=partial)}

        return Launch(run)


def _rows_of(batch, group):
    """Rows one launch computes: decode first, then prefill."""
    return slice(0, batch.decode_rows) if group == "decode" else slice(batch.decode_rows, None)


def _partial(batch, group):
    """The output is partial when the batch also has rows of the other group."""
    if group == "decode":
        return DECODE_ONLY if batch.prefill_rows else None
    return PREFILL_ONLY if batch.decode_rows else None


def _positions(torch, batch, group):
    positions = [position for _, position in batch.requests_and_positions()][_rows_of(batch, group)]
    return torch.tensor(positions, dtype=torch.int32, device="cuda")


@register
class PoolKeyGather(_TorchOp):
    """Gather the prefill request's pool keys and scales from pages into two contiguous buffers."""

    kind, backend = "pool_key_gather", "vllm_cuda"
    supplies = ("page table",)

    def check_call(self, call, operands, batch):
        only_launch(call)
        if len(batch.prefill_chunks) != 1:
            raise ProgramError("supports only one prefill request")
        cache, keys = operands["pool_cache"], operands["pool_keys"]
        if (cache.shape, cache.dtype) != (keys.shape, keys.dtype):
            raise ProgramError(f"pool_keys is {keys.shape} {keys.dtype}")

    def derive_args(self, operands, given):
        shape = operands["pool_cache"].shape
        given = super().derive_args(operands, given)
        return {**given, "head_dim": shape[2] - 4, "cache_shape": shape}

    def prepare_call(self, torch, call, batch):
        from vllm import _custom_ops as ops

        args = only_launch(call)
        ((prefix, rows),) = batch.prefill_chunks
        count = (prefix + rows) // args["tokens_per_pool"]
        cumulative = torch.tensor([0, count], dtype=torch.int32, device="cuda")
        key = torch.empty((count, args["head_dim"]), dtype=torch.float8_e4m3fn, device="cuda")
        scale = torch.empty((count, 4), dtype=torch.uint8, device="cuda")
        shape = tuple(args["cache_shape"])

        def run(inputs, segment):
            cache = inputs["pool_cache"]
            table = cache.aux["page_table"][batch.decode_rows :]
            segment(
                "",
                lambda: ops.cp_gather_indexer_k_quant_cache(
                    cache.tensor.view(torch.uint8), key, scale, table, cumulative
                ),
            )
            value = Value(
                key,
                {"scale": scale},
                ir_shape=shape,
                partial="only the prefill request's existing pools, contiguous",
            )
            return {"pool_keys": value}

        return Launch(run)


@register
class PoolIdsToInt64(_TorchOp):
    kind, backend = "pool_ids_to_int64", "torch"

    def check(self, args, operands):
        # The IR holds an int64 as two fp32 columns.
        rows, width = operands["input"].shape
        check_shapes(
            {"input": ((rows, width), FP32), "output": ((rows, 2 * width), FP32)}, operands
        )

    def derive_args(self, operands, given):
        return {**super().derive_args(operands, given), "width": operands["input"].shape[1]}

    def prepare_call(self, torch, call, batch):
        args = only_launch(call)
        shape, partial = (batch.tokens, 2 * args["width"]), _partial(batch, args["rows"])

        def run(inputs, segment):
            source = inputs["input"].tensor
            out = output_address("output", source.shape, torch.int64)
            wide = segment("", lambda: source.to(torch.int64) if out is None else out.copy_(source))
            return {"output": Value(wide, ir_shape=shape, partial=partial)}

        return Launch(run)


@register
class ExpandPools(_TorchOp):
    """Expand the decode or prefill rows' selected pools into token indices, plus the open pool."""

    kind, backend = "expand_pools_and_append_tail", "vllm_glm5next"
    supplies = ("the length of each row (position + 1)",)

    def check(self, args, operands):
        rows, columns = operands["pools"].shape  # int64 pool ids, two columns each
        width = columns // 2 * args["tokens_per_pool"] + args["tokens_per_pool"] - 1
        check_shapes({"pools": ((rows, columns), FP32), "output": ((rows, width), FP32)}, operands)

    def prepare_call(self, torch, call, batch):
        from vllm.models.glm5next.nvidia.ops.kpool_compress import expand_pools_and_append_tail

        args = only_launch(call)
        lengths = _positions(torch, batch, args["rows"]) + 1
        partial = _partial(batch, args["rows"])

        def run(inputs, segment):
            pools = inputs["pools"].tensor
            indices = segment(
                "", lambda: expand_pools_and_append_tail(pools, lengths, args["tokens_per_pool"])
            )
            shape = (batch.tokens, indices.shape[1])
            return {"output": Value(indices, ir_shape=shape, partial=partial)}

        return Launch(run)


@register
class TokenIndicesClear(_TorchOp):
    """The index buffer the sparse attention reads: built here, cleared on every execution."""

    kind, backend = "token_indices_clear", "torch"

    def check(self, args, operands):
        check_shapes({"token_indices": (tuple(args["shape"]), FP32)}, operands)

    def derive_args(self, operands, given):
        return {**super().derive_args(operands, given), "shape": operands["token_indices"].shape}

    def prepare(self, torch, args):
        buffer = torch.empty(args["shape"], dtype=torch.int32, device="cuda")

        def run(inputs, segment):
            target = output_buffer("token_indices", buffer)
            segment("", lambda: target.fill_(args["value"]))
            return {"token_indices": Value(target)}

        return Launch(run)


@register
class TokenIndicesWrite(_TorchOp):
    """Copy the expanded indices into the first columns of this group's rows in the buffer."""

    kind, backend = "token_indices_write", "torch"

    def check(self, args, operands):
        (rows, width), buffer = operands["indices"].shape, operands["token_indices"].shape
        if buffer[0] != rows or buffer[1] < width:
            raise ProgramError(f"the buffer is {buffer}, too small for {(rows, width)}")

    def prepare_call(self, torch, call, batch):
        rows = _rows_of(batch, only_launch(call)["rows"])

        def run(inputs, segment):
            indices, buffer = inputs["indices"].tensor, inputs["token_indices"].tensor
            segment("", lambda: buffer[rows, : indices.shape[1]].copy_(indices))
            return {"token_indices": inputs["token_indices"]}

        return Launch(run)


@register
class TokenIndicesCausalFill(_TorchOp):
    """Without scoring, each row writes itself and all earlier positions. Launches four kernels."""

    kind, backend = "token_indices_causal_fill", "torch"
    supplies = ("each row's position (int32; the engine's conversion is another launch in the IR)",)

    def check(self, args, operands):
        shape = operands["token_indices"].shape
        check_shapes({"token_indices": (shape, FP32)}, operands)

    def prepare_call(self, torch, call, batch):
        group = only_launch(call)["rows"]
        rows, positions = _rows_of(batch, group), _positions(torch, batch, group)

        def fill(buffer):
            columns = torch.arange(buffer.shape[1], device="cuda", dtype=torch.int32)
            buffer[:] = columns[None, :]
            buffer[columns[None, :] > positions[:, None]] = -1

        def run(inputs, segment):
            segment("", lambda: fill(inputs["token_indices"].tensor[rows]))
            return {"token_indices": inputs["token_indices"]}

        return Launch(run)


# ───── Sparse attention ─────


def _aligned_bytes(size, alignment=256):
    return -(-size // alignment) * alignment


def _mla_page_table(torch, batch, block, columns=None):
    """Where each request's pages are in the MLA cache, and the total page count.

    The seed is fixed: the adapters that write and read the cache build the same table.
    """
    lengths = [*batch.decode_contexts, *(prefix + new for prefix, new in batch.prefill_chunks)]
    counts = [math.ceil(length / block) for length in lengths]
    generator = torch.Generator(device="cuda").manual_seed(0)
    pages = torch.randperm(sum(counts), generator=generator, device="cuda").to(torch.int32)
    shape = (len(lengths), columns or max(counts))
    table = torch.full(shape, -1, dtype=torch.int32, device="cuda")
    for request, own in enumerate(pages.split(counts)):
        table[request, : own.numel()] = own
    return table, sum(counts)


@register
class MlaCacheAppend(Adapter):
    """Write this iteration's latent KV into the cache, which this adapter builds."""

    kind, backend = "mla_cache_append", "vllm_cuda"
    supplies = ("page table and the place each row is written to",)
    notes = ("the cache is random history except for the tokens written here",)

    def check_call(self, call, operands, batch):
        args, cache = only_launch(call), operands["cache"]
        if args["num_tokens"] != batch.tokens:
            raise ProgramError("supports only one write of the whole batch")
        latent = ((batch.tokens, args["kv_lora_rank"]), args["input_dtype"])
        check_shapes({"latent_kv": latent}, {"latent_kv": operands["latent_kv"]})
        requests = len(batch.decode_contexts) + len(batch.prefill_chunks)
        if (cache.shape[0], cache.shape[2], cache.dtype) != (requests, args["kv_lora_rank"], FP8):
            raise ProgramError(f"cache is {cache.shape} {cache.dtype}")

    def prepare_call(self, torch, call, batch):
        from vllm import _custom_ops as ops

        args = only_launch(call)
        block, latent = args["block_size"], args["kv_lora_rank"]
        table, total_pages = _mla_page_table(torch, batch, block)
        # Random history: standard normal, as in the isolated runner; about 1 GiB, filled in chunks.
        generator = torch.Generator(device="cuda").manual_seed(1)
        cache = torch.empty((total_pages, block, latent), dtype=torch.float8_e4m3fn, device="cuda")
        for chunk in cache.split(4096):
            chunk.copy_(torch.randn(chunk.shape, generator=generator, device="cuda"))

        where = torch.tensor(batch.requests_and_positions(), device="cuda")
        request, position = where[:, 0], where[:, 1]
        slot = table[request, position // block].to(torch.int64) * block + position % block
        empty_rope = torch.empty((batch.tokens, 0), dtype=torch.bfloat16, device="cuda")
        unit_scale = torch.ones((), dtype=torch.float32, device="cuda")

        def run(inputs, segment):
            latent_kv, cache = inputs["latent_kv"].tensor, inputs["cache"].tensor
            segment(
                "",
                lambda: ops.concat_and_cache_mla(
                    latent_kv, empty_rope, cache, slot, "fp8_e4m3", unit_scale
                ),
            )
            return {"cache": inputs["cache"]}

        history = Value(cache, partial="only each request's real pages, random history")
        return Launch(run, owned={"cache": history})


@register
class SparseMla(Adapter):
    slots = (
        ("dsa_sparse_index_remap", "vllm_triton"),
        ("dsa_sparse_mla_attention", "flashinfer_trtllm_fp8"),
    )
    interval_union = frozenset({"dsa_sparse_index_remap"})
    counted_kernel = {"dsa_sparse_mla_attention": "fmhaSm100"}
    supplies = ("page table, the request id of each row",)
    notes = (
        "the page table has the batch's real requests; the simulator prices the index conversion "
        "with all rows as one request",
        "one launch computes all rows",
    )

    def check_call(self, call, operands, batch):
        remap, attention = (_launch_args(call, kind) for kind, _ in self.slots)
        rows, heads, latent = batch.tokens, attention["num_heads"], attention["latent_dim"]
        if attention["rope_dim"] or remap["workspace_partition"] != "none":
            raise ProgramError("supports only layouts without rope and without a prefill workspace")
        counts = {remap["num_queries"], attention["num_queries"]}
        if counts != {rows}:
            raise ProgramError(f"the two slots have {counts} rows, the batch {rows}")
        shapes = {
            "query": ((rows, heads * latent), attention["q_dtype"]),
            "output": ((rows, heads * attention["value_dim"]), attention["output_dtype"]),
        }
        indices = operands["token_indices"]
        if indices.shape[0] != rows or indices.shape[1] != remap["selected_k"]:
            raise ProgramError(
                f"token_indices is {indices.shape}, needed {rows} rows of width selected_k"
            )
        cache = operands["cache"]
        requests = len(batch.decode_contexts) + len(batch.prefill_chunks)
        if (cache.shape[0], cache.shape[2], cache.dtype) != (requests, latent, FP8):
            raise ProgramError(f"cache is {cache.shape} {cache.dtype}")
        checked = ("token_indices", "cache")
        check_shapes(shapes, {name: operands[name] for name in operands if name not in checked})

    def prepare_call(self, torch, call, batch):
        from flashinfer.decode import trtllm_batch_decode_with_kv_cache_mla
        from vllm.v1.attention.backends.mla.sparse_utils import (
            triton_convert_req_index_to_global_index,
        )

        from profiling.runners.attention import dsa_sparse_index_remap as remap_runner
        from profiling.runners.attention import dsa_sparse_mla_attention as attention_runner

        remap, attention = (_launch_args(call, kind) for kind, _ in self.slots)
        validated = remap_runner._validate_args(**remap)
        rows, heads, latent = batch.tokens, attention["num_heads"], attention["latent_dim"]
        selected_k = remap["selected_k"]
        table, _ = _mla_page_table(
            torch, batch, remap["block_size"], remap["max_blocks_per_request"]
        )
        owners = [request for request, _ in batch.requests_and_positions()]
        owners = torch.tensor(owners, dtype=torch.int32, device="cuda")
        remap_operands = remap_runner._Operands(owners, table, None, None, None, None, None)
        workspace = torch.zeros(
            attention_runner._TRTLLM_WORKSPACE_BYTES, dtype=torch.uint8, device="cuda"
        )

        def run(inputs, segment):
            cache, indices = inputs["cache"].tensor, inputs["token_indices"].tensor
            convert = triton_convert_req_index_to_global_index
            if (scratch := workspace_buffer("page_table")) is not None:
                split = _aligned_bytes(4 * indices.numel())
                convert = functools.partial(
                    convert,
                    out=scratch[: 4 * indices.numel()].view(torch.int32).view(indices.shape),
                    valid_counts_out=scratch[split : split + 4 * rows].view(torch.int32),
                )
            tables, counts = segment(
                "dsa_sparse_index_remap",
                lambda: remap_runner._launch_vllm_triton(
                    convert,
                    dataclasses.replace(remap_operands, token_indices=indices),
                    validated,
                ),
            )
            query = inputs["query"].tensor.reshape(rows, 1, heads, latent)
            attend = trtllm_batch_decode_with_kv_cache_mla
            if (out := output_address("output", query.shape, torch.bfloat16)) is not None:
                attend = functools.partial(attend, out=out)
                counters = workspace_buffer("multi_cta_counters")
                if counters is not None:
                    # FlashInfer needs zeros on entry; the declaration says so and it comes cleared.
                    attend = functools.partial(attend, multi_ctas_kv_counter_buffer=counters)
            operands = attention_runner._TrtllmFp8Operands(
                query=query,
                cache=cache.view(-1, 1, attention_runner._TRTLLM_PAGE_SIZE, latent),
                block_tables=tables.unsqueeze(1),
                seq_lens=counts,
                workspace=workspace_buffer("fi_sparse_mla", workspace),
                top_k_lens=counts,
            )
            output = segment(
                "dsa_sparse_mla_attention",
                lambda: attention_runner._launch_trtllm_fp8(
                    attend,
                    operands,
                    softmax_scale=attention["softmax_scale"],
                    selected_k=selected_k,
                    rope_dim=0,
                ),
            )
            return {"output": Value(output.reshape(rows, -1))}

        return Launch(run)
