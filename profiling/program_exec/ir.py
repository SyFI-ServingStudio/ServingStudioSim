"""Execution IR (from ``simulator unison-export``): load, views, substitution. No torch import."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

IR_VERSION = 5

#: The real kernel for a placeholder whose ``math`` in the IR says what it computes; parameter names
#: are in the IR's operand order. Source: vLLM 5629b2614 for all of them.
KERNEL_OF_MATH: Mapping[str, Mapping[str, Any]] = {
    # a plain ``a + b``
    "add": {
        "kind": "tensor_add",
        "backend": "torch",
        "reads": ["left", "right"],
        "writes": ["output"],
    },
    # SiluAndMulWithClamp.forward_cuda and swiglu_limit_func call the same silu_and_mul_with_clamp
    "clamped_swiglu": {
        "kind": "clamped_swiglu",
        "backend": "vllm_inductor",
        "reads": ["input"],
        "writes": ["output"],
    },
    # _cast_sigmoid in glm5next/common/kda.py
    "sigmoid": {
        "kind": "kda_beta_sigmoid",
        "backend": "vllm_glm5next",
        "reads": ["input"],
        "writes": ["output"],
    },
    # _fused_indexer_k_norm in glm5next/common/attention.py
    "layer_norm": {
        "kind": "indexer_key_norm",
        "backend": "vllm_glm5next",
        "reads": ["key", "weight", "bias"],
        "writes": ["output"],
    },
    # _fused_indexer_weight_scale in glm5next/common/attention.py
    "indexer_weight_scale": {
        "kind": "indexer_weight_scale",
        "backend": "vllm_glm5next",
        "reads": ["head_weights", "query_scale"],
        "writes": ["output"],
    },
    # _kpool_compress_insert in glm5next/nvidia/sparse_indexer.py: k[idx], gate_score[idx]
    "gather_pools": {
        "kind": "prefill_pool_gather",
        "backend": "torch_index",
        "reads": ["key", "gate_score"],
        "writes": ["key_pools", "gate_score_pools"],
    },
    # The next three are in glm5next/nvidia/ops/kpool_compress.py: kpool_compress_and_write_cache,
    # kpool_seed_tail_cache, expand_pools_and_append_tail
    "write_pools": {
        "kind": "kpool_prefill_write",
        "backend": "vllm_glm5next",
        "reads": ["key_pools", "gate_score_pools", "position_bias", "pool_cache"],
        "writes": ["pool_cache"],
    },
    "seed_pool_tail": {
        "kind": "kpool_tail_seed",
        "backend": "vllm_glm5next",
        "reads": ["key", "gate_score", "tail_cache"],
        "writes": ["tail_cache"],
    },
    "expand_pools": {
        "kind": "expand_pools_and_append_tail",
        "backend": "vllm_glm5next",
        "reads": ["pools"],
        "writes": ["output"],
    },
    # The next few are plain torch expressions in glm5next/nvidia/sparse_indexer.py
    "to_int64": {
        "kind": "pool_ids_to_int64",
        "backend": "torch",
        "reads": ["input"],
        "writes": ["output"],
    },
    "clear_token_indices": {
        "kind": "token_indices_clear",
        "backend": "torch",
        "reads": [],
        "writes": ["token_indices"],
    },
    "write_token_indices": {
        "kind": "token_indices_write",
        "backend": "torch",
        "reads": ["indices", "token_indices"],
        "writes": ["token_indices"],
    },
    # _fill_causal_indices in glm5next/common/sparse_indexer.py
    "write_causal_indices": {
        "kind": "token_indices_causal_fill",
        "backend": "torch",
        "reads": ["token_indices"],
        "writes": ["token_indices"],
    },
    "gather_pool_keys": {
        "kind": "pool_key_gather",
        "backend": "vllm_cuda",
        "reads": ["pool_cache"],
        "writes": ["pool_keys"],
    },
    # weights_proj(hidden.float()) in glm5next/common/attention.py
    "to_fp32": {
        "kind": "tensor_to_fp32",
        "backend": "torch",
        "reads": ["input"],
        "writes": ["output"],
    },
    # mamba/ops/gather_initial_states.py, scatter_states.py
    "gather_request_state": {
        "kind": "kda_state_gather",
        "backend": "vllm_triton",
        "reads": ["state"],
        "writes": ["state"],
    },
    "scatter_request_state": {
        "kind": "kda_state_scatter",
        "backend": "vllm_triton",
        "reads": ["state"],
        "writes": ["state"],
    },
}


class ProgramError(ValueError):
    """The IR is invalid, or a call cannot be executed."""


@dataclass(frozen=True)
class TensorSpec:
    id: int
    name: str
    kind: str
    dtype: str
    shape: tuple[int, ...]
    view: Mapping[str, Any] | None
    #: A parameter's dtype in the checkpoint, converted to ``dtype`` on load; None: none declared.
    checkpoint_dtype: str | None = None

    @property
    def elements(self) -> int:
        return math.prod(self.shape)


@dataclass(frozen=True)
class Slot:
    """One kind of kernel in a call: args of each launch; the whole set repeats ``repeat`` times."""

    kind: str
    backend: str
    launches: tuple[Mapping[str, Any], ...]
    repeat: int
    #: The simulator's prediction for all launches (``time_ms`` None: no row in
    #: profile.db, or a ``price_rule`` the launches do not add up to).
    prediction: Mapping[str, Any]


@dataclass(frozen=True)
class Call:
    """An executed call: tensor ids by parameter name and its slots (several in a composite op)."""

    index: int
    name: str
    layer: int | None
    reads: tuple[tuple[str, int], ...]
    writes: tuple[tuple[str, int], ...]
    slots: tuple[Slot, ...]
    #: The formula it computes and its constants (Rust's ``OpMath``); None when not given.
    math: Mapping[str, Any] | None = None
    #: The entry used to replace an elementwise placeholder.
    substitution: Mapping[str, Any] | None = None

    @property
    def key(self) -> tuple[tuple[str, str], ...]:
        """How adapters are looked up: (kind, backend) of each slot."""
        return tuple((slot.kind, slot.backend) for slot in self.slots)

    @property
    def label(self) -> str:
        return self.name if self.layer is None else f"L{self.layer} {self.name}"

    @property
    def is_placeholder(self) -> bool:
        """Timed as an elementwise of the same byte size, not as the op's real kernel."""
        return all(slot.kind == "elementwise" for slot in self.slots)

    def slot_of(self, segment: str) -> Slot | None:
        """The slot of a timing segment; None for launches that the IR lacks.

        With a single slot the segment is "", otherwise it is named after the kind.
        """
        if len(self.slots) == 1:
            return self.slots[0] if segment == "" else None
        return next((slot for slot in self.slots if slot.kind == segment), None)

    def operands(self) -> dict[str, int]:
        return {**dict(self.reads), **dict(self.writes)}


@dataclass(frozen=True)
class Batch:
    """The iteration's requests. Rows as in vLLM: decode (one per request), then prefill chunks."""

    tokens: int
    #: Each prefill request: (tokens already in the cache, tokens in this iteration).
    prefill_chunks: tuple[tuple[int, int], ...]
    #: Context length of each decode request, this iteration's token included.
    decode_contexts: tuple[int, ...]

    @property
    def decode_rows(self) -> int:
        return len(self.decode_contexts)

    @property
    def prefill_rows(self) -> int:
        return sum(tokens for _, tokens in self.prefill_chunks)

    def requests_and_positions(self) -> list[tuple[int, int]]:
        """The request each row belongs to, and its token position there."""
        rows = [(request, length - 1) for request, length in enumerate(self.decode_contexts)]
        for index, (prefix, tokens) in enumerate(self.prefill_chunks):
            request = self.decode_rows + index
            rows += [(request, prefix + offset) for offset in range(tokens)]
        return rows


@dataclass(frozen=True)
class Program:
    name: str
    gpu_name: str
    #: Rank within the TP group.
    rank: int
    batch: Batch
    tensors: Mapping[int, TensorSpec]
    calls: tuple[Call, ...]
    output_ports: tuple[tuple[str, tuple[int, ...]], ...]
    #: Storages of calls that did not run (prefill indexer in a decode-only batch); read as None.
    unwritten: frozenset[int] = frozenset()

    def storage_of(self, tensor_id: int) -> int:
        """The tensor that owns the storage under a view."""
        while (view := self.tensors[tensor_id].view) is not None:
            tensor_id = view["base"]
        return tensor_id


def parse(document: Mapping[str, Any]) -> Program:
    if document.get("version") != IR_VERSION:
        raise ProgramError(f"only IR version {IR_VERSION} works, got {document.get('version')}")
    tensors = {
        entry["id"]: TensorSpec(
            entry["id"],
            entry["name"],
            entry["kind"],
            entry["dtype"],
            tuple(entry["shape"]),
            entry["view"],
            entry["checkpoint_dtype"],
        )
        for entry in document["tensors"]
    }
    calls = []
    skipped = []
    for entry in document["calls"]:
        if entry["kind"] == "identity":
            continue
        if not entry["executed"]:
            skipped += [write["tensor"] for write in entry["writes"]]
            continue
        if entry["kind"] == "wait" or entry["stream"] != "default":
            raise ProgramError(
                f"{entry['name']}: the executor supports only serial programs on a single stream"
            )
        slots = tuple(
            _parse_slot(document["slots"][slot])
            for slot in entry["slots"]
            if document["slots"][slot]["executed"]
        )
        if not slots:
            raise ProgramError(f"{entry['name']}: marked as executed, but no slot is")
        calls.append(
            Call(
                index=entry["index"],
                name=entry["name"],
                layer=entry["layer"],
                reads=tuple((read["name"], read["tensor"]) for read in entry["reads"]),
                writes=tuple((write["name"], write["tensor"]) for write in entry["writes"]),
                slots=slots,
                math=entry["math"],
            )
        )
    ports = tuple((port["name"], tuple(port["tensors"])) for port in document["output_ports"])
    batch = Batch(
        document["batch"]["tokens"],
        tuple((prefix, tokens) for prefix, tokens in document["batch"]["prefill_chunk_pairs"]),
        tuple(document["batch"]["decode_kv_lens"]),
    )
    program = Program(
        document["program"],
        document["gpu_name"],
        document["rank"],
        batch,
        tensors,
        tuple(calls),
        ports,
    )
    written = {program.storage_of(tensor) for call in calls for _, tensor in call.writes}
    unwritten = {
        storage
        for storage in map(program.storage_of, skipped)
        if storage not in written and tensors[storage].kind == "activation"
    }
    program = replace(program, unwritten=frozenset(unwritten))
    _check_data_flow(program)
    return program


def _parse_slot(entry: Mapping[str, Any]) -> Slot:
    if entry["backend"] is None:
        backends = sorted({launch["backend"] for launch in entry["launches"]})
        raise ProgramError(
            f"{entry['name']}: launches of one slot use different backends {backends}, "
            "which the adapters do not run"
        )
    for launch in entry["launches"]:
        if not launch["profilable"]:
            raise ProgramError(
                f"{entry['kind']} cannot run {launch['args']} in one launch: its time comes "
                "from smaller launches, or from rows of a narrower config"
            )
    launches = tuple(
        {key: value for key, value in launch["args"].items() if key != "backend"}
        for launch in entry["launches"]
    )
    return Slot(entry["kind"], entry["backend"], launches, entry["repeat"], entry["prediction"])


def load(path: Path) -> Program:
    return parse(json.loads(path.read_text(encoding="utf-8")))


def _check_data_flow(program: Program) -> None:
    """Every storage read is resident, a port, or written by an earlier call."""
    written = {tensor.id for tensor in program.tensors.values() if tensor.kind != "activation"}
    written |= program.unwritten
    for call in program.calls:
        for operand, tensor in call.reads:
            if program.storage_of(tensor) not in written:
                raise ProgramError(
                    f"{call.name}.{operand} reads {program.tensors[tensor].name}, not written yet"
                )
        written.update(program.storage_of(tensor) for _, tensor in call.writes)


def substitute(program: Program, substitutions: Mapping[str, Mapping[str, Any]]) -> Program:
    """Replace elementwise placeholders with real kernels.

    A call whose ``math`` in the IR says what it computes uses :data:`KERNEL_OF_MATH`; the others
    are looked up in ``substitutions``, which wins when both have the call. ``substitutions``: call
    name → ``{kind, backend, reads, writes, args?}``. ``reads`` / ``writes`` name the target
    adapter's parameters in IR order; ``args`` holds what the IR does not imply, and the adapter's
    ``derive_args`` gets the rest from the tensor shapes and the ``math`` constants. Only
    placeholders can be replaced. The table may name calls this program does not execute
    (:func:`unused_substitutions`).
    """
    from profiling.program_exec.adapters import find_adapter

    calls = []
    for call in program.calls:
        entry = substitutions.get(call.name)
        if entry is None and call.is_placeholder and call.math is not None:
            entry = KERNEL_OF_MATH.get(call.math["op"])
        if entry is None:
            calls.append(call)
            continue
        if not call.is_placeholder:
            raise ProgramError(f"{call.name} is already the real kernel {call.key}")
        if len(entry["reads"]) != len(call.reads) or len(entry["writes"]) != len(call.writes):
            raise ProgramError(
                f"{call.name}: the table's parameter count differs from the call's operand count"
            )
        (placeholder,) = call.slots
        renamed = replace(
            call,
            reads=tuple(zip(entry["reads"], (tensor for _, tensor in call.reads), strict=True)),
            writes=tuple(zip(entry["writes"], (tensor for _, tensor in call.writes), strict=True)),
            substitution=entry,
        )
        adapter = find_adapter(((entry["kind"], entry["backend"]),))
        shapes = {name: program.tensors[tensor] for name, tensor in renamed.operands().items()}
        args = adapter.derive_args(shapes, {**(call.math or {}), **entry.get("args", {})})
        slot = Slot(entry["kind"], entry["backend"], (args,), 1, placeholder.prediction)
        calls.append(replace(renamed, slots=(slot,)))
    return replace(program, calls=tuple(calls))


def unused_substitutions(
    program: Program, substitutions: Mapping[str, Mapping[str, Any]]
) -> list[str]:
    return sorted(set(substitutions) - {call.name for call in program.calls})


def validate(program: Program) -> None:
    """Checks without a GPU: every call has an adapter whose shapes and dtypes match the IR."""
    from profiling.program_exec.adapters import find_adapter

    for call in program.calls:
        operands = {name: program.tensors[tensor] for name, tensor in call.operands().items()}
        try:
            find_adapter(call.key).check_call(call, operands, program.batch)
        except ProgramError as error:
            raise ProgramError(f"{call.label} ({call.key}): {error}") from None


def validate_group(programs: Sequence[Program]) -> None:
    """Whether the programs of a TP group's ranks can run together.

    Ranks are 0, 1, …; every step is the same kernel, collectives have the same args on every rank,
    and the group size is the number of ranks.
    """
    from profiling.program_exec.adapters import find_adapter

    ranks = [program.rank for program in programs]
    if ranks != list(range(len(programs))):
        raise ProgramError(f"ranks must be 0 to {len(programs) - 1} in order, got {ranks}")
    first = programs[0]
    for program in programs[1:]:
        if [call.key for call in program.calls] != [call.key for call in first.calls]:
            raise ProgramError(f"rank {program.rank} and rank 0 run different kernel sequences")
        if program.batch != first.batch:
            raise ProgramError(f"rank {program.rank} and rank 0 have different batches")
    for steps in zip(*(program.calls for program in programs), strict=True):
        if not find_adapter(steps[0].key).collective:
            continue
        launches = [slot.launches for slot in steps[0].slots]
        for rank, call in enumerate(steps):
            if [slot.launches for slot in call.slots] != launches:
                raise ProgramError(
                    f"{call.label}: the communication args of rank {rank} and rank 0 differ"
                )
        size = launches[0][0]["num_gpus"]
        if size != len(programs):
            raise ProgramError(
                f"{steps[0].label}: the communication group has {size} ranks, "
                f"there are {len(programs)} programs"
            )
