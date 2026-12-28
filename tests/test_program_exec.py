"""Loading the execution IR, replacing placeholders, and the shape checks that need no GPU."""

from __future__ import annotations

import copy
import subprocess
import sys
from pathlib import Path

import pytest

from profiling.db.layout import DEFAULT_ROOT
from profiling.db.registry import find_kernel_profiler_spec
from profiling.program_exec import coverage, ir, report
from profiling.program_exec.adapters import ADAPTERS
from profiling.program_exec.launch import worker_environment

T, H = 512, 256


def _part(base, name, offset):
    return {"kind": "part", "base": base, "part": name, "offset": offset}


def _tensor(id, name, shape, dtype="bf16", kind="activation", view=None):
    return {
        "id": id, "name": name, "shape": shape, "dtype": dtype, "checkpoint_dtype": None,
        "kind": kind, "view": view,
    }  # fmt: skip


def _call(index, name, reads, writes, *slots, executed=True):
    def bind(operands):
        return [{"name": name, "tensor": tensor} for name, tensor in operands]

    return {
        "index": index, "kind": "op", "name": name, "layer": None,
        "reads": bind(reads), "writes": bind(writes),
        "stream": "default", "executed": executed, "slots": list(slots), "math": None,
    }  # fmt: skip


def _slot(kind, backend, args, time_ms=0.01, executed=True, repeat=1):
    launch = {
        "args": {"backend": backend, **args},
        "exact_row": True,
        "profilable": True,
        "rows_read": [[T]],
    }
    return {
        "kind": kind, "backend": backend, "launches": [launch], "repeat": repeat,
        "prediction": {"time_ms": time_ms, "exact_row": True, "extrapolated": False},
        "executed": executed,
    }  # fmt: skip


@pytest.fixture
def document():
    """linear → take a part → gate (a placeholder); only one of the two branches runs."""
    linear = {"m": T, "n": 2 * H, "k": H, "dtype": "bf16"}
    placeholder = {"input_size_bytes": T * 2 * H * 2, "output_size_bytes": T * H * 2}
    return {
        "version": ir.IR_VERSION, "program": "p", "gpu_name": "NVIDIA B200", "rank": 0,
        "batch": {"tokens": T, "prefill_chunk_pairs": [], "decode_kv_lens": [4096] * T},
        "tensors": [
            _tensor(0, "x", [T, H], kind="input_port"),
            _tensor(1, "w", [2 * H, H], kind="parameter"),
            _tensor(2, "projected", [T, 2 * H]),
            _tensor(3, "projected.a", [T, H], view=_part(2, "a", 0)),
            _tensor(4, "projected.b", [T, H], view=_part(2, "b", H)),
            _tensor(5, "gated", [T, H]),
            _tensor(6, "other", [T, H]),
            _tensor(7, "out", [T, H], view={"kind": "select", "base": 5}),
            _tensor(8, "never", [T, H]),
        ],
        "calls": [
            _call(0, "linear", [("input", 0), ("weight", 1)], [("output", 2)], 0),
            _call(1, "gate", [("read_0", 3), ("read_1", 4)], [("write_0", 5)], 1),
            _call(2, "gate", [("read_0", 3), ("read_1", 4)], [("write_0", 6)], 2, executed=False),
        ],
        "slots": [
            _slot("single_gemm", "torch_linear_vllm", linear),
            _slot("elementwise", "triton", placeholder),
            _slot("elementwise", "triton", placeholder, executed=False),
        ],
        "output_ports": [{"name": "out", "tensors": [7]}],
    }  # fmt: skip


GATE = {
    "gate": {
        "kind": "tensor_add", "backend": "torch",
        "reads": ["left", "right"], "writes": ["output"],
    }
}  # fmt: skip


def test_a_launch_that_cannot_be_profiled_is_refused(document):
    document["slots"][0]["launches"][0]["profilable"] = False
    with pytest.raises(ir.ProgramError, match="cannot run"):
        ir.parse(document)


def test_only_executed_calls_remain_and_views_reach_storage(document):
    program = ir.parse(document)
    assert [call.name for call in program.calls] == ["linear", "gate"]
    assert program.storage_of(4) == 2
    assert program.storage_of(7) == 5
    assert "backend" not in program.calls[0].slots[0].launches[0]
    ir.validate(program)


def test_substitution_derives_the_real_kernel_arguments(document):
    program = ir.substitute(ir.parse(document), GATE)
    gate = program.calls[1]
    assert gate.key == (("tensor_add", "torch"),)
    assert gate.slots[0].launches == ({"shape": (T, H), "dtype": "bf16"},)
    assert gate.slots[0].prediction == program.calls[0].slots[0].prediction
    assert [name for name, _ in gate.reads] == ["left", "right"]
    ir.validate(program)


def test_math_in_the_ir_names_the_real_kernel(document):
    document["calls"][1]["math"] = {"op": "add"}
    gate = ir.substitute(ir.parse(document), {}).calls[1]
    assert gate.key == (("tensor_add", "torch"),)
    assert [name for name, _ in gate.reads] == ["left", "right"]
    for entry in ir.KERNEL_OF_MATH.values():
        assert ((entry["kind"], entry["backend"]),) in ADAPTERS


def test_substitution_refuses_real_kernels_and_reports_unused_entries(document):
    program = ir.parse(document)
    with pytest.raises(ir.ProgramError, match="already the real kernel"):
        ir.substitute(program, {"linear": GATE["gate"]})
    table = {**GATE, "missing": GATE["gate"]}
    assert ir.unused_substitutions(ir.substitute(program, table), table) == ["missing"]


def test_validate_names_the_operand_whose_shape_disagrees(document):
    document["slots"][0]["launches"][0]["args"]["m"] = T + 1
    with pytest.raises(ir.ProgramError, match=r"linear.*input \(x\)"):
        ir.validate(ir.parse(document))


def test_only_placeholders_may_launch_repeatedly(document):
    document["slots"][1]["repeat"] = 17
    ir.validate(ir.parse(document))
    document["slots"][0]["repeat"] = 2
    with pytest.raises(ir.ProgramError, match="only one launch"):
        ir.validate(ir.parse(document))


def test_reading_unwritten_storage_is_an_error(document):
    broken = copy.deepcopy(document)
    broken["calls"][1]["reads"][0]["tensor"] = 8
    with pytest.raises(ir.ProgramError, match="not written yet"):
        ir.parse(broken)


def test_outputs_of_skipped_calls_may_be_read(document):
    document["calls"][1]["reads"][0]["tensor"] = 6
    assert ir.parse(document).unwritten == {6}


def test_rows_are_decodes_then_prefill_chunks():
    batch = ir.Batch(5, ((8, 3),), (10, 20))
    assert (batch.decode_rows, batch.prefill_rows) == (2, 3)
    assert batch.requests_and_positions() == [(0, 9), (1, 19), (2, 8), (2, 9), (2, 10)]


def test_composite_segments_are_named_by_slot_kind(document):
    document["slots"][2]["executed"] = True
    document["slots"][2]["kind"] = "second"
    document["calls"][1]["slots"] = [1, 2]
    call = ir.parse(document).calls[1]
    assert call.key == (("elementwise", "triton"), ("second", "triton"))
    assert [call.slot_of(name) and call.slot_of(name).kind for name in ("second", "", "copy")] == [
        "second", None, None,
    ]  # fmt: skip


def test_async_streams_are_refused(document):
    document["calls"][1]["stream"] = "shared_experts"
    with pytest.raises(ir.ProgramError, match="single stream"):
        ir.parse(document)


def test_registered_adapters_name_profiler_backends():
    for key, adapter in ADAPTERS.items():
        for kind, backend in key if adapter.registered else ():
            assert find_kernel_profiler_spec(kind, backend).runner_ref is not None


def test_worker_environment_collects_registry_requirements(document):
    program = ir.parse(document)
    assert worker_environment(program) == {"VIBESIM_AUTOTUNE": "allow"}


def _all_reduce_ranks(document, ranks=2, num_gpus=2):
    """Add one all-reduce after the fixture's program, one copy per rank."""
    args = {
        "num_gpus": num_gpus, "num_tokens": T, "hidden_dim": H, "dtype": "bf16", "fabric": "nvlink",
    }  # fmt: skip
    document["tensors"].append(_tensor(9, "reduced", [T, H]))
    document["calls"].append(_call(3, "all_reduce", [("input", 7)], [("output", 9)], 3))
    document["slots"].append(_slot("all_reduce_fusion", "flashinfer_mnnvl", args))
    return [copy.deepcopy(document) | {"rank": rank} for rank in range(ranks)]


def _group(documents):
    programs = [ir.parse(document) for document in documents]
    for program in programs:
        ir.validate(program)
    ir.validate_group(programs)
    return programs


def test_a_group_runs_the_same_collectives_on_every_rank(document):
    documents = _all_reduce_ranks(document)
    _group(documents)
    with pytest.raises(ir.ProgramError, match="ranks must be"):
        _group(documents[::-1])
    documents[1]["slots"][3]["launches"][0]["args"]["fabric"] = "nvlink_c2c"
    with pytest.raises(ir.ProgramError, match="communication args"):
        _group(documents)


def test_group_size_must_match_the_collectives(document):
    with pytest.raises(ir.ProgramError, match="group has 4 ranks, there are 2 programs"):
        _group(_all_reduce_ranks(document, num_gpus=4))


def test_group_report_separates_collectives_from_other_kernels(document):
    programs = _group(_all_reduce_ranks(document))

    def measured(serial):
        def entry(index, ms):
            return {"index": index, "segments": {"": {"kernels": ["k"], "serial": {"mean_ms": ms}}}}

        calls = [entry(0, serial), entry(1, serial), entry(3, 0.05)]
        return {"environment": {}, "calls": calls, "layer": {"span": {"mean_ms": 1.0}}}

    ranks = [
        report.compare(program, measured(ms), DEFAULT_ROOT)
        for program, ms in zip(programs, (0.03, 0.02), strict=True)
    ]
    group = report.compare_group(ranks)
    kernels, collectives = group["totals"]
    assert kernels["serial_ms"] == pytest.approx([0.06, 0.04])
    assert collectives["serial_ms"] == pytest.approx([0.05, 0.05])
    assert "all-reduce" in report.render_group(group)


def test_coverage_reads_every_op_from_the_source():
    ops, unresolved = coverage.op_kinds()
    assert ops["kda::ShortConv"] == {"gdn_causal_conv_prefill", "gdn_causal_conv_decode"}
    assert "dsa_sparse_index_remap" in ops["dsa::KpoolSparseMla"]
    assert not any(names for names in unresolved.values())


def test_ir_and_adapters_import_without_torch():
    code = "import sys, profiling.program_exec.report; print('torch' in sys.modules)"
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=root, capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "False"


def test_comparison_keeps_simulator_and_real_kernel_predictions_apart(document):
    program = ir.substitute(ir.parse(document), GATE)

    def stats(value):
        return {"mean_ms": value}

    linear = {"serial": stats(0.03), "serial_clear_l2": stats(0.02), "serial_synced": stats(0.03)}
    gated = {
        "": {"kernels": ["g"], "serial": stats(0.01)},
        "copy": {"kernels": ["c"], "serial": stats(0.002)},
    }
    calls = [
        {
            "index": 0,
            "isolated": {"": [0.03, 0.02, 0.01]},
            "segments": {"": {"kernels": ["k"], **linear}},
        },
        {"index": 1, "segments": gated},
    ]
    measured = {"environment": {}, "calls": calls}
    comparison = report.compare(program, measured, DEFAULT_ROOT)
    linear, gate, extra = comparison["rows"]
    assert (linear["sim_ms"], linear["db_ms"], linear["isolated_ms"]) == (0.01, 0.01, 0.02)
    assert (gate["status"], gate["sim_ms"]) == ("substituted", 0.01)
    assert (extra["status"], extra["sim_ms"]) == ("extra", None)
    assert comparison["totals"]["serial_ms"] == pytest.approx(0.042)
    assert comparison["comparable_calls"] == ["linear"]
    assert "gate + copy" in report.render(comparison)


# ───── Execution at static addresses (a small program on the CPU) ─────


@pytest.fixture
def static_case(monkeypatch):
    """y = x·w; z = y + y; out = z + y. Adds write in place; the product is copied afterwards."""
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    from profiling.program_exec import static_executor as static
    from profiling.program_exec.adapters.base import Launch, Value, output_address

    monkeypatch.setattr(static, "DEVICE", "cpu")
    rows, width = 8, 128
    kinds = {0: "input_port", 1: "parameter", 2: "activation", 3: "activation", 4: "activation"}
    shapes = {index: (rows, width) for index in kinds} | {1: (width, width)}
    names = ["x", "w", "y", "z", "out"]
    tensors = {
        index: ir.TensorSpec(index, names[index], kind, "fp32", shapes[index], None)
        for index, kind in kinds.items()
    }
    slot = ir.Slot("real", "torch", ({},), 1, {})

    def call(index, reads, output):
        return ir.Call(index, names[output], None, reads, (("output", output),), (slot,))

    calls = (
        call(0, (("a", 0), ("w", 1)), 2),
        call(1, (("a", 2), ("b", 2)), 3),
        call(2, (("a", 3), ("b", 2)), 4),
    )
    program = ir.Program("p", "cpu", 0, ir.Batch(rows, (), ()), tensors, calls, (("output", (4,)),))

    def multiply(inputs, segment):
        return {"output": Value(segment("", lambda: inputs["a"].tensor @ inputs["w"].tensor))}

    def add(inputs, segment):
        left, right = inputs["a"].tensor, inputs["b"].tensor
        out = output_address("output", left.shape, left.dtype)
        return {"output": Value(segment("", lambda: torch.add(left, right, out=out)))}

    from profiling.program_exec.executor import Executor

    launches = list(zip(calls, map(Launch, (multiply, add, add)), strict=True))
    weight, x = torch.randn(shapes[1]), torch.randn(shapes[0])
    executor = Executor(program, launches, {0: Value(x)}, {1: Value(weight)})
    used = {0: [0], 1: [0], 2: [0, 1, 2], 3: [1, 2], 4: [2]}
    storages = [
        {
            "id": index, "storage": names[index], "kind": kinds[index].replace("_", " "),
            "bytes": tensors[index].elements * 4, "attached_to": None, "calls": used[index],
            "first_write": index - 2 if index > 1 else None, "in_place_writes": [],
            "held_by": ["output port output"] if index == 4 else [],
        }
        for index in kinds
    ]  # fmt: skip

    def listed(entry):
        return {
            "name": entry.name, "kind": "op", "layer": None, "launched": True, "stream": None,
            "async_handle": None, "conditions": [], "not_launched_because": None, "kernels": [],
            "reads": [{"storage_id": tensor} for _, tensor in entry.reads],
            "writes": [{"storage_id": tensor} for _, tensor in entry.writes],
        }  # fmt: skip

    run = {"rank": [0], "calls": [listed(entry) for entry in calls], "storages": storages}
    document = {"calls": [{"name": entry.name, "index": entry.index} for entry in calls]}
    listing = static.Listing.of(run, document)
    layout = static.memory_layout.lay_out(*static.memory_layout.buffers_of(run))
    return SimpleNamespace(static=static, executor=executor, listing=listing, layout=layout)


def _static_differences(case, layout, reference, **options):
    memory = case.static.StaticMemory.allocate(case.executor, case.listing, layout)
    resident = {
        storage: memory.place(storage, value)[0]
        for storage, value in case.executor.resident.items()
    }
    differences = []
    options = {"pattern": 0xFF, **options}
    observe = reference.comparison(differences)
    ran = case.static.run_static(case.executor, memory, resident, {}, observe=observe, **options)
    return differences, ran


def test_static_addresses_give_the_same_bits(static_case):
    from profiling.program_exec import static_run

    case, reference = static_case, static_run.Reference()
    values = case.static.run_plain(case.executor, {}, pattern=0, observe=reference.record)
    final = static_run.final_values(case.executor, values)
    case.static.memory_layout.check(case.layout)
    for options in ({}, {"pattern": 0}, {"poison_dead": True}):
        differences, ran = _static_differences(case, case.layout, reference, **options)
        assert differences == []
        assert ran.copied == {"y": ["output:output"]}
        at_the_end = static_run.final_values(case.executor, ran.values)
        assert static_run.compare_final(final, at_the_end) == {"port output[0]": 0}


def test_a_workspace_that_must_be_zero_is_cleared_for_each_call(static_case):
    case = static_case
    kernel = {
        "slot": "first", "launches": [{}],
        "workspaces": [
            {"name": "counters", "share_key": None}, {"name": "scratch", "share_key": None}
        ],
    }  # fmt: skip
    case.listing.run["calls"][0]["kernels"] = [kernel]
    pool = case.static.memory_layout.POOL
    buffers = [
        case.static.memory_layout.Buffer(f"#0 first {name}", pool, 64, 0, 0, name == "counters")
        for name in ("counters", "scratch")
    ]
    layout = case.static.memory_layout.lay_out(buffers)
    memory = case.static.StaticMemory.allocate(case.executor, case.listing, layout)
    memory.regions[pool].fill_(0xFF)
    memory.call = case.executor.launches[0][0]
    assert memory.workspace("counters").unique().tolist() == [0]
    assert memory.workspace("scratch").unique().tolist() == [0xFF]


def test_a_difference_is_followed_or_replaced(static_case):
    import dataclasses

    from profiling.program_exec import static_run
    from profiling.program_exec.adapters.base import Launch, Value

    case, reference = static_case, static_run.Reference()
    values = case.static.run_plain(case.executor, {}, pattern=0, observe=reference.record)
    final = static_run.final_values(case.executor, values)
    (call, launch), *others = case.executor.launches

    def other_output(inputs, segment):
        return {"output": Value(launch.run(inputs, segment)["output"].tensor + 1)}

    executor = dataclasses.replace(case.executor, launches=[(call, Launch(other_output)), *others])
    for replaced, calls, same in ((True, 1, True), (False, 3, False)):
        differences = []
        observe = reference.comparison(differences, replace=replaced)
        values = case.static.run_plain(executor, {}, pattern=0, observe=observe)
        assert len(differences) == calls
        at_the_end = static_run.compare_final(final, static_run.final_values(executor, values))
        assert (at_the_end == {"port output[0]": 0}) is same


def test_an_overlap_or_a_short_lifetime_is_found(static_case):
    import dataclasses

    from profiling.program_exec import static_run

    case, reference = static_case, static_run.Reference()
    case.static.run_plain(case.executor, {}, pattern=0, observe=reference.record)
    overlap = dataclasses.replace(
        case.layout, offsets={**case.layout.offsets, "z": case.layout.offsets["y"]}
    )
    with pytest.raises(case.static.memory_layout.LayoutError):
        case.static.memory_layout.check(overlap)
    differences, _ = _static_differences(case, overlap, reference)
    assert [entry["call"] for entry in differences] == ["out"]

    short = tuple(
        dataclasses.replace(b, last=1) if b.name == "y" else b for b in case.layout.buffers
    )
    layout = dataclasses.replace(case.layout, buffers=short)
    differences, _ = _static_differences(case, layout, reference, poison_dead=True)
    assert [entry["call"] for entry in differences] == ["out"]
