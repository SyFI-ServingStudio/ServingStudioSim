"""Golden tests for the optimal necessary-work labeler (model/work/).

Every expected value below is HAND-DERIVED from the Llama3-8B config and asserted
against the labeler — the point is to catch a formula drift, so the expectations are
written out independently rather than recomputed through the code under test.

Llama3-8B: L=32, hidden=4096, num_qo=32, num_kv=8, head_dim=128, intermediate=14336,
vocab=128256, bf16 (2 B), lm_head untied.
"""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import pytest

from model.work import Workload, load_model
from model.work import floors as work_floors
from model.work.attention.linear import GatedDeltaNet
from model.work.core import AttnInteraction, LayerStack, Model, gpu_peak_tflops
from model.work.ffn.moe import MoE
from model.work.parameter_counts import compute_parameter_counts
from model.work.quantization import parse_quantization_config
from model.work.registry import REGISTRY, UnknownArchitecture, build_model

CONFIG = Path(__file__).resolve().parents[1] / "model" / "config" / "llama3_8b.json"

L = 32
HIDDEN = 4096
HEAD_DIM = 128
NUM_QO = 32
NUM_KV = 8
INTERMEDIATE = 14336
VOCAB = 128256

# per-layer weight params
QKV = (NUM_QO + 2 * NUM_KV) * HEAD_DIM * HIDDEN  # 6144 * 4096 = 25_165_824
O_PROJ = (NUM_QO * HEAD_DIM) * HIDDEN  # 4096 * 4096 = 16_777_216
ATTN_LAYER = QKV + O_PROJ  # 41_943_040
FFN_LAYER = (2 * INTERMEDIATE) * HIDDEN + HIDDEN * INTERMEDIATE  # 176_160_768
EMBED = VOCAB * HIDDEN  # 525_336_576
NORMS = (2 * L + 1) * HIDDEN


def _columns(weighted_shapes: list[dict]) -> dict:
    """The column-per-field wire form of `{"occurrences", "totals"}` rows."""
    fields = weighted_shapes[0]["totals"] if weighted_shapes else {}
    return {
        "occurrences": [shape["occurrences"] for shape in weighted_shapes],
        "totals": {name: [shape["totals"][name] for shape in weighted_shapes] for name in fields},
    }


@pytest.fixture(scope="module")
def model():
    return load_model(CONFIG)


def test_params(model):
    label = model.label(Workload.causal_lm(decode=[4096], sampled=1))
    activated = (ATTN_LAYER + FFN_LAYER) * L + NORMS
    total = activated + EMBED + EMBED  # + embedding + untied lm_head
    assert label.params["activated"]["layers"] == activated
    assert label.params["activated"]["with_embed_head"] == total  # dense: layers == total minus io
    assert label.params["total"] == total
    assert label.params["total"] == 8_030_261_248  # includes all RMSNorm scales
    breakdown = label.params["breakdown"]
    assert breakdown["attn"] == ATTN_LAYER * L
    assert breakdown["ffn"] == FFN_LAYER * L
    assert breakdown["embedding"] == EMBED
    assert breakdown["lm_head"] == EMBED
    assert breakdown["norm"] == NORMS
    assert breakdown["experts"] == 0 and breakdown["shared"] == 0


def test_parameter_count_subprocess_contract():
    counts = compute_parameter_counts(CONFIG)
    assert counts == {
        "total": 8_030_261_248,
        "active": 8_030_261_248,
        "active_layers": 6_979_588_096,
        "active_definition": "with_embed_head",
    }


def test_floor_batch_isolates_one_heterogeneous_level(monkeypatch, model):
    pool_specs = {
        "main": {"config": str(CONFIG), "gpu": "H200", "dtype": "bf16", "arch_fp8": False},
        "other": {
            "config": "different-model.json",
            "gpu": "H200",
            "dtype": "bf16",
            "arch_fp8": False,
        },
    }
    monkeypatch.setattr(work_floors, "_pool_specs", lambda _log_dir: pool_specs)
    monkeypatch.setattr(work_floors, "_model", lambda _config_path: model)
    totals = {
        "matmul_tokens": 1,
        "prefill_tokens": 0,
        "decode_passes": 1,
        "prefill_pairs": 0,
        "prefill_cached": 0,
        "decode_kv": 1,
        "prefill_requests": 0,
    }

    result = work_floors.compute_floors(Path("unused"), {"cluster": totals, "main": totals})

    assert "error" in result["cluster"]
    assert result["main"]["necessary"] > 0
    assert result["main"]["segmented"] >= result["main"]["necessary"]


def test_speculative_floors_refuse_incomplete_stage_geometry(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "params.json").write_text(
        json.dumps(
            {
                "pools": {
                    "main": {
                        "groups": [
                            {
                                "gpu": "NVIDIA B200",
                                "arch": {
                                    "type": "glm52_vllm_nvfp4_dsa_moe_speculative",
                                    "model_config": str(GLM52_NVFP4),
                                    "fp8": False,
                                    "draft_tokens": 5,
                                },
                            }
                        ]
                    }
                },
            }
        )
    )
    unlocked = work_floors.compute_floors(tmp_path, {"main": {}})
    locked = work_floors.compute_locked_compositions(tmp_path, {"main/0": _columns([])})
    assert "per-stage workload geometry" in unlocked["main"]["error"]
    assert "per-stage workload geometry" in locked["main/0"]["error"]


@pytest.mark.parametrize("force_direct_fallback", [False, True])
def test_locked_composition_evaluates_each_shape_before_addition(
    monkeypatch, model, force_direct_fallback
):
    spec = {"config": str(CONFIG), "gpu": "H200", "dtype": "bf16", "arch_fp8": False}
    monkeypatch.setattr(work_floors, "_pool_specs", lambda _log_dir: {"main": spec})
    monkeypatch.setattr(work_floors, "_model", lambda _config_path: model)
    # Let group size out of the decision so this case is purely about the two
    # reduction paths; `_MIN_BASIS_GROUP` has its own test below.
    monkeypatch.setattr(work_floors, "_MIN_BASIS_GROUP", 1)
    if force_direct_fallback:
        monkeypatch.setattr(work_floors, "_segment_work_matches", lambda *_values: False)
    decode_shape = {
        "matmul_tokens": 1,
        "prefill_tokens": 0,
        "decode_passes": 1,
        "prefill_pairs": 0,
        "prefill_cached": 0,
        "decode_kv": 4096,
        "prefill_requests": 0,
    }
    long_decode_shape = {**decode_shape, "decode_kv": 65536}
    prefill_shape = {
        "matmul_tokens": 128,
        "prefill_tokens": 128,
        "decode_passes": 0,
        "prefill_pairs": 128 * 129 // 2,
        "prefill_cached": 0,
        "decode_kv": 0,
        "prefill_requests": 1,
    }
    weighted_shapes = [
        {"occurrences": 3, "totals": decode_shape},
        {"occurrences": 4, "totals": long_decode_shape},
        {"occurrences": 2, "totals": prefill_shape},
    ]

    result = work_floors.compute_locked_compositions(
        Path("unused"), {"main/0": _columns(weighted_shapes)}
    )["main/0"]

    expected_fused = 0.0
    expected_segmented = 0.0
    for weighted_shape in weighted_shapes:
        label = model.label(work_floors._aggregate_workload(weighted_shape["totals"]))
        compute_ms, memory_ms, _bound = label.roofline_ms("H200", "bf16")
        expected_fused += max(compute_ms, memory_ms) / 1e3 * weighted_shape["occurrences"]
        expected_segmented += (
            label.segmented_lower_bound_ms("H200", "bf16") / 1e3 * weighted_shape["occurrences"]
        )
    assert result["necessary"] == pytest.approx(expected_fused)
    assert result["segmented"] == pytest.approx(expected_segmented)
    assert sum(segment["necessary"] for segment in result["segments"]) == pytest.approx(
        expected_segmented
    )
    # Two bases, not one: the pure-decode shapes and the prefill shape sit on
    # opposite sides of the mode-presence cliff, which the basis key pins.
    assert result["composition"] == {
        "unique_shapes": 3,
        "iterations": 9,
        "affine_bases": 0 if force_direct_fallback else 2,
        "direct_fallback_bases": 2 if force_direct_fallback else 0,
    }


def test_small_group_skips_the_basis_it_cannot_pay_for(monkeypatch, model):
    """A group below `_MIN_BASIS_GROUP` takes the direct path, same numbers.

    Fitting a basis costs ~22 `model.label` calls to then evaluate the group as
    array math, so on a handful of shapes it is strictly more work than labeling
    each one — and routed models make near-singleton prefill groups routine.
    """
    spec = {"config": str(CONFIG), "gpu": "H200", "dtype": "bf16", "arch_fp8": False}
    monkeypatch.setattr(work_floors, "_pool_specs", lambda _log_dir: {"main": spec})
    monkeypatch.setattr(work_floors, "_model", lambda _config_path: model)
    shapes = [
        {
            "occurrences": 1,
            "totals": {
                "matmul_tokens": 1,
                "prefill_tokens": 0,
                "decode_passes": 1,
                "prefill_pairs": 0,
                "prefill_cached": 0,
                "decode_kv": kv,
                "prefill_requests": 0,
            },
        }
        for kv in (4096, 8192, 16384)
    ]

    monkeypatch.setattr(work_floors, "_MIN_BASIS_GROUP", 24)
    small = work_floors.compute_locked_compositions(Path("unused"), {"main/0": _columns(shapes)})[
        "main/0"
    ]
    monkeypatch.setattr(work_floors, "_MIN_BASIS_GROUP", 1)
    affine = work_floors.compute_locked_compositions(Path("unused"), {"main/0": _columns(shapes)})[
        "main/0"
    ]

    assert small["composition"]["affine_bases"] == 0
    assert small["composition"]["direct_fallback_bases"] == 1
    assert affine["composition"]["affine_bases"] == 1
    assert small["necessary"] == pytest.approx(affine["necessary"])
    assert small["segmented"] == pytest.approx(affine["segmented"])


def test_qwen3_235b_fp8_prefills_precision_is_fp8():
    """The FP8 recipe serves prefill (FA3) with FP8 Q/KV, so its necessary math
    must be labeled at the FP8 tensor-core peak; decode QK stays BF16. A bf16
    pin here re-inflates R6 above R5 and hides every quant/norm excess."""
    from pathlib import Path

    qwen = load_model(str(Path("model/config/qwen3_235b_fp8.json")))
    label = qwen.label(Workload.causal_lm(prefill=[(16384, 0)], sampled=1))
    dtype = {s.name: s.compute_dtype for s in label.segments}
    assert dtype["attn.prefill"] == "fp8"
    assert dtype["attn.decode"] != "fp8"  # decode QK in the FP8 recipe is BF16


def test_decode_flop_buckets(model):
    # 1 decode token at kv_len=4096: matmul_tokens=1, causal pairs = kv = 4096.
    label = model.label(Workload.causal_lm(decode=[4096], sampled=1))
    assert label.flops["attn_proj"] == 2 * 1 * ATTN_LAYER * L  # 2_684_354_560
    assert label.flops["ffn"] == 2 * 1 * FFN_LAYER * L  # 11_274_289_152
    assert label.flops["attn_internal"] == 4 * NUM_QO * HEAD_DIM * 4096 * L  # 2_147_483_648
    assert label.flops["lm_head"] == 2 * 1 * HIDDEN * VOCAB  # 1_050_673_152
    assert label.flops["router"] == 0
    assert label.flops_total == 17_156_800_512


def test_decode_kv_bytes(model):
    # Cached reads plus the compulsory new-token K/V write cover kv_len tokens.
    label = model.label(Workload.causal_lm(decode=[4096], sampled=1))
    per_token = 2 * NUM_KV * HEAD_DIM * 2  # 4096 bytes/token/layer
    assert label.bytes["kv"] == per_token * 4096 * L  # 536_870_912


def test_prefill_uses_causal_triangle(model):
    # append=8 from empty: pairs must be the triangle 8*9/2 = 36, NOT the square 64.
    label = model.label(Workload.causal_lm(prefill=[(8, 0)], sampled=1))
    triangle_pairs = 8 * 9 // 2
    assert label.flops["attn_internal"] == 4 * NUM_QO * HEAD_DIM * triangle_pairs * L
    # a full-rectangle bug would give 8*8 = 64 pairs -> ~1.78x larger
    assert label.flops["attn_internal"] != 4 * NUM_QO * HEAD_DIM * 64 * L


def test_full_mask_aggregation_equals_stepwise_sum(model):
    """The `model.work.floors` optimality-floor aggregation trick, validated.

    `internal_flops` and `kv_bytes` are LINEAR sums over `wl.attn`
    (`per_pair·Σ pairs()` and `per_cached·Σ num_cached_key`), so a whole batch of
    per-step causal interactions collapses to ONE `mask="full"` interaction carrying
    the summed pair / cached counts — which is exactly what `floors.py` builds from the
    Rust-aggregated scalars instead of materializing 1.7-billion decode interactions.
    Here we prove the collapse is exact against the step-by-step `causal_lm` reference.
    """
    # A realistic mixed batch: two chunked-prefill requests + a spread of decode steps.
    prefill = [(512, 0), (128, 512), (300, 0)]  # (append_len, prefix_len)
    decode = [4096, 4097, 1, 2048, 33, 100000]  # per-step kv_len
    reference = Workload.causal_lm(
        prefill=prefill, decode=decode, sampled=len(decode) + len(prefill)
    )

    # Collapse prefill and decode each into a single full interaction (floors.py shape):
    # num_key = Σ pairs(), num_cached_key = Σ num_cached_key — over that side's steps.
    def collapse(interactions: list[AttnInteraction]) -> AttnInteraction:
        total_pairs = sum(interaction.pairs() for interaction in interactions)
        total_cached = sum(interaction.num_cached_key for interaction in interactions)
        # pairs() for full = num_query·num_key, so num_query=1 makes pairs() == total_pairs.
        assert total_pairs == int(total_pairs)  # integer for integer step geometry
        return AttnInteraction(1, int(total_pairs), int(total_cached), "full")

    prefill_interactions = reference.attn[: len(prefill)]
    decode_interactions = reference.attn[len(prefill) :]
    aggregate = Workload(
        matmul_tokens=reference.matmul_tokens,
        head_positions=reference.head_positions,
        attn=[collapse(prefill_interactions), collapse(decode_interactions)],
        attention_step_count=len(reference.attn),
        attention_step_count_by_phase={
            "prefill": len(prefill_interactions),
            "decode": len(decode_interactions),
        },
        attention_tokens_by_phase={
            "prefill": sum(append_len for append_len, _prefix_len in prefill),
            "decode": len(decode),
        },
    )

    ref_label = model.label(reference)
    agg_label = model.label(aggregate)
    # The attention terms are the whole point of the trick — they must be bit-identical.
    assert agg_label.flops["attn_internal"] == ref_label.flops["attn_internal"]
    assert agg_label.bytes["kv"] == ref_label.bytes["kv"]
    # matmul_tokens / head_positions match, so every other bucket does too -> totals equal.
    assert agg_label.flops_total == ref_label.flops_total
    assert agg_label.bytes_total == ref_label.bytes_total


def test_roofline_memory_bound_decode(model):
    label = model.label(Workload.causal_lm(decode=[4096] * 256, sampled=256))
    compute_ms, memory_ms, bound = label.roofline_ms("H200", "bf16")
    assert bound == "memory"
    # memory floor = total_bytes / 4800 GB/s
    assert memory_ms == pytest.approx(label.bytes_total / 4800e9 * 1e3, rel=1e-9)
    assert compute_ms == pytest.approx(label.flops_total / 990e12 * 1e3, rel=1e-9)


def test_segments_roll_up_to_buckets(model):
    label = model.label(Workload.causal_lm(decode=[4096] * 256, sampled=256))
    assert sum(s.flops_total for s in label.segments) == pytest.approx(label.flops_total)
    assert sum(s.bytes_total for s in label.segments) == pytest.approx(label.bytes_total)


def test_segmented_bound_is_tighter_than_global(model):
    label = model.label(Workload.causal_lm(decode=[4096] * 256, sampled=256))
    compute_ms, memory_ms, _ = label.roofline_ms("H200", "bf16")
    global_floor = max(compute_ms, memory_ms)
    segmented = label.segmented_lower_bound_ms("H200", "bf16")
    # Σ per-segment max(compute, memory) >= max(Σcompute, Σmemory).
    assert segmented >= global_floor - 1e-9


def test_decode_segments_are_memory_bound(model):
    # 1 decode token: GEMMs read weights for a single token (memory-bound), and
    # attention reads a large KV cache (memory-bound).
    label = model.label(Workload.causal_lm(decode=[4096], sampled=1))
    rows = {row["name"]: row for row in label.segment_rows("H200", "bf16")}
    assert rows["qkv"]["bound"] == "memory"
    assert rows["attn.decode"]["bound"] == "memory"


def test_llama_semantic_segments_include_attention_phases_and_cache_write(model):
    label = model.label(Workload.causal_lm(prefill=[(8, 0)], decode=[4096], sampled=2))
    rows = {segment.name: segment for segment in label.segments}
    assert {"attn.prefill", "attn.decode", "kv_cache_append"} <= rows.keys()
    assert rows["attn.prefill"].flops_total > 0
    assert rows["attn.decode"].bytes_total > 0
    assert rows["kv_cache_append"].flops_total == 0
    assert rows["kv_cache_append"].bytes_total == 2 * NUM_KV * HEAD_DIM * 2 * 9 * L
    assert rows["input_norm"].bytes_total == HIDDEN * 2 * L
    assert rows["post_norm"].bytes_total == HIDDEN * 2 * L
    assert rows["final_norm"].bytes_total == HIDDEN * 2
    assert rows["input_norm"].flops_total == 0


def test_replicated_batch_amortizes_weights_but_preserves_per_iteration_kv(model):
    replication_factor = 1_000
    base = {s.name: s for s in model.label(Workload.causal_lm(decode=[4096])).segments}
    replicated = {
        s.name: s
        for s in model.label(Workload.causal_lm(decode=[4096] * replication_factor)).segments
    }

    # Replication means more independent batch entries, never a longer context.
    assert replicated["qkv"].flops_total / replication_factor == base["qkv"].flops_total
    assert (
        replicated["attn.decode"].bytes_total / replication_factor
        == base["attn.decode"].bytes_total
    )
    assert (
        replicated["kv_cache_append"].bytes_total / replication_factor
        == base["kv_cache_append"].bytes_total
    )
    # Dense weights load once for the mega-batch and are amortized on normalization.
    assert replicated["qkv"].bytes_total == base["qkv"].bytes_total
    assert replicated["qkv"].bytes_total / replication_factor < base["qkv"].bytes_total


# --------------------------------------------------------------------------- #
# Phase 2: MoE (Qwen3-MoE)
# --------------------------------------------------------------------------- #

QWEN_FIXTURE = Path(__file__).resolve().parents[1] / "model" / "config" / "qwen3_235b.json"


def test_qwen3_235b_params_exact():
    # Hand-derived from the real Qwen3-235B-A22B config (moe_intermediate=1536, 94 all-MoE
    # layers, vocab 151936): per layer = attn 71_303_168 + router 524_288 + 128 experts *
    # 18_874_368 = 2_487_746_560; total = 2_487_746_560*94 + 2*(151936*4096); the
    # activated.layers figure counts attn + router + only top_k=8 experts per layer.
    label = load_model(QWEN_FIXTURE).label(Workload.causal_lm(decode=[4096], sampled=1))
    assert label.params["total"] == 235_092_836_352
    assert label.params["activated"]["layers"] == 20_945_305_600


def test_qwen3_235b_matches_model_card():
    # The config file is the real checkpoint, so it must land on the published headline
    # "235B / A22B" figures — an independent model-card oracle over the exact test above.
    label = load_model(QWEN_FIXTURE).label(Workload.causal_lm(decode=[4096], sampled=1))
    assert label.params["total"] == pytest.approx(235e9, rel=0.01)
    # "A22B" activated counts embedding + lm_head alongside the per-token layer params
    assert label.params["activated"]["with_embed_head"] == pytest.approx(22e9, rel=0.02)
    # the layers-only figure (per-token compute) is lower
    assert label.params["activated"]["layers"] == pytest.approx(21e9, rel=0.03)


def _routed_group(model, row: str):
    """The ``(stack, group)`` behind semantic row ``row``."""
    for stack in model.layers:
        prefix = f"{stack.tag}." if stack.tag else ""
        mixer = stack.mixer.matmul_groups() if stack.mixer is not None else []
        for group in (
            *stack.attn.matmul_groups(),
            *stack.ffn.matmul_groups(),
            *stack.extra_matmuls,
            *mixer,
        ):
            if f"{prefix}{group.name}" == row:
                return stack, group
    raise KeyError(row)


def _routed_expert_bytes(model, label) -> float:
    """Every routed expert of ``label``'s routed rows read once at its stored
    precision: the weight bytes ``model.work`` leaves to the run's MoE leaves."""
    total = 0.0
    for segment in label.segments:
        if segment.routed:
            stack, group = _routed_group(model, segment.name)
            total += stack.count * group.total_count * model.weight_bytes_per_instance(group)
    return total


def test_routed_expert_rows_carry_flops_but_no_weight_bytes():
    """Which experts a step reads is a run fact: the label keeps a routed row's
    top-k FLOPs and leaves its weight bytes to the simulator's MoE leaves."""
    from model.work.ffn.moe import MoE

    expert = next(g for g in MoE(4096, 1536, 128, 8).matmul_groups() if g.name == "expert_gate_up")
    assert expert.routed and expert.total_count == 128 and expert.activated_mult == 8
    label = load_model(QWEN3_235B_A22B).label(Workload.causal_lm(decode=[4096], sampled=1))
    routed = {segment.name: segment for segment in label.segments if segment.routed}
    assert set(routed) == {"expert_gate_up", "expert_down"}
    assert all(segment.bytes == 0.0 and segment.flops > 0.0 for segment in routed.values())
    assert routed["expert_gate_up"].flops == 2 * 8 * 2 * 1536 * 4096


def test_moe_flops_use_top_k():
    # expert (ffn bucket) FLOPs scale with top_k, not num_experts; router is nonzero.
    label = load_model(QWEN_FIXTURE).label(Workload.causal_lm(decode=[1], sampled=1))
    per_expert = (2 * 1536) * 4096 + 4096 * 1536  # gate_up + down = 18_874_368
    assert label.flops["ffn"] == 2 * 1 * 8 * per_expert * 94
    assert label.flops["router"] == 2 * 1 * 128 * 4096 * 94


def test_unknown_architecture_errors():
    with pytest.raises(UnknownArchitecture):
        build_model({"architectures": ["NotARealForCausalLM"], "num_hidden_layers": 1})


# --------------------------------------------------------------------------- #
# Hybrid attention (Qwen3.6-27B: 48 GatedDeltaNet linear + 16 gated-full layers)
# --------------------------------------------------------------------------- #

QWEN36 = Path(__file__).resolve().parents[1] / "model" / "config" / "qwen3_6_27b.json"
QWEN36_MOE = Path(__file__).resolve().parents[1] / "model" / "config" / "qwen3_6_35b_a3b_fp8.json"
LOCATION_MAPS = Path(__file__).resolve().parents[1] / "model" / "work" / "location_maps"


def _rows_by_calls(name: str, arch_type: str, *labels) -> list[tuple[set[str], list[str]]]:
    """``(calls, rows)`` of each location of map ``name`` that ``labels`` have, after
    checking that it covers every semantic row of theirs.

    Two locations may share a row only as alternatives: a fused call and its parts.
    """
    location_map = json.loads((LOCATION_MAPS / f"{name}.json").read_text())
    assert location_map["schema_version"] == 2
    assert arch_type in location_map["arch_types"]
    names = {segment.name for segment in labels[0].segments}
    assert all({segment.name for segment in label.segments} == names for label in labels)
    live = []
    for location in location_map["locations"]:
        rows = [row for row in location["semantics"] if row in names]
        if rows:
            live.append((set(location["calls"]), rows))
    assert {row for _, rows in live for row in rows} == names
    for index, (calls, rows) in enumerate(live):
        for other_calls, other_rows in live[:index]:
            assert not (set(rows) & set(other_rows) and calls & other_calls), rows
    return live


def _rows_of_call(live, call: str) -> list[list[str]]:
    """The rows of each location that lists ``call``."""
    return [rows for calls, rows in live if call in calls]


def test_location_maps_list_each_call_and_row_once_per_layer_kind():
    maps = {path.stem: json.loads(path.read_text()) for path in LOCATION_MAPS.glob("*.json")}
    assert maps
    for name, location_map in maps.items():
        assert set(location_map) == {
            "schema_version",
            "mapping_id",
            "arch_types",
            "locations",
            "no_work",
        }
        assert location_map["mapping_id"] == name.replace("_", "-")
        assert location_map["no_work"] == sorted(set(location_map["no_work"]))
        for location in location_map["locations"]:
            assert location["calls"] and location["semantics"], name
            assert len(location["semantics"]) == len(set(location["semantics"])), name


#: Words that name opposite work, each with its other spellings.
OPPOSITES = [
    ({"prefill"}, {"decode"}),
    ({"attn", "attention"}, {"mlp", "ffn"}),
    ({"up"}, {"down"}),
    ({"q", "k", "v", "kv", "qkv", "qkvr", "qkvz"}, {"o", "out"}),
    ({"routed", "expert", "experts"}, {"shared"}),
    ({"embedding"}, {"hidden", "head"}),
    ({"gather", "read"}, {"scatter", "write"}),
]


def _swapped_rows(locations: list[dict]) -> list[str]:
    """What the names say is mapped to another call's row.

    Coverage alone cannot tell: swapping the rows of two calls that run in the same
    layers still covers every call and every row.

    - A call named like a row of its layer kind (``kda.f_b_proj``,
      ``<kind>.f_b_proj``) must be a call of that row.
    - A call named after one of two opposites must not have rows named after the
      other, unless it also has its own.
    """
    calls_by_row: dict[str, set[str]] = defaultdict(set)
    for location in locations:
        for row in location["semantics"]:
            calls_by_row[row].update(location["calls"])
    problems = []
    for location in locations:
        kinds = {row.rpartition(".")[0] for row in location["semantics"]}
        rows = [
            set(re.split(r"[._]", row.partition(".")[2] or row)) for row in location["semantics"]
        ]
        for call in location["calls"]:
            leaf = call.rpartition(".")[2]
            for kind in kinds:
                namesake = f"{kind}.{leaf}" if kind else leaf
                if call not in calls_by_row.get(namesake, {call}):
                    problems.append(f"{call} is not a call of {namesake}")
            if any(row.rpartition(".")[2] == leaf for row in location["semantics"]):
                continue
            words = set(re.split(r"[._]", call))
            for pair in OPPOSITES:
                for named, opposite in (pair, pair[::-1]):
                    if words & named and not words & opposite:
                        if any(row & opposite for row in rows) and not any(
                            row & named for row in rows
                        ):
                            problems.append(f"{call} has the rows {location['semantics']}")
    return problems


def test_location_maps_do_not_swap_rows():
    for path in LOCATION_MAPS.glob("*.json"):
        assert _swapped_rows(json.loads(path.read_text())["locations"]) == [], path.name


@pytest.mark.parametrize(
    ("name", "rows"),
    [
        # Same shape, same layers: nothing else tells them apart.
        ("glm53_flash", ("kda_moe.f_b_proj", "kda_moe.g_b_proj")),
        ("llama3", ("qkv", "o")),
        ("glm52", ("dflash2_draft.attention_conv_proj", "dflash2_draft.mlp_conv_proj")),
        ("qwen4_exp", ("mtp_first.fc_embedding", "mtp_first.fc_hidden")),
    ],
)
def test_a_swap_of_two_calls_rows_is_found(name, rows):
    locations = json.loads((LOCATION_MAPS / f"{name}.json").read_text())["locations"]
    first, second = (next(one for one in locations if one["semantics"] == [row]) for row in rows)
    first["semantics"], second["semantics"] = second["semantics"], first["semantics"]
    assert _swapped_rows(locations)


GLM52 = Path(__file__).resolve().parents[1] / "model" / "config" / "glm52.json"

# GLM-5.2 hand-derived geometry. q_absorb and v_up partition kv_b_proj's learned
# matrix into the W_UK and W_UV per-head views, so their total parameters equal
# heads * (kv_lora * qk_nope + v_head * kv_lora).
GLM_LAYERS = 78
GLM_HIDDEN = 6144
GLM_HEADS = 64
GLM_Q_LORA = 2048
GLM_KV_LORA = 512
GLM_QK_NOPE = 192
GLM_QK_ROPE = 64
GLM_V_HEAD = 256
GLM_INDEX_HEADS = 32
GLM_INDEX_DIM = 128
GLM_INDEX_TOPK = 2048
GLM_VOCAB = 154880
GLM_ROUTED_EXPERTS = 256
GLM_TOPK = 8
GLM_MOE_INTERMEDIATE = 2048
GLM_DENSE_INTERMEDIATE = 12288
GLM_BF16_BYTES = 2

GLM_ATTN_PARAMS = (
    (GLM_Q_LORA + GLM_KV_LORA + GLM_QK_ROPE) * GLM_HIDDEN
    + GLM_HEADS * (GLM_QK_NOPE + GLM_QK_ROPE) * GLM_Q_LORA
    + GLM_HEADS * GLM_KV_LORA * GLM_QK_NOPE
    + GLM_HEADS * GLM_V_HEAD * GLM_KV_LORA
    + GLM_HIDDEN * GLM_HEADS * GLM_V_HEAD
)
GLM_INDEX_PARAMS = (
    GLM_INDEX_HEADS * GLM_INDEX_DIM * GLM_Q_LORA + (GLM_INDEX_DIM + GLM_INDEX_HEADS) * GLM_HIDDEN
)
GLM_DENSE_FFN_PARAMS = 3 * GLM_DENSE_INTERMEDIATE * GLM_HIDDEN
GLM_ROUTER_PARAMS = GLM_ROUTED_EXPERTS * GLM_HIDDEN
GLM_EXPERT_PARAMS = GLM_ROUTED_EXPERTS * (
    2 * GLM_MOE_INTERMEDIATE * GLM_HIDDEN + GLM_HIDDEN * GLM_MOE_INTERMEDIATE
)
GLM_SHARED_PARAMS = 3 * GLM_MOE_INTERMEDIATE * GLM_HIDDEN
GLM_NORM_PARAMS = (
    (GLM_HIDDEN + GLM_Q_LORA + GLM_KV_LORA + GLM_HIDDEN) * GLM_LAYERS
    + GLM_INDEX_DIM * 21
    + GLM_HIDDEN
)


def test_glm52_schedule_and_attention_holdouts():
    model = load_model(GLM52)
    assert model.num_layers == 78
    stacks = {stack.tag: stack for stack in model.layers}
    assert [(stack.tag, stack.count, stack.stage) for stack in model.layers] == [
        ("dense_full_index", 3, None),
        ("sparse_initial_index_share", 3, None),
        ("sparse_cycle_full_index", 18, None),
        ("sparse_cycle_index_share", 54, None),
        # The one MTP layer, entered under two index regimes. Staged, so it is
        # outside `num_layers` and outside any non-speculative label.
        ("mtp_first_index", 1, "mtp_first"),
        ("mtp_recurrent", 1, "mtp_recurrent"),
    ]
    assert stacks["mtp_first_index"].attn.full_index is True
    assert stacks["mtp_recurrent"].attn.full_index is False
    # Both passes read the layer's weights; only the first owns them.
    assert stacks["mtp_first_index"].distinct_instances == 1
    assert stacks["mtp_recurrent"].distinct_instances == 0
    assert stacks["dense_full_index"].ffn.__class__.__name__ == "DenseSwiGLU"
    assert stacks["sparse_initial_index_share"].ffn.__class__.__name__ == "MoE"
    assert stacks["dense_full_index"].attn.full_index is True
    assert stacks["sparse_initial_index_share"].attn.full_index is False
    assert stacks["sparse_cycle_full_index"].attn.full_index is True
    assert stacks["sparse_cycle_index_share"].attn.full_index is False
    assert stacks["dense_full_index"].attn.mla_cache_dtype_bytes == GLM_BF16_BYTES
    assert stacks["dense_full_index"].attn.index_cache_dtype_bytes == 1

    full_names = {group.name for group in stacks["dense_full_index"].attn.matmul_groups()}
    shared_names = {
        group.name for group in stacks["sparse_initial_index_share"].attn.matmul_groups()
    }
    assert {"indexer.q_proj", "indexer.wk", "indexer.weights_proj"} <= full_names
    assert not any(name.startswith("indexer.") for name in shared_names)
    assert {"q_absorb", "v_up", "o_proj"} <= shared_names


def test_glm52_hand_derived_params_and_decode_goldens():
    label = load_model(GLM52).label(Workload.causal_lm(decode=[4096], sampled=1))
    dense_full = GLM_ATTN_PARAMS + GLM_INDEX_PARAMS + GLM_DENSE_FFN_PARAMS
    sparse_share = GLM_ATTN_PARAMS + GLM_ROUTER_PARAMS + GLM_EXPERT_PARAMS + GLM_SHARED_PARAMS
    sparse_full = sparse_share + GLM_INDEX_PARAMS
    expected_total = (
        3 * dense_full
        + 3 * sparse_share
        + 18 * sparse_full
        + 54 * sparse_share
        + GLM_NORM_PARAMS
        + 2 * GLM_VOCAB * GLM_HIDDEN
    )
    expected_active_layers = (
        3 * (GLM_ATTN_PARAMS + GLM_INDEX_PARAMS + GLM_DENSE_FFN_PARAMS)
        + 3 * GLM_ATTN_PARAMS
        + 18 * (GLM_ATTN_PARAMS + GLM_INDEX_PARAMS)
        + 54 * GLM_ATTN_PARAMS
        + 75
        * (
            GLM_ROUTER_PARAMS
            + GLM_TOPK * (2 * GLM_MOE_INTERMEDIATE * GLM_HIDDEN + GLM_HIDDEN * GLM_MOE_INTERMEDIATE)
            + GLM_SHARED_PARAMS
        )
        + GLM_NORM_PARAMS
    )
    assert label.params["total"] == expected_total == 743_376_998_016
    assert label.params["activated"]["layers"] == expected_active_layers == 39_347_342_976
    assert label.params["activated"]["with_embed_head"] == 41_250_508_416
    assert label.params["breakdown"] == {
        "embedding": GLM_VOCAB * GLM_HIDDEN,
        "norm": GLM_NORM_PARAMS,
        "attn": GLM_ATTN_PARAMS * 78 + GLM_INDEX_PARAMS * 21,
        "ffn": GLM_DENSE_FFN_PARAMS * 3,
        "experts": GLM_EXPERT_PARAMS * 75,
        "shared": GLM_SHARED_PARAMS * 75,
        "router": GLM_ROUTER_PARAMS * 75,
        "lm_head": GLM_VOCAB * GLM_HIDDEN,
    }

    # Decode: 4096 causal pairs, 2048 selected keys, and 4095 cached keys.
    expected_proj = 2 * GLM_ATTN_PARAMS * 78 + 2 * GLM_INDEX_PARAMS * 21
    expected_internal = (
        2 * GLM_HEADS * (GLM_KV_LORA + GLM_QK_ROPE + GLM_KV_LORA) * GLM_INDEX_TOPK * 78
        + 2 * GLM_INDEX_HEADS * GLM_INDEX_DIM * 4096 * 21
    )
    expected_ffn = 2 * (
        GLM_DENSE_FFN_PARAMS * 3
        + GLM_TOPK
        * (2 * GLM_MOE_INTERMEDIATE * GLM_HIDDEN + GLM_HIDDEN * GLM_MOE_INTERMEDIATE)
        * 75
        + GLM_SHARED_PARAMS * 75
    )
    expected_router = 2 * GLM_ROUTER_PARAMS * 75
    assert label.flops["attn_proj"] == expected_proj == 26_136_674_304
    assert label.flops["attn_internal"] == expected_internal == 22_951_231_488
    assert label.flops["ffn"] == expected_ffn == 52_319_748_096
    assert label.flops["router"] == expected_router == 235_929_600
    assert label.flops["lm_head"] == 2 * GLM_HIDDEN * GLM_VOCAB
    assert label.bytes["kv"] == 195_469_056


def test_glm52_segments_and_holdouts_are_complete():
    model = load_model(GLM52)
    label = model.label(Workload.causal_lm(prefill=[(8, 0)], decode=[4096], sampled=2))
    names = {segment.name for segment in label.segments}
    assert {
        "dense_full_index.indexer.prefill",
        "dense_full_index.indexer.decode",
        "dense_full_index.attn.prefill",
        "dense_full_index.attn.decode",
        "dense_full_index.index_cache_append",
        "dense_full_index.mla_cache_append",
    } <= names
    assert not any(
        "indexer." in segment.name for segment in label.segments if "index_share" in segment.name
    )
    assert not any(segment.name.endswith(".kv_cache_append") for segment in label.segments)
    assert sum(segment.flops_total for segment in label.segments) == pytest.approx(
        label.flops_total
    )
    assert sum(segment.bytes_total for segment in label.segments) == pytest.approx(
        label.bytes_total
    )

    prefill = model.label(Workload.causal_lm(prefill=[(8, 0)], sampled=1))
    # The empty-prefix causal triangle is 8*9/2 = 36 pairs. The selected-key
    # count is the same short triangle because index_topk is 2048.
    assert (
        prefill.flops["attn_internal"]
        == (
            2 * GLM_INDEX_HEADS * GLM_INDEX_DIM * 36 * 21
            + 2 * GLM_HEADS * (GLM_KV_LORA + GLM_QK_ROPE + GLM_KV_LORA) * 36 * 78
        )
        == 397_246_464
    )
    assert (
        prefill.bytes["kv"]
        == (
            36 * (GLM_KV_LORA + GLM_QK_ROPE) * GLM_BF16_BYTES * 78
            + 8 * (GLM_KV_LORA + GLM_QK_ROPE) * GLM_BF16_BYTES * 78
            + 8 * (GLM_INDEX_DIM + 4) * 21
        )
        == 3_975_840
    )


# Real Qwen3.6-27B text_config: L=64, hidden=5120, intermediate=17408, vocab=248320,
# head_dim=256, num_qo=24, num_kv=4, attn_output_gate; GDN: v_heads=48, k_heads=16,
# d_k=d_v=128, conv_kernel=4. Hand-derived per-layer params:
#   full attn (gated GQA): qkv (24*256*2 + 2*4*256)=14336 *5120 + o 5120*(24*256)=6144
#                          = 73_400_320 + 31_457_280 = 104_857_600
#   linear GDN block: in_proj_qkv (2048*2+6144)=10240*5120 + z 6144*5120 + b/a 48*5120 (x2)
#                     + conv 10240*4 + out 5120*6144 = 115_875_840
#   dense MLP: 3*17408*5120 = 267_386_880 ; embed = lm_head = 248320*5120 = 1_271_398_400
Q36_FULL_ATTN = 104_857_600
# Packed projections plus the attention-owned A-log and dt-bias. The gated
# RMSNorm scale is accounted independently in the norm breakdown.
Q36_LINEAR_ATTN = 115_875_840 + 48 + 48
Q36_MLP = 267_386_880
VOCAB_Q36 = 248320
# RMSNorm scales: input + post-attention on every layer (2 * 5120), q/k norm on the
# 16 full layers (2 * 256), the GDN gated norm (128) on the 48 linear ones, and the
# final norm (5120): 655_360 + 8_192 + 6_144 + 5_120.
Q36_NORMS = 64 * 2 * 5120 + 16 * 2 * 256 + 48 * 128 + 5120  # 674_816


def test_qwen3_6_hybrid_stack():
    model = load_model(QWEN36)
    assert model.num_layers == 64
    by_tag = {stack.tag: stack for stack in model.layers}
    assert by_tag["linear"].count == 48
    assert type(by_tag["linear"].attn).__name__ == "GatedDeltaNet"
    assert by_tag["full"].count == 16
    assert by_tag["full"].attn.output_gate is True  # Qwen3.6 gated full attention


def test_qwen3_6_params_exact():
    label = load_model(QWEN36).label(Workload.causal_lm(decode=[4096], sampled=1))
    # Equals the text path of the Qwen3.8-27B checkpoint's safetensors headers, whose
    # text_config is the same: 2 * 1_271_398_400 + 7_239_766_528 + 17_112_760_320 + 674_816.
    assert label.params["total"] == 26_895_998_464  # "27B"
    # dense model: every layer param is activated, so activated == total minus embed/head.
    assert label.params["activated"]["layers"] == 24_353_201_664
    assert label.params["activated"]["with_embed_head"] == label.params["total"]
    breakdown = label.params["breakdown"]
    assert breakdown["attn"] == 48 * Q36_LINEAR_ATTN + 16 * Q36_FULL_ATTN  # 7_239_766_528
    assert breakdown["norm"] == Q36_NORMS
    assert breakdown["ffn"] == 64 * Q36_MLP  # 17_112_760_320
    assert breakdown["experts"] == 0 and breakdown["router"] == 0  # dense, not MoE
    assert breakdown["embedding"] == breakdown["lm_head"] == VOCAB_Q36 * 5120


def test_qwen3_6_matches_27b_card():
    label = load_model(QWEN36).label(Workload.causal_lm(decode=[1], sampled=1))
    assert label.params["total"] == pytest.approx(27e9, rel=0.01)


def test_qwen3_6_segments_roll_up():
    # the heterogeneous fold must still reconcile: Σ segment work == aggregate buckets.
    label = load_model(QWEN36).label(Workload.causal_lm(decode=[4096] * 32, sampled=32))
    assert sum(s.flops_total for s in label.segments) == pytest.approx(label.flops_total)
    assert sum(s.bytes_total for s in label.segments) == pytest.approx(label.bytes_total)


def test_collapsed_workload_preserves_linear_attention_state_transactions():
    """Geometry compression must retain recurrent-state read/write count."""
    model = load_model(QWEN36)
    reference = Workload.causal_lm(prefill=[(8, 0), (4, 8)], decode=[32, 64, 128])
    aggregate = Workload(
        matmul_tokens=reference.matmul_tokens,
        head_positions=reference.head_positions,
        attn=[
            AttnInteraction(1, 1, 0, "full", phase="prefill"),
            AttnInteraction(1, 1, 0, "full", phase="decode"),
        ],
        attention_step_count=len(reference.attn),
        attention_step_count_by_phase={"prefill": 2, "decode": 3},
        attention_tokens_by_phase={"prefill": 12, "decode": 3},
        prefill_stateful_requests=1,
    )

    reference_label = model.label(reference)
    aggregate_label = model.label(aggregate)
    state_names = {
        "linear.recurrent_state.prefill_read",
        "linear.recurrent_state.prefill_write",
        "linear.recurrent_state.decode_read",
        "linear.recurrent_state.decode_write",
        "linear.conv_state.prefill_read",
        "linear.conv_state.prefill_write",
        "linear.conv_state.decode_read",
        "linear.conv_state.decode_write",
    }
    assert sum(s.bytes_total for s in aggregate_label.segments if s.name in state_names) == sum(
        s.bytes_total for s in reference_label.segments if s.name in state_names
    )


def test_gdn_state_is_context_independent():
    model = load_model(QWEN36)
    short = {s.name: s for s in model.label(Workload.causal_lm(decode=[4096], sampled=1)).segments}
    long = {s.name: s for s in model.label(Workload.causal_lm(decode=[131072], sampled=1)).segments}
    # linear-attention recurrent state does NOT grow with context (its whole point)...
    state_suffixes = ("state.decode_read", "state.decode_write")
    assert sum(v.bytes for k, v in short.items() if k.endswith(state_suffixes)) == sum(
        v.bytes for k, v in long.items() if k.endswith(state_suffixes)
    )
    # ...while the full-attention KV cache does.
    assert long["full.attn.decode"].bytes > 10 * short["full.attn.decode"].bytes


def test_gdn_internal_flops_linear_and_state_scaling():
    from model.work.attention.linear import GatedDeltaNet

    gdn = GatedDeltaNet(
        hidden=5120,
        num_v_heads=48,
        num_k_heads=16,
        head_k_dim=128,
        head_v_dim=128,
        conv_kernel=4,
        state_dtype_bytes=4,
    )
    # O(T): 3 d_k·d_v products per (token, v-head) -> 6·num_v·d_k·d_v, linear in tokens.
    ten = Workload.causal_lm(decode=[4096] * 10, sampled=10)
    assert gdn.internal_flops(ten) == 6 * 48 * 128 * 128 * 10
    # fixed state per sequence (read+write), context-independent, scales with #sequences.
    one_short = Workload.causal_lm(decode=[128], sampled=1)
    one_long = Workload.causal_lm(decode=[1 << 17], sampled=1)
    state_and_conv = 48 * 128 * 128 * 4 + (2 * 16 * 128 + 48 * 128) * 4 * 2
    assert gdn.kv_bytes(one_short) == gdn.kv_bytes(one_long) == 2 * state_and_conv
    five = Workload.causal_lm(decode=[128] * 5, sampled=5)
    assert gdn.kv_bytes(five) == 5 * gdn.kv_bytes(one_short)


def _qwen_gdn() -> GatedDeltaNet:
    return GatedDeltaNet(
        hidden=2048,
        num_v_heads=32,
        num_k_heads=16,
        head_k_dim=128,
        head_v_dim=128,
        conv_kernel=4,
        state_dtype_bytes=4,
        activation_dtype_bytes=2,
    )


def test_workload_tracks_stateful_prefill_requests_and_legacy_default():
    fresh = Workload.causal_lm(prefill=[(128, 0)])
    stateful = Workload.causal_lm(prefill=[(64, 64)])
    decode = Workload.causal_lm(decode=[32, 64])
    mixed = Workload.causal_lm(prefill=[(3, 0), (4, 8)], decode=[32])
    assert fresh.prefill_stateful_requests == 0
    assert stateful.prefill_stateful_requests == 1
    assert decode.prefill_stateful_requests == 0
    assert mixed.prefill_stateful_requests == 1
    assert dict(mixed.attention_phases())["prefill"].prefill_stateful_requests == 1
    assert Workload(0, 0).prefill_stateful_requests == 0
    with pytest.raises(ValueError, match="non-negative integer"):
        Workload(0, 0, prefill_stateful_requests=-1)


def test_floors_stateful_prefill_axis_and_legacy_payload_default():
    totals = {
        "matmul_tokens": 65,
        "prefill_tokens": 64,
        "decode_passes": 1,
        "prefill_pairs": 64 * 129 - 64 * 63 // 2,
        "prefill_cached": 64,
        "decode_kv": 32,
        "prefill_requests": 1,
        "prefill_stateful_requests": 1,
    }
    assert work_floors._aggregate_workload(totals).prefill_stateful_requests == 1
    assert (
        work_floors._aggregate_workload(
            {k: v for k, v in totals.items() if k != "prefill_stateful_requests"}
        ).prefill_stateful_requests
        == 0
    )
    with pytest.raises(ValueError, match="cannot exceed"):
        work_floors._aggregate_workload({**totals, "prefill_stateful_requests": 2})
    with pytest.raises(ValueError, match="exact integer"):
        work_floors._aggregate_workload({**totals, "prefill_stateful_requests": 0.5})


def test_qwen_gdn_packed_groups_learned_weights_and_state_formula():
    gdn = _qwen_gdn()
    groups = {group.name: group for group in gdn.matmul_groups()}
    assert (groups["qkvz"].n, groups["qkvz"].k, groups["qkvz"].module) == (
        12288,
        2048,
        "linear_attn.in_proj_qkvz",
    )
    assert (groups["ba"].n, groups["ba"].k, groups["ba"].module) == (
        64,
        2048,
        "linear_attn.in_proj_ba",
    )
    assert (groups["conv1d"].n, groups["conv1d"].k, groups["conv1d"].module) == (
        8192,
        4,
        "linear_attn.conv1d",
    )
    assert (groups["out_proj"].n, groups["out_proj"].k) == (2048, 4096)
    assert [(w.name, w.elements, w.breakdown) for w in gdn.learned_weight_groups()] == [
        ("a_log", 32, "attn"),
        ("dt_bias", 32, "attn"),
        ("gated_norm", 128, "norm"),
    ]
    assert gdn.recurrent_state_bytes == 2_097_152
    assert gdn.convolution_state_bytes == 65_536
    unit = 2_097_152 + 65_536
    assert gdn.kv_bytes(Workload.causal_lm(prefill=[(3, 0)])) == unit
    assert gdn.kv_bytes(Workload.causal_lm(prefill=[(3, 8)])) == 2 * unit
    assert gdn.kv_bytes(Workload.causal_lm(decode=[32])) == 2 * unit
    assert gdn.kv_bytes(Workload.causal_lm(prefill=[(3, 0), (4, 8)], decode=[32, 64])) == 7 * unit
    assert gdn.internal_flops(Workload.causal_lm(decode=[32] * 5)) == 6 * 32 * 128 * 128 * 5


def test_gdn_weight_only_groups_add_params_and_bytes_but_no_flops():
    class EmptyFfn:
        def matmul_groups(self):
            return []

    gdn = _qwen_gdn()
    model = Model(
        name="test",
        hidden=2048,
        vocab=1,
        weight_dtype_bytes=2,
        tie_word_embeddings=True,
        layers=[LayerStack(gdn, EmptyFfn(), 30, "gdn")],
    )
    label = model.label(Workload.causal_lm(decode=[32], sampled=0))
    learned = [
        s for s in label.segments if s.name in {"gdn.a_log", "gdn.dt_bias", "gdn.gated_norm"}
    ]
    assert sum(s.bytes_total for s in learned) == 30 * 2 * (32 + 32 + 128)
    assert all(s.flops_total == 0 for s in learned)
    matrix_params = sum(g.total_params for g in gdn.matmul_groups())
    old_attn_classification = 30 * (matrix_params + 32 + 32 + 128)
    assert label.params["breakdown"]["attn"] == old_attn_classification - 3_840
    assert label.params["breakdown"]["norm"] == 3_840
    assert label.params["activated"]["layers"] == 30 * (matrix_params + 32 + 32 + 128)


def test_gdn_packed_quant_scale_is_counted_once():
    class EmptyFfn:
        def matmul_groups(self):
            return []

    raw = json.loads(
        (Path(__file__).resolve().parents[1] / "model/config/qwen3_6_35b_a3b_fp8.json").read_text()
    )
    model = Model(
        name="test",
        hidden=2048,
        vocab=1,
        weight_dtype_bytes=2,
        tie_word_embeddings=True,
        layers=[LayerStack(_qwen_gdn(), EmptyFfn(), 1, "gdn")],
        quant=parse_quantization_config(raw),
        master_dtype="bfloat16",
    )
    label = model.label(Workload.causal_lm(decode=[32], sampled=0))
    qkvz = next(segment for segment in label.segments if segment.name == "gdn.qkvz")
    expected_bytes = 12_288 * 2_048 + 4 * (12_288 // 128) * (2_048 // 128)
    assert qkvz.bytes_total == expected_bytes
    assert qkvz.compute_dtype == "fp8"
    assert not any(segment.name in {"gdn.qkv", "gdn.z"} for segment in label.segments)


# Qwen3.6-35B-A3B independent checkpoint arithmetic. Converted matrices carry
# one FP32 scale per 128x128 block; checkpoint-excluded matrices remain BF16.
def _qwen36_fp8_matrix_bytes(n: int, k: int) -> int:
    return n * k + 4 * math.ceil(n / 128) * math.ceil(k / 128)


def _qwen36_bf16_matrix_bytes(n: int, k: int) -> int:
    return 2 * n * k


def _qwen36_expected_weight_bytes(tokens: int) -> float:
    # G/F include their mechanism-specific learned vectors and external norms.
    gdn = 33_898_880
    gated_gqa = 27_278_848
    fixed_moe = 4_199_168  # router and shared expert; routed experts are the run's
    return (
        30 * gdn
        + 10 * gated_gqa
        + 40 * fixed_moe
        + 4096 * min(tokens, 248_320)
        + 2 * 2048 * 248_320
        + 4096
    )


# Qwen3.8-27B-NVFP4: the Qwen3.6-27B text model under ModelOpt MIXED_PRECISION.
# Its checkpoint's `quantized_layers` stores the GDN in_proj_qkv / in_proj_z /
# out_proj and the full-attention q/k/v/o_proj as FP8 E4M3 with one FP32 scale per
# tensor, the MLP gate/up/down_proj and lm_head as NVFP4 (E2M1 + one E4M3 scale per
# 16 weights), and leaves in_proj_b/a, conv1d, the norms and the embedding BF16.
QWEN38 = Path(__file__).resolve().parents[1] / "model" / "config" / "qwen3_8_27b_nvfp4.json"


def _fp8_tensor_bytes(n: int, k: int) -> int:
    return n * k + 4


def _nvfp4_bytes(n: int, k: int) -> int:
    return n * k // 2 + n * k // 16


# Per-layer compulsory weight bytes (hidden 5120; GDN q/k 2048, v/z 6144, 48 heads;
# gated GQA q+gate 12288, k/v 1024, o input 6144; MLP 17408):
Q38_GDN_BYTES = (
    _fp8_tensor_bytes(2 * 2048 + 2 * 6144, 5120)  # in_proj_qkvz      83_886_084
    + 2 * 96 * 5120  # in_proj_ba, BF16                                  983_040
    + 2 * 10240 * 4  # conv1d, BF16                                       81_920
    + _fp8_tensor_bytes(5120, 6144)  # out_proj                       31_457_284
    + 2 * (48 + 48 + 128)  # A_log, dt_bias, gated norm                      448
    + 2 * 2 * 5120  # input + post-attention norms                        20_480
)  # 116_429_256
Q38_GQA_BYTES = (
    _fp8_tensor_bytes(12288 + 1024 + 1024, 5120)  # qkv_proj          73_400_324
    + _fp8_tensor_bytes(5120, 6144)  # o_proj                         31_457_284
    + 2 * 2 * 256  # q/k norms                                             1_024
    + 2 * 2 * 5120  # input + post-attention norms                        20_480
)  # 104_879_112
Q38_MLP_BYTES = _nvfp4_bytes(2 * 17408, 5120) + _nvfp4_bytes(5120, 17408)  # 150_405_120
Q38_LM_HEAD_BYTES = _nvfp4_bytes(248_320, 5120)  # 715_161_600
# Per-token matmul FLOPs by precision (2 * n * k per weight, summed over layers):
Q38_FP8_FLOPS = 2 * 48 * (16384 * 5120 + 5120 * 6144) + 2 * 16 * (14336 * 5120 + 5120 * 6144)
Q38_FP4_FLOPS = 2 * 64 * 3 * 17408 * 5120
Q38_BF16_MATMUL_FLOPS = 2 * 48 * (96 * 5120 + 10240 * 4)
Q38_LM_HEAD_FLOPS = 2 * 248_320 * 5120


@pytest.fixture(scope="module")
def qwen38():
    return load_model(QWEN38)


def test_qwen38_is_the_qwen36_text_model_under_a_quantization_config(qwen38):
    raw, twin = json.loads(QWEN38.read_text()), json.loads(QWEN36.read_text())
    assert raw["architectures"] == ["Qwen3_5ForConditionalGeneration"]
    assert raw["text_config"] == twin["text_config"]
    assert raw["quantization_config"]["quant_algo"] == "MIXED_PRECISION"
    wl = Workload.causal_lm(prefill=[(512, 1024)], decode=[4096] * 8, sampled=9)
    quantized, bf16 = qwen38.label(wl), load_model(QWEN36).label(wl)
    # Precision changes what a weight costs to read and where it computes, not how
    # many parameters or FLOPs the model has.
    assert quantized.params == bf16.params
    assert quantized.params["total"] == 26_895_998_464
    assert quantized.flops == bf16.flops
    assert quantized.bytes["kv"] == bf16.bytes["kv"]


def test_qwen38_mixed_precision_follows_the_checkpoint_module_by_module(qwen38):
    label = qwen38.label(Workload.causal_lm(decode=[4096], sampled=1))
    dtypes = {segment.name: segment.compute_dtype for segment in label.segments}
    for name in ("linear.qkvz", "linear.out_proj", "full.qkv", "full.o"):
        assert dtypes[name] == "fp8"
    for name in ("linear.gate_up", "linear.down", "full.gate_up", "full.down", "lm_head"):
        assert dtypes[name] == "fp4"
    for name in ("linear.ba", "linear.conv1d", "embedding", "full.attn.decode"):
        assert dtypes[name] == "bf16"
    # The checkpoint's MTP layer (`mtp.*`, ignored and unlisted) is not part of the label.
    assert not any(module.startswith("mtp") for module in qwen38.quant.converted_prefixes)


def test_mixed_precision_resolves_per_layer_type_and_fused_shards():
    def config(layers: dict, ignore=()):
        return {
            "quantization_config": {
                "quant_method": "modelopt",
                "quant_algo": "MIXED_PRECISION",
                "ignore": list(ignore),
                "quantized_layers": layers,
            }
        }

    fp8, nvfp4 = {"quant_algo": "FP8"}, {"quant_algo": "NVFP4", "group_size": 16}
    kinds = ["linear", "full"]
    layers = {
        "model.language_model.layers.0.linear_attn.out_proj": fp8,
        "model.language_model.layers.0.mlp.up_proj": nvfp4,
        "model.language_model.layers.0.mlp.gate_proj": nvfp4,
        "model.language_model.layers.1.self_attn.q_proj": fp8,
        "model.language_model.layers.1.self_attn.k_proj": fp8,
        "model.language_model.layers.1.mlp.up_proj": nvfp4,
        "model.language_model.layers.1.mlp.gate_proj": nvfp4,
        "model.language_model.layers.2.mlp.up_proj": fp8,  # past the body: an MTP layer
        "mtp.layers.0.mlp.up_proj": fp8,  # excluded by `ignore`
    }
    packed = {"qkv_proj": ("q_proj", "k_proj"), "gate_up_proj": ("gate_proj", "up_proj")}
    with pytest.raises(ValueError, match="layer schedule"):
        parse_quantization_config(config(layers))
    quant = parse_quantization_config(
        config(layers, ignore=["mtp*"]), layer_types=kinds, packed_modules=packed
    )
    assert quant.converted_prefixes == {
        "linear_attn.out_proj",
        "self_attn.qkv_proj",
        "mlp.gate_up_proj",
    }
    assert quant.compute_dtype == "fp4"
    assert quant.scheme_for("mlp.gate_up_proj").scale_bytes(32, 64) == 32 * 4
    assert quant.scheme_for("self_attn.qkv_proj").compute_dtype == "fp8"
    assert quant.scheme_for("self_attn.qkv_proj").scale_bytes(32, 64) == 4
    assert not quant.is_converted("linear_attn.in_proj_ba")

    def refused(entries: dict, match: str, layer_types=kinds) -> None:
        with pytest.raises(ValueError, match=match):
            parse_quantization_config(
                config(entries), layer_types=layer_types, packed_modules=packed
            )

    prefix = "model.language_model.layers"
    # One q/k shard listed, or the two stored differently: no single fused matrix.
    refused({f"{prefix}.1.self_attn.q_proj": fp8}, "one algorithm")
    refused(
        {f"{prefix}.1.self_attn.q_proj": fp8, f"{prefix}.1.self_attn.k_proj": nvfp4},
        "one algorithm",
    )
    # Two layers of one kind, or two kinds sharing the MLP, quantized differently.
    refused({f"{prefix}.0.mlp.down_proj": fp8}, "layer 1 differently", ["linear", "linear"])
    refused({f"{prefix}.0.mlp.down_proj": fp8, f"{prefix}.1.mlp.down_proj": nvfp4}, "across")
    refused({"lm_head": {"quant_algo": "W4A16_NVFP4"}}, "W4A16_NVFP4")


def test_qwen38_decode_weight_bytes_and_precision_split(qwen38):
    label = qwen38.label(Workload.causal_lm(decode=[4096] * 256, sampled=256))
    embedding_rows = 256 * 5120 * 2
    final_norm = 5120 * 2
    assert label.bytes["weights"] == (
        48 * Q38_GDN_BYTES
        + 16 * Q38_GQA_BYTES
        + 64 * Q38_MLP_BYTES
        + final_norm
        + embedding_rows
        + Q38_LM_HEAD_BYTES
    )  # 17_610_391_040
    flops_by_dtype: dict[str, float] = {}
    for segment in label.segments:
        if segment.bucket != "attn_internal":
            flops_by_dtype[segment.compute_dtype] = (
                flops_by_dtype.get(segment.compute_dtype, 0.0) + segment.flops_total
            )
    assert flops_by_dtype == {
        "fp8": 256 * Q38_FP8_FLOPS,
        "fp4": 256 * (Q38_FP4_FLOPS + Q38_LM_HEAD_FLOPS),
        "bf16": 256 * Q38_BF16_MATMUL_FLOPS,
    }


def test_qwen38_prefill_work_goldens(qwen38):
    tokens = 8192
    label = qwen38.label(Workload.causal_lm(prefill=[(tokens, 0)], sampled=1))
    assert label.flops["attn_proj"] == tokens * (Q38_FP8_FLOPS + Q38_BF16_MATMUL_FLOPS)
    assert label.flops["ffn"] == tokens * Q38_FP4_FLOPS
    assert label.flops["lm_head"] == Q38_LM_HEAD_FLOPS
    causal_pairs = tokens * (tokens + 1) // 2
    assert label.flops["attn_internal"] == (
        16 * 2 * 24 * (256 + 256) * causal_pairs  # gated GQA, QK^T + PV per pair
        + 48 * 6 * 48 * 128 * 128 * tokens  # GDN delta rule, O(T)
    )
    # A fresh request reads no state; it writes its GQA K/V (config-declared BF16)
    # and each GDN layer's FP32 recurrent and BF16 conv state once.
    assert label.bytes["kv"] == (
        16 * tokens * 4 * (256 + 256) * 2 + 48 * (48 * 128 * 128 * 4 + 10240 * 4 * 2)
    )


def test_qwen38_floors_label_the_served_fp8_kv_cache_under_the_fp4_arch(qwen38, tmp_path):
    """vLLM serves the checkpoint with `--kv-cache-dtype fp8`, which config.json does
    not state: the arch fixes it, so the floors halve the GQA K/V bytes and run the
    prefill attention math on FP8 queries and keys. GDN state keeps its own dtype."""
    arch = "qwen35_vllm_nvfp4_gdn_dense"
    raw = json.loads(QWEN38.read_text())
    group = {
        "gpu": "NVIDIA B200",
        "arch": {"type": arch, "model_config": str(QWEN38), "fp8": False},
    }
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / "params.json").write_text(
        json.dumps({"pools": {"main": {"groups": [group]}}})
    )
    spec = work_floors._pool_specs(tmp_path)["main"]
    assert spec["arch_quant_dtype"] == "fp4"
    served = work_floors._model_for_spec(spec)
    # The mixed scheme (NVFP4 MLPs + lm_head, FP8 projections) matches the FP4 arch
    # without an `fp8` flag; an `fp8` flag would claim a uniformly FP8 model.
    assert served.quant.compute_dtypes == {"fp4", "fp8"}
    work_floors._check_precision(served, spec)
    with pytest.raises(ValueError, match="declares fp4\\+fp8 quantized compute"):
        work_floors._check_precision(served, {**spec, "arch_fp8": True, "arch_quant_dtype": "fp8"})
    # The compute dtype alone needs no builder: the config states its layer_types.
    assert parse_quantization_config(raw).compute_dtype == "fp4"

    linear, full = (stack.attn for stack in served.layers)
    assert linear == qwen38.layers[0].attn
    assert (full.kv_dtype_bytes, full.prefill_compute_dtype) == (1.0, "fp8")
    wl = Workload.causal_lm(prefill=[(512, 0)], decode=[4096], sampled=2)
    rows = {segment.name: segment for segment in served.label(wl).segments}
    base = {segment.name: segment for segment in qwen38.label(wl).segments}
    kv_entry = 4 * (256 + 256)  # one token at one layer, FP8
    assert rows["full.attn.decode"].bytes_total == 16 * 4095 * kv_entry
    assert rows["full.kv_cache_append"].bytes_total == 16 * (512 + 1) * kv_entry
    assert rows["full.attn.prefill"].compute_dtype == "fp8"
    assert rows["full.attn.decode"].compute_dtype == "bf16"
    for name in base:
        if not name.startswith("full.attn") and name != "full.kv_cache_append":
            assert rows[name] == base[name], name


def test_qwen38_location_map_consumes_every_semantic_once(qwen38):
    live = _rows_by_calls(
        "qwen35",
        "qwen35_vllm_nvfp4_gdn_dense",
        qwen38.label(Workload.causal_lm(decode=[4096] * 3, sampled=3)),
        qwen38.label(Workload.causal_lm(prefill=[(2048, 0)], decode=[300], sampled=2)),
    )
    # The first input norm consumes the embedding gather (the arch has no embedding leaf).
    assert _rows_of_call(live, "input_norm") == [
        ["embedding", "linear.input_norm", "full.input_norm"]
    ]
    assert _rows_of_call(live, "gdn.qkvz_proj") == [["linear.qkvz"]]
    assert _rows_of_call(live, "lm_head") == [["lm_head"]]


@pytest.fixture(scope="module")
def qwen36_moe():
    return load_model(QWEN36_MOE)


def test_qwen36_moe_registry_geometry_schedule_and_quantization(qwen36_moe):
    from model.work.models import qwen3_6, qwen3_6_moe

    assert REGISTRY["Qwen3_5MoeForConditionalGeneration"] is qwen3_6_moe.build
    assert REGISTRY["Qwen3_5ForConditionalGeneration"] is qwen3_6.build
    assert qwen36_moe.name == "Qwen3_5MoeForConditionalGeneration"
    assert qwen36_moe.hidden == 2048
    assert qwen36_moe.vocab == 248_320
    assert qwen36_moe.tie_word_embeddings is False
    assert qwen36_moe.master_dtype == "bf16"
    assert qwen36_moe.quant.compute_dtype == "fp8"
    assert qwen36_moe.quant.block_shape == (128, 128)
    assert [(stack.tag, stack.count) for stack in qwen36_moe.layers] == [
        ("gdn", 30),
        ("gated_gqa", 10),
    ]
    gdn, gated_gqa = (stack.attn for stack in qwen36_moe.layers)
    assert (
        gdn.num_k_heads,
        gdn.num_v_heads,
        gdn.head_k_dim,
        gdn.head_v_dim,
        gdn.conv_kernel,
        gdn.state_dtype_bytes,
    ) == (16, 32, 128, 128, 4, 4)
    assert (
        gated_gqa.num_qo_heads,
        gated_gqa.num_kv_heads,
        gated_gqa.head_dim,
        gated_gqa.output_gate,
        gated_gqa.kv_dtype_bytes,
    ) == (16, 2, 256, True, 2)
    for stack in qwen36_moe.layers:
        assert stack.ffn.moe_intermediate == 512
        assert stack.ffn.num_experts == 256
        assert stack.ffn.top_k == 8
        assert stack.ffn.shared_intermediate == 512
        assert stack.ffn.shared_module == "shared_expert"
        assert stack.ffn.shared_gate is True
    # The nested checkpoint also contains vision and MTP metadata, but this
    # text-only accountant has exactly the two 40-layer text stacks above.
    assert qwen36_moe.num_layers == 40


def test_qwen36_moe_schedule_is_explicit_and_position_checked():
    raw = json.loads(QWEN36_MOE.read_text())
    missing = json.loads(json.dumps(raw))
    missing["text_config"].pop("layer_types")
    with pytest.raises(ValueError, match="explicit 40-entry"):
        build_model(missing)

    short = json.loads(json.dumps(raw))
    short["text_config"]["layer_types"].pop()
    with pytest.raises(ValueError, match="explicit 40-entry"):
        build_model(short)

    misplaced = json.loads(json.dumps(raw))
    misplaced["text_config"]["layer_types"][2:4] = ["full_attention", "linear_attention"]
    with pytest.raises(ValueError, match="three linear then one full"):
        build_model(misplaced)

    wrong_count = json.loads(json.dumps(raw))
    wrong_count["text_config"]["num_hidden_layers"] = 39
    with pytest.raises(ValueError, match="num_hidden_layers=40"):
        build_model(wrong_count)


def test_qwen36_moe_exact_parameter_inventory_and_subprocess_contract(qwen36_moe):
    label = qwen36_moe.label(Workload.causal_lm(decode=[4096], sampled=1))
    # Literal checkpoint inventory: I/O tables + attention + norm vectors +
    # all 256 routed experts + shared path + router, over 30/10 layers.
    embedding = lm_head = 248_320 * 2048
    gdn_attn = 30 * (12_288 * 2048 + 64 * 2048 + 8192 * 4 + 2048 * 4096 + 32 + 32)
    gated_gqa_attn = 10 * (9216 * 2048 + 2048 * 4096)
    norms = 30 * 128 + 30 * 2 * 2048 + 10 * (2 * 2048 + 2 * 256) + 2048
    expert_matrix = 1024 * 2048 + 2048 * 512
    experts = 40 * 256 * expert_matrix
    shared = 40 * (expert_matrix + 2048)
    router = 40 * 256 * 2048
    expected_breakdown = {
        "embedding": embedding,
        "norm": norms,
        "attn": gdn_attn + gated_gqa_attn,
        "ffn": 0,
        "experts": experts,
        "shared": shared,
        "router": router,
        "lm_head": lm_head,
    }
    assert expected_breakdown == {
        "embedding": 508_559_360,
        "norm": 174_848,
        "attn": 1_284_179_840,
        "ffn": 0,
        "experts": 32_212_254_720,
        "shared": 125_911_040,
        "router": 20_971_520,
        "lm_head": 508_559_360,
    }
    assert label.params["breakdown"] == expected_breakdown
    assert sum(expected_breakdown.values()) == 34_660_610_688
    activated_layers = (
        expected_breakdown["attn"]
        + expected_breakdown["norm"]
        + 40 * 8 * expert_matrix
        + expected_breakdown["shared"]
        + expected_breakdown["router"]
    )
    assert activated_layers == 2_437_870_208
    assert label.params == {
        "total": 34_660_610_688,
        "activated": {
            "layers": 2_437_870_208,
            "with_embed_head": 3_454_988_928,
        },
        "breakdown": expected_breakdown,
    }
    assert compute_parameter_counts(QWEN36_MOE) == {
        "total": 34_660_610_688,
        "active": 3_454_988_928,
        "active_layers": 2_437_870_208,
        "active_definition": "with_embed_head",
    }


def test_qwen36_moe_prefill_and_decode_work_goldens(qwen36_moe):
    prefill = qwen36_moe.label(Workload.causal_lm(prefill=[(128, 0)], sampled=1))
    assert prefill.flops == {
        "attn_proj": 328_749_547_520,
        "attn_internal": 13_432_258_560,
        "ffn": 289_931_264_000,
        "router": 5_368_709_120,
        "lm_head": 1_017_118_720,
    }
    assert prefill.flops_total == 638_498_897_920
    assert prefill.bytes["kv"] == 64_880_640 + 2_621_440 == 67_502_080
    assert prefill.bytes["weights"] == _qwen36_expected_weight_bytes(128) == 2_475_368_704

    decode = qwen36_moe.label(Workload.causal_lm(decode=[4096], sampled=1))
    assert decode.flops == {
        "attn_proj": 2_568_355_840,
        "attn_internal": 765_460_480,
        "ffn": 2_265_088_000,
        "router": 41_943_040,
        "lm_head": 1_017_118_720,
    }
    assert decode.flops_total == 6_657_966_080
    assert decode.bytes["kv"] == 129_761_280 + 83_886_080 == 213_647_360
    assert decode.bytes["weights"] == _qwen36_expected_weight_bytes(1) == 2_474_848_512


def test_qwen36_moe_weight_formulas_and_precision_exclusions(qwen36_moe):
    assert _qwen36_fp8_matrix_bytes(12_288, 2048) == 25_171_968
    assert _qwen36_bf16_matrix_bytes(64, 2048) == 262_144
    # Fixed per-layer byte formulas, independently expanded from checkpoint math.
    gdn = (
        _qwen36_fp8_matrix_bytes(12_288, 2048)
        + _qwen36_bf16_matrix_bytes(64, 2048)
        + _qwen36_bf16_matrix_bytes(8192, 4)
        + _qwen36_fp8_matrix_bytes(2048, 4096)
        + 2 * (32 + 32 + 128 + 2 * 2048)
    )
    gated_gqa = (
        _qwen36_fp8_matrix_bytes(9216, 2048)
        + _qwen36_fp8_matrix_bytes(2048, 4096)
        + 2 * (2 * 2048 + 2 * 256)
    )
    fixed_moe = (
        _qwen36_bf16_matrix_bytes(256, 2048)
        + _qwen36_fp8_matrix_bytes(1024, 2048)
        + _qwen36_fp8_matrix_bytes(2048, 512)
        + _qwen36_bf16_matrix_bytes(1, 2048)
    )
    routed_expert = _qwen36_fp8_matrix_bytes(1024, 2048) + _qwen36_fp8_matrix_bytes(2048, 512)
    assert (gdn, gated_gqa, fixed_moe, routed_expert) == (
        33_898_880,
        27_278_848,
        4_199_168,
        3_146_496,
    )

    by_tag = {stack.tag: stack for stack in qwen36_moe.layers}
    gdn_groups = {group.name: group for group in by_tag["gdn"].attn.matmul_groups()}
    gqa_groups = {group.name: group for group in by_tag["gated_gqa"].attn.matmul_groups()}
    moe_groups = {group.name: group for group in by_tag["gdn"].ffn.matmul_groups()}
    assert {
        name for name, group in gdn_groups.items() if qwen36_moe.quant.is_converted(group.module)
    } == {
        "qkvz",
        "out_proj",
    }
    assert {
        name
        for name, group in gdn_groups.items()
        if not qwen36_moe.quant.is_converted(group.module)
    } == {
        "ba",
        "conv1d",
    }
    assert all(qwen36_moe.quant.is_converted(group.module) for group in gqa_groups.values())
    assert {
        name
        for name, group in moe_groups.items()
        if not qwen36_moe.quant.is_converted(group.module)
    } == {
        "router",
        "shared_gate",
    }
    assert all(
        qwen36_moe.quant.is_converted(moe_groups[name].module)
        for name in ("expert_gate_up", "expert_down", "shared_gate_up", "shared_down")
    )


def test_qwen36_moe_semantic_names_roll_up_and_sampled_head(qwen36_moe):
    prefill = qwen36_moe.label(Workload.causal_lm(prefill=[(128, 0)], sampled=1))
    names = {segment.name for segment in prefill.segments}
    assert names == {
        "gdn.qkvz",
        "gdn.ba",
        "gdn.conv1d",
        "gdn.out_proj",
        "gdn.router",
        "gdn.expert_gate_up",
        "gdn.expert_down",
        "gdn.shared_gate_up",
        "gdn.shared_down",
        "gdn.shared_gate",
        "gdn.a_log",
        "gdn.dt_bias",
        "gdn.gated_norm",
        "gdn.attn.prefill",
        "gdn.attn.decode",
        "gdn.recurrent_state.prefill_read",
        "gdn.recurrent_state.prefill_write",
        "gdn.recurrent_state.decode_read",
        "gdn.recurrent_state.decode_write",
        "gdn.conv_state.prefill_read",
        "gdn.conv_state.prefill_write",
        "gdn.conv_state.decode_read",
        "gdn.conv_state.decode_write",
        "gated_gqa.qkv",
        "gated_gqa.o",
        "gated_gqa.router",
        "gated_gqa.expert_gate_up",
        "gated_gqa.expert_down",
        "gated_gqa.shared_gate_up",
        "gated_gqa.shared_down",
        "gated_gqa.shared_gate",
        "gated_gqa.attn.prefill",
        "gated_gqa.attn.decode",
        "gated_gqa.kv_cache_append",
        "gdn.input_norm",
        "gdn.post_norm",
        "gated_gqa.input_norm",
        "gated_gqa.q_norm",
        "gated_gqa.k_norm",
        "gated_gqa.post_norm",
        "final_norm",
        "embedding",
        "lm_head",
    }
    segment_dtypes = {segment.name: segment.compute_dtype for segment in prefill.segments}
    assert segment_dtypes["gdn.qkvz"] == "fp8"
    assert segment_dtypes["gdn.out_proj"] == "fp8"
    for name in (
        "gdn.ba",
        "gdn.conv1d",
        "gdn.router",
        "gdn.shared_gate",
        "gdn.input_norm",
        "gdn.gated_norm",
        "final_norm",
        "embedding",
        "lm_head",
    ):
        assert segment_dtypes[name] == "bf16"
    assert sum(segment.flops_total for segment in prefill.segments) == prefill.flops_total
    assert sum(segment.bytes_total for segment in prefill.segments) == pytest.approx(
        prefill.bytes_total
    )
    assert next(segment for segment in prefill.segments if segment.name == "lm_head").flops == (
        2 * 2048 * 248_320
    )
    decode = qwen36_moe.label(Workload.causal_lm(decode=[4096], sampled=1))
    assert next(segment for segment in decode.segments if segment.name == "lm_head").flops == (
        2 * 2048 * 248_320
    )
    norm = next(segment for segment in decode.segments if segment.name == "final_norm")
    assert norm.flops_total == 0
    assert norm.bytes_total == 4096


def test_qwen36_local_location_map_consumes_mixed_semantics_exactly_once(qwen36_moe):
    mixed = qwen36_moe.label(
        Workload.causal_lm(
            prefill=[(64, 64), (64, 0)],
            decode=[32] * 8,
            sampled=10,
        )
    )
    segment_names = [segment.name for segment in mixed.segments]
    assert len(segment_names) == len(set(segment_names)) == 43
    assert sum(segment.flops_total for segment in mixed.segments) == mixed.flops_total
    assert sum(segment.bytes_total for segment in mixed.segments) == pytest.approx(
        mixed.bytes_total
    )
    live = _rows_by_calls("qwen36_local", "qwen36_local", mixed)
    # Both layer kinds run one MoE, so one slot carries both kinds' rows.
    for row in ("router", "expert_gate_up", "expert_down", "shared_gate_up", "shared_gate"):
        assert [f"gdn.{row}", f"gated_gqa.{row}"] in [rows for _, rows in live]
    # Scale multiplicity lives on semantic Segment.count, never duplicate map rows.
    assert [(stack.tag, stack.count) for stack in qwen36_moe.layers] == [
        ("gdn", 30),
        ("gated_gqa", 10),
    ]
    segments = {segment.name: segment for segment in mixed.segments}
    assert segments["gdn.router"].count == 30
    assert segments["gated_gqa.router"].count == 10


def test_moe_shared_scalar_gate_is_opt_in():
    base = MoE(2048, 512, 256, 8, shared_intermediate=512, shared_module="shared_expert")
    assert "shared_gate" not in {g.name for g in base.matmul_groups()}
    enabled = MoE(
        2048,
        512,
        256,
        8,
        shared_intermediate=512,
        shared_module="shared_expert",
        shared_gate=True,
    )
    gate = next(g for g in enabled.matmul_groups() if g.name == "shared_gate")
    assert (gate.n, gate.k, gate.module, gate.bucket) == (
        1,
        2048,
        "mlp.shared_expert_gate",
        "shared_expert",
    )
    with pytest.raises(ValueError, match="requires shared_intermediate"):
        MoE(2048, 512, 256, 8, shared_gate=True).matmul_groups()


def test_nested_quantization_paths_preserve_component_boundaries():
    raw = json.loads(
        (Path(__file__).resolve().parents[1] / "model/config/qwen3_6_35b_a3b_fp8.json").read_text()
    )
    quant = parse_quantization_config(raw)
    assert quant is not None
    for module in (
        "linear_attn.in_proj_ba",
        "linear_attn.conv1d",
        "mlp.gate",
        "mlp.shared_expert_gate",
        "lm_head",
        "embed_tokens",
    ):
        assert not quant.is_converted(module)
    assert quant.is_converted("linear_attn.in_proj_qkvz")
    assert quant.is_converted("linear_attn.out_proj")
    assert quant.is_converted("mlp.experts.gate_up_proj")
    # Legacy model.layers paths still normalize, and component matching must not
    # make `mlp.gate` exclude `mlp.gate_proj`.
    legacy = parse_quantization_config(
        {
            "quantization_config": {
                "quant_method": "fp8",
                "modules_to_not_convert": ["model.layers.7.mlp.gate"],
            }
        }
    )
    assert not legacy.is_converted("mlp.gate")
    assert legacy.is_converted("mlp.gate_proj")


def test_memoized_conversion_answers_repeat_and_leave_scheme_identity_alone():
    raw = {
        "quantization_config": {
            "quant_method": "fp8",
            "modules_to_not_convert": ["model.layers.7.mlp.gate"],
        }
    }
    queried, fresh = parse_quantization_config(raw), parse_quantization_config(raw)
    for _ in range(2):
        assert not queried.is_converted("mlp.gate")
        assert not queried.is_converted("mlp.gate.e_score_correction_bias")
        assert queried.is_converted("mlp.gate_proj")
    # The memo is a cache, not part of the scheme: a queried scheme still equals
    # and hashes like one that answered nothing.
    assert queried == fresh
    assert hash(queried) == hash(fresh)


def test_gated_attention_doubles_q_projection():
    from model.work.attention.gqa import GQA

    plain = GQA(hidden=5120, num_qo_heads=24, num_kv_heads=4, head_dim=256, kv_dtype_bytes=2.0)
    gated = GQA(
        hidden=5120,
        num_qo_heads=24,
        num_kv_heads=4,
        head_dim=256,
        kv_dtype_bytes=2.0,
        output_gate=True,
    )
    qkv_plain = next(g for g in plain.matmul_groups() if g.name == "qkv")
    qkv_gated = next(g for g in gated.matmul_groups() if g.name == "qkv")
    assert qkv_plain.n == (24 + 2 * 4) * 256  # 8192
    assert qkv_gated.n == qkv_plain.n + 24 * 256  # + output gate on the q side = 14336


# --------------------------------------------------------------------------- #
# Mixed precision: a quantized checkpoint's weight bytes and per-segment peaks
# --------------------------------------------------------------------------- #

GLM52_FP8 = Path(__file__).resolve().parents[1] / "model" / "config" / "glm52_fp8.json"
GLM52_NVFP4 = Path(__file__).resolve().parents[1] / "model" / "config" / "glm52_nvfp4.json"
QWEN3_235B_A22B = Path(__file__).resolve().parents[1] / "model" / "config" / "qwen3_235b.json"
QWEN3_235B_A22B_FP8 = (
    Path(__file__).resolve().parents[1] / "model" / "config" / "qwen3_235b_fp8.json"
)

# A large prefill: the checkpoint-reconcile tests add every routed expert's
# weights (`_routed_expert_bytes`), which the label leaves to the run.
FULL_LOAD = Workload.causal_lm(prefill=[(1_000_000, 0)], sampled=1)


@pytest.mark.parametrize(
    ("bf16_path", "fp8_path"),
    [
        (GLM52, GLM52_FP8),
        (QWEN3_235B_A22B, QWEN3_235B_A22B_FP8),
    ],
)
def test_fp8_config_differs_from_its_bf16_twin_by_exactly_one_key(bf16_path, fp8_path):
    """Both files are verbatim HF downloads; the FP8 repo adds only the quant block.

    If either side is ever hand-edited, or upstream changes one and not the other,
    this drifts and the pair no longer describes the same model.
    """
    bf16 = json.loads(bf16_path.read_text())
    fp8 = json.loads(fp8_path.read_text())
    quantization = fp8.pop("quantization_config")
    assert fp8 == bf16
    assert quantization["quant_method"] == "fp8"
    assert quantization["fmt"] == "e4m3"
    assert quantization["weight_block_size"] == [128, 128]


def test_glm52_fp8_weight_bytes_are_half_the_bf16_checkpoint():
    """The strongest independent check: predict the FP8 byte total from scratch.

    741.35e9 converted weights at one byte + their FP32 block scales + the 2.03e9
    parameters the checkpoint declines to convert at two bytes. Cross-checked
    against the published `total_size` of 755,617,140,416 bytes minus the MTP
    layer this non-speculative workload does not run (~9.96e9) = 745.7e9.

    `FULL_LOAD` carries no draft stage, so the prediction walks the body stacks
    only — the same stacks `label` charged.
    """
    fp8 = load_model(GLM52_FP8)
    bf16 = load_model(GLM52)
    fp8_label = fp8.label(FULL_LOAD)
    bf16_label = bf16.label(FULL_LOAD)

    converted = not_converted = 0
    for stack in fp8.layers:
        if stack.stage is not None:
            continue
        for group in (*stack.attn.matmul_groups(), *stack.ffn.matmul_groups()):
            params = group.total_params * stack.count
            if fp8.quant.is_converted(group.module):
                converted += params
            else:
                not_converted += params
    norm_params = sum(norm.elements * norm.count for norm in fp8.norm_weights if norm.stage is None)
    embed_and_head = 2 * GLM_VOCAB * GLM_HIDDEN
    predicted = (
        converted
        + converted / (128 * 128) * 4  # one FP32 scale per 128x128 block
        + (not_converted + norm_params + embed_and_head) * GLM_BF16_BYTES
    )
    # The label leaves routed experts to the run; every one is read under FULL_LOAD.
    fp8_weights = fp8_label.bytes["weights"] + _routed_expert_bytes(fp8, fp8_label)
    bf16_weights = bf16_label.bytes["weights"] + _routed_expert_bytes(bf16, bf16_label)
    assert fp8_weights == pytest.approx(predicted)
    assert fp8_weights == pytest.approx(745.58e9, rel=1e-3)
    fp8_ratio = fp8_weights / bf16_weights
    assert fp8_ratio == pytest.approx(0.5015, abs=1e-4)

    # Quantization changes stored bytes, never parameter counts or FLOPs.
    assert fp8_label.params == bf16_label.params
    assert fp8_label.flops == bf16_label.flops
    assert fp8_label.bytes["kv"] == bf16_label.bytes["kv"]


def test_glm52_fp8_leaves_router_and_indexer_weights_at_the_master_dtype():
    """Exactly two matmul families sit in the checkpoint's modules_to_not_convert."""
    model = load_model(GLM52_FP8)
    unconverted = {
        group.name
        for stack in model.layers
        for group in (*stack.attn.matmul_groups(), *stack.ffn.matmul_groups())
        if not model.quant.is_converted(group.module)
    }
    assert unconverted == {"router", "indexer.weights_proj"}
    # `mlp.gate` must not swallow the dense layers' `mlp.gate_up_proj`.
    assert model.quant.is_converted("mlp.gate_up_proj")
    assert not model.quant.is_converted("mlp.gate")
    assert not model.quant.is_converted("mlp.gate.e_score_correction_bias")


def test_glm52_nvfp4_hand_derived_weight_and_work_goldens():
    """NVFP4 changes routed-expert storage, not model math or parameters."""
    nvfp4 = load_model(GLM52_NVFP4)
    bf16 = load_model(GLM52)
    nvfp4_label = nvfp4.label(FULL_LOAD)
    bf16_label = bf16.label(FULL_LOAD)

    routed_elements = 75 * GLM_EXPERT_PARAMS
    # Stored bytes with every routed expert read once (the label leaves them to the run).
    bf16_weights = bf16_label.bytes["weights"] + _routed_expert_bytes(bf16, bf16_label)
    nvfp4_weights = nvfp4_label.bytes["weights"] + _routed_expert_bytes(nvfp4, nvfp4_label)
    expected_weights = (
        bf16_weights - routed_elements * GLM_BF16_BYTES + routed_elements * (0.5 + 1 / 16)
    )
    assert nvfp4_weights == pytest.approx(expected_weights)
    assert nvfp4_weights == pytest.approx(444_888_882_432.0)
    assert nvfp4_label.bytes["weights"] == bf16_label.bytes["weights"]
    assert nvfp4_label.params == bf16_label.params
    assert nvfp4_label.flops == bf16_label.flops
    assert gpu_peak_tflops("B200", "fp4") == 9000


def test_glm52_nvfp4_quantizes_only_routed_experts_and_uses_fp8_mla_cache():
    model = load_model(GLM52_NVFP4)
    assert model.quant.compute_dtype == "fp4"
    assert model.quant.bytes_per_weight == 0.5
    assert model.quant.block_shape == (1, 16)
    assert model.quant.scale_dtype_bytes == 1.0

    converted = {
        group.name
        for stack in model.layers
        for group in (*stack.attn.matmul_groups(), *stack.ffn.matmul_groups())
        if model.quant.is_converted(group.module)
    }
    assert converted == {"expert_gate_up", "expert_down"}
    assert all(stack.attn.mla_cache_dtype_bytes == 1.0 for stack in model.layers)

    sparse = next(stack for stack in model.layers if stack.tag == "sparse_cycle_full_index")
    gate_up = next(group for group in sparse.ffn.matmul_groups() if group.name == "expert_gate_up")
    elements = gate_up.n * gate_up.k
    assert model.weight_bytes_per_instance(gate_up) == elements * (0.5 + 1 / 16)


def test_glm52_nvfp4_location_map_consumes_every_semantic_once():
    label = load_model(GLM52_NVFP4).label(
        Workload.causal_lm(prefill=[(8, 0)], decode=[4096], sampled=2)
    )
    live = _rows_by_calls("glm52", "glm52_vllm_nvfp4_dsa_moe", label)
    tag = "sparse_cycle_full_index"
    fused = _rows_of_call(live, "moe.routed_experts")
    assert [f"{tag}.expert_gate_up", f"{tag}.expert_down"] in fused


#: One MTP layer: a full-index DSA block, a sparse MoE, the embedding/hidden
#: fusion projection, and its own norms. Its output projection is `shared_head`,
#: tied to `lm_head`, so it adds no head parameters.
GLM_MTP_PARAMS = (
    GLM_ATTN_PARAMS
    + GLM_INDEX_PARAMS
    + GLM_ROUTER_PARAMS
    + GLM_EXPERT_PARAMS
    + GLM_SHARED_PARAMS
    + GLM_HIDDEN * 2 * GLM_HIDDEN  # eh_proj
    # input_norm, q_a_norm, kv_a_norm, post_norm, indexer_k_norm, enorm, hnorm,
    # shared_head norm
    + (GLM_HIDDEN + GLM_Q_LORA + GLM_KV_LORA + GLM_HIDDEN)
    + GLM_INDEX_DIM
    + 3 * GLM_HIDDEN
)


def _speculative_workload(requests: int, kv_len: int, draft_tokens: int) -> Workload:
    """A verify step for ``requests`` decoders plus the draft passes that fed it.

    The target scores ``draft_tokens + 1`` rows per request. The proposer's first
    pass forwards that same batch (it is the pass that builds the MTP layer's
    index) but samples only one row per request; each of the remaining
    ``draft_tokens - 1`` passes forwards one row per request, one token further
    along, and samples it.
    """
    verify_rows = requests * (draft_tokens + 1)
    verify = Workload.causal_lm(decode=[kv_len] * verify_rows, sampled=verify_rows)
    first = Workload.causal_lm(decode=[kv_len] * verify_rows, sampled=requests)
    recurrent = Workload.causal_lm(
        decode=[kv_len + step for step in range(1, draft_tokens) for _ in range(requests)],
        sampled=requests * (draft_tokens - 1),
    )
    return replace(verify, stages={"mtp_first": first, "mtp_recurrent": recurrent})


def test_glm52_draft_stages_add_the_mtp_layer_and_nothing_else():
    """A speculative label is the ordinary one plus MTP rows — never a changed one.

    The proposer must not perturb what the target was already charged, or every
    recorded floor would move the day speculation is switched on.
    """
    model = load_model(GLM52)
    requests, kv_len, draft_tokens = 4, 4096, 5
    speculative = _speculative_workload(requests, kv_len, draft_tokens)
    ordinary = Workload.causal_lm(
        decode=[kv_len] * (requests * (draft_tokens + 1)),
        sampled=requests * (draft_tokens + 1),
    )

    plain = {segment.name: segment for segment in model.label(ordinary).segments}
    spec = {segment.name: segment for segment in model.label(speculative).segments}

    assert set(plain) < set(spec)
    for name, segment in plain.items():
        assert (spec[name].flops_total, spec[name].bytes_total) == (
            segment.flops_total,
            segment.bytes_total,
        ), name
    added = set(spec) - set(plain)
    assert all(name.startswith(("mtp_first", "mtp_recurrent")) for name in added), added

    # Two passes over one physical layer: its parameters are counted once.
    assert (
        model.label(speculative).params["total"] - model.label(ordinary).params["total"]
        == GLM_MTP_PARAMS
    )


def test_glm52_draft_stage_rows_drive_the_mtp_projections():
    """Hand-derived: eh_proj scales with a stage's rows, its head with its samples."""
    model = load_model(GLM52)
    requests, kv_len, draft_tokens = 4, 4096, 5
    segments = {
        segment.name: segment
        for segment in model.label(_speculative_workload(requests, kv_len, draft_tokens)).segments
    }

    first_rows = requests * (draft_tokens + 1)
    recurrent_rows = requests * (draft_tokens - 1)
    eh_proj_weights = GLM_HIDDEN * 2 * GLM_HIDDEN * GLM_BF16_BYTES
    for tag, rows in (("mtp_first_index", first_rows), ("mtp_recurrent", recurrent_rows)):
        eh_proj = segments[f"{tag}.eh_proj"]
        assert eh_proj.flops_total == 2.0 * rows * GLM_HIDDEN * (2 * GLM_HIDDEN)
        # Both passes re-read the one layer's weights: the draft steps are
        # serially dependent, so nothing can fuse the reads away.
        assert eh_proj.bytes_total == eh_proj_weights

    # `shared_head` is tied to lm_head, so the draft head is FLOPs without bytes.
    assert segments["mtp_first.lm_head"].flops_total == 2.0 * requests * GLM_HIDDEN * GLM_VOCAB
    assert segments["mtp_recurrent.lm_head"].flops_total == (
        2.0 * recurrent_rows * GLM_HIDDEN * GLM_VOCAB
    )
    assert segments["mtp_first.lm_head"].bytes_total == 0.0
    assert segments["mtp_recurrent.lm_head"].bytes_total == 0.0

    # Only the first pass builds the DSA index; the rest reuse it.
    assert "mtp_first_index.indexer.decode" in segments
    assert not any(name.startswith("mtp_recurrent.indexer") for name in segments)


def test_glm52_nvfp4_leaves_the_mtp_layer_experts_in_bf16():
    """`routed_experts_only` is layer-relative, and the MTP layer is not converted.

    A layer-relative rule cannot say "every `mlp.experts` except layer 78", so the
    MTP stack names its modules under `nextn` to stay out of it. Billing those
    experts at FP4 would put the floor below the BF16 weights the layer holds.
    """
    model = load_model(GLM52_NVFP4)
    converted = {
        (stack.tag, group.name)
        for stack in model.layers
        for group in stack.ffn.matmul_groups()
        if model.quant.is_converted(group.module)
    }
    assert {tag for tag, _ in converted} == {
        "sparse_initial_index_share",
        "sparse_cycle_full_index",
        "sparse_cycle_index_share",
    }

    mtp = next(stack for stack in model.layers if stack.tag == "mtp_first_index")
    gate_up = next(group for group in mtp.ffn.matmul_groups() if group.name == "expert_gate_up")
    assert model.weight_bytes_per_instance(gate_up) == gate_up.n * gate_up.k * GLM_BF16_BYTES
    assert model.matmul_compute_dtype(gate_up) == "bf16"


def test_glm52_rejects_a_workload_naming_an_unknown_stage():
    model = load_model(GLM52)
    with pytest.raises(ValueError, match="no layer stack runs"):
        model.label(Workload(matmul_tokens=8, head_positions=1, stages={"typo": FULL_LOAD}))


def test_glm52_fp8_compute_floor_is_mixed_not_globally_fp8():
    """~20% of the FLOPs stay on the BF16 tensor cores, so one global peak is wrong.

    Sparse MLA runs vLLM's BF16 FlashMLA kernel, and the router / lm_head /
    indexer weight projection are unconverted. H200's FP8 peak is 1979 against
    990 BF16, so the mixed compute floor exceeds the naive all-FP8 one by exactly
    `bf16_share * (1979/990 - 1)` — a fifth on the alignment run's prefill shape,
    not a rounding detail.
    """
    model = load_model(GLM52_FP8)
    for workload, expected_bf16_share in (
        (Workload.causal_lm(prefill=[(8192, 0)], sampled=1), 0.1994),
        (Workload.causal_lm(decode=[4096] * 64, sampled=64), 0.2356),
    ):
        label = model.label(workload)
        flops_by_dtype: dict[str, float] = {}
        for segment in label.segments:
            flops_by_dtype[segment.compute_dtype] = (
                flops_by_dtype.get(segment.compute_dtype, 0.0) + segment.flops_total
            )
        assert set(flops_by_dtype) == {"fp8", "bf16"}
        bf16_share = flops_by_dtype["bf16"] / sum(flops_by_dtype.values())
        assert bf16_share == pytest.approx(expected_bf16_share, abs=1e-4)

        mixed_compute_ms, _memory_ms, _bound = label.roofline_ms("H200", "fp8")
        naive_fp8_ms = label.flops_total / (1979.0 * 1e12) * 1e3
        penalty = bf16_share * (1979.0 / 990.0 - 1.0)
        assert mixed_compute_ms / naive_fp8_ms == pytest.approx(1.0 + penalty, rel=1e-9)

    # The BF16 twin makes no fp8 claim on its matmuls, but the DSA index logits
    # are FP8 by construction of the mechanism, not of the checkpoint.
    bf16_dtypes = {segment.compute_dtype for segment in load_model(GLM52).label(FULL_LOAD).segments}
    assert bf16_dtypes == {"bf16", "fp8"}


def test_floors_refuses_a_run_whose_arch_precision_contradicts_its_config():
    fp8_spec = {"config": str(GLM52_FP8), "gpu": "H200", "dtype": "fp8", "arch_fp8": True}
    bf16_spec = {"config": str(GLM52), "gpu": "H200", "dtype": "bf16", "arch_fp8": False}
    work_floors._check_precision(load_model(GLM52_FP8), fp8_spec)
    work_floors._check_precision(load_model(GLM52), bf16_spec)
    with pytest.raises(ValueError, match="no quantization_config"):
        work_floors._check_precision(load_model(GLM52), {**bf16_spec, "arch_fp8": True})
    with pytest.raises(ValueError, match="does not set fp8"):
        work_floors._check_precision(load_model(GLM52_FP8), {**fp8_spec, "arch_fp8": False})

    nvfp4_spec = {
        "config": str(GLM52_NVFP4),
        "gpu": "B200",
        "dtype": "bf16",
        "arch_fp8": False,
        "arch_quant_dtype": "fp4",
    }
    work_floors._check_precision(load_model(GLM52_NVFP4), nvfp4_spec)
    with pytest.raises(ValueError, match="declares fp4"):
        work_floors._check_precision(
            load_model(GLM52_NVFP4), {**nvfp4_spec, "arch_quant_dtype": "fp8"}
        )


def test_every_public_arch_on_an_fp4_checkpoint_is_labeled_fp4():
    """A public preset whose checkpoint declares FP4 compute runs an FP4 arch;
    an arch missing from the floors' FP4 set is refused as a precision clash,
    which drops its exact necessary work."""
    import yaml

    root = Path(__file__).resolve().parents[1]
    catalog = yaml.safe_load((root / "model" / "catalog.yaml").read_text())
    for path in sorted((root / "presets" / "public").glob("*/*.yaml")):
        preset = yaml.safe_load(path.read_text())
        if "arch" not in preset or "checkpoint" not in preset:
            continue
        config = root / "model" / "config" / f"{catalog[preset['checkpoint']]['config']}.json"
        raw = json.loads(config.read_text())
        # Only the compute dtype matters here, so per-layer ModelOpt exclusions
        # (GLM-5.3-Flash NVFP4) need no layer resolution. Qwen3.8-Flash-Next's
        # per-layer list (PLE table, MTP experts) and Hy4.1-flash's inner wildcards
        # only their own builders read, so they report the scheme that builder resolved.
        if raw["architectures"][0] in (
            "Qwen4ExpForConditionalGeneration",
            "HYV4FlashForConditionalGeneration",
        ):
            quant = build_model(raw).quant
        else:
            quant = parse_quantization_config(raw, layer_qualified_exclusions=True)
        # Inkling keeps ModelOpt's hf_quant_config.json verbatim instead of a
        # quantization_config; model/work/models/inkling.py reads it from there.
        hf_quant = (raw.get("hf_quant_config") or {}).get("quantization") or {}
        fp4 = (quant is not None and quant.compute_dtype == "fp4") or hf_quant.get(
            "quant_algo"
        ) == "NVFP4"
        assert (preset["arch"]["type"] in work_floors._FP4_ARCHS) == fp4, path.name
        # Checkpoints whose name says FP4 or MXFP8, but whose matrices compute in FP8;
        # an arch of a plain FP8 checkpoint has the `fp8` flag instead.
        fp8 = (raw.get("quantization_config") or {}).get("quant_method") in ("mxfp4", "mxfp8")
        assert (preset["arch"]["type"] in work_floors._FP8_COMPUTE_ARCHS) == fp8, path.name


def test_vllm_location_map_covers_every_semantic_row():
    label = load_model(GLM52_FP8).label(
        Workload.causal_lm(prefill=[(8, 0)], decode=[4096], sampled=2)
    )
    live = _rows_by_calls("glm52", "glm52_vllm_dsa_moe", label)
    assert ["sparse_cycle_full_index.expert_gate_up"] in _rows_of_call(
        live, "moe.routed_experts.gate_up.gemm"
    )


def test_qwen3_moe_fp8_quantizes_experts_but_not_the_router():
    """The shared MoE/GQA specs carry checkpoint module names, so Qwen quantizes too."""
    fp8 = load_model(QWEN3_235B_A22B_FP8)
    bf16 = load_model(QWEN3_235B_A22B)
    unconverted = {
        group.name
        for stack in fp8.layers
        for group in (*stack.attn.matmul_groups(), *stack.ffn.matmul_groups())
        if not fp8.quant.is_converted(group.module)
    }
    assert unconverted == {"router"}

    workload = Workload.causal_lm(prefill=[(1_000_000, 0)], sampled=1)
    fp8_label, bf16_label = fp8.label(workload), bf16.label(workload)
    assert fp8_label.params == bf16_label.params
    assert fp8_label.flops == bf16_label.flops
    # lm_head and the embedding table stay BF16 in this checkpoint too, so the
    # ratio sits just above the 0.5 a fully converted model would reach.
    ratio = (fp8_label.bytes["weights"] + _routed_expert_bytes(fp8, fp8_label)) / (
        bf16_label.bytes["weights"] + _routed_expert_bytes(bf16, bf16_label)
    )
    assert 0.50 < ratio < 0.52

    # modules_to_not_convert is an exclusion list over the Linear modules the
    # quantizer walks, so it is silent about the embedding table here while GLM
    # lists it explicitly. Neither checkpoint stores a
    # `model.embed_tokens.weight_scale_inv`, so both must price it at BF16.
    assert fp8.quant.is_converted("embed_tokens")
    assert not load_model(GLM52_FP8).quant.is_converted("embed_tokens")
    for model, label in ((fp8, fp8_label), (load_model(GLM52_FP8), None)):
        label = label or model.label(FULL_LOAD)
        embedding = next(seg for seg in label.segments if seg.name == "embedding")
        assert embedding.compute_dtype == "bf16"
        assert embedding.bytes == min(1_000_000, model.vocab) * model.hidden * 2


# ---------------------------------------------------------------------------
# GLM-5.3-Flash (Glm5NextForConditionalGeneration): 34 KDA + 11 kpool-DSA layers over
# a 4-stream mHC residual; 3 dense + 42 MoE FFNs. Every expectation below is written
# out from the checkpoint's safetensors shapes (the vision tower and the MTP layer
# 45 are out of scope); none is recomputed through the code under test.
# ---------------------------------------------------------------------------

GLM53 = Path(__file__).resolve().parents[1] / "model" / "config" / "glm53_flash.json"
GLM53_SNAPSHOT = Path(
    "/raid/hf/hub/models--zai-org--GLM-5.3-Flash/snapshots/03eb5366286afd40d2221b1d9c63a6dd1ba4832e"
)
G53_H = 4096
G53_VOCAB = 154880
G53_KDA_LAYERS, G53_DSA_LAYERS, G53_LAYERS = 34, 11, 45
G53_DENSE_LAYERS, G53_MOE_LAYERS = 3, 42
G53_KDA_HEADS, G53_KDA_DIM = 64, 128
G53_KDA_WIDTH = G53_KDA_HEADS * G53_KDA_DIM  # 8192
# KDA, per layer (all BF16): q/k/v 8192x4096; b_proj 64x4096; f_a/g_a 128x4096;
# f_b/g_b 8192x128; three depthwise convs 8192x4; o_proj 4096x8192.
G53_KDA_MATMUL = (
    3 * G53_KDA_WIDTH * G53_H
    + 64 * G53_H
    + 2 * 128 * G53_H
    + 2 * G53_KDA_WIDTH * 128
    + 3 * G53_KDA_WIDTH * 4
    + G53_H * G53_KDA_WIDTH
)  # 137_199_616
G53_KDA_VECTORS = 64 + G53_KDA_WIDTH + 128  # A_log, dt_bias, o_norm
# DSA, per layer: q_a 1536x4096 (FP8), kv_a_proj_with_mqa 512x4096 (FP8), q_b
# 16384x1536 (FP8), kv_b 32768x512 (BF16; the q_absorb + v_up views), o_proj
# 4096x16384 (FP8); indexer wq_b 4096x1536, wk 128x4096, weights_proj 32x4096,
# kpool gate 128x4096 (all BF16).
G53_DSA_MATMUL = (
    1536 * G53_H
    + 512 * G53_H
    + 16384 * 1536
    + 32768 * 512
    + G53_H * 16384
    + 4096 * 1536
    + 128 * G53_H
    + 32 * G53_H
    + 128 * G53_H
)  # 142_606_336
G53_DSA_VECTORS = 1536 + 512 + 4 * 128 + 2 * 128  # q_a/kv_a norms, kpool ape, k_norm w+b
# mHC, per layer: hc_{attn,ffn}_fn 24x16384, _base 24, _scale 3; plus the input and
# post-attention RMSNorm scales that run inside the pre kernels.
G53_MHC_FN = 2 * 24 * (4 * G53_H)
G53_MHC_VECTORS = 2 * (24 + 3) + 2 * G53_H
G53_DENSE = 3 * 12288 * G53_H
G53_EXPERT = 3 * 2048 * G53_H
G53_ROUTER = 288 * G53_H
G53_MOE_TOTAL = G53_ROUTER + 288 + 288 * G53_EXPERT + G53_EXPERT  # + e_score bias + shared
G53_MOE_ACTIVE = G53_ROUTER + 288 + 8 * G53_EXPERT + G53_EXPERT
G53_EMBED = G53_VOCAB * G53_H
G53_COMMON = (
    G53_KDA_LAYERS * (G53_KDA_MATMUL + G53_KDA_VECTORS)
    + G53_DSA_LAYERS * (G53_DSA_MATMUL + G53_DSA_VECTORS)
    + G53_LAYERS * (G53_MHC_FN + G53_MHC_VECTORS)
    + G53_DENSE_LAYERS * G53_DENSE
    + G53_H  # final norm
)
G53_TOTAL = G53_COMMON + G53_MOE_LAYERS * G53_MOE_TOTAL + 2 * G53_EMBED
G53_ACTIVE_LAYERS = G53_COMMON + G53_MOE_LAYERS * G53_MOE_ACTIVE


@pytest.fixture(scope="module")
def glm53():
    return load_model(GLM53)


def test_glm53_registry_schedule_and_hand_derived_params(glm53):
    assert REGISTRY["Glm5NextForConditionalGeneration"] is not None
    assert [(stack.tag, stack.count) for stack in glm53.layers] == [
        ("first_kda_dense", 1),
        ("kda_dense", 2),
        ("dsa_moe", 11),
        ("kda_moe", 31),
    ]
    assert glm53.num_layers == G53_LAYERS
    label = glm53.label(Workload(matmul_tokens=0, head_positions=0))
    assert G53_TOTAL == 313_326_811_966
    assert label.params["total"] == G53_TOTAL
    assert label.params["activated"]["layers"] == G53_ACTIVE_LAYERS == 16_107_944_766
    assert label.params["activated"]["with_embed_head"] == G53_ACTIVE_LAYERS + 2 * G53_EMBED
    breakdown = label.params["breakdown"]
    assert breakdown["residual_mix"] == G53_LAYERS * (G53_MHC_FN + 2 * (24 + 3))
    assert breakdown["router"] == G53_MOE_LAYERS * (G53_ROUTER + 288)
    assert breakdown["experts"] == G53_MOE_LAYERS * 288 * G53_EXPERT


@pytest.mark.skipif(not GLM53_SNAPSHOT.exists(), reason="GLM-5.3-Flash checkpoint not present")
def test_glm53_params_and_weight_bytes_match_the_safetensors_index(glm53):
    """The checkpoint is the oracle: elements exactly; bytes up to FP32 vectors.

    Excluded: ``model.visual.*`` (vision tower), layer 45 (the MTP layer), and
    ``*.weight_scale_inv`` (FP8 block scales are not parameters; their bytes are
    compared separately). The accountant bills learned vectors at the master dtype,
    so the checkpoint's FP32 vectors (A_log, dt_bias, hc base/scale, e_score bias)
    are the only byte residual: 2 extra bytes per FP32 element.
    """
    import struct

    index = json.loads((GLM53_SNAPSHOT / "model.safetensors.index.json").read_text())
    element_bytes = {"BF16": 2, "F32": 4, "F8_E4M3": 1}
    elements = weight_bytes = scale_bytes = fp32_elements = 0
    for shard in sorted(set(index["weight_map"].values())):
        with open(GLM53_SNAPSHOT / shard, "rb") as handle:
            header = json.loads(handle.read(struct.unpack("<Q", handle.read(8))[0]))
        for name, tensor in header.items():
            if name == "__metadata__" or "visual" in name or ".layers.45." in name:
                continue
            count = math.prod(tensor["shape"])
            size = count * element_bytes[tensor["dtype"]]
            if name.endswith("weight_scale_inv"):
                scale_bytes += size
                continue
            elements += count
            weight_bytes += size
            fp32_elements += count if tensor["dtype"] == "F32" else 0
    assert elements == G53_TOTAL

    # Full-model weight bytes at stored precision, one pass over every instance.
    accountant_bytes = 2 * G53_EMBED * 2  # BF16 embedding + lm_head
    for stack in glm53.layers:
        groups = [
            *stack.attn.matmul_groups(),
            *stack.ffn.matmul_groups(),
            *stack.mixer.matmul_groups(),
        ]
        accountant_bytes += stack.count * sum(
            group.total_count * glm53.weight_bytes_per_instance(group) for group in groups
        )
        vectors = [
            *stack.attn.learned_weight_groups(),
            *stack.mixer.learned_weight_groups(),
        ]
        accountant_bytes += stack.count * 2 * sum(weight.elements for weight in vectors)
    accountant_bytes += 2 * sum(norm.elements * norm.count for norm in glm53.norm_weights)
    assert fp32_elements == 295_230
    assert accountant_bytes == weight_bytes + scale_bytes - 2 * fp32_elements


def test_glm53_precision_follows_the_layer_qualified_exclusions(glm53):
    """FP8 exactly where the checkpoint ships a ``weight_scale_inv``."""
    dtypes = {
        stack.tag: {
            group.name: glm53.matmul_compute_dtype(group)
            for group in (
                *stack.attn.matmul_groups(),
                *stack.ffn.matmul_groups(),
                *stack.mixer.matmul_groups(),
            )
        }
        for stack in glm53.layers
    }
    fp8 = {name for name, dtype in dtypes["dsa_moe"].items() if dtype == "fp8"}
    assert fp8 == {
        "q_a_proj",
        "kv_a_proj",
        "q_b_proj",
        "o_proj",
        "expert_gate_up",
        "expert_down",
        "shared_gate_up",
        "shared_down",
    }
    # `self_attn.o_proj` is excluded on KDA layers only; DSA's o_proj stays FP8.
    assert dtypes["kda_moe"]["o_proj"] == "bf16"
    assert {name for name, dtype in dtypes["kda_dense"].items() if dtype == "fp8"} == {
        "gate_up",
        "down",
    }
    assert dtypes["kda_moe"]["router"] == "bf16"


GLM53_NVFP4 = GLM53.with_name("glm53_flash_nvfp4.json")


def test_glm53_nvfp4_converts_the_routed_experts_and_dense_ffn_only():
    """NVIDIA's ModelOpt export: FP4 routed experts and dense FFN; attention, router,
    shared expert and the mHC parameters (not nn.Linear) stay BF16; FP8 KV cache."""
    model = load_model(GLM53_NVFP4)
    assert model.quant.compute_dtype == "fp4"
    assert model.quant.block_shape == (1, 16)
    fp4 = {
        stack.tag: {
            group.name
            for group in (
                *stack.attn.matmul_groups(),
                *stack.ffn.matmul_groups(),
                *stack.mixer.matmul_groups(),
            )
            if model.matmul_compute_dtype(group) == "fp4"
        }
        for stack in model.layers
    }
    assert fp4 == {
        "first_kda_dense": {"gate_up", "down"},
        "kda_dense": {"gate_up", "down"},
        "dsa_moe": {"expert_gate_up", "expert_down"},
        "kda_moe": {"expert_gate_up", "expert_down"},
    }
    dsa = next(stack for stack in model.layers if stack.tag == "dsa_moe")
    assert dsa.attn.mla_cache_dtype_bytes == dsa.attn.index_cache_dtype_bytes == 1.0
    label = model.label(Workload(matmul_tokens=0, head_positions=0))
    assert (
        label.params == load_model(GLM53).label(Workload(matmul_tokens=0, head_positions=0)).params
    )


def test_glm53_nvfp4_hand_derived_weight_bytes():
    """Stored bytes: FP4 + one E4M3 scale per 16 for the converted, BF16 for the rest."""
    model = load_model(GLM53_NVFP4)
    fp4 = 0.5 + 1 / 16
    converted = G53_MOE_LAYERS * 288 * G53_EXPERT + G53_DENSE_LAYERS * G53_DENSE
    bf16 = (
        G53_KDA_LAYERS * G53_KDA_MATMUL
        + G53_DSA_LAYERS * G53_DSA_MATMUL
        + G53_LAYERS * G53_MHC_FN
        + G53_MOE_LAYERS * (G53_ROUTER + G53_EXPERT)
    )
    stored = 0.0
    for stack in model.layers:
        groups = [
            *stack.attn.matmul_groups(),
            *stack.ffn.matmul_groups(),
            *stack.mixer.matmul_groups(),
        ]
        stored += stack.count * sum(
            group.total_count * model.weight_bytes_per_instance(group) for group in groups
        )
    assert stored == pytest.approx(converted * fp4 + 2 * bf16)


def test_modelopt_exclusions_need_a_per_layer_reader():
    """A layer-qualified or inner-wildcard ModelOpt exclusion cannot be flattened."""
    raw = json.loads(GLM53_NVFP4.read_text())
    with pytest.raises(ValueError, match="name single layers"):
        parse_quantization_config(raw)
    assert parse_quantization_config(raw, layer_qualified_exclusions=True) is not None
    quant = raw["quantization_config"]
    flat = {"quantization_config": {**quant, "ignore": ["lm_head", "model.visual*"]}}
    assert parse_quantization_config(flat).not_converted == {"lm_head", "visual"}
    renamed = {**quant, "exclude_modules": quant["ignore"]}
    del renamed["ignore"]
    assert (
        load_model(GLM53_NVFP4).quant == build_model({**raw, "quantization_config": renamed}).quant
    )
    for entry in ("*.mlp.gate", "model.layers.*.self_attn*"):
        bad = {"quantization_config": {**quant, "ignore": [entry]}}
        with pytest.raises(ValueError, match="one trailing"):
            parse_quantization_config(bad)


def test_glm53_kpool_closed_forms_match_brute_force():
    from model.work.attention.pooled_topk import (
        pooled_prefix_sum,
        selected_keys,
        selected_prefix_sum,
    )

    for n in (0, 1, 3, 4, 5, 2047, 2048, 2051, 2052, 2053, 4100, 8193):
        assert pooled_prefix_sum(n, 4) == sum(k // 4 for k in range(1, n + 1))
        assert selected_prefix_sum(n, 2048, 4) == sum(min(k, 2048 + k % 4) for k in range(1, n + 1))
    # All keys are selected up to 512 complete pools (k <= 2051), then top-2048 + tail.
    assert [selected_keys(k, 2048, 4) for k in (2051, 2052, 8000, 8001)] == [2051, 2048, 2048, 2049]


def test_glm53_decode_flop_and_byte_goldens(glm53):
    """32 decodes at context 2048 (FP8 KV not declared by the config -> BF16 latent)."""
    tokens = 32
    label = glm53.label(Workload.causal_lm(decode=[2048] * tokens, sampled=tokens))
    rows = {segment.name: segment for segment in label.segments}
    kda_internal = 6 * G53_KDA_HEADS * G53_KDA_DIM * G53_KDA_DIM * tokens * G53_KDA_LAYERS
    # k = 2048: floor(2048/4) = 512 pools scored; min(2048, 2048 + 0) = 2048 keys.
    indexer = 2 * 32 * 128 * 512 * tokens * G53_DSA_LAYERS
    sparse_mla = 2 * 64 * (512 + 512) * 2048 * tokens * G53_DSA_LAYERS
    assert label.flops["attn_internal"] == kda_internal + indexer + sparse_mla
    kda_proj = G53_KDA_MATMUL
    dsa_proj = G53_DSA_MATMUL
    assert label.flops["attn_proj"] == 2 * tokens * (
        G53_KDA_LAYERS * kda_proj + G53_DSA_LAYERS * dsa_proj
    )
    assert label.flops["ffn"] == 2 * tokens * (
        G53_DENSE_LAYERS * G53_DENSE + G53_MOE_LAYERS * 9 * G53_EXPERT
    )
    # The router is necessary once per MoE layer (vLLM computes it twice).
    assert label.flops["router"] == 2 * tokens * G53_ROUTER * G53_MOE_LAYERS
    assert label.flops["lm_head"] == 2 * tokens * G53_H * G53_VOCAB
    pre, post = 2 * 4 * G53_H, 2 * 16 * G53_H + 2 * 4 * G53_H
    mhc = (
        G53_LAYERS * 2 * (2 * 24 * (4 * G53_H))  # hc_attn_fn + hc_ffn_fn projections
        + G53_LAYERS * 2 * pre
        + (2 * G53_LAYERS - 1) * post  # every boundary but the first has a post ...
        + post  # ... and the last FFN's post is the standalone final post
    ) * tokens
    assert label.flops["residual_mix"] == mhc
    # Decode reads the other 2047 selected keys' 512-wide BF16 latent, 511 index pools
    # (2047 // 4) at 128 B + 4 B scale, and read+writes the 4 MiB fp32 KDA state.
    assert rows["dsa_moe.attn.decode"].bytes_total == tokens * 2047 * 1024 * G53_DSA_LAYERS
    assert rows["dsa_moe.indexer.decode"].bytes_total == tokens * 511 * 132 * G53_DSA_LAYERS
    state = G53_KDA_HEADS * G53_KDA_DIM * G53_KDA_DIM * 4
    assert rows["kda_moe.recurrent_state.decode_read"].bytes_total == tokens * state * 31
    assert rows["kda_moe.conv_state.decode_write"].bytes_total == tokens * 3 * 8192 * 3 * 2 * 31
    # Each request's new token is its 2048th, completing pool 512 (one 132 B entry);
    # each new latent row is written once.
    assert rows["dsa_moe.index_cache_append"].bytes_total == tokens * 132 * G53_DSA_LAYERS
    assert rows["dsa_moe.mla_cache_append"].bytes_total == tokens * 1024 * G53_DSA_LAYERS


def test_glm53_prefill_flop_goldens_and_saturated_chunk(glm53):
    """One fresh 2048-token prefill, and a 100-token chunk past the top-k cap."""
    label = glm53.label(Workload.causal_lm(prefill=[(2048, 0)], sampled=1))
    # sum_{k=1..2048} floor(k/4) = 4*512*511/2 + 512 = 523_776 scored pools;
    # every k <= 2051 keeps all keys: sum k = 2048*2049/2 = 2_098_176.
    indexer = 2 * 32 * 128 * 523_776 * G53_DSA_LAYERS
    sparse_mla = 2 * 64 * 1024 * 2_098_176 * G53_DSA_LAYERS
    kda_internal = 6 * G53_KDA_HEADS * G53_KDA_DIM**2 * 2048 * G53_KDA_LAYERS
    assert label.flops["attn_internal"] == kda_internal + indexer + sparse_mla
    assert label.flops["lm_head"] == 2 * 1 * G53_H * G53_VOCAB
    rows = {segment.name: segment for segment in label.segments}
    # 2048 / 4 = 512 pools complete; nothing is cached before a fresh prefill.
    assert rows["dsa_moe.index_cache_append"].bytes_total == 512 * 132 * G53_DSA_LAYERS
    assert rows["dsa_moe.attn.prefill"].bytes_total == 0
    assert rows["kda_moe.recurrent_state.prefill_write"].bytes_total == (
        G53_KDA_HEADS * G53_KDA_DIM**2 * 4 * 31
    )
    assert rows["kda_moe.recurrent_state.prefill_read"].bytes_total == 0

    chunk = glm53.label(Workload.causal_lm(prefill=[(100, 4000)], sampled=1))
    rows = {segment.name: segment for segment in chunk.segments}
    # k = 4001..4100: floors 3x1000 + 4x(1001..1024) + 1025 = 101_225;
    # selected 100x2048 + sum(k mod 4) = 204_800 + 25x(1+2+3+0) = 204_950.
    assert rows["dsa_moe.indexer.prefill"].flops_total == 2 * 32 * 128 * 101_225 * 11
    assert rows["dsa_moe.attn.prefill"].flops_total == 2 * 64 * 1024 * 204_950 * 11
    # The first query (k = 4001) reads min(4001, 2048 + 1) - 1 = 2048 cached latents.
    assert rows["dsa_moe.attn.prefill"].bytes_total == 2048 * 1024 * 11
    assert rows["dsa_moe.indexer.prefill"].bytes_total == 1000 * 132 * 11
    assert rows["dsa_moe.index_cache_append"].bytes_total == (1025 - 1000) * 132 * 11


def test_glm53_kpool_dsa_rejects_collapsed_geometry(glm53):
    collapsed = Workload(
        matmul_tokens=32,
        head_positions=32,
        attn=[AttnInteraction(1, 65536, 65536, "full", phase="decode")],
        attention_step_count=32,
        attention_step_count_by_phase={"prefill": 0, "decode": 32},
        attention_tokens_by_phase={"prefill": 0, "decode": 32},
    )
    with pytest.raises(ValueError, match="per-request causal geometry"):
        glm53.label(collapsed)


def _g53_geometry_totals(prefill: list[tuple[int, int]], decode: list[int]) -> dict:
    """Analyzer wire totals for one iteration, with its per-request geometry."""
    geometry: dict[str, int] = {}
    for prefix, append in prefill:
        key = f"prefill:{prefix}:{append}"
        geometry[key] = geometry.get(key, 0) + 1
    for kv_len in decode:
        geometry[f"decode:{kv_len}"] = geometry.get(f"decode:{kv_len}", 0) + 1
    return {
        "matmul_tokens": sum(append for _, append in prefill) + len(decode),
        "prefill_tokens": sum(append for _, append in prefill),
        "decode_passes": len(decode),
        "prefill_pairs": sum(a * p + a * (a + 1) // 2 for p, a in prefill),
        "prefill_cached": sum(p for p, _ in prefill),
        "decode_kv": sum(decode),
        "prefill_requests": len(prefill),
        "prefill_stateful_requests": sum(p > 0 for p, _ in prefill),
        "request_geometry": geometry,
    }


def test_glm53_request_geometry_rebuilds_the_exact_causal_workload(glm53):
    """The mixed timing-predict case (a 29-token chunk at 2019 + 3 decodes)."""
    totals = _g53_geometry_totals([(2019, 29)], [3000, 10, 3000])
    exact = Workload.causal_lm(prefill=[(29, 2019)], decode=[3000, 10, 3000])
    rebuilt = glm53.label(work_floors._aggregate_workload(totals))
    direct = glm53.label(exact)
    assert {s.name: (s.flops_total, s.bytes_total) for s in rebuilt.segments} == {
        s.name: (s.flops_total, s.bytes_total) for s in direct.segments
    }
    # The collapsed scalars alone are refused, and so is geometry that disagrees.
    with pytest.raises(ValueError, match="per-request causal geometry"):
        glm53.label(work_floors._aggregate_workload({**totals, "request_geometry": {}}))
    with pytest.raises(ValueError, match="decode_kv=6010"):
        work_floors._aggregate_workload({**totals, "decode_kv": 6000})


def test_layer_stacks_name_the_decoder_layers_of_each_row_prefix(tmp_path):
    configs = {
        "main": ("glm53_flash_vllm_fp8_kda_dsa_moe", GLM53),
        "missing": ("glm53_flash_vllm_fp8_kda_dsa_moe", GLM53.with_name("no_such_config.json")),
    }
    pools = {
        pool: {
            "groups": [
                {
                    "gpu": "NVIDIA B200",
                    "arch": {"type": arch_type, "model_config": str(config), "fp8": True},
                }
            ]
        }
        for pool, (arch_type, config) in configs.items()
    }
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / "params.json").write_text(json.dumps({"pools": pools}))
    result = work_floors.layer_stacks(tmp_path, ["main", "missing"])
    stacks = {stack["tag"]: stack for stack in result["main"]["stacks"]}
    assert stacks["dsa_moe"]["layers"] == list(range(3, 44, 4))
    # Every decoder layer belongs to exactly one stack.
    num_layers = json.loads(GLM53.read_text())["num_hidden_layers"]
    covered = sorted(layer for stack in stacks.values() for layer in stack["layers"])
    assert covered == list(range(num_layers))
    assert "error" in result["missing"]


def test_layer_stacks_count_mtp_passes_past_the_decoder_layers(tmp_path):
    def stacks(draft_tokens):
        arch = {
            "type": "glm52_vllm_nvfp4_dsa_moe_speculative",
            "model_config": str(GLM53.with_name("glm52_nvfp4.json")),
            "mtp_mode": "full_index",
            "draft_tokens": draft_tokens,
        }
        pools = {"main": {"groups": [{"gpu": "NVIDIA B200", "arch": arch}]}}
        (tmp_path / "raw").mkdir(exist_ok=True)
        (tmp_path / "raw" / "params.json").write_text(json.dumps({"pools": pools}))
        result = work_floors.layer_stacks(tmp_path, ["main"])["main"]["stacks"]
        return {s["tag"]: s["layers"] for s in result if s["tag"].startswith("mtp")}

    assert stacks(5) == {"mtp_first_index": [78], "mtp_recurrent": [79, 80, 81, 82]}
    # One draft token runs no recurrent pass.
    assert stacks(1) == {"mtp_first_index": [78], "mtp_recurrent": []}


def test_glm53_locked_floor_uses_the_served_fp8_mla_cache(tmp_path):
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / "params.json").write_text(
        json.dumps(
            {
                "pools": {
                    "main": {
                        "groups": [
                            {
                                "gpu": "NVIDIA B200",
                                "arch": {
                                    "type": "glm53_flash_vllm_fp8_kda_dsa_moe",
                                    "model_config": str(GLM53),
                                    "fp8": True,
                                },
                            }
                        ]
                    }
                }
            }
        )
    )
    shapes = [
        {"occurrences": 2, "totals": _g53_geometry_totals([], [2048] * 32)},
        {"occurrences": 1, "totals": _g53_geometry_totals([(0, 2048)], [])},
    ]
    result = work_floors.compute_locked_compositions(tmp_path, {"main/0": _columns(shapes)})[
        "main/0"
    ]
    assert "error" not in result, result
    assert result["composition"]["affine_bases"] == 0
    rows = {segment["name"]: segment for segment in result["segments"]}
    # FP8 latent: 512 B per token (the config alone would say BF16, 1024 B).
    assert rows["dsa_moe.mla_cache_append"]["bytes"] == (2 * 32 + 2048) * 512 * 11
    assert rows["dsa_moe.attn.decode"]["bytes"] == 2 * 32 * 2047 * 512 * 11
    assert rows["dsa_moe.attn.decode"]["compute_dtype"] == "fp8"
    assert result["segmented"] >= result["necessary"] > 0


def test_glm53_geometry_rows_and_the_rest_partition_the_label(glm53):
    """`geometry_segments` is exactly what `geometry_attention=False` leaves out."""
    workload = work_floors._aggregate_workload(
        _g53_geometry_totals([(2019, 29), (0, 512)], [3000, 10, 70000])
    )
    whole = {s.name: (s.flops_total, s.bytes_total) for s in glm53.label(workload).segments}
    rest = {
        s.name: (s.flops_total, s.bytes_total)
        for s in glm53.label(workload, geometry_attention=False).segments
    }
    geometry = {s.name: (s.flops_total, s.bytes_total) for s in glm53.geometry_segments(workload)}
    assert set(geometry) == {
        f"dsa_moe.{name}"
        for name in (
            "indexer.prefill",
            "attn.prefill",
            "indexer.decode",
            "attn.decode",
            "mla_cache_append",
            "index_cache_append",
        )
    }
    assert not rest.keys() & geometry.keys()
    assert rest | geometry == whole


def test_glm53_kpool_batch_and_array_paths_match_the_per_request_sums(glm53):
    """`semantic_segments_batch`, and the numpy path a long interaction list takes,
    equal the per-request Python-int sums."""
    from model.work.attention.pooled_topk import _VECTORIZE_FROM

    attn = next(stack.attn for stack in glm53.layers if stack.tag == "dsa_moe")
    small = work_floors._aggregate_workload(_g53_geometry_totals([(2019, 29)], [3000, 10, 70000]))
    long_decode = [1 + 997 * i for i in range(_VECTORIZE_FROM * 2)]
    large = work_floors._aggregate_workload(_g53_geometry_totals([(0, 512)], long_decode))
    assert len(large.attn) >= _VECTORIZE_FROM

    def per_request(wl):
        # Every interaction on its own is below the vectorize threshold.
        rows = [attn.semantic_segments(Workload(**{**vars(wl), "attn": [i]})) for i in wl.attn]
        names = [row.name for row in rows[0]]
        return {
            name: tuple(
                sum(getattr(r, field) for row in rows for r in row if r.name == name)
                for field in ("flops", "bytes")
            )
            for name in names
            if "cache_append" not in name
        }

    def rows(semantics):
        return {
            row.name: (row.flops, row.bytes) for row in semantics if "cache_append" not in row.name
        }

    batch = attn.semantic_segments_batch([small, large])
    for wl, batched in zip((small, large), batch, strict=True):
        direct = attn.semantic_segments(wl)
        assert [row.name for row in batched] == [row.name for row in direct]
        for got, want in zip(batched, direct, strict=True):
            assert got.flops == pytest.approx(want.flops, rel=1e-12)
            assert got.bytes == pytest.approx(want.bytes, rel=1e-12)
        for name, (flops, bytes_) in per_request(wl).items():
            assert rows(direct)[name][0] == pytest.approx(flops, rel=1e-12)
            assert rows(direct)[name][1] == pytest.approx(bytes_, rel=1e-12)


def test_replicated_geometry_past_2_53_is_compared_as_a_double():
    """The saturated-worker label replicates a whole run 10,000x; its f64 scalars
    past 2**53 carry only the nearest double, which must not read as a missing
    group, while a real gap still does."""
    totals = _g53_geometry_totals([(240_001, 16_383)], [])
    factor = 10_000_019
    replicated = {
        name: float(value * factor) for name, value in totals.items() if name != "request_geometry"
    }
    replicated["request_geometry"] = {
        key: float(count * factor) for key, count in totals["request_geometry"].items()
    }
    assert replicated["prefill_pairs"] > 2**53
    assert replicated["prefill_pairs"] != int(totals["prefill_pairs"]) * factor
    assert len(work_floors._request_interactions(replicated)) == 1

    replicated["prefill_pairs"] *= 1.001
    with pytest.raises(ValueError, match="per-request geometry must cover every group"):
        work_floors._request_interactions(replicated)


@pytest.mark.parametrize(
    "key",
    ["decode:0", "decode:5:6", "decode:x", "prefill:3", "prefill:3:0", "prefill:3:4:5", "other:1"],
)
def test_malformed_request_geometry_keys_are_refused(key):
    totals = {**_g53_geometry_totals([], []), "request_geometry": {key: 1.0}}
    with pytest.raises(ValueError, match="malformed request_geometry key"):
        work_floors._request_interactions(totals)


def test_glm53_geometry_groups_split_off_their_attention_rows(monkeypatch, tmp_path, glm53):
    """A group of geometry-carrying shapes reduces through a split basis — the
    scalar rows as array math, the kpool DSA rows exactly per shape — and lands
    on the per-shape direct reduction."""
    spec = {
        "arch_type": "glm53_flash_vllm_fp8_kda_dsa_moe",
        "config": str(GLM53),
        "gpu": "NVIDIA B200",
        "dtype": "fp8",
        "arch_fp8": True,
        "arch_quant_dtype": "fp8",
    }
    monkeypatch.setattr(work_floors, "_pool_specs", lambda _log_dir: {"main": spec})
    # One decode batch size (routed models pin `matmul_tokens` in the key) with
    # contexts on both sides of the kpool top-k cap, so the attention rows are
    # far from affine in the summed `decode_kv`; a second group mixes prefill.
    decode = [
        {
            "occurrences": 1 + i % 3,
            "totals": _g53_geometry_totals([], [64 + 997 * i * j for j in range(8)]),
        }
        for i in range(30)
    ]
    mixed = [
        {"occurrences": 2, "totals": _g53_geometry_totals([(4096 * i, 504)], [100 * i + 1] * 8)}
        for i in range(30)
    ]
    composition = {"main/0": _columns(decode + mixed)}

    split = work_floors.compute_locked_compositions(tmp_path, composition)["main/0"]
    monkeypatch.setattr(work_floors, "_MIN_BASIS_GROUP", 10**9)
    direct = work_floors.compute_locked_compositions(tmp_path, composition)["main/0"]

    assert "error" not in split, split
    assert split["composition"]["affine_bases"] == 2
    assert split["composition"]["direct_fallback_bases"] == 0
    assert direct["composition"]["affine_bases"] == 0
    assert split["necessary"] == pytest.approx(direct["necessary"], rel=1e-12)
    assert split["segmented"] == pytest.approx(direct["segmented"], rel=1e-12)
    split_rows = {row["name"]: row for row in split["segments"]}
    direct_rows = {row["name"]: row for row in direct["segments"]}
    assert split_rows.keys() == direct_rows.keys()
    for name, row in direct_rows.items():
        assert split_rows[name]["compute_dtype"] == row["compute_dtype"]
        for field in ("flops", "bytes", "necessary"):
            assert split_rows[name][field] == pytest.approx(row[field], rel=1e-12, abs=1e-300)


def test_split_basis_falls_back_when_validation_fails(monkeypatch, tmp_path):
    spec = {
        "arch_type": "glm53_flash_vllm_fp8_kda_dsa_moe",
        "config": str(GLM53),
        "gpu": "NVIDIA B200",
        "dtype": "fp8",
        "arch_fp8": True,
        "arch_quant_dtype": "fp8",
    }
    monkeypatch.setattr(work_floors, "_pool_specs", lambda _log_dir: {"main": spec})
    monkeypatch.setattr(work_floors, "_segment_work_matches", lambda *_values: False)
    shapes = [
        {"occurrences": 1, "totals": _g53_geometry_totals([], [100 + 50 * i] * 4)}
        for i in range(30)
    ]
    result = work_floors.compute_locked_compositions(tmp_path, {"main/0": _columns(shapes)})[
        "main/0"
    ]
    assert "error" not in result, result
    assert result["composition"]["affine_bases"] == 0
    assert result["composition"]["direct_fallback_bases"] == 1


@pytest.mark.parametrize("dtype", ["fp8", "nvfp4"])
@pytest.mark.parametrize("arch", ["kda_dsa_moe", "dp_attn_ep_moe", "pp_kda_dsa_moe"])
def test_glm53_location_map_consumes_every_semantic_row_once(dtype, arch):
    arch_type = f"glm53_flash_vllm_{dtype}_{arch}"
    config = GLM53 if dtype == "fp8" else GLM53_NVFP4
    model = work_floors._model_for_spec({"arch_type": arch_type, "config": str(config)})
    shapes = (([], [2048] * 32), ([(0, 2048)], []), ([(2019, 29)], [3000]))
    labels = [
        model.label(work_floors._aggregate_workload(_g53_geometry_totals(prefill, decode)))
        for prefill, decode in shapes
    ]
    _rows_by_calls("glm53_flash", arch_type, *labels)


# --- DFlash2 proposer (glm53_vllm_nvfp4_dsa_moe_dflash2) -------------------------
#
# Draft checkpoint incoai/GLM-5.3-DFlash2 (`model/config/glm53_dflash2.json`): six
# non-causal sliding-window Qwen3 layers, hidden 6144, intermediate 12288, 64 query /
# 8 KV heads of 128, window 2048, two-tap grouped convolutions of group 16, six
# target layers fused by `fc`, a rank-256 top-16 candidate selector. It ships no
# embedding or lm_head: vLLM shares the target's.

GLM53_DFLASH2 = Path(__file__).resolve().parents[1] / "model" / "config" / "glm53_dflash2.json"
DFLASH2_SNAPSHOT = Path(
    "/raid/hf/hub/models--incoai--GLM-5.3-DFlash2/snapshots/425aa615ce320caac34400208b30808c8f14f76c"
)
D_H, D_I, D_HQ, D_HKV, D_HD, D_L, D_V, D_W = 6144, 12288, 64, 8, 128, 6, 154880, 2048
D_CONV_N = 2 * 2 * (D_H // 16)  # kernel_projection: hidden -> 2 * taps * groups
D_CONV_BASE = 2 * 2 * D_H  # base_kernel [2, taps, hidden]
D_RANK, D_TOPK = 256, 16
D_LAYER_PARAMS = (
    (D_HQ + 2 * D_HKV) * D_HD * D_H  # q/k/v
    + D_H * D_HQ * D_HD  # o
    + 3 * D_H * D_I  # gate, up, down
    + 2 * D_CONV_N * D_H  # attention_conv / mlp_conv projections
    + 2 * D_CONV_BASE
    + 2 * D_H  # input / post-attention norms
    + 2 * D_HD  # q_norm, k_norm
)
D_PARAMS = (
    D_L * D_LAYER_PARAMS
    + D_H * 6 * D_H  # fc over six target layers
    + 2 * D_H  # hidden_norm, final norm
    + D_RANK * D_H  # selector hidden_projection
    + 2 * D_V * D_RANK  # predecessor / successor codebooks
)


@pytest.fixture(scope="module")
def dflash2():
    return work_floors._dflash2_model(str(GLM52_NVFP4), str(GLM53_DFLASH2), D_W)


def _speculative_totals(prefill, decode, depth=7) -> dict:
    geometry = {"draft_tokens": depth, "max_model_len": 8192, "prefill": prefill, "decode": decode}
    return {
        "matmul_tokens": sum(q for _, q in prefill) + sum(q for _, q in decode),
        "prefill_tokens": sum(q for _, q in prefill),
        "prefill_requests": len(prefill),
        "prefill_pairs": sum(q * p + q * (q + 1) // 2 for p, q in prefill),
        "prefill_cached": sum(p for p, _ in prefill),
        "decode_passes": len(decode),
        "decode_kv": sum(kv - q for kv, q in decode),
        "speculative_geometry": {json.dumps(geometry): 1},
    }


def _dflash2_workload(prefill, decode, depth=7):
    from model.work.speculative import aggregate_workload

    return aggregate_workload(_speculative_totals(prefill, decode, depth), "dflash2")


def test_dflash2_window_pairs_match_brute_force():
    from model.work.attention.dflash2 import window_pairs

    for q, context, window in [
        (8, 0, 2048),
        (8, 100, 16),
        (8, 2040, 2048),
        (3, 7, 4),
        (8, 9000, 2048),
    ]:
        keys = context + q
        brute = sum(
            1
            for i in range(q)
            for key in range(keys)
            if abs((context + i) - key) < window  # HF/vLLM symmetric non-causal window
        )
        assert window_pairs(q, keys, window) == brute


def test_dflash2_draft_params_are_hand_derived(dflash2):
    assert D_PARAMS == 2_459_424_256
    target = load_model(GLM52_NVFP4)
    wl = _dflash2_workload([[0, 16]], [[100, 8]])
    body = target.label(replace(wl, stages={})).params["total"]
    assert dflash2.label(wl).params["total"] - body == D_PARAMS
    # The proposer replaces the checkpoint's MTP layer, which the target never runs.
    assert not any(stack.stage and stack.stage.startswith("mtp") for stack in dflash2.layers)


@pytest.mark.skipif(not DFLASH2_SNAPSHOT.exists(), reason="GLM-5.3-DFlash2 checkpoint not present")
def test_dflash2_params_match_the_safetensors_header():
    import struct

    with open(DFLASH2_SNAPSHOT / "model.safetensors", "rb") as handle:
        header = json.loads(handle.read(struct.unpack("<Q", handle.read(8))[0]))
    header.pop("__metadata__", None)
    assert sum(math.prod(entry["shape"]) for entry in header.values()) == D_PARAMS
    assert not any("embed_tokens" in name or "lm_head" in name for name in header)


def test_dflash2_stage_flop_and_byte_goldens(dflash2):
    # Two verify requests ending at contexts 100 and 4104, one 16-token prompt:
    # R = 3 requests, k = 7, C = 32 context rows, 24 draft rows, 21 scored positions.
    label = dflash2.label(_dflash2_workload([[0, 16]], [[100, 8], [4104, 8]]))
    seg = {s.name: s for s in label.segments}
    assert seg["dflash2_context.fc"].flops_total == 2 * 32 * D_H * 6 * D_H
    assert seg["dflash2_context.fc"].bytes_total == D_H * 6 * D_H * 2
    assert seg["dflash2_context_kv.kv_proj"].flops_total == D_L * 2 * 32 * 2 * D_HKV * D_HD * D_H
    # FP8 cache (`--kv-cache-dtype fp8_e4m3`): one byte per element, K and V.
    assert seg["dflash2_context_kv.kv_cache_append"].bytes_total == D_L * 32 * 2 * D_HKV * D_HD
    assert seg["dflash2_draft.qkv"].flops_total == D_L * 2 * 24 * (D_HQ + 2 * D_HKV) * D_HD * D_H
    assert seg["dflash2_draft.attention_conv_proj"].flops_total == D_L * 2 * 24 * D_CONV_N * D_H
    # Blocks of 8 over 100+8 and 16+8 keys see every key; over 4104+8 keys each
    # query sees min(4112, 2048 + t), t = 0..7: 8 * 2048 + 28.
    pairs = 8 * 108 + (8 * 2048 + 28) + 8 * 24
    assert seg["dflash2_draft.attn"].flops_total == D_L * 4 * D_HQ * D_HD * pairs
    assert seg["dflash2_draft.attn"].compute_dtype == "fp8"
    # Cached context keys read: the window's union, min(context, W - 1).
    assert seg["dflash2_draft.attn"].bytes_total == D_L * (100 + 2047 + 16) * 2 * D_HKV * D_HD
    assert seg["dflash2_select.lm_head"].flops_total == 2 * 21 * D_H * D_V
    assert seg["dflash2_select.lm_head"].bytes_total == 0  # the target's head, read once
    assert seg["dflash2_select.hidden_projection"].flops_total == 2 * 21 * D_RANK * D_H
    assert seg["dflash2_select.edge_scores"].flops_total == 2 * 21 * D_TOPK * D_TOPK * D_RANK
    # Predecessors: an anchor plus the candidates of positions 1..6; successors:
    # the candidates of all seven positions; each a BF16 rank-256 row.
    gathered = (3 * (1 + 6 * D_TOPK) + 21 * D_TOPK) * D_RANK * 2
    assert seg["dflash2_select.codebook_gather"].bytes_total == gathered
    # The target verifies every row and samples each one.
    assert seg["lm_head"].flops_total == 2 * (1 + 16) * D_H * D_V
    assert all(s.compute_dtype in ("bf16", "fp8") for name, s in seg.items() if "dflash2" in name)


def test_dflash2_rejects_a_sliding_window_the_checkpoint_does_not_have():
    with pytest.raises(ValueError, match="draft_sliding_window"):
        work_floors._dflash2_model(str(GLM52_NVFP4), str(GLM53_DFLASH2), 4096)


# --------------------------------------------------------------------------- #
# DeepSeek-V4.1-Flash: sliding-window + compressed sparse attention, mHC, engram
# --------------------------------------------------------------------------- #
# Hand-derived from DeepSeek's reference inference/model.py, the config, and the
# checkpoint's safetensors headers (logical FP4 elements unpacked, scales not
# parameters). The vision tower is excluded; the DSpark draft (mtp.*) is staged and
# counts only when a workload runs it (DSpark goldens below).

DSV41 = Path(__file__).resolve().parents[1] / "model" / "config" / "deepseek_v41_flash.json"
V41_H, V41_V, V41_Q, V41_HD, V41_NH, V41_OL, V41_OG = 5120, 129280, 1280, 512, 64, 1024, 8
V41_E, V41_K, V41_I = 384, 6, 2304
V41_IH, V41_ID, V41_TOPK, V41_W, V41_HC, V41_MIX = 32, 128, 512, 128, 4, 24
V41_CAND = 2048 * 8
V41_ENGRAM_ROWS = (384_006_168, 384_016_682)
V41_ENGRAM_COLS = 3 * 8  # (max_ngram 4 - 1) n-grams x 8 heads
V41_ATTN_MM = (
    V41_Q * V41_H  # wq_a
    + V41_NH * V41_HD * V41_Q  # wq_b
    + V41_HD * V41_H  # wkv
    + V41_OG * V41_OL * (V41_NH * V41_HD // V41_OG)  # block-diagonal wo_a
    + V41_H * V41_OG * V41_OL  # wo_b
)
V41_ATTN_VEC = V41_Q + V41_HD + V41_NH  # q_norm, kv_norm, attn_sink
V41_COMP2 = 2 * V41_HD * V41_H + V41_HD  # compressor wkv + wgate + norm (ratio 2)
V41_COMP1 = V41_HD * V41_H + V41_HD  # compressor wkv + norm (ratio 1)
V41_IDX_Q = V41_IH * V41_ID * V41_Q + V41_IH * V41_H  # indexer wq_b + weights_proj
V41_IDX_OWNER = V41_IDX_Q + V41_ID * V41_HD + V41_ID  # + wk + k_norm
V41_MHC = 2 * (V41_MIX * V41_HC * V41_H + V41_MIX + 3)  # fn, base, scale per sublayer
V41_EXPERT = 3 * V41_I * V41_H
V41_LAYER = (
    V41_ATTN_MM
    + V41_ATTN_VEC
    + 2 * V41_H  # attn_norm, ffn_norm
    + V41_MHC
    + V41_E * V41_H  # router
    + V41_E  # router selection bias
    + V41_E * V41_EXPERT
    + V41_EXPERT  # shared expert
)
V41_ENGRAM_WKV = V41_H * (V41_HC + 1) * V41_ENGRAM_COLS * 256
V41_ENGRAM = sum(V41_ENGRAM_ROWS) * 256 + 2 * (V41_ENGRAM_WKV + 2 * V41_HC * V41_H)


@pytest.fixture(scope="module")
def dsv41():
    return load_model(DSV41)


def test_dsv41_parameter_goldens_reconcile_with_the_checkpoint(dsv41):
    label = dsv41.label(Workload(matmul_tokens=0, head_positions=0))
    total = (
        40 * V41_LAYER
        + 3 * V41_COMP2
        + V41_COMP1
        + 4 * V41_IDX_OWNER
        + 4 * V41_IDX_Q
        + V41_ENGRAM
        + 2 * V41_V * V41_H  # embed + untied head
        + V41_H  # final norm
    )
    # Sum of every non-vision, non-mtp, non-scale safetensors tensor (I8 FP4
    # packs x2), minus the image-only router bias_vl: 763,205,315,794 - MTP
    # 14,225,362,530 - vision/aligner/image tokens 485,268,480 - bias_vl 15,360.
    assert total == 763_205_315_794 - 14_225_362_530 - 485_268_480 - 15_360
    assert label.params["total"] == total == 748_494_669_424
    active_layers = (
        40 * (V41_LAYER - V41_E * V41_EXPERT + V41_K * V41_EXPERT)
        + 3 * V41_COMP2
        + V41_COMP1
        + 4 * V41_IDX_OWNER
        + 4 * V41_IDX_Q
        + 2 * (V41_ENGRAM_WKV + 2 * V41_HC * V41_H + V41_ENGRAM_COLS * 256)  # hashed rows only
        + V41_H
    )
    assert label.params["activated"]["layers"] == active_layers == 15_468_672_112
    assert label.params["activated"]["with_embed_head"] == active_layers + 2 * V41_V * V41_H
    breakdown = label.params["breakdown"]
    assert breakdown["experts"] == 40 * V41_E * V41_EXPERT == 543_581_798_400
    assert breakdown["engram"] == V41_ENGRAM == 196_928_504_320
    assert breakdown["mhc"] == 40 * V41_MHC
    assert sum(breakdown.values()) == total
    assert compute_parameter_counts(DSV41)["total"] == total


def test_dsv41_weight_bytes_reconcile_with_the_checkpoint(dsv41):
    # MXFP4 experts: half a byte per weight plus one E8M0 byte per 32 along K.
    expert_bytes = V41_EXPERT // 2 + (2 * V41_I * V41_H + V41_H * V41_I) // 32
    assert expert_bytes == 17_694_720 + 1_105_920
    # 278.6 GB quoted for the checkpoint's packed experts = 40x384 body experts
    # plus 3x128 DSpark experts, values only.
    assert (40 * V41_E + 3 * 128) * V41_EXPERT // 2 == 278_585_671_680
    # 196.9 GB quoted for engram = both FP8 tables plus both wkv, values only.
    assert sum(V41_ENGRAM_ROWS) * 256 + 2 * V41_ENGRAM_WKV == 196_928_422_400
    label = dsv41.label(Workload.causal_lm(prefill=[(2048, 0)], sampled=1))
    by_name = {segment.name: segment for segment in label.segments}
    # Routed experts are read as the run routes them; the model gives one's bytes.
    routed = [segment for segment in label.segments if segment.routed]
    assert sum(segment.count for segment in routed) == 2 * 40
    assert all(segment.bytes == 0.0 for segment in routed)
    assert _routed_expert_bytes(dsv41, label) == 40 * V41_E * expert_bytes
    # FP8 32x32 blocks with one E8M0 byte each; FP32 mixing; gathered engram rows.
    assert by_name["l0_swa.wq_a"].bytes == V41_Q * V41_H + (V41_Q // 32) * (V41_H // 32)
    assert by_name["l0_swa.wo_a"].bytes == V41_OG * (V41_OL * 4096 + 32 * 128)
    assert by_name["l0_swa.router"].bytes == V41_E * V41_H * 2
    assert by_name["l0_swa.mhc_attn.fn"].bytes == V41_MIX * V41_HC * V41_H * 4
    assert by_name["l1_swa_engram.engram.table"].bytes == 2048 * V41_ENGRAM_COLS * 264
    assert by_name["lm_head"].bytes == V41_V * V41_H * 2


def _dsv41_attention_expectations(prefill: bool):
    """(attn pairs by ratio, index pairs by role, kv bytes) for the two goldens."""
    if prefill:  # one 2048-token chunk, no prefix
        window = V41_W * (V41_W + 1) // 2 + (2048 - V41_W) * V41_W
        # sum_j min(512, j // 2): floor sum to j=1023, then 1025 saturated queries.
        ratio2 = (2 * 511 * 510 // 2 + 511 * 2) + 1025 * V41_TOPK
        ratio1 = V41_TOPK * (V41_TOPK + 1) // 2 + (2048 - V41_TOPK) * V41_TOPK
        index2 = 1024 * 1024  # sum_j j // 2
        index1 = 2048 * 2049 // 2  # below the 16384-position candidate cap
        kv = (
            40 * V41_W * 528  # ring keeps only the last window of the chunk
            + (3 * 1024 + 2048) * 288  # new compressed latents
            + (3 * 1024 + 2048) * 68  # new index keys
        )  # no cached reads, no carried partial group (2048 is even)
    else:  # one decode token at kv_len 4096 (4095 cached)
        window = V41_W
        ratio2 = V41_TOPK  # min(512, 4096 // 2)
        ratio1 = V41_TOPK
        index2 = 4096 // 2
        index1 = 4096
        reads = (
            40 * (V41_W - 1) * 528
            + 38 * V41_TOPK * 288
            + 3 * (4095 // 2) * 68  # ratio-2 owners score every cached entry
            + 5 * 4095 * 68  # layer 20 and the four candidate consumers
        )
        appends = 40 * 528 + 4 * 288 + 4 * 68
        kv = reads + appends + 3 * 4096  # position 4095 completes a pair: one state read
    attn_pairs = 2 * window + 18 * (window + ratio2) + 20 * (window + ratio1)
    index_pairs = 3 * index2 + 5 * index1
    return attn_pairs, index_pairs, kv


@pytest.mark.parametrize("prefill", [False, True])
def test_dsv41_flop_and_state_goldens(dsv41, prefill):
    tokens = 2048 if prefill else 1
    workload = (
        Workload.causal_lm(prefill=[(2048, 0)], sampled=1)
        if prefill
        else Workload.causal_lm(decode=[4096], sampled=1)
    )
    label = dsv41.label(workload)
    attn_pairs, index_pairs, kv = _dsv41_attention_expectations(prefill)
    new_latents = 3 * 1024 + 2048 if prefill else 4
    expected = {
        "attn_proj": 2
        * tokens
        * (40 * V41_ATTN_MM + 3 * 2 * V41_HD * V41_H + V41_HD * V41_H + 8 * V41_IDX_Q)
        + 2 * new_latents * V41_ID * V41_HD,  # indexer wk runs per new latent
        "attn_internal": 2 * V41_NH * (2 * V41_HD) * attn_pairs + 2 * V41_IH * V41_ID * index_pairs,
        "ffn": 2 * tokens * 40 * (V41_K + 1) * V41_EXPERT,
        "router": 2 * tokens * 40 * V41_E * V41_H,
        "lm_head": 2 * V41_V * V41_H,
        "mhc": 2 * tokens * 80 * V41_MIX * V41_HC * V41_H,
        "engram": 2 * tokens * 2 * V41_ENGRAM_WKV,
    }
    assert label.flops == expected
    if prefill:
        assert label.flops_total == 69_062_896_386_048
    else:
        assert label.flops_total == 35_699_294_208
    assert label.bytes["kv"] == kv


def test_dsv41_collapsed_analyzer_geometry_matches_exact_single_requests(dsv41):
    """floors.py sends one summed interaction per phase; one request is exact."""
    for totals, exact in (
        (
            {"matmul_tokens": 1, "prefill_tokens": 0, "decode_passes": 1, "prefill_pairs": 0,
             "prefill_cached": 0, "decode_kv": 4096, "prefill_requests": 0},
            Workload.causal_lm(decode=[4096], sampled=1),
        ),
        (
            {"matmul_tokens": 2048, "prefill_tokens": 2048, "decode_passes": 0,
             "prefill_pairs": 2048 * 2049 // 2, "prefill_cached": 0, "decode_kv": 0,
             "prefill_requests": 1},
            Workload.causal_lm(prefill=[(2048, 0)], sampled=1),
        ),
    ):
        collapsed = dsv41.label(work_floors._aggregate_workload(totals))
        direct = dsv41.label(exact)
        assert {s.name: (s.flops_total, s.bytes_total) for s in collapsed.segments} == {
            s.name: (s.flops_total, s.bytes_total) for s in direct.segments
        }


def test_dsv41_sparse_caps_and_candidate_restriction(dsv41):
    long_decode = dsv41.label(Workload.causal_lm(decode=[65_536], sampled=1))
    rows = {segment.name: segment for segment in long_decode.segments}
    # Attention saturates at window + top-k regardless of context.
    assert rows["c1_share.attn.decode"].flops == 2 * V41_NH * 2 * V41_HD * (V41_W + V41_TOPK)
    # Layer 20 scores every entry; the candidate consumers only 2048 blocks x 8.
    assert rows["c1_source_candidate.indexer.decode"].flops == 2 * V41_IH * V41_ID * 65_536
    assert rows["c1_candidate_index.indexer.decode"].flops == 2 * V41_IH * V41_ID * V41_CAND
    assert rows["c1_candidate_index.indexer.decode"].bytes == V41_CAND * 68
    # A ratio-2 decode token makes exactly one carried-group transaction.
    for kv_len in (4096, 4097):
        label = dsv41.label(Workload.causal_lm(decode=[kv_len], sampled=1))
        state = {s.name: s for s in label.segments}["c2_source.compressor_state"]
        assert state.bytes == 2 * V41_HD * 4
    # Every semantic row exists at zero work, so row sets never depend on the batch.
    empty = {s.name for s in dsv41.label(Workload.causal_lm(decode=[4096])).segments}
    mixed = {
        s.name for s in dsv41.label(Workload.causal_lm(prefill=[(7, 3)], decode=[9])).segments
    }
    assert empty == mixed


def test_dsv41_excludes_mtp_and_vision_and_keeps_bf16_modules(dsv41):
    assert dsv41.num_layers == 40
    body = [stack.count for stack in dsv41.layers if stack.stage is None]
    assert body == [1, 1, 2, 10, 1, 5, 1, 12, 4, 3]
    label = dsv41.label(Workload.causal_lm(decode=[4096], sampled=1))
    dtypes = {segment.name: segment.compute_dtype for segment in label.segments}
    assert dtypes["c2_source.compressor.wkv"] == "bf16"
    assert dtypes["c2_source.indexer.weights_proj"] == "bf16"
    assert dtypes["l0_swa.router"] == "bf16"
    assert dtypes["lm_head"] == "bf16"
    assert dtypes["l0_swa.expert_gate_up"] == "fp8"  # MXFP4 weights x FP8 activations
    assert dtypes["l0_swa.shared_down"] == "fp8"
    assert not any(name.startswith(("mtp", "dspark", "vision")) for name in dtypes)


# --- DSpark proposer (the checkpoint's mtp.{0,1,2}) -------------------------------
#
# Hand-derived from the reference inference/model.py (DSparkBlock, DSparkAttention,
# DSparkMarkovHead, forward_spec) and the safetensors headers: three sliding-window
# draft layers with the body's attention shapes, a 128-expert top-3 MXFP4 MoE with
# one FP8 shared expert, main_proj over layers 37/38/39 (3 x 5120 -> 5120), a
# rank-256 Markov head, block size 5. The confidence head and bias_vl never run.

V41_DS_L, V41_DS_E, V41_DS_K, V41_DS_RANK, V41_DS_BLOCK = 3, 128, 3, 256, 5
V41_DS_LAYER = (
    V41_ATTN_MM
    + V41_ATTN_VEC
    + 2 * V41_H  # attn_norm, ffn_norm
    + V41_MHC
    + V41_DS_E * V41_H  # router
    + V41_DS_E  # router selection bias
    + V41_DS_E * V41_EXPERT
    + V41_EXPERT  # shared expert
)
V41_DS_PARAMS = (
    V41_DS_L * V41_DS_LAYER
    + 3 * V41_H * V41_H  # main_proj
    + 2 * V41_H  # main_norm, final norm
    + 2 * V41_V * V41_DS_RANK  # markov embed + head
)


def _dspark_workload(prefill, decode, depth=V41_DS_BLOCK):
    from model.work.speculative import aggregate_workload

    geometry = {"draft_tokens": depth, "max_model_len": 131072, "prefill": prefill,
                "decode": decode}
    totals = {
        "matmul_tokens": sum(q for _, q in prefill) + sum(q for _, q in decode),
        "prefill_tokens": sum(q for _, q in prefill),
        "prefill_requests": len(prefill),
        "prefill_pairs": sum(q * p + q * (q + 1) // 2 for p, q in prefill),
        "prefill_cached": sum(p for p, _ in prefill),
        "decode_passes": len(decode),
        "decode_kv": sum(kv - q for kv, q in decode),
        "speculative_geometry": {json.dumps(geometry): 1},
    }
    return aggregate_workload(totals, "dspark")


def test_dsv41_moe_fusion_only_groups_the_fused_calls(dsv41):
    label = dsv41.label(_dspark_workload([[0, 16]], [[100, 6]]))
    live = _rows_by_calls("deepseek_v41", "deepseek_v41_vllm_dp_attn_ep_moe_dspark", label)
    # The same work is reached either by five separate locations or by two fused calls.
    for prefix in ("ffn.", "draft.ffn."):
        def rows(call):
            return sorted(row for group in _rows_of_call(live, prefix + call) for row in group)

        gate, topk = rows("routed.gate"), rows("routed.topk")
        routed, up, down = rows("routed.experts"), rows("shared.gate_up"), rows("shared.down")
        separate = gate + topk + routed + up + down
        assert all((gate, topk, routed, up, down))
        assert len(set(separate)) == len(separate)
        assert rows("routed.mega_gate") == sorted(gate + topk)
        assert rows("routed.mega_moe") == sorted(routed + up + down)


def test_dspark_params_reconcile_with_the_checkpoint(dsv41):
    from model.work.speculative import proposer_for

    assert proposer_for({s.stage for s in dsv41.layers if s.stage}) == "dspark"
    # Sum of every mtp.* safetensors tensor (I8 FP4 packs x2, scales excluded),
    # 14,225,362,530, minus three bias_vl [128] and the confidence head [1, 5376].
    assert V41_DS_PARAMS == 14_225_362_530 - 3 * 128 - 5376 == 14_225_356_770
    wl = _dspark_workload([[0, 16]], [[100, 6]])
    body = dsv41.label(replace(wl, stages={})).params
    label = dsv41.label(wl).params
    assert label["total"] - body["total"] == V41_DS_PARAMS
    active = (
        V41_DS_L * (V41_DS_LAYER - V41_DS_E * V41_EXPERT + V41_DS_K * V41_EXPERT)
        + 3 * V41_H * V41_H
        + 2 * V41_H
        + V41_DS_RANK  # one gathered markov embedding row
        + V41_V * V41_DS_RANK  # markov head
    )
    assert label["activated"]["layers"] - body["activated"]["layers"] == active
    # The non-speculative parameter overview is unchanged.
    assert compute_parameter_counts(DSV41)["total"] == 748_494_669_424


def test_dspark_stage_flop_and_byte_goldens(dsv41):
    # One 16-token prompt and two verifies (width 6) ending at contexts 100 and
    # 4104: R = 3 requests, C = 28 target rows, 15 block rows, 15 Markov steps.
    label = dsv41.label(_dspark_workload([[0, 16]], [[100, 6], [4104, 6]]))
    seg = {s.name: s for s in label.segments}
    fp8 = lambda n, k: n * k + (n // 32) * (k // 32)  # noqa: E731  FP8 32x32 + UE8M0
    # Context: main_proj over every target row, then each layer's wkv and the
    # surviving window entries (min(rows, 128) per request) at 528 B.
    assert seg["dspark_context.main_proj"].flops_total == 2 * 28 * V41_H * 3 * V41_H
    assert seg["dspark_context.main_proj"].bytes_total == fp8(V41_H, 3 * V41_H)
    assert seg["dspark_context.main_proj"].compute_dtype == "fp8"
    assert seg["dspark_context_kv.wkv"].flops_total == V41_DS_L * 2 * 28 * V41_HD * V41_H
    assert seg["dspark_context_kv.window_cache_append"].bytes_total == V41_DS_L * 28 * 528
    # Draft: 15 block rows through three full layers.
    rows = 15
    assert seg["dspark_draft.wq_b"].flops_total == V41_DS_L * 2 * rows * V41_NH * V41_HD * V41_Q
    assert seg["dspark_draft.router"].flops_total == V41_DS_L * 2 * rows * V41_DS_E * V41_H
    assert seg["dspark_draft.expert_gate_up"].flops_total == (
        V41_DS_L * 2 * rows * V41_DS_K * 2 * V41_I * V41_H
    )
    # One MXFP4 gate|up expert; which ones a step reads is the run's routing.
    expert_bytes = 2 * V41_I * V41_H // 2 + 2 * V41_I * V41_H // 32
    assert seg["dspark_draft.expert_gate_up"].bytes_total == 0.0
    _stack, gate_up = _routed_group(dsv41, "dspark_draft.expert_gate_up")
    assert dsv41.weight_bytes_per_instance(gate_up) == expert_bytes
    assert seg["dspark_draft.mhc_ffn.fn"].flops_total == V41_DS_L * 2 * rows * V41_MIX * 4 * V41_H
    # Each block query sees min(128, context) context keys plus the 5 block keys.
    pairs = 5 * ((16 + 5) + (100 + 5) + (128 + 5))
    assert seg["dspark_draft.attn"].flops_total == V41_DS_L * 2 * V41_NH * 2 * V41_HD * pairs
    assert seg["dspark_draft.attn"].bytes_total == V41_DS_L * (16 + 100 + 128) * 528
    assert "dspark_draft.window_cache_append" not in seg  # block keys are not cached
    # The target's head over every block row: FLOPs only, its weights read once.
    assert seg["dspark_draft.lm_head"].flops_total == 2 * rows * V41_H * V41_V
    assert seg["dspark_draft.lm_head"].bytes_total == 0
    # Markov: one rank-256 bias per drafted position, the BF16 head read once.
    assert seg["dspark_markov.markov_head"].flops_total == 2 * rows * V41_DS_RANK * V41_V
    assert seg["dspark_markov.markov_head"].bytes_total == V41_V * V41_DS_RANK * 2
    assert seg["dspark_markov.markov_embed"].bytes_total == rows * V41_DS_RANK * 2
    # The target verifies and samples every row.
    assert seg["lm_head"].flops_total == 2 * (1 + 12) * V41_H * V41_V
    draft_flops = sum(s.flops_total for name, s in seg.items() if name.startswith("dspark"))
    expected = (
        2 * 28 * V41_H * 3 * V41_H
        + V41_DS_L * 2 * 28 * V41_HD * V41_H
        + V41_DS_L * 2 * rows * (
            V41_ATTN_MM
            + 2 * V41_MIX * 4 * V41_H
            + V41_DS_E * V41_H
            + (V41_DS_K + 1) * V41_EXPERT
        )
        + V41_DS_L * 2 * V41_NH * 2 * V41_HD * pairs
        + 2 * rows * V41_H * V41_V
        + 2 * rows * V41_DS_RANK * V41_V
    )
    assert draft_flops == expected


def test_dspark_drafts_as_deep_as_the_engine_was_asked(dsv41):
    # SGLang runs the block that --speculative-dspark-block-size names, here 6 on a
    # block-5 checkpoint. Two verifies (width 7) ending at contexts 100 and 4104.
    label = dsv41.label(_dspark_workload([], [[100, 7], [4104, 7]], depth=6))
    seg = {s.name: s for s in label.segments}
    rows = 2 * 6
    assert seg["dspark_draft.wq_b"].flops_total == V41_DS_L * 2 * rows * V41_NH * V41_HD * V41_Q
    pairs = 6 * ((100 + 6) + (128 + 6))
    assert seg["dspark_draft.attn"].flops_total == V41_DS_L * 2 * V41_NH * 2 * V41_HD * pairs
    assert seg["dspark_draft.attn"].bytes_total == V41_DS_L * (100 + 128) * 528
    assert seg["dspark_markov.markov_head"].flops_total == 2 * rows * V41_DS_RANK * V41_V
    assert seg["lm_head"].flops_total == 2 * 14 * V41_H * V41_V


def test_dspark_never_touches_a_non_speculative_label(dsv41):
    workload = Workload.causal_lm(decode=[4096] * 3, sampled=3)
    assert not any(s.name.startswith("dspark") for s in dsv41.label(workload).segments)


# ---------------------------------------------------------------------------
# Pipeline-parallel stages: each stage keeps its share of the whole model's label.
# ---------------------------------------------------------------------------

# Uneven, non-default splits, so a stage boundary cuts through every stack.
_PP_LAYOUTS = {
    "glm53": (GLM53, [(0, 2), (2, 9), (9, 30), (30, 45)]),
    "glm52": (GLM52, [(0, 4), (4, 7), (7, 41), (41, 78)]),
}
_PP_DECODE = {
    "matmul_tokens": 8,
    "prefill_tokens": 0,
    "decode_passes": 8,
    "prefill_pairs": 0,
    "prefill_cached": 0,
    "decode_kv": 8 * 4096,
    "prefill_requests": 0,
    # Exact per-request geometry: GLM-5.3's kpool DSA refuses collapsed sums.
    "request_geometry": {"decode:4096": 8},
}
_PP_PREFILL = {
    "matmul_tokens": 256,
    "prefill_tokens": 256,
    "decode_passes": 0,
    "prefill_pairs": 256 * 257 // 2,
    "prefill_cached": 0,
    "decode_kv": 0,
    "prefill_requests": 1,
    "request_geometry": {"prefill:0:256": 1},
}


def _pp_case(monkeypatch, arch: str):
    config, layout = _PP_LAYOUTS[arch]
    pp_model = load_model(config)
    spec = {
        "config": str(config),
        "gpu": "H200",
        "dtype": "bf16",
        "arch_fp8": pp_model.quant is not None,
    }
    monkeypatch.setattr(work_floors, "_pool_specs", lambda _log_dir: {"pp": spec})
    monkeypatch.setattr(work_floors, "_model", lambda _config_path: pp_model)
    stages = {f"pp/{index}": list(layers) for index, layers in enumerate(layout)}
    return pp_model, stages


def _assert_stages_sum_to_whole(stage_results: list[dict], whole: dict) -> None:
    assert sum(result["necessary"] for result in stage_results) == pytest.approx(
        whole["necessary"], rel=1e-12
    )
    assert sum(result["segmented"] for result in stage_results) == pytest.approx(
        whole["segmented"], rel=1e-12
    )
    for result in stage_results:
        assert 0 < result["necessary"] <= result["segmented"] * (1 + 1e-12)
    whole_segments = {segment["name"]: segment for segment in whole["segments"]}
    for field in ("flops", "bytes", "necessary"):
        stage_sums: dict[str, float] = {}
        for result in stage_results:
            for segment in result["segments"]:
                stage_sums[segment["name"]] = stage_sums.get(segment["name"], 0.0) + segment[field]
        assert stage_sums.keys() <= whole_segments.keys()
        for name, segment in whole_segments.items():
            assert stage_sums.get(name, 0.0) == pytest.approx(segment[field], rel=1e-12, abs=1e-30)


@pytest.mark.parametrize("arch", sorted(_PP_LAYOUTS))
def test_pipeline_stage_shares_own_every_row_exactly_once(arch):
    config, layout = _PP_LAYOUTS[arch]
    pp_model = load_model(config)
    segments = pp_model.label(
        Workload.causal_lm(decode=[4096] * 4, prefill=[(512, 0)], sampled=5)
    ).segments
    for segment in segments:
        shares = [pp_model.pipeline_stage_share(segment, layers) for layers in layout]
        assert sum(shares) == pytest.approx(1.0), segment.name
    by_name = {segment.name: segment for segment in segments}
    first, last = layout[0], layout[-1]
    assert pp_model.pipeline_stage_share(by_name["embedding"], first) == 1.0
    assert pp_model.pipeline_stage_share(by_name["lm_head"], last) == 1.0
    assert pp_model.pipeline_stage_share(by_name["lm_head"], first) == 0.0
    # Stacks own their checkpoint layers and tile the decoder.
    body = [stack for stack in pp_model.layers if stack.stage is None]
    assert sorted(layer for stack in body for layer in stack.layers) == list(
        range(pp_model.num_layers)
    )
    per_layer = next(segment for segment in segments if segment.count > 1)
    with pytest.raises(ValueError, match="cannot be placed"):
        pp_model.pipeline_stage_share(replace(per_layer, stack=None), first)
    with pytest.raises(ValueError):
        pp_model.pipeline_stage_share(by_name["embedding"], (0, pp_model.num_layers + 1))


def test_pipeline_stage_layers_follow_the_checkpoint_schedule(glm53):
    glm52 = load_model(GLM52)
    stacks52 = {stack.tag: stack.layers for stack in glm52.layers}
    assert stacks52["dense_full_index"] == (0, 1, 2)
    assert stacks52["sparse_initial_index_share"] == (3, 4, 5)
    assert stacks52["sparse_cycle_full_index"] == tuple(range(6, 78, 4))
    stacks53 = {stack.tag: stack.layers for stack in glm53.layers}
    assert stacks53["first_kda_dense"] == (0,)
    assert stacks53["dsa_moe"] == tuple(range(3, 45, 4))


def test_a_model_without_layer_ownership_refuses_a_stage_view(model):
    segments = model.label(Workload.causal_lm(decode=[4096], sampled=1)).segments
    stack_row = next(segment for segment in segments if segment.stack is not None)
    with pytest.raises(ValueError):
        model.pipeline_stage_share(stack_row, (0, 16))


@pytest.mark.parametrize("force_direct_fallback", [False, True])
@pytest.mark.parametrize("arch", sorted(_PP_LAYOUTS))
def test_locked_pipeline_stages_add_up_to_one_whole_model(monkeypatch, arch, force_direct_fallback):
    _pp_model, stages = _pp_case(monkeypatch, arch)
    monkeypatch.setattr(work_floors, "_MIN_BASIS_GROUP", 1)
    if force_direct_fallback:
        monkeypatch.setattr(work_floors, "_segment_work_matches", lambda *_values: False)
    composition = _columns(
        [
            {"occurrences": 5, "totals": _PP_DECODE},
            {
                "occurrences": 2,
                "totals": {
                    **_PP_DECODE,
                    "decode_kv": 8 * 65536,
                    "request_geometry": {"decode:65536": 8},
                },
            },
            {"occurrences": 3, "totals": _PP_PREFILL},
        ]
    )
    whole = work_floors.compute_locked_compositions(Path("unused"), {"pp/0": composition})["pp/0"]
    aliases = {key: "pp/0" for key in stages if key != "pp/0"}
    result = work_floors.compute_locked_compositions(
        Path("unused"), {"pp/0": composition}, stages, aliases
    )
    assert sorted(result) == sorted(stages)
    stage_results = [result[key] for key in sorted(stages, key=lambda key: int(key[3:]))]
    assert all("error" not in stage for stage in stage_results)
    _assert_stages_sum_to_whole(stage_results, whole)
    assert any(segment["name"] == "embedding" for segment in stage_results[0]["segments"])
    assert all(
        segment["name"] not in {"embedding", "lm_head"}
        for stage in stage_results[1:-1]
        for segment in stage["segments"]
    )
    # The pre-fix over-count: every stage carrying the whole model.
    assert sum(stage["necessary"] for stage in stage_results) < len(stages) * whole["necessary"]
    for stage in stage_results:
        assert stage["composition"] == whole["composition"]

    # Aliases alone (no stages) repeat the sent label unchanged.
    plain = work_floors.compute_locked_compositions(
        Path("unused"), {"pp/0": composition}, None, {"pp/1": "pp/0"}
    )
    assert plain["pp/1"] == plain["pp/0"] == whole


def test_locked_pipeline_stages_refuse_bad_layouts(monkeypatch):
    _pp_model, stages = _pp_case(monkeypatch, "glm53")
    composition = _columns([{"occurrences": 1, "totals": _PP_DECODE}])
    gap = {"pp/0": [0, 10], "pp/1": [12, 45]}
    result = work_floors.compute_locked_compositions(
        Path("unused"), {"pp/0": composition}, gap, {"pp/1": "pp/0"}
    )
    assert "do not tile" in result["pp/0"]["error"]
    assert result["pp/1"] == result["pp/0"]
    mixed = work_floors.compute_locked_compositions(
        Path("unused"), {"pp/0": composition}, {"pp/0": [0, 45]}, {"pp/1": "pp/0"}
    )
    assert "is not a stage" in mixed["pp/0"]["error"]
    with pytest.raises(ValueError, match="unsent"):
        work_floors.compute_locked_compositions(
            Path("unused"), {"pp/0": composition}, stages, {"pp/1": "pp/9"}
        )


def test_locked_pipeline_stages_accept_whole_replicated_pipelines(monkeypatch):
    _pp_model, stages = _pp_case(monkeypatch, "glm53")
    composition = _columns([{"occurrences": 1, "totals": _PP_DECODE}])
    ranges = list(stages.values())
    # Two replicas of the pipeline: each stage's layer range appears twice.
    replicated = {f"pp/{index}": layers for index, layers in enumerate(ranges + ranges)}
    aliases = {key: "pp/0" for key in replicated if key != "pp/0"}
    result = work_floors.compute_locked_compositions(
        Path("unused"), {"pp/0": composition}, replicated, aliases
    )
    assert all("error" not in result[key] for key in replicated)
    assert result[f"pp/{len(ranges)}"]["necessary"] == result["pp/0"]["necessary"]
    # One replica short a stage is not a whole number of pipelines.
    partial = {f"pp/{index}": layers for index, layers in enumerate(ranges + ranges[:1])}
    result = work_floors.compute_locked_compositions(
        Path("unused"),
        {"pp/0": composition},
        partial,
        {key: "pp/0" for key in partial if key != "pp/0"},
    )
    assert "not whole pipeline replicas" in result["pp/0"]["error"]


@pytest.mark.parametrize("arch", sorted(_PP_LAYOUTS))
def test_unlocked_pipeline_stage_levels_add_up_to_one_whole_model(monkeypatch, arch):
    _pp_model, stages = _pp_case(monkeypatch, arch)
    totals = {
        field: _PP_DECODE[field] * 10 + _PP_PREFILL[field] * 3
        for field in _PP_DECODE
        if field != "request_geometry"
    }
    totals["request_geometry"] = {"decode:4096": 80, "prefill:0:256": 3}
    whole = work_floors.compute_floors(Path("unused"), {"pp/0": totals})["pp/0"]
    levels = {key: totals for key in stages}
    levels["pp/__saturated_worker__/1"] = totals
    levels["pp"] = totals
    levels["cluster"] = totals
    result = work_floors.compute_floors(Path("unused"), levels, stages)
    _assert_stages_sum_to_whole([result[key] for key in stages], whole)
    assert result["pp/__saturated_worker__/1"] == result["pp/1"]
    assert "sum of its stages" in result["pp"]["error"]
    assert "sum of its stages" in result["cluster"]["error"]


# ---------------------------------------------------------------------------
# Inkling (InklingForConditionalGeneration): relative-position SWA/global attention,
# short convolutions, sink-expert MoE, ModelOpt NVFP4 routed experts.
# ---------------------------------------------------------------------------

INKLING_SMALL = (
    Path(__file__).resolve().parents[1] / "model" / "config" / "inkling_small_nvfp4.json"
)
INKLING_LARGE = Path(__file__).resolve().parents[1] / "model" / "config" / "inkling_nvfp4.json"
# Inkling-Small text_config, read off config.json and the checkpoint shapes.
INK_H, INK_LAYERS, INK_HEADS, INK_KV, INK_HD, INK_DREL = 4096, 42, 32, 8, 128, 16
INK_REL_EXTENT, INK_WINDOW, INK_SCONV = 1024, 512, 4
INK_DENSE_I, INK_I, INK_E, INK_TOPK, INK_SINKS = 16384, 2048, 256, 6, 2
INK_VOCAB, INK_VOCAB_ROWS = 200_058, 201_024
INK_GLOBAL = (5, 11, 17, 23, 29, 35, 41)
INK_STACKS = {
    "local_dense": (0, 1),
    "local_bf16_moe": (2,),
    "local_nvfp4_moe": tuple(
        layer for layer in range(3, INK_LAYERS) if layer not in INK_GLOBAL
    ),
    "global_nvfp4_moe": INK_GLOBAL,
}
# Logical text-path (`model.llm.*`) parameters of the safetensors headers: equal in
# thinkingmachines/Inkling-Small (BF16; 265,956,439,090 in all, with 64,080,384
# vision + 5,246,976 audio + 2,231,912,456 MTP) and Inkling-Small-NVFP4 @ b6a99534
# (two E2M1 weights per packed byte, scales excluded).
INK_SMALL_TEXT_PARAMS = 263_655_199_274
# thinkingmachines/Inkling-NVFP4 headers, model.llm.* (952,377,623,626 in all).
INK_LARGE_TEXT_PARAMS = 947_025_564_226
# Inkling-Small-NVFP4 model.llm.* stored bytes, and the parts model.work leaves
# out: the per-tensor scalars it treats as negligible — per-expert FP32 scale2
# (79,872 B), BF16 input_amax (156 B), int64 original_shape (1,872 B) — and the
# 966 padding rows of embed and unembed, which no forward reads.
INK_SMALL_TEXT_BYTES = 166_130_594_960
INK_SMALL_UNREAD_BYTES = 79_872 + 156 + 1_872 + 2 * (INK_VOCAB_ROWS - INK_VOCAB) * INK_H * 2


def _inkling_text_params(
    hidden, layers, heads, kv_global, kv_local, head_dim, global_layers, dense_layers,
    dense_intermediate, intermediate, *, d_rel=16, rel_extent=1024, window=512, sconv=4,
    experts=256, top_k=6, sinks=2, rows=201_024, activated=False,
):
    """Hand inventory of one Inkling text decoder, tensor by checkpoint tensor."""
    total = 2 * rows * hidden + 2 * hidden  # embed, unembed; embed_norm, final norm
    if activated:
        total -= 2 * rows * hidden
    for layer in range(layers):
        is_global = layer in global_layers
        kv = kv_global if is_global else kv_local
        total += (heads + 2 * kv) * head_dim * hidden + heads * d_rel * hidden  # wq|wk|wv|wr
        total += hidden * heads * head_dim  # wo_ud
        total += d_rel * (rel_extent if is_global else window)  # rel_logits_proj
        total += 2 * kv * head_dim * sconv + 2 * head_dim  # k/v_sconv, q/k_norm
        total += 2 * hidden * sconv + 2 * hidden  # attn/mlp_sconv, attn/mlp_norm
        if layer < dense_layers:
            total += 3 * dense_intermediate * hidden + 1  # w13_dn, w2_md, global_scale
            continue
        used_experts = top_k if activated else experts
        total += used_experts * 3 * intermediate * hidden  # routed w13 + w2
        total += sinks * 3 * intermediate * hidden  # sink (shared) w13 + w2
        total += (experts + sinks) * hidden + experts + 1  # gate weight, bias, global_scale
    return total


@pytest.fixture(scope="module")
def inkling():
    return load_model(INKLING_SMALL)


def test_inkling_registry_schedule_and_precision(inkling):
    from model.work.models import inkling as inkling_builder

    assert REGISTRY["InklingForConditionalGeneration"] is inkling_builder.build
    assert {stack.tag: stack.layers for stack in inkling.layers} == INK_STACKS
    assert inkling.vocab == INK_VOCAB and inkling.param_vocab == INK_VOCAB_ROWS
    by_tag = {stack.tag: stack for stack in inkling.layers}
    assert by_tag["global_nvfp4_moe"].attn.window is None
    assert by_tag["global_nvfp4_moe"].attn.rel_extent == INK_REL_EXTENT
    assert by_tag["local_nvfp4_moe"].attn.window == INK_WINDOW
    assert by_tag["local_nvfp4_moe"].attn.rel_extent == INK_WINDOW
    router = by_tag["local_nvfp4_moe"].ffn.matmul_groups()[0]
    assert (router.name, router.n) == ("router", INK_E + INK_SINKS)  # 258, not vLLM's 264
    dtypes = {
        segment.name: segment.compute_dtype
        for segment in inkling.label(Workload.causal_lm(decode=[64])).segments
    }
    assert dtypes["local_nvfp4_moe.expert_gate_up"] == "fp4"
    assert dtypes["global_nvfp4_moe.expert_down"] == "fp4"
    # Layer 2's experts are excluded from quantization; everything else is BF16.
    assert dtypes["local_bf16_moe.expert_gate_up"] == "bf16"
    fp4 = {name for name, dtype in dtypes.items() if dtype == "fp4"}
    assert fp4 == {
        f"{tag}.expert_{projection}"
        for tag in ("local_nvfp4_moe", "global_nvfp4_moe")
        for projection in ("gate_up", "down")
    }


def test_inkling_params_reconcile_with_the_safetensors_headers(inkling):
    params = inkling.label(Workload(matmul_tokens=0, head_positions=0)).params
    hand = _inkling_text_params(
        INK_H, INK_LAYERS, INK_HEADS, INK_KV, INK_KV, INK_HD, INK_GLOBAL, 2, INK_DENSE_I, INK_I
    )
    assert hand == INK_SMALL_TEXT_PARAMS
    assert params["total"] == INK_SMALL_TEXT_PARAMS
    activated = _inkling_text_params(
        INK_H, INK_LAYERS, INK_HEADS, INK_KV, INK_KV, INK_HD, INK_GLOBAL, 2, INK_DENSE_I, INK_I,
        activated=True,
    )
    assert params["activated"]["layers"] == activated == 10_350_170_666
    assert params["activated"]["with_embed_head"] == 11_996_959_274
    assert params["breakdown"]["embedding"] == params["breakdown"]["lm_head"] == 201_024 * 4096
    assert params["breakdown"]["experts"] == 40 * INK_E * 3 * INK_I * INK_H
    assert params["breakdown"]["shared"] == 40 * INK_SINKS * 3 * INK_I * INK_H
    assert params["breakdown"]["router"] == 40 * ((INK_E + INK_SINKS) * INK_H + INK_E + 1)
    assert compute_parameter_counts(INKLING_SMALL)["total"] == INK_SMALL_TEXT_PARAMS
    # The large checkpoint: 66 layers, 6144 wide, 16 KV heads on its local layers.
    large = load_model(INKLING_LARGE).label(Workload(matmul_tokens=0, head_positions=0))
    large_global = tuple(range(5, 66, 6))
    assert (
        _inkling_text_params(6144, 66, 64, 8, 16, 128, large_global, 2, 24576, 3072)
        == large.params["total"]
        == INK_LARGE_TEXT_PARAMS
    )


def test_inkling_saturated_weight_bytes_reconcile_with_the_checkpoint(inkling):
    """With every expert hit, every table row gathered and every context past the
    relative extent, the label reads each text-path tensor once at its stored
    precision — exactly the checkpoint bytes less the bytes no forward needs."""
    tokens = 300_000  # > vocab; every routed expert read once is added below
    workload = Workload(
        matmul_tokens=tokens,
        head_positions=tokens,
        attn=[AttnInteraction(1, 2048, 2047, "causal", "decode", tokens)],
        attention_step_count=tokens,
        attention_step_count_by_phase={"prefill": 0, "decode": tokens},
        attention_tokens_by_phase={"prefill": 0, "decode": tokens},
    )
    label = inkling.label(workload)
    weights = label.bytes["weights"] + _routed_expert_bytes(inkling, label)
    assert weights == INK_SMALL_TEXT_BYTES - INK_SMALL_UNREAD_BYTES


# Per-token matmul FLOPs (2·n·k), hand-derived per Inkling-Small layer.
INK_QKVR = (INK_HEADS + 2 * INK_KV) * INK_HD + INK_HEADS * INK_DREL  # 6656
INK_ATTN_MM = 2 * INK_QKVR * INK_H + 2 * INK_H * INK_HEADS * INK_HD  # 88,080,384
INK_SCONV_MM = 2 * 2 * INK_KV * INK_HD * INK_SCONV + 2 * 2 * INK_H * INK_SCONV  # 81,920
INK_DENSE_MM = 2 * 3 * INK_DENSE_I * INK_H  # 402,653,184
INK_ROUTER_MM = 2 * (INK_E + INK_SINKS) * INK_H  # 2,113,536
INK_MOE_MM = (INK_TOPK + INK_SINKS) * 2 * 3 * INK_I * INK_H  # 402,653,184
INK_LM_HEAD = 2 * INK_H * INK_VOCAB  # 1,638,875,136
INK_PAIR = 4 * INK_HEADS * INK_HD  # QK + PV per (query, key) pair
INK_REL = 2 * INK_HEADS * INK_DREL  # relative logits per (query, distance) pair


def _ink_capped(n: int, cap: int) -> int:
    """sum_{j=1..n} min(j, cap), written out independently of the spec."""
    return sum(min(j, cap) for j in range(1, n + 1))


def _ink_layer_flops(tokens: int, local: bool, dense: bool, pairs: int, distances: int) -> int:
    ffn = INK_DENSE_MM if dense else INK_ROUTER_MM + INK_MOE_MM
    return tokens * (INK_ATTN_MM + INK_SCONV_MM + ffn) + INK_PAIR * pairs + INK_REL * distances


def test_inkling_decode_and_prefill_flop_goldens(inkling):
    # One decode token at kv_len 4096 (4095 cached): a local layer sees 512 keys and
    # 512 distances, a global layer 4096 keys and 1024 distances.
    decode = {
        "local_dense": _ink_layer_flops(1, True, True, 512, 512),
        "local_moe": _ink_layer_flops(1, True, False, 512, 512),
        "global_moe": _ink_layer_flops(1, False, False, 4096, 1024),
    }
    assert decode == {
        "local_dense": 499_728_384,
        "local_moe": 501_841_920,
        "global_moe": 561_086_464,
    }
    label = inkling.label(Workload.causal_lm(decode=[4096]))
    assert sum(label.flops.values()) == (
        2 * decode["local_dense"] + 33 * decode["local_moe"] + 7 * decode["global_moe"]
        + INK_LM_HEAD
    ) == 23_126_720_512
    assert label.flops["lm_head"] == INK_LM_HEAD
    assert label.flops["router"] == 40 * INK_ROUTER_MM
    assert label.flops["residual_mix"] == 42 * 2 * 2 * INK_H * INK_SCONV

    # A 1024-token prefill from position 0, one sampled position.
    local_pairs, global_pairs = _ink_capped(1024, 512), 1024 * 1025 // 2
    assert (local_pairs, global_pairs) == (393_472, 524_800)
    prefill = {
        "local_dense": _ink_layer_flops(1024, True, True, local_pairs, local_pairs),
        "local_moe": _ink_layer_flops(1024, True, False, local_pairs, local_pairs),
        "global_moe": _ink_layer_flops(1024, False, False, global_pairs, global_pairs),
    }
    assert prefill == {
        "local_dense": 509_444_620_288,
        "local_moe": 511_608_881_152,
        "global_moe": 513_895_038_976,
    }
    label = inkling.label(Workload.causal_lm(prefill=[(1024, 0)]))
    assert sum(label.flops.values()) == (
        2 * prefill["local_dense"] + 33 * prefill["local_moe"] + 7 * prefill["global_moe"]
        + INK_LM_HEAD
    ) == 21_500_886_466_560
    names = {segment.name: segment for segment in label.segments}
    assert names["global_nvfp4_moe.attn.prefill"].flops == INK_PAIR * global_pairs
    assert names["local_dense.attn.prefill"].flops == INK_PAIR * local_pairs
    assert names["local_dense.rel_logits"].flops == INK_REL * local_pairs


def test_inkling_decode_byte_goldens(inkling):
    label = inkling.label(Workload.causal_lm(decode=[4096]))
    rows = {segment.name: segment.bytes for segment in label.segments}
    kv_token = 2 * INK_KV * INK_HD * 2  # K + V, BF16
    # Cached keys: 511 inside a local window, all 4095 on a global layer.
    assert rows["local_nvfp4_moe.attn.decode"] == 511 * kv_token
    assert rows["global_nvfp4_moe.attn.decode"] == 4095 * kv_token
    assert rows["local_nvfp4_moe.kv_cache_append"] == kv_token
    # Short-conv state: three cached rows read, one new row written, per stream.
    assert rows["local_dense.kv_sconv_state"] == (3 + 1) * kv_token
    assert rows["local_dense.attn_sconv_state"] == (3 + 1) * INK_H * 2
    assert rows["global_nvfp4_moe.rel_logits"] == INK_DREL * INK_REL_EXTENT * 2
    assert rows["local_dense.rel_logits"] == INK_DREL * INK_WINDOW * 2
    # NVFP4: half a byte per weight plus one FP8 scale per 16; BF16 elsewhere.
    # One routed expert's bytes; which experts a step reads is the run's routing.
    expert = 3 * INK_I * INK_H
    for stack, per_weight in (("local_nvfp4_moe", 0.5 + 1 / 16), ("local_bf16_moe", 2)):
        rows_ = (f"{stack}.expert_gate_up", f"{stack}.expert_down")
        assert rows[rows_[0]] == rows[rows_[1]] == 0.0
        groups = [_routed_group(inkling, row)[1] for row in rows_]
        assert sum(inkling.weight_bytes_per_instance(g) for g in groups) == pytest.approx(
            expert * per_weight
        )
    assert rows["local_nvfp4_moe.shared_gate_up"] == 2 * INK_I * INK_SINKS * INK_H * 2
    assert rows["local_nvfp4_moe.router"] == (INK_E + INK_SINKS) * INK_H * 2
    assert rows["local_nvfp4_moe.router_bias"] == INK_E * 4
    assert rows["local_nvfp4_moe.router_global_scale"] == 4
    assert rows["local_dense.global_scale"] == 2
    assert rows["lm_head"] == INK_VOCAB * INK_H * 2  # the padding rows are never read
    assert rows["local_dense.qkvr"] == INK_QKVR * INK_H * 2


def test_inkling_large_decode_kv_bytes_follow_each_layer_kind():
    """Inkling-NVFP4 (the TP8 checkpoint) gives its local layers 16 KV heads
    (``swa_num_key_value_heads``) and its global layers 8 (``num_key_value_heads``),
    so the two kinds read different bytes per cached key."""
    label = load_model(INKLING_LARGE).label(Workload.causal_lm(decode=[4096]))
    rows = {segment.name: segment.bytes for segment in label.segments}
    # K + V x KV heads x head_dim 128 x 2 B (BF16): 2*16*128*2 = 8192 B local,
    # 2*8*128*2 = 4096 B global.
    # Local: 511 cached keys inside the 512-key window, 511 * 8192 = 4,186,112 B.
    assert rows["local_nvfp4_moe.attn.decode"] == 4_186_112
    # Global: every one of the 4095 cached keys, 4095 * 4096 = 16,773,120 B.
    assert rows["global_nvfp4_moe.attn.decode"] == 16_773_120


def test_inkling_window_extent_and_state_caps(inkling):
    def rows(workload):
        return {segment.name: segment for segment in inkling.label(workload).segments}

    short, long = rows(Workload.causal_lm(decode=[1024])), rows(Workload.causal_lm(decode=[8192]))
    # A local layer's attention and relative logits saturate at its window ...
    assert short["local_nvfp4_moe.attn.decode"].flops == long["local_nvfp4_moe.attn.decode"].flops
    assert short["local_nvfp4_moe.rel_logits"].flops == long["local_nvfp4_moe.rel_logits"].flops
    # ... a global layer's attention grows with context, its logits stop at 1024.
    assert long["global_nvfp4_moe.attn.decode"].flops == 8 * short[
        "global_nvfp4_moe.attn.decode"
    ].flops
    assert short["global_nvfp4_moe.rel_logits"].flops == long["global_nvfp4_moe.rel_logits"].flops
    # A long prefill chunk keeps only the last 511 keys of a local layer.
    chunk = rows(Workload.causal_lm(prefill=[(2048, 0)]))
    assert chunk["local_dense.kv_cache_append"].bytes == 511 * 2 * INK_KV * INK_HD * 2
    assert chunk["global_nvfp4_moe.kv_cache_append"].bytes == 2048 * 2 * INK_KV * INK_HD * 2
    # A fresh prefill reads no state and writes the newest three rows.
    assert chunk["local_dense.mlp_sconv_state"].bytes == 3 * INK_H * 2
    # A short prefill reads only the columns of the relative table it reaches.
    tiny = rows(Workload.causal_lm(prefill=[(100, 0)]))
    assert tiny["global_nvfp4_moe.rel_logits"].bytes == INK_DREL * 100 * 2
    assert tiny["global_nvfp4_moe.rel_logits"].flops == INK_REL * 100 * 101 // 2


def test_inkling_collapsed_geometry_matches_single_requests(inkling):
    """The analyzer's collapsed scalars rebuild a mean request: exact for one
    request; the global causal triangle is exact for any batch."""
    for exact, totals in (
        (
            Workload.causal_lm(prefill=[(1500, 700)]),
            {"matmul_tokens": 1500, "prefill_tokens": 1500, "decode_passes": 0,
             "prefill_pairs": 1500 * 700 + 1500 * 1501 // 2, "prefill_cached": 700,
             "decode_kv": 0, "prefill_requests": 1},
        ),
        (
            Workload.causal_lm(decode=[3000] * 5),
            {"matmul_tokens": 5, "prefill_tokens": 0, "decode_passes": 5, "prefill_pairs": 0,
             "prefill_cached": 0, "decode_kv": 15000, "prefill_requests": 0},
        ),
    ):
        collapsed = work_floors._aggregate_workload(totals)
        expected = {s.name: (s.flops_total, s.bytes_total) for s in inkling.label(exact).segments}
        got = {s.name: (s.flops_total, s.bytes_total) for s in inkling.label(collapsed).segments}
        assert got.keys() == expected.keys()
        for name, value in expected.items():
            assert got[name] == pytest.approx(value, rel=1e-12), name
    # Logged request geometry rebuilds exact causal interactions per request.
    geometry = work_floors._aggregate_workload(
        {"matmul_tokens": 3, "prefill_tokens": 0, "decode_passes": 3, "prefill_pairs": 0,
         "prefill_cached": 0, "decode_kv": 100 + 600 + 5000, "prefill_requests": 0,
         "request_geometry": {"decode:100": 1, "decode:600": 1, "decode:5000": 1}}
    )
    rows = {s.name: s for s in inkling.label(geometry).segments}
    assert rows["local_dense.attn.decode"].flops == INK_PAIR * (100 + 512 + 512)
    assert rows["local_dense.attn.decode"].bytes == (99 + 511 + 511) * 2 * INK_KV * INK_HD * 2


def test_inkling_rejects_unmodeled_checkpoints():
    raw = json.loads(INKLING_SMALL.read_text())
    with pytest.raises(ValueError, match="does not model exclusion"):
        quant = raw["hf_quant_config"]["quantization"]
        build_model(
            {**raw, "hf_quant_config": {"quantization": {
                **quant, "exclude_modules": [*quant["exclude_modules"], "model.llm.extra"]
            }}}
        )
    without_attn = [
        entry for entry in raw["hf_quant_config"]["quantization"]["exclude_modules"]
        if entry != "model.llm.layers.7.attn"
    ]
    with pytest.raises(ValueError, match="layer 7"):
        build_model(
            {**raw, "hf_quant_config": {"quantization": {
                **raw["hf_quant_config"]["quantization"], "exclude_modules": without_attn
            }}}
        )
    with pytest.raises(ValueError, match="hf_quant_config"):
        build_model({key: value for key, value in raw.items() if key != "hf_quant_config"})


def test_inkling_floors_accept_the_nvfp4_arch(inkling):
    spec = {"config": str(INKLING_SMALL), "arch_fp8": False, "arch_quant_dtype": "fp4"}
    assert "inkling_vllm_nvfp4_rel_attn_moe" in work_floors._FP4_ARCHS
    work_floors._check_precision(inkling, spec)


@pytest.mark.parametrize("config", [INKLING_SMALL, INKLING_LARGE])
def test_inkling_location_map_consumes_every_semantic_once(config):
    model = load_model(config)
    labels = [
        model.label(workload)
        for workload in (
            Workload.causal_lm(decode=[4096] * 3, sampled=3),
            Workload.causal_lm(prefill=[(2048, 0)], sampled=1),
            work_floors._aggregate_workload(
                {"matmul_tokens": 2048, "prefill_tokens": 2020, "decode_passes": 28,
                 "prefill_pairs": 2020 * 2021 // 2, "prefill_cached": 0, "decode_kv": 60_000,
                 "prefill_requests": 1}
            ),
        )
    ]
    live = _rows_by_calls("inkling", "inkling_vllm_nvfp4_rel_attn_moe", *labels)
    rows = [rows for _, rows in live]
    # The Lamport boundary is not a communication kind: it carries the sublayer
    # short convolution, its state and the next norm.
    boundary = ("attn_sconv", "attn_sconv_state", "mlp_norm")
    assert [f"local_dense.{row}" for row in boundary] in rows
    assert any(row[0].startswith("global_nvfp4_moe") and row[-1] == "final_norm" for row in rows)
    for tag in ("local_bf16_moe", "local_nvfp4_moe", "global_nvfp4_moe"):
        assert [f"{tag}.router_bias", f"{tag}.router_global_scale"] in rows
        assert [f"{tag}.expert_gate_up", f"{tag}.expert_down"] in rows


# ---------------------------------------------------------------------------
# MiMo-V2.6-Flash (MiMoV2ForCausalLM): GA/SWA hybrid with asymmetric QK/V heads and
# SWA sinks, dense layer 0 then MXFP4 MoE, FP8 block-quantized Linear weights.
# ---------------------------------------------------------------------------

MIMO = Path(__file__).resolve().parents[1] / "model" / "config" / "mimo_v2_6_flash_rl.json"
# Read off config.json (XiaomiMiMo/MiMo-V2.6-Flash-RL @ 5711b268) and its safetensors.
MIMO_H, MIMO_V, MIMO_Q, MIMO_DQK, MIMO_DV = 4096, 152_576, 64, 192, 128
MIMO_KV_GA, MIMO_KV_SWA, MIMO_WINDOW = 4, 8, 128
MIMO_DENSE_I, MIMO_I, MIMO_E, MIMO_TOPK = 16_384, 2048, 256, 8
MIMO_GA = (0, 5, 11, 17, 23, 29, 35, 41, 47)
MIMO_STACKS = {
    "global_dense": (0,),
    "swa_moe": tuple(layer for layer in range(48) if layer not in MIMO_GA),
    "global_moe": MIMO_GA[1:],
}
# Per-layer matrices (n x k), by hand:
#   GA  qkv_proj: (64*192 + 4*(192 + 128)) x 4096 = 13568 x 4096 = 55,574,528
#   SWA qkv_proj: (64*192 + 8*(192 + 128)) x 4096 = 14848 x 4096 = 60,817,408
#   o_proj: 4096 x (64*128 = 8192) = 33,554,432
#   layer-0 dense SwiGLU: 3 x 16384 x 4096 = 201,326,592
#   one routed expert: 3 x 2048 x 4096 = 25,165,824; router: 256 x 4096 = 1,048,576
MIMO_GA_QKV = 13_568 * 4096
MIMO_SWA_QKV = 14_848 * 4096
MIMO_O = 4096 * 8192
MIMO_DENSE = 3 * 16_384 * 4096
MIMO_EXPERT = 3 * 2048 * 4096
MIMO_ROUTER = 256 * 4096
# 2 RMSNorms x 48 layers + final norm, 64 SWA sinks x 39 layers, 256 FP32 router
# biases x 47 MoE layers: 397,312 + 2,496 + 12,032 = 411,840.
MIMO_LEARNED = 97 * 4096 + 39 * 64 + 47 * 256
MIMO_TABLE = 152_576 * 4096  # embed_tokens and (untied) lm_head, each 624,951,296
# Text-path parameters of the safetensors headers (model.layers.*, embed_tokens,
# norm, lm_head): BF16 1,660,291,520 + FP32 router biases 12,032 + FP8
# 3,073,376,256 + 2 x 151,397,597,184 packed E2M1 bytes + 2 x 624,951,296 + 4,096.
# Weight scales are not parameters; vision, audio and MTP tensors are not labelled.
MIMO_TEXT_PARAMS = 308_778_780_864


@pytest.fixture(scope="module")
def mimo():
    return load_model(MIMO)


def test_mimo_registry_schedule_and_geometry(mimo):
    from model.work.attention.sliding_window import SlidingWindowGQA
    from model.work.models import mimo_v2

    assert REGISTRY["MiMoV2ForCausalLM"] is mimo_v2.build
    assert mimo.name == "MiMoV2ForCausalLM" and mimo.num_layers == 48
    assert {stack.tag: stack.layers for stack in mimo.layers} == MIMO_STACKS
    by_tag = {stack.tag: stack for stack in mimo.layers}
    for tag, kv_heads in (("global_dense", 4), ("global_moe", 4), ("swa_moe", 8)):
        attn = by_tag[tag].attn
        assert (attn.num_qo_heads, attn.num_kv_heads) == (MIMO_Q, kv_heads)
        assert (attn.head_dim, attn.v_dim) == (MIMO_DQK, MIMO_DV)
        assert attn.attention_sinks == (tag == "swa_moe")
    assert isinstance(by_tag["swa_moe"].attn, SlidingWindowGQA)
    assert by_tag["swa_moe"].attn.window == MIMO_WINDOW
    assert not isinstance(by_tag["global_moe"].attn, SlidingWindowGQA)
    assert by_tag["global_dense"].ffn.intermediate == MIMO_DENSE_I
    moe = by_tag["swa_moe"].ffn
    assert (moe.num_experts, moe.top_k, moe.moe_intermediate) == (MIMO_E, MIMO_TOPK, MIMO_I)
    assert moe.shared_intermediate == 0


def test_mimo_params_reconcile_with_the_safetensors_headers(mimo):
    params = mimo.label(Workload(matmul_tokens=0, head_positions=0)).params
    attn = 9 * (MIMO_GA_QKV + MIMO_O) + 39 * (MIMO_SWA_QKV + MIMO_O)  # 4,482,662,400
    routed = 47 * MIMO_E * MIMO_EXPERT  # 302,795,194,368
    total = attn + MIMO_DENSE + routed + 47 * MIMO_ROUTER + MIMO_LEARNED + 2 * MIMO_TABLE
    assert total == params["total"] == MIMO_TEXT_PARAMS
    # Activated: 8 of 256 experts per MoE layer -> 14.20 B, 15.45 B with the tables
    # (the model card's "A15B").
    activated = attn + MIMO_DENSE + 47 * 8 * MIMO_EXPERT + 47 * MIMO_ROUTER + MIMO_LEARNED
    assert params["activated"]["layers"] == activated == 14_196_033_728
    assert params["activated"]["with_embed_head"] == 15_445_936_320
    breakdown = params["breakdown"]
    assert breakdown["attn"] == attn + 39 * 64
    assert breakdown["ffn"] == MIMO_DENSE
    assert breakdown["experts"] == routed
    assert breakdown["router"] == 47 * (MIMO_ROUTER + 256)
    assert breakdown["norm"] == 97 * 4096
    assert breakdown["embedding"] == breakdown["lm_head"] == MIMO_TABLE
    assert compute_parameter_counts(MIMO)["total"] == MIMO_TEXT_PARAMS


# Per-token matmul FLOPs (2·n·k) per layer kind.
MIMO_GA_ATTN_MM = 2 * (MIMO_GA_QKV + MIMO_O)  # 178,257,920
MIMO_SWA_ATTN_MM = 2 * (MIMO_SWA_QKV + MIMO_O)  # 188,743,680
MIMO_MOE_MM = 2 * MIMO_TOPK * MIMO_EXPERT  # 402,653,184
MIMO_DENSE_MM = 2 * MIMO_DENSE  # 402,653,184
MIMO_ROUTER_MM = 2 * MIMO_ROUTER  # 2,097,152
# QK^T (2 x 192) + P·V (2 x 128) per (query head, key): 2 x 64 x 320 = 40,960.
MIMO_PAIR = 2 * MIMO_Q * (MIMO_DQK + MIMO_DV)
MIMO_LM_HEAD = 2 * MIMO_H * MIMO_V  # 1,249,902,592


def _mimo_requests(prefill, decode):
    """(append, prefix) per request; a decode kv_len counts its own new token."""
    return [*prefill, *((1, kv_len - 1) for kv_len in decode)]


def _mimo_window_counts(prefill, decode):
    """Brute-force key loops, independent of the spec: global pairs, window pairs,
    cached keys read (global, window) and window-cache rows kept."""
    ga = swa = ga_cached = swa_cached = swa_kept = 0
    for append, prefix in _mimo_requests(prefill, decode):
        old_window_keys = set()
        for position in range(prefix, prefix + append):
            visible = range(max(0, position - MIMO_WINDOW + 1), position + 1)
            ga += position + 1
            swa += len(visible)
            old_window_keys.update(key for key in visible if key < prefix)
        ga_cached += prefix
        swa_cached += len(old_window_keys)
        # Only the newest W - 1 rows of a chunk are ever read by a later query.
        newest = prefix + append - (MIMO_WINDOW - 1)
        swa_kept += sum(1 for key in range(prefix, prefix + append) if key >= newest)
    return ga, swa, ga_cached, swa_cached, swa_kept


@pytest.mark.parametrize(
    ("prefill", "decode", "sampled"),
    [
        ([(8192, 0)], [], 1),
        ([], [4096] * 4, 4),
        ([(3, 126), (130, 0), (2, 127)], [1, 127, 128, 129, 8192], 4),
    ],
)
def test_mimo_flop_and_byte_goldens(mimo, prefill, decode, sampled):
    label = mimo.label(Workload.causal_lm(prefill=prefill, decode=decode, sampled=sampled))
    tokens = sum(append for append, _ in prefill) + len(decode)
    ga, swa, ga_cached, swa_cached, swa_kept = _mimo_window_counts(prefill, decode)
    assert label.flops == {
        "attn_proj": tokens * (9 * MIMO_GA_ATTN_MM + 39 * MIMO_SWA_ATTN_MM),
        "attn_internal": MIMO_PAIR * (9 * ga + 39 * swa),
        "ffn": tokens * (MIMO_DENSE_MM + 47 * MIMO_MOE_MM),
        "router": tokens * 47 * MIMO_ROUTER_MM,
        "lm_head": sampled * MIMO_LM_HEAD,
    }
    # KV entry: K (192) + V (128) per KV head, BF16 -> 2,560 B GA, 5,120 B SWA.
    ga_entry, swa_entry = 4 * 320 * 2, 8 * 320 * 2
    assert label.bytes["kv"] == (
        9 * ga_entry * (ga_cached + tokens) + 39 * swa_entry * (swa_cached + swa_kept)
    )
    # Weights at their stored precision, each read once:
    # FP8 matrices add one FP32 scale per 128x128 block (ceil(n/128)·ceil(k/128)·4 B).
    ga_qkv = MIMO_GA_QKV + 106 * 32 * 4
    swa_qkv = MIMO_SWA_QKV + 116 * 32 * 4
    dense = MIMO_DENSE + (256 * 32 + 32 * 128) * 4  # gate|up 32768x4096, down 4096x16384
    # MXFP4 experts: half a byte per weight + one E8M0 byte per 32, every one read
    # once here (the label leaves routed experts to the run).
    experts = 47 * 256 * MIMO_EXPERT * (1 / 2 + 1 / 32)
    expected_weights = (
        9 * ga_qkv + 39 * swa_qkv + 48 * 2 * MIMO_O  # BF16 o_proj (ignored_layers)
        + dense + experts
        + 47 * (2 * MIMO_ROUTER + 4 * 256)  # BF16 router, FP32 selection bias
        + 2 * (97 * 4096 + 39 * 64)  # BF16 norms and SWA sinks
        + 2 * 4096 * min(tokens, MIMO_V)  # embedding rows gathered
        + 2 * MIMO_TABLE  # BF16 lm_head
    )
    weights = label.bytes["weights"] + _routed_expert_bytes(mimo, label)
    assert weights == pytest.approx(expected_weights, rel=1e-12)
    assert sum(segment.flops_total for segment in label.segments) == sum(label.flops.values())


def test_mimo_8k_prefill_and_4k_decode_totals(mimo):
    """The two reference workloads, written out to the last FLOP."""
    # 8192-token prefill from 0: global triangle 8192·8193/2 = 33,558,528 pairs; a
    # window layer sees 128·129/2 + (8192 - 128)·128 = 1,040,448 pairs.
    prefill = mimo.label(Workload.causal_lm(prefill=[(8192, 0)]))
    assert prefill.flops == {
        # 8192 x (9 x 178,257,920 + 39 x 188,743,680) = 8192 x 8,965,324,800
        "attn_proj": 73_443_940_761_600,
        # 40,960 x (9 x 33,558,528 + 39 x 1,040,448) = 40,960 x 342,604,224
        "attn_internal": 14_033_069_015_040,
        # 8192 x (dense 402,653,184 + 47 x top-8 402,653,184) = 8192 x 19,327,352,832
        "ffn": 158_329_674_399_744,
        "router": 807_453_851_648,  # 8192 x 47 x 2,097,152
        "lm_head": 1_249_902_592,  # one sampled position
    }
    assert sum(prefill.flops.values()) == 246_615_387_930_624
    # 4 decodes at kv_len 4096: 4 x 4096 global keys, 4 x 128 window keys.
    decode = mimo.label(Workload.causal_lm(decode=[4096] * 4))
    assert decode.flops == {
        "attn_proj": 35_861_299_200,  # 4 x 8,965,324,800
        "attn_internal": 6_857_687_040,  # 40,960 x 4 x (9 x 4096 + 39 x 128)
        "ffn": 77_309_411_328,  # 4 x 19,327,352,832
        "router": 394_264_576,  # 4 x 47 x 2,097,152
        "lm_head": 4_999_610_368,  # 4 x 1,249,902,592
    }
    assert sum(decode.flops.values()) == 125_422_272_512
    rows = {segment.name: segment.bytes_total for segment in decode.segments}
    assert rows["global_moe.attn.decode"] == 8 * 4 * 4095 * 2560
    assert rows["swa_moe.attn.decode"] == 39 * 4 * 127 * 5120
    assert rows["swa_moe.kv_cache_append"] == 39 * 4 * 5120


def test_mimo_precision_follows_the_checkpoint(mimo):
    label = mimo.label(Workload.causal_lm(decode=[256]))
    dtypes = {segment.name: segment.compute_dtype for segment in label.segments}
    for tag in MIMO_STACKS:
        assert dtypes[f"{tag}.qkv"] == "fp8"
        assert dtypes[f"{tag}.o"] == "bf16"  # every layer's o_proj is in ignored_layers
    assert dtypes["global_dense.gate_up"] == dtypes["global_dense.down"] == "fp8"
    for tag in ("global_moe", "swa_moe"):
        assert dtypes[f"{tag}.router"] == "bf16"
        # MXFP4 storage, BF16 activations.
        assert dtypes[f"{tag}.expert_gate_up"] == dtypes[f"{tag}.expert_down"] == "bf16"
    assert dtypes["lm_head"] == "bf16"
    assert mimo.quant.compute_dtype == "fp8"
    spec = {"config": str(MIMO), "arch_fp8": True, "arch_quant_dtype": "fp8"}
    work_floors._check_precision(mimo, spec)


def test_mimo_rejects_layer_specific_exclusions_and_unmodeled_configs():
    raw = json.loads(MIMO.read_text())
    quant = raw["quantization_config"]
    # One layer's o_proj converted while the others stay BF16 is not one stack.
    partial = [
        entry for entry in quant["ignored_layers"] if entry != "model.layers.7.self_attn.o_proj"
    ]
    with pytest.raises(ValueError, match="layer 7"):
        build_model({**raw, "quantization_config": {**quant, "ignored_layers": partial}})
    with pytest.raises(ValueError, match="layers"):
        parse_quantization_config(raw)  # per-layer ignored_layers need the builder
    with pytest.raises(ValueError, match="store_dtype"):
        build_model({**raw, "quantization_config": {**quant, "store_dtype": "nvfp4"}})
    for key, value in (
        ("n_shared_experts", 1),
        ("tie_word_embeddings", True),
        ("hybrid_layer_pattern", [0] * 47),
        ("attention_projection_layout", "split"),
    ):
        with pytest.raises(ValueError, match=key):
            build_model({**raw, key: value})
    with pytest.raises(UnknownArchitecture):
        build_model({**raw, "architectures": ["MiMoV3ForCausalLM"]})


@pytest.mark.parametrize(("append", "prefix"), [(1, 0), (3, 126), (129, 0), (8, 127), (1, 131_071)])
def test_sliding_window_gqa_matches_brute_force_key_loops(append, prefix):
    from model.work.attention.sliding_window import SlidingWindowGQA

    spec = SlidingWindowGQA(
        hidden=8, num_qo_heads=4, num_kv_heads=2, head_dim=6, v_head_dim=2,
        kv_dtype_bytes=2, window=128,
    )
    rows = {row.name: row for row in spec.semantic_segments(
        Workload.causal_lm(prefill=[(append, prefix)])
    )}
    pairs = sum(
        len(range(max(0, position - 127), position + 1))
        for position in range(prefix, prefix + append)
    )
    entry = 2 * (6 + 2) * 2  # 2 KV heads x (QK 6 + V 2) x 2 B
    assert rows["attn.prefill"].flops == 2 * 4 * (6 + 2) * pairs
    assert rows["attn.prefill"].bytes == entry * min(prefix, 127)
    assert rows["kv_cache_append"].bytes == entry * min(append, 127)
    # Sinks join the softmax denominator only: no key, no FLOP, one vector read.
    assert SlidingWindowGQA(
        hidden=8, num_qo_heads=4, num_kv_heads=2, head_dim=6, kv_dtype_bytes=2,
        attention_sinks=True, window=128,
    ).learned_weight_groups()[0].elements == 4


@pytest.mark.parametrize(
    "interaction",
    [
        AttnInteraction(1, 5000, 5000, "full", "decode"),  # analyzer-collapsed decode
        AttnInteraction(2, 129, 128, "causal", "prefill"),  # key != prefix + append
    ],
)
def test_sliding_window_gqa_refuses_inexact_geometry(interaction):
    from model.work.attention.sliding_window import SlidingWindowGQA

    spec = SlidingWindowGQA(
        hidden=8, num_qo_heads=4, num_kv_heads=2, head_dim=6, kv_dtype_bytes=2, window=128
    )
    with pytest.raises(ValueError, match="exact per-request"):
        spec.semantic_segments(Workload(2, 1, [interaction]))


def test_mimo_floors_label_logged_request_geometry_exactly(mimo):
    exact = mimo.label(Workload.causal_lm(prefill=[(300, 50)], decode=[100, 600, 5000], sampled=4))
    totals = {
        "matmul_tokens": 303, "prefill_tokens": 300, "decode_passes": 3,
        "prefill_pairs": 300 * 50 + 300 * 301 // 2, "prefill_cached": 50,
        "decode_kv": 100 + 600 + 5000, "prefill_requests": 1,
        "request_geometry": {"prefill:50:300": 1, "decode:100": 1, "decode:600": 1,
                             "decode:5000": 1},
    }
    logged = mimo.label(work_floors._aggregate_workload(totals))
    expected = {s.name: (s.flops_total, s.bytes_total) for s in exact.segments}
    assert {s.name: (s.flops_total, s.bytes_total) for s in logged.segments} == expected
    # Without per-request geometry the window rows cannot be labelled.
    with pytest.raises(ValueError, match="exact per-request"):
        mimo.label(work_floors._aggregate_workload(
            {key: value for key, value in totals.items() if key != "request_geometry"}
        ))
    # The scalar rows remain available for the analyzer's split labelling.
    scalar = mimo.label(work_floors._aggregate_workload(
        {key: value for key, value in totals.items() if key != "request_geometry"}
    ), geometry_attention=False)
    assert not any(segment.name.startswith("swa_moe.attn") for segment in scalar.segments)


def test_mimo_location_map_consumes_every_semantic_once(mimo):
    live = _rows_by_calls(
        "mimo_v2",
        "mimo_v2_vllm_fp8_swa_moe",
        mimo.label(Workload.causal_lm(decode=[4096] * 3, sampled=3)),
        mimo.label(Workload.causal_lm(prefill=[(2048, 0)], decode=[300], sampled=2)),
    )
    rows = [rows for _, rows in live]
    # The RMSNorms run inside the fused communication leaves (or, above the fused
    # cap, the residual-norm leaves), so each learned scale sits at the GEMM its
    # output feeds; the final norm feeds the head.
    assert ["swa_moe.qkv", "swa_moe.input_norm"] in rows
    assert ["lm_head", "final_norm"] in rows
    for tag in ("swa_moe", "global_moe"):
        assert [f"{tag}.expert_gate_up", f"{tag}.expert_down", f"{tag}.router_bias"] in rows


# ---------------------------------------------------------------------------
# Qwen3.8-Flash-Next (Qwen4ExpForConditionalGeneration), language model only: 36
# Gated DeltaNet + 12 QSA layers ([G, G, G, Q] x 12) over a 4-stream gated
# hyper-connection residual, a per-layer n-gram embedding (PLE) at layer 1, a
# 512-expert top-10 MoE with a sigmoid-gated shared expert on every layer, and one
# QSA MTP layer. Every number below is read off config.json and the safetensors
# header of nvidia/Qwen3.8-Flash-Next-NVFP4 @ fc694b54 by hand.
# ---------------------------------------------------------------------------

QF_SNAPSHOT = Path(
    "/raid/hf/hub/models--nvidia--Qwen3.8-Flash-Next-NVFP4/snapshots/"
    "fc694b54fb0174e0913e6adf86691ef85a4ead47"
)
QF_CONFIG = Path(__file__).resolve().parents[1] / "model/config/qwen3_8_flash_next_nvfp4.json"

QF_H, QF_V, QF_S, QF_R = 2560, 248_320, 4, 320  # hidden, vocab, HC streams, HC rank
QF_W = QF_S * QF_H  # 10,240-wide multi-stream state
QF_QSA_LAYERS = tuple(range(3, 48, 4))
# GDN, per layer (BF16): in_proj_qkv 10240x2560 + in_proj_z 6144x2560, in_proj_b/a
# 48x2560 each, conv1d 10240x4, out_proj 2560x6144; A_log 48, dt_bias 48, norm 128.
QF_GDN_MM = 16_384 * QF_H + 96 * QF_H + 10_240 * 4 + QF_H * 6144  # 57,958,400
QF_GDN_VEC = 48 + 48 + 128
# QSA, per layer (BF16): q_proj 12288x2560 (24 heads of Q and of the output gate),
# k/v_proj 512x2560 each, o_proj 2560x6144, indexer index_qk_proj 640x2560; q/k
# norms 256 each, indexer q/k layernorms 128 each.
QF_QSA_MM = 13_312 * QF_H + QF_H * 6144 + 640 * QF_H  # 51,445,760
QF_QSA_VEC = 2 * 256 + 2 * 128
# One HC module: down 320x10240, block_inject 4x10240, up 10240x320, hc_norm 10240.
QF_HC_MM = QF_R * QF_W + QF_S * QF_W + QF_W * QF_R  # 6,594,560
QF_FINAL_MM = 2 * QF_R * QF_W  # final mixer: no block_inject
# MoE, per layer: router 512x2560; an expert's gate/up 640x2560 and down 2560x640;
# shared expert of the same shape and shared_expert_gate 1x2560.
QF_EXPERT = 3 * 640 * QF_H  # 4,915,200
QF_ROUTER = 512 * QF_H
QF_SHARED = QF_EXPERT + QF_H
# PLE at layer 1: key_proj 10240x2560 + value_proj 2560x2560, conv1d 10240x4, three
# 10240 norms; table 128 shards x 2,500,012 rows x 160 (FP8). The rows are the 16
# primes from 20,000,003 to 20,000,171 (320,001,446) padded to a multiple of 128.
QF_PLE_ROWS = 320_001_536
QF_PLE_MM = (QF_W + QF_H) * QF_H + QF_W * 4
QF_PLE_TABLE = QF_PLE_ROWS * 160
QF_TABLE = QF_V * QF_H  # embed_tokens and (untied) lm_head
QF_BODY_PARAMS = (
    36 * (QF_GDN_MM + QF_GDN_VEC)
    + 12 * (QF_QSA_MM + QF_QSA_VEC)
    + 48 * 2 * (QF_HC_MM + QF_W)
    + 48 * (QF_ROUTER + 512 * QF_EXPERT + QF_SHARED)
    + QF_PLE_MM
    + 3 * QF_W
    + QF_PLE_TABLE
    + QF_FINAL_MM
    + QF_W
    + 2 * QF_TABLE
)
# MTP: fc_embedding/fc_hidden 2560x2560, pre_fc norms 2560 + 10240, one QSA layer
# with its two HC modules and MoE, and its own final mixer; no head or embedding.
QF_MTP_PARAMS = (
    2 * QF_H * QF_H
    + QF_H
    + QF_W
    + QF_QSA_MM
    + QF_QSA_VEC
    + 2 * (QF_HC_MM + QF_W)
    + QF_ROUTER
    + 512 * QF_EXPERT
    + QF_SHARED
    + QF_FINAL_MM
    + QF_W
)


@pytest.fixture(scope="module")
def qf():
    return load_model(QF_CONFIG)


def test_qf_registry_schedule_and_geometry(qf):
    from model.work.attention.qsa import QuerySparseAttention
    from model.work.models import qwen4_exp

    assert REGISTRY["Qwen4ExpForConditionalGeneration"] is qwen4_exp.build
    assert qf.name == "Qwen4ExpForConditionalGeneration" and qf.num_layers == 48
    body = {stack.tag: stack.layers for stack in qf.layers if stack.stage is None}
    assert body == {
        "gdn_first": (0,),
        "gdn_ple": (1,),
        "gdn": tuple(layer for layer in range(2, 48) if layer not in QF_QSA_LAYERS),
        "qsa": QF_QSA_LAYERS,
    }
    staged = {stack.tag: (stack.stage, stack.param_count) for stack in qf.layers if stack.stage}
    assert staged == {"mtp_first": ("mtp_first", None), "mtp_recurrent": ("mtp_recurrent", 0)}
    by_tag = {stack.tag: stack for stack in qf.layers}
    qsa = by_tag["qsa"].attn
    assert isinstance(qsa, QuerySparseAttention)
    assert (qsa.num_heads, qsa.num_kv_heads, qsa.head_dim) == (24, 2, 256)
    assert (qsa.index_n_heads, qsa.index_head_dim, qsa.budget, qsa.ratio) == (4, 128, 2048, 4)
    ple = by_tag["gdn_ple"].attn.ple
    assert (ple.ngram_heads, ple.head_dim, ple.table_rows, ple.history) == (16, 160, QF_PLE_ROWS, 9)
    moe = by_tag["gdn"].ffn
    assert (moe.num_experts, moe.top_k, moe.moe_intermediate, moe.shared_intermediate) == (
        512,
        10,
        640,
        640,
    )
    combines = {
        tag: [module.combine for module in by_tag[tag].mixer.modules]
        for tag in ("gdn_first", "gdn", "mtp_first")
    }
    assert combines == {
        "gdn_first": ["none", "injected"],
        "gdn": ["injected", "injected"],
        "mtp_first": ["unit", "injected", "injected"],
    }


def test_qf_ple_table_rows_follow_the_prime_vocabulary_layout():
    from model.work.mixers.ngram_embedding import ngram_table_rows

    # 20,000,003 + ... + 20,000,171 = 320,001,446, padded to a multiple of 128.
    assert ngram_table_rows(20_000_000, 16, 128) == QF_PLE_ROWS
    assert ngram_table_rows(20_000_000, 16, 1) == 320_001_446
    # A second PLE layer takes the next 16 primes.
    assert ngram_table_rows(20_000_000, 16, 1, dense_layer_id=1) > 320_001_446


def test_qf_hand_derived_params(qf):
    assert QF_BODY_PARAMS == 176_943_899_520
    assert QF_MTP_PARAMS == 2_607_150_848
    params = qf.label(Workload(matmul_tokens=0, head_positions=0)).params
    assert params["total"] == QF_BODY_PARAMS
    # Activated: 10 of 512 experts and 16 of the table's 320,001,536 rows (2,560
    # elements) per token.
    activated = QF_BODY_PARAMS - 2 * QF_TABLE - 48 * 502 * QF_EXPERT - (QF_PLE_TABLE - 2560)
    assert params["activated"]["layers"] == activated == 6_035_598_720
    assert params["activated"]["with_embed_head"] == activated + 2 * QF_TABLE
    breakdown = params["breakdown"]
    assert breakdown["experts"] == 48 * 512 * QF_EXPERT
    assert breakdown["engram"] == QF_PLE_MM + QF_PLE_TABLE
    assert breakdown["embedding"] == breakdown["lm_head"] == QF_TABLE
    assert compute_parameter_counts(QF_CONFIG)["total"] == QF_BODY_PARAMS
    # A draft stage adds the MTP layer's parameters, once for both stages.
    from model.work.speculative import DRAFT_FIRST_STAGE, DRAFT_RECURRENT_STAGE

    draft = Workload(
        0, 0, stages={DRAFT_FIRST_STAGE: Workload(0, 0), DRAFT_RECURRENT_STAGE: Workload(0, 0)}
    )
    assert qf.label(draft).params["total"] == QF_BODY_PARAMS + QF_MTP_PARAMS


@pytest.mark.skipif(not QF_SNAPSHOT.exists(), reason="Qwen3.8-Flash-Next checkpoint not present")
def test_qf_params_and_expert_bytes_reconcile_with_the_safetensors_header(qf):
    """The checkpoint is the oracle. Parameters: every text tensor (packed E2M1
    bytes count two elements) except weight scales and the PLE hashing buffers
    (I64 multipliers, head offsets and vocabulary sizes). The vision tower is out."""
    import struct

    index = json.loads((QF_SNAPSHOT / "model.safetensors.index.json").read_text())
    body = mtp = ple_rows = 0
    expert_bytes = {"body": 0, "mtp": 0}
    for shard in sorted(set(index["weight_map"].values())):
        with open(QF_SNAPSHOT / shard, "rb") as handle:
            header = json.loads(handle.read(struct.unpack("<Q", handle.read(8))[0]))
        for name, tensor in header.items():
            if name == "__metadata__" or "visual" in name:
                continue
            count = math.prod(tensor["shape"])
            part = "mtp" if name.startswith("mtp.") else "body"
            size = count * {"BF16": 2, "F32": 4, "F8_E4M3": 1, "U8": 1, "I64": 8}[tensor["dtype"]]
            if ".mlp.experts." in name and "input_scale" not in name and "scale_2" not in name:
                expert_bytes[part] += size  # weights and their block scales
            if "scale" in name or tensor["dtype"] == "I64":
                continue
            count *= 2 if tensor["dtype"] == "U8" else 1
            if part == "mtp":
                mtp += count
            else:
                body += count
            if "ngram_embedding.shard_" in name:
                ple_rows += tensor["shape"][0]
    assert (body, mtp, ple_rows) == (QF_BODY_PARAMS, QF_MTP_PARAMS, QF_PLE_ROWS)
    # Routed-expert weight bytes per instance at the checkpoint's stored precision:
    # NVFP4 (half a byte, one FP8 scale per 16) in the body, FP8 with one BF16
    # scale per 128x128 block in the MTP layer.
    for tag, part in (("gdn", "body"), ("mtp_first", "mtp")):
        stack = next(stack for stack in qf.layers if stack.tag == tag)
        groups = [group for group in stack.ffn.matmul_groups() if group.routed]
        per_layer = sum(group.total_count * qf.weight_bytes_per_instance(group) for group in groups)
        assert per_layer * (48 if part == "body" else 1) == expert_bytes[part]


def test_qf_precision_follows_the_checkpoint(qf):
    quant = qf.quant
    assert quant.is_converted("mlp.experts.gate_up_proj")
    assert quant.is_converted("mtp.mlp.experts.down_proj")
    for module in (
        "mlp.gate",
        "mlp.shared_expert.gate_up_proj",
        "mlp.shared_expert_gate",
        "self_attn.qkv_proj",
        "self_attn.indexer.index_qk_proj",
        "linear_attn.in_proj_qkvz",
        "attn_hyper_connection.input_mix_weight_down",
        "ple.kv_proj",
        "mtp.fc_hidden",
        "mtp.self_attn.o_proj",
        "lm_head",
    ):
        assert not quant.is_converted(module), module
    by_tag = {stack.tag: stack for stack in qf.layers}
    for tag, dtype in (("gdn", "fp4"), ("mtp_first", "fp8")):
        routed = [group for group in by_tag[tag].ffn.matmul_groups() if group.routed]
        assert {qf.matmul_compute_dtype(group) for group in routed} == {dtype}
    assert {
        qf.matmul_compute_dtype(group)
        for stack in qf.layers
        for group in (*stack.attn.matmul_groups(), *stack.mixer.matmul_groups())
    } == {"bf16"}
    # NVFP4: 0.5 B + one FP8 scale per 16; FP8 block: 1 B + a BF16 scale per 128x128.
    gate_up = next(g for g in by_tag["gdn"].ffn.matmul_groups() if g.name == "expert_gate_up")
    assert qf.weight_bytes_per_instance(gate_up) == 1280 * QF_H * (0.5 + 1 / 16)
    mtp_up = next(g for g in by_tag["mtp_first"].ffn.matmul_groups() if g.name == "expert_gate_up")
    assert qf.weight_bytes_per_instance(mtp_up) == 1280 * QF_H + 10 * 20 * 2
    assert by_tag["gdn_ple"].attn.ple.table_dtype_bytes == 1.0


# Per-token FLOPs (2 x elements of every matrix a token passes).
QF_GDN_PROJ = 2 * QF_GDN_MM  # 115,916,800
QF_QSA_PROJ = 2 * QF_QSA_MM  # 102,891,520
QF_FFN = 2 * (10 * QF_EXPERT + QF_SHARED)  # 108,139,520
QF_ROUTER_MM = 2 * QF_ROUTER  # 2,621,440
# HC at every token: 48 layers x 2 modules of projections, plus 2 x 10240 per mix
# and per injected combine (layer 0's attention module has no combine; the final
# mixer's combine counts). The final mixer's down/up and mix feed only lm_head, so
# they run at the sampled positions.
QF_HC = 48 * 2 * 2 * QF_HC_MM + (48 * 4 - 1 + 1) * 2 * QF_W
QF_HC_SAMPLED = 2 * QF_FINAL_MM + 2 * QF_W
QF_PLE = 2 * QF_PLE_MM + 2 * QF_W  # kv_proj + conv + per-stream key/query dot
QF_GDN_CORE = 6 * 48 * 128 * 128  # per token per GDN layer
QF_INDEX_PAIR = 2 * 4 * 128  # per (query, complete group)
QF_ATTN_PAIR = 4 * 24 * 256  # QK + PV per (query, attended key)
QF_LM_HEAD = 2 * QF_H * QF_V


def _qf_flops(tokens: int, groups: int, selected: int, sampled: int) -> dict:
    return {
        "attn_proj": tokens * (36 * QF_GDN_PROJ + 12 * QF_QSA_PROJ),
        "attn_internal": 36 * tokens * QF_GDN_CORE
        + 12 * (QF_INDEX_PAIR * groups + QF_ATTN_PAIR * selected),
        "ffn": 48 * tokens * QF_FFN,
        "router": 48 * tokens * QF_ROUTER_MM,
        "lm_head": sampled * QF_LM_HEAD,
        "residual_mix": tokens * QF_HC + sampled * QF_HC_SAMPLED,
        "engram": tokens * QF_PLE,
    }


def test_qf_prefill_and_decode_flop_goldens(qf):
    assert QF_HC == 1_270_087_680 and QF_HC_SAMPLED == 13_127_680 and QF_PLE == 65_638_400
    # 8192 tokens from an empty cache: the query at context k scores floor(k / 4)
    # complete groups and attends min(k, 2048 + k mod 4) keys (brute-force sums).
    groups = sum(k // 4 for k in range(1, 8193))
    selected = sum(min(k, 2048 + k % 4) for k in range(1, 8193))
    # 4 x (0 + ... + 2047) + 2048; and 2051 x 2052 / 2 dense, then 6141 x 2048 + the
    # 1535 full cycles of k mod 4 (6 each).
    assert (groups, selected) == (8_386_560, 2_104_326 + 12_576_768 + 9_210)
    prefill = qf.label(Workload.causal_lm(prefill=[(8192, 0)]))
    assert prefill.flops == _qf_flops(8192, groups, selected, 1)
    # 256 decodes at kv_len 4096: 1024 complete groups, 512 of them selected.
    decode = qf.label(Workload.causal_lm(decode=[4096] * 256))
    assert decode.flops == _qf_flops(256, 256 * 1024, 256 * 2048, 256)
    for label in (prefill, decode):
        assert sum(s.flops_total for s in label.segments) == pytest.approx(
            sum(label.flops.values()), rel=1e-15
        )


def test_qf_decode_byte_goldens(qf):
    label = qf.label(Workload.causal_lm(decode=[4096] * 256))
    tokens = 256
    # Weights read once: every BF16 matrix and vector of the body except the
    # experts, the PLE table, embedding and head; the gathered embedding and PLE
    # rows; the BF16 head. Routed experts are read as the run routes them.
    dense = QF_BODY_PARAMS - 48 * 512 * QF_EXPERT - QF_PLE_TABLE - 2 * QF_TABLE
    assert dense == 3_676_300_160
    expected_weights = (
        2 * dense
        + 2 * QF_H * tokens
        + tokens * 16 * 160  # FP8 PLE rows
        + 2 * QF_TABLE
    )
    assert label.bytes["weights"] == pytest.approx(expected_weights, rel=1e-12)
    # State and caches per request (BF16 KV and index cache as the config states):
    # GDN FP32 recurrent state 48x128x128 and conv state 10240x4 read and written;
    # QSA reads 2047 selected keys (K+V, 2 heads x 256) and 1023 index entries
    # (128 wide), appends one token and completes one group; the PLE conv history
    # reads 9 cached rows and writes 1 (10240 wide).
    gdn = 2 * (48 * 128 * 128 * 4 + 10_240 * 4 * 2)
    qsa = 2047 * 2048 + 1023 * 256 + 2048 + 256
    ple = (9 + 1) * QF_W * 2
    assert label.bytes["kv"] == tokens * (36 * gdn + 12 * qsa + ple)
    rows = {s.name: s.bytes_total for s in label.segments}
    assert rows["gdn_ple.ple.lookup"] == tokens * 16 * 160
    assert rows["qsa.attn.decode"] == 12 * tokens * 2047 * 2048


def test_qf_prefill_byte_goldens(qf):
    tokens = 8192
    label = qf.label(Workload.causal_lm(prefill=[(tokens, 0)]))
    # Weights read once, as for decode, plus every NVFP4 expert of every layer read
    # once (added to the label, which leaves routed experts to the run); one
    # embedding row, 16 FP8 PLE rows (160 wide) per token.
    dense = QF_BODY_PARAMS - 48 * 512 * QF_EXPERT - QF_PLE_TABLE - 2 * QF_TABLE
    expected_weights = (
        2 * dense
        + 48 * 512 * QF_EXPERT * (0.5 + 1 / 16)
        + 2 * QF_H * tokens
        + tokens * 16 * 160
        + 2 * QF_TABLE
    )
    assert expected_weights == 76_634_638_080
    weights = label.bytes["weights"] + _routed_expert_bytes(qf, label)
    assert weights == pytest.approx(expected_weights, rel=1e-12)
    # A fresh request reads no state and no cached keys. GDN writes its FP32 state
    # (48x128x128) and BF16 conv state (10240x4) once; QSA appends every token's
    # K/V (2 heads x 256 x 2, BF16) and one 128-wide BF16 index entry per completed
    # group of 4; the PLE convolution keeps its last 9 rows (10240 wide, BF16).
    gdn = 48 * 128 * 128 * 4 + 10_240 * 4 * 2
    qsa = tokens * 2048 + tokens // 4 * 256
    ple = 9 * QF_W * 2
    assert label.bytes == {"weights": label.bytes["weights"], "kv": 36 * gdn + 12 * qsa + ple}
    rows = {s.name: s.bytes_total for s in label.segments}
    assert rows["qsa.kv_cache_append"] == 12 * tokens * 2048
    assert rows["qsa.index_cache_append"] == 12 * 2048 * 256
    assert rows["gdn_ple.ple.conv_state"] == ple


def test_qf_mtp_stages_follow_the_draft_geometry(qf):
    from model.work.speculative import (
        DRAFT_FIRST_STAGE,
        DRAFT_RECURRENT_STAGE,
        aggregate_workload,
        proposer_for,
    )

    assert proposer_for({stack.stage for stack in qf.layers if stack.stage}) == "mtp"
    # One 2048-token prefill and two verifies of 4 rows, 3 draft tokens.
    geometry = {
        "draft_tokens": 3,
        "max_model_len": 131_072,
        "prefill": [[0, 2048]],
        "decode": [[4100, 4], [8000, 4]],
    }
    workload = aggregate_workload(
        {
            "speculative_geometry": {json.dumps(geometry): 1},
            "matmul_tokens": 2056,
            "prefill_tokens": 2048,
            "decode_passes": 2,
            "prefill_requests": 1,
            "prefill_pairs": 2048 * 2049 / 2,
            "prefill_cached": 0,
        },
        "mtp",
    )
    label = qf.label(workload)
    rows = {s.name: s for s in label.segments}
    first, recurrent = workload.stages[DRAFT_FIRST_STAGE], workload.stages[DRAFT_RECURRENT_STAGE]
    assert (first.matmul_tokens, recurrent.matmul_tokens) == (2056, 6)
    # fc_hidden is shared by the four carried streams: one row per (token, stream).
    assert rows["mtp_first.fc_hidden"].flops_total == 2 * 4 * 2056 * QF_H * QF_H
    assert rows["mtp_first.fc_embedding"].flops_total == 2 * 2056 * QF_H * QF_H
    # The attention module merges the projected embedding with unit weight.
    assert "mtp_first.hc.attn.combine" not in rows
    assert rows["mtp_first.hc.final.combine"].flops_total == 2056 * 2 * QF_W
    # Each request advances twice past its final context (2048, 4100, 8000); each
    # endpoint attends min(k, 2048 + k mod 4) keys at its own context k.
    endpoints = [2049, 2050, 4101, 4102, 8001, 8002]
    assert rows["mtp_recurrent.attn.decode"].flops_total == QF_ATTN_PAIR * sum(
        min(k, 2048 + k % 4) for k in endpoints
    )
    # No index_share_for_mtp_iteration: every draft step projects, scores its own
    # floor(k / 4) complete groups, and writes the index cache.
    assert rows["mtp_recurrent.indexer.decode"].flops_total == 2 * 4 * 128 * sum(
        k // 4 for k in endpoints
    )
    assert rows["mtp_recurrent.indexer.index_qk_proj"].flops_total == 2 * 6 * QF_H * 5 * 128
    assert "mtp_recurrent.index_cache_append" in rows
    # Draft heads share the target lm_head: FLOPs at the endpoints, no second read.
    assert rows["mtp_first.lm_head"].flops_total == 3 * QF_LM_HEAD
    assert rows["mtp_recurrent.lm_head"].bytes_total == 0
    assert label.params["total"] == QF_BODY_PARAMS + QF_MTP_PARAMS


def test_qsa_closed_forms_match_brute_force_key_loops():
    from model.work.attention.qsa import QuerySparseAttention

    spec = QuerySparseAttention(
        hidden=64,
        num_heads=3,
        num_kv_heads=1,
        head_dim=8,
        index_n_heads=2,
        index_head_dim=4,
        budget=8,
        ratio=4,
    )
    for append, prefix in ((1, 0), (5, 0), (3, 6), (17, 3), (1, 30), (4, 41), (40, 9)):
        groups = selected = 0
        for position in range(prefix, prefix + append):
            k = position + 1
            complete = k // 4
            groups += complete
            # top 2 complete groups (8 tokens) plus the open group's tokens.
            selected += 4 * min(complete, 2) + k % 4
        # First query: its selected keys other than itself; cached groups scored.
        first = prefix + 1
        first_cached = 4 * min(first // 4, 2) + first % 4 - 1
        completed = (prefix + append) // 4 - prefix // 4
        rows = {
            row.name: row
            for row in spec.semantic_segments(Workload.causal_lm(prefill=[(append, prefix)]))
        }
        assert rows["indexer.prefill"].flops == 2 * 2 * 4 * groups
        assert rows["attn.prefill"].flops == 4 * 3 * 8 * selected
        assert rows["indexer.prefill"].bytes == (prefix // 4) * 4 * 2
        assert rows["attn.prefill"].bytes == first_cached * 2 * 8 * 2
        assert rows["index_cache_append"].bytes == completed * 4 * 2
        assert rows["kv_cache_append"].bytes == append * 2 * 8 * 2
    # Many requests take the array path; it agrees with the per-request sums.
    many = Workload.causal_lm(decode=list(range(1, 200)))
    single = [
        {row.name: row.flops for row in spec.semantic_segments(Workload.causal_lm(decode=[k]))}
        for k in range(1, 200)
    ]
    vector = {row.name: row.flops for row in spec.semantic_segments(many)}
    assert vector["attn.decode"] == sum(rows["attn.decode"] for rows in single) > 0
    assert spec.semantic_segments_batch([many])[0] == spec.semantic_segments(many)
    with pytest.raises(ValueError, match="causal"):
        spec.semantic_segments(Workload(4, 1, [AttnInteraction(4, 400, 396, "full")]))


def test_ple_conv_history_matches_per_request_rows():
    from model.work.mixers.ngram_embedding import NgramEmbeddingInjection

    ple = NgramEmbeddingInjection(
        hidden=8,
        streams=2,
        embed_dim=12,
        ngram_heads=4,
        table_rows=10,
        table_dtype_bytes=1.0,
        conv_kernel=4,
        conv_dilation=3,
        state_dtype_bytes=2.0,
    )
    workload = Workload.causal_lm(prefill=[(2, 0), (20, 5), (4, 30)], decode=[100])
    rows = {row.name: row for row in ple.semantic_segments(workload)}
    # history (4 - 1) x 3 = 9: reads min(prefix, 9), writes min(append, 9).
    state_rows = (0 + 2) + (5 + 9) + (9 + 4) + (9 + 1)
    assert rows["ple.conv_state"].bytes == state_rows * 16 * 2
    # 27 tokens x 4 heads = 108 lookups, capped at the 10-row table; 3-wide heads.
    assert rows["ple.lookup"].bytes == 10 * 3 * 1
    assert rows["ple.gate"].flops == 2 * 16 * 27
    with pytest.raises(ValueError, match="causal"):
        ple.semantic_segments(Workload(4, 1, [AttnInteraction(4, 400, 396, "full")]))


def test_qf_geometry_rows_and_the_rest_partition_the_label(qf):
    workload = Workload.causal_lm(prefill=[(2019, 29), (512, 0)], decode=[3000, 10, 70000])
    whole = {s.name: (s.flops_total, s.bytes_total) for s in qf.label(workload).segments}
    rest = {
        s.name: (s.flops_total, s.bytes_total)
        for s in qf.label(workload, geometry_attention=False).segments
    }
    geometry = {s.name: (s.flops_total, s.bytes_total) for s in qf.geometry_segments(workload)}
    assert {name.split(".")[0] for name in geometry} == {"gdn_ple", "qsa"}
    assert "gdn_ple.ple.conv_state" in geometry
    assert not rest.keys() & geometry.keys()
    assert rest | geometry == whole


QF_ARCH = "qwen4_exp_vllm_nvfp4_gdn_qsa_moe_speculative"


def _qf_served(tmp_path, **arch_fields):
    """The floors' pool spec and served model for a params.json written as a preset
    states it: omitted arch fields stay omitted."""
    arch = {"type": QF_ARCH, "model_config": str(QF_CONFIG), **arch_fields}
    (tmp_path / "raw").mkdir(exist_ok=True)
    (tmp_path / "raw" / "params.json").write_text(
        json.dumps({"pools": {"main": {"groups": [{"gpu": "NVIDIA B200", "arch": arch}]}}})
    )
    spec = work_floors._pool_specs(tmp_path)["main"]
    return spec, work_floors._model_for_spec(spec)


def _qf_speculative_label(model, depth, prefill, decode):
    from model.work.speculative import aggregate_workload

    geometry = {
        "draft_tokens": depth,
        "max_model_len": 131_072,
        "prefill": prefill,
        "decode": decode,
    }
    tokens = sum(q for _, q in prefill)
    workload = aggregate_workload(
        {
            "speculative_geometry": {json.dumps(geometry): 1},
            "matmul_tokens": tokens + len(decode) * (depth + 1),
            "prefill_tokens": tokens,
            "decode_passes": len(decode),
            "prefill_requests": len(prefill),
            "prefill_pairs": sum(q * (q + 1) / 2 + c * q for c, q in prefill),
            "prefill_cached": sum(c for c, _ in prefill),
        },
        "mtp",
    )
    return model.label(workload)


def test_qf_floors_resolve_the_arch_defaults(qf, tmp_path):
    """A preset that omits the arch's knobs ran the simulator's serde defaults:
    three draft tokens, FP8 KV and FP8 index caches. The floors resolve the same."""
    spec, served = _qf_served(tmp_path)
    assert spec["draft_tokens"] == 3
    assert spec["arch_quant_dtype"] == "fp4"
    work_floors._check_precision(served, spec)
    work_floors._validate_speculative_totals(
        spec, {"speculative_geometry": {json.dumps({"draft_tokens": 3}): 1}}
    )
    qsa = {stack.tag: stack.attn for stack in served.layers}
    for tag in ("qsa", "mtp_first", "mtp_recurrent"):
        assert (qsa[tag].kv_dtype_bytes, qsa[tag].index_cache_dtype_bytes) == (1.0, 1.0)

    # One verify of 4 rows at context 4100: 2047 selected keys of 2 K/V heads x 256
    # and 1023 complete 128-wide index groups per QSA layer row, now one byte each.
    def bytes_by_row(model):
        label = _qf_speculative_label(model, 3, [], [[4100, 4]])
        return {s.name: s.bytes_total for s in label.segments}

    rows, base = bytes_by_row(served), bytes_by_row(qf)
    for name in (
        "qsa.attn.decode",
        "qsa.indexer.decode",
        "qsa.kv_cache_append",
        "qsa.index_cache_append",
        "mtp_recurrent.attn.decode",
    ):
        assert rows[name] == base[name] / 2 > 0, name
    # GDN and PLE state are not KV cache.
    assert rows["gdn.recurrent_state.decode_read"] == base["gdn.recurrent_state.decode_read"]
    assert rows["gdn_ple.ple.conv_state"] == base["gdn_ple.ple.conv_state"]
    # Each cache follows its own knob.
    _, bf16_index = _qf_served(tmp_path, indexer_kv_dtype="bf16", draft_tokens=2)
    stack = next(stack.attn for stack in bf16_index.layers if stack.tag == "qsa")
    assert (stack.kv_dtype_bytes, stack.index_cache_dtype_bytes) == (1.0, 2.0)
    assert work_floors._pool_specs(tmp_path)["main"]["draft_tokens"] == 2


@pytest.mark.parametrize("depth", [1, 3, 5])
def test_qf_location_map_consumes_every_semantic_once(qf, depth):
    labels = [
        _qf_speculative_label(qf, depth, prefill, decode)
        for prefill, decode in (
            ([[0, 2048]], [[4100, depth + 1]]),
            ([], [[4100, depth + 1], [900, depth + 1]]),
            ([[100, 500]], []),
        )
    ]
    live = _rows_by_calls("qwen4_exp", QF_ARCH, *labels)
    rows = [rows for _, rows in live]
    # Layer 0 mixes the repeated embedding: no combine is pending.
    assert ["gdn_first.hc.attn.norm"] in rows
    # The PLE layer runs its pending combine standalone before adding the n-gram
    # embedding, so its attention module's entry is a plain norm.
    assert ["gdn_ple.hc.attn.combine"] in rows
    assert ["gdn_ple.hc.attn.norm"] in rows
    assert ["qsa.hc.attn.combine", "qsa.hc.attn.norm"] in rows
    # The merged down GEMM also emits the next combine's injection weights.
    assert ["gdn.hc.mlp.down", "gdn.hc.mlp.inject"] in rows
    # The MTP attention module merges the projected embedding with unit weight.
    assert ["mtp_first.hc.attn.norm"] in rows
    assert any(row[0].startswith("mtp_recurrent.") for row in rows) == (depth > 1)


@pytest.mark.parametrize(("prefix", "q", "verify"), [(0, 17, False), (131072, 8, True)])
def test_minimax_m4_target_and_dense_dspark(prefix, q, verify):
    """Enumerate visible pages/finished pools directly, independent of prefix sums."""
    from model.work.speculative import aggregate_workload

    model = load_model(CONFIG.with_name("minimax_m4.json"))
    h, v, layers = 7168, 200064, 68
    positions = range(prefix + 1, prefix + q + 1)
    sampled = q if verify else 1
    target = Workload.causal_lm(prefill=[(q, prefix)], sampled=sampled)
    if verify:
        geometry = dict(draft_tokens=7, max_model_len=1048576, prefill=[], decode=[[prefix + q, q]])
        staged = aggregate_workload(
            dict(
                speculative_geometry={json.dumps(geometry): 1},
                matmul_tokens=q,
                prefill_tokens=0,
                decode_passes=1,
                prefill_requests=0,
                prefill_pairs=0,
                prefill_cached=0,
            ),
            proposer="dspark",
        )
        target = replace(staged, stages={})

    label = model.label(target)
    proj = layers * h * (128 * 256 + 256 + 17 * 128 + 128 * 192)
    dense = 4 * 3 * h * 20480
    one_expert = 64 * 3 * h * 5120
    router = 64 * h * 384
    norms = layers * (2 * h + 2 * 256 + 2 * 128) + h
    pool_weights, bias = layers * 128, 64 * 384
    active = proj + dense + 5 * one_expert + router + norms + pool_weights + bias
    assert label.params["activated"] == dict(layers=active, with_embed_head=active + 2 * h * v)
    assert label.params["total"] == active + 380 * one_expert + 2 * h * v
    selected = sum(min((c - 1) // 16, 127) * 16 + (c - 1) % 16 + 1 for c in positions)
    scores = sum(c // 4 for c in positions)
    assert label.flops == {
        "attn_proj": 2 * q * proj,
        "attn_internal": layers
        * (2 * 128 * (256 + 192) * selected + 2 * 16 * 128 * scores + 4 * 128 * q),
        "ffn": 2 * q * (dense + 5 * one_expert),
        "router": 2 * q * router,
        "lm_head": 2 * sampled * h * v,
    }
    assert label.bytes == {
        "weights": proj
        + dense
        + one_expert
        + 2 * (router + norms + pool_weights + h * v + q * h)
        + 4 * bias,
        "kv": layers
        * (256 * (min(prefix // 16, 127) * 16 + prefix % 16 + q) + 72 * ((prefix + q) // 4)),
    }
    if verify:
        block = model.label(staged)
        delta = {k: block.flops[k] - label.flops[k] for k in label.flops}
        cached = prefix + q
        # Released DSpark: 7-row block, 128 q heads x 256, one KV head, window 2048.
        draft_pairs = sum(min(cached + 7, 2048 + i) for i in range(7))
        assert delta == {
            "attn_proj": 2 * q * (5 * h * h + 5 * h * 2 * 1 * 256)
            + 2 * 7 * 5 * h * (128 * 256 + (128 + 2 * 1) * 256),
            "attn_internal": 5 * 4 * 128 * 256 * draft_pairs,
            "ffn": 2 * 7 * 5 * 3 * h * 20480,
            "router": 0,
            "lm_head": 2 * 7 * v * (h + 256),
        }
        assert block.bytes["kv"] - label.bytes["kv"] == 5 * 2 * 1 * 256 * 2 * (q + 2047)


def test_minimax_m4_floors_target_only_and_fused_shared_expert():
    """draft_tokens 0 is an ordinary causal-LM run; MegaMoE's shared expert is
    the routed leaf's work, while ag_rs keeps it in the label."""
    spec = dict(
        arch_type="minimax_m4_dp_attn_ep_moe_dspark",
        config=str(CONFIG.with_name("minimax_m4.json")),
        draft_tokens=0,
    )
    work_floors._validate_speculative_totals(spec, {})
    with pytest.raises(ValueError, match="requires a speculative architecture"):
        work_floors._validate_speculative_totals(spec, {"speculative_geometry": {"{}": 1}})
    with pytest.raises(ValueError, match="per-stage workload geometry"):
        work_floors._validate_speculative_totals(dict(spec, draft_tokens=7), {})
    workload = Workload.causal_lm(decode=[5000], sampled=1)
    shared = {"moe.shared_gate_up", "moe.shared_down"}
    mega = work_floors._floor_label(work_floors._model_for_spec(spec), workload)
    ag_rs = work_floors._floor_label(
        work_floors._model_for_spec(dict(spec, moe_path="ag_rs")), workload
    )
    assert all(s.flops == s.bytes == 0 for s in mega.segments if s.name in shared)
    assert all(s.flops > 0 and s.bytes > 0 for s in ag_rs.segments if s.name in shared)
    others = {s.name: (s.flops, s.bytes) for s in mega.segments if s.name not in shared}
    assert others == {s.name: (s.flops, s.bytes) for s in ag_rs.segments if s.name not in shared}
    # The PP prefill arch prices its MoE layers the same way.
    pp_model = work_floors._model_for_spec(dict(spec, arch_type="minimax_m4_pp"))
    pp = work_floors._floor_label(pp_model, workload)
    assert {s.name: (s.flops, s.bytes) for s in pp.segments} == {
        s.name: (s.flops, s.bytes) for s in mega.segments
    }


def _m4_label(prefill, decode, verify):
    """A target-only (``verify=False``, decode = KV lengths) or DSpark k7
    (decode = final context, eight verify rows) label of MiniMax-M4."""
    from model.work.speculative import aggregate_workload

    model = load_model(CONFIG.with_name("minimax_m4.json"))
    if not verify:
        attn = [AttnInteraction(a, p + a, p, "causal", "prefill") for p, a in prefill]
        attn += [AttnInteraction(1, kv, kv - 1, "causal", "decode") for kv in decode]
        tokens = sum(a for _, a in prefill) + len(decode)
        return model.label(
            Workload(
                matmul_tokens=tokens,
                head_positions=len(prefill) + len(decode),
                attn=attn,
                attention_tokens_by_phase={
                    "prefill": sum(a for _, a in prefill),
                    "decode": len(decode),
                },
            )
        )
    geometry = dict(
        draft_tokens=7,
        max_model_len=1048576,
        prefill=[[p, a] for p, a in prefill],
        decode=[[kv, 8] for kv in decode],
    )
    rows = sum(a for _, a in prefill) + 8 * len(decode)
    totals = dict(
        speculative_geometry={json.dumps(geometry): 1},
        matmul_tokens=rows,
        prefill_tokens=sum(a for _, a in prefill),
        decode_passes=len(decode),
        prefill_requests=len(prefill),
        prefill_pairs=sum(a * p + a * (a + 1) // 2 for p, a in prefill),
        prefill_cached=sum(p for p, _ in prefill),
    )
    return model.label(aggregate_workload(totals, proposer="dspark"))


@pytest.mark.parametrize(
    ("mapping", "arch_type", "verify"),
    [
        ("minimax_m4", "minimax_m4_tp_attn_ep_moe_dspark", True),
        ("minimax_m4", "minimax_m4_dp_attn_ep_moe_dspark", True),
        ("minimax_m4", "minimax_m4_owner_attn_ep_moe_dspark", True),
        ("minimax_m4", "minimax_m4_owner_attn_ep_moe_dspark", False),
        ("minimax_m4", "minimax_m4_pp", False),
        ("minimax_m4_separate_prologue", "minimax_m4_owner_attn_ep_moe_dspark", True),
        ("minimax_m4_separate_prologue", "minimax_m4_tp_attn_ep_moe_dspark", True),
        ("minimax_m4_separate_prologue", "minimax_m4_tp_attn_ep_moe_dspark", False),
        ("minimax_m4_cp_prefill", "minimax_m4_cp_prefill_ep_moe", False),
    ],
)
def test_minimax_m4_location_maps_consume_every_semantic_once(mapping, arch_type, verify):
    shapes = (([(0, 2048)], [4100]), ([], [4100, 900]), ([(100, 500)], []))
    labels = [_m4_label(prefill, decode, verify) for prefill, decode in shapes]
    live = _rows_by_calls(mapping, arch_type, *labels)
    rows = [rows for _, rows in live]
    # Layer 0's MLP shares the dense layers' location.
    assert ["first.gate_up", "dense.gate_up"] in rows
    # The routed leaf runs the shared expert too; floors.py takes both from its R5.
    experts = ("expert_gate_up", "expert_down", "shared_gate_up", "shared_down")
    assert [f"moe.{row}" for row in experts] in rows
    pooled_index = ["index_pool.prefill", "index_pool.decode", "pool_query"]
    stored = ["index_k_norm", "index_cache_append"]
    fused = ["q_norm", "k_norm", "kv_cache_append", *pooled_index, *stored]
    if mapping == "minimax_m4_separate_prologue":
        # The indexer pools and stores its own keys.
        assert [f"moe.{name}" for name in stored] in rows
    else:
        # The fused attention prologue writes the pooled index keys.
        assert [f"moe.{name}" for name in fused] in rows


# --- GLM-5.4: GLM-5.2's layers with a middle span that runs twice ---------------------
#
# 26 prelude + 28 loop x 2 cycles + 24 coda: 78 layers, 106 visits. 3 dense and 103 MoE
# visits; 21 visits with an indexer; 28 in the later cycle. Matrix sizes are GLM-5.2's.
GLM54 = GLM52.with_name("glm54_nvfp4.json")
GLM54_SNAPSHOT = Path(
    "/raid/hf/hub/models--Inferact--GLM-5.4-NVFP4/snapshots/4f25c919c6d9465c592683b95c01ca1befa288b7"
)
G54_VISITS, G54_MOE_VISITS, G54_LATER = 106, 103, 28
G54_WINDOW = 128
G54_ROW = 256 + 64 + 32  # 512 E2M1 latent values, 64 E4M3 RoPE values, 32 E4M3 scales
G54_INDEX_ROW = 128 + 4
G54_PAIR_FLOPS = 2 * 64 * (576 + 512)
#: Learned vectors: GLM-5.2's norms, the index key LayerNorms' biases, the routers'
#: FP32 selection biases, and each cycle's gate (a 6144-wide row and a bias).
G54_TOTAL = 743_376_998_016 + 21 * 128 + 75 * 256 + 2 * (6144 + 1)


@pytest.fixture(scope="module")
def glm54():
    return load_model(GLM54)


def _by_name(label):
    return {segment.name: segment for segment in label.segments}


def test_glm54_visits_and_params(glm54):
    assert {stack.tag: stack.count for stack in glm54.layers} == {
        "dense_full_index": 3,
        "sparse_full_index": 18,
        "sparse_index_share": 57,
        "sparse_later_cycle": 28,
    }
    assert (glm54.num_layers, glm54.executed_layers) == (78, G54_VISITS)
    visits = {stack.tag: stack.layers for stack in glm54.layers}
    assert visits["sparse_later_cycle"] == tuple(range(54, 82))
    # The coda's first layer (54 in the checkpoint) has an indexer and runs at 82.
    assert visits["sparse_full_index"] == (
        *range(6, 54, 4),
        *range(82, 106, 4),
    )
    label = glm54.label(Workload(matmul_tokens=0, head_positions=0))
    assert label.params["total"] == G54_TOTAL == 743_377_032_194
    assert label.params["breakdown"]["loop_gate"] == 2 * 6145
    assert label.params["breakdown"]["experts"] == 75 * GLM_EXPERT_PARAMS


@pytest.mark.skipif(not GLM54_SNAPSHOT.exists(), reason="GLM-5.4 checkpoint not present")
def test_glm54_params_and_weight_bytes_match_the_checkpoint(glm54):
    """Text tensors without the MTP layer. NVFP4's FP32 per-matrix global scales are the
    only bytes the label leaves out."""
    import struct

    element_bytes = {"BF16": 2, "F32": 4, "F8_E4M3": 1, "U8": 1}
    elements = stored_bytes = global_scale_bytes = 0
    for shard in GLM54_SNAPSHOT.glob("*.safetensors"):
        with open(shard, "rb") as handle:
            header = json.loads(handle.read(struct.unpack("<Q", handle.read(8))[0]))
        for name, tensor in header.items():
            if name == "__metadata__" or "visual" in name or ".layers.78." in name:
                continue
            count = math.prod(tensor["shape"])
            size = count * element_bytes[tensor["dtype"]]
            if name.endswith("global_scale"):
                global_scale_bytes += size
                continue
            stored_bytes += size
            if name.endswith("weight_packed"):
                elements += 2 * count
            elif not name.endswith(("weight_scale_inv", "weight_scale")):
                elements += count
    assert elements == G54_TOTAL
    assert global_scale_bytes == 4 * 6 * 75 * 256

    label_bytes = 2 * 2 * GLM_VOCAB * GLM_HIDDEN
    label_bytes += sum(
        stack.distinct_instances * group.total_count * glm54.weight_bytes_per_instance(group)
        for stack in glm54.layers
        for group in (*stack.attn.matmul_groups(), *stack.ffn.matmul_groups())
    )
    label_bytes += sum(map(glm54.weight_bytes_per_instance, glm54.between_layer_matmuls))
    for norm in glm54.norm_weights:
        copies = norm.count if norm.param_count is None else norm.param_count
        label_bytes += copies * norm.elements * (norm.dtype_bytes or 2)
    assert label_bytes == stored_bytes


def test_glm54_precision_follows_the_checkpoint(glm54):
    segments = _by_name(glm54.label(Workload.causal_lm(prefill=[(4, 0)], decode=[9])))
    bf16 = {"indexer.weights_proj", "router"}
    fp4 = {"expert_gate_up", "expert_down"}
    for stack in glm54.layers:
        for group in (*stack.attn.matmul_groups(), *stack.ffn.matmul_groups()):
            expected = "bf16" if group.name in bf16 else "fp4" if group.name in fp4 else "fp8"
            assert segments[f"{stack.tag}.{group.name}"].compute_dtype == expected, group.name
    for name in ("loop_gate.0", "loop_gate.1", "lm_head", "embedding"):
        assert segments[name].compute_dtype == "bf16"
    # MXFP8: one scale byte per 32 weights along K.
    assert segments["dense_full_index.o_proj"].bytes == 6144 * 16384 * 33 / 32
    assert segments["sparse_later_cycle.router_bias"].bytes == 256 * 4


def _glm54_matmul_flops(tokens: int) -> dict[str, int]:
    routed = 8 * 3 * 2048 * 6144
    return {
        "attn_proj": 2 * tokens * (G54_VISITS * GLM_ATTN_PARAMS + 21 * GLM_INDEX_PARAMS),
        "ffn": 2
        * tokens
        * (3 * GLM_DENSE_FFN_PARAMS + G54_MOE_VISITS * (routed + GLM_SHARED_PARAMS)),
        "router": 2 * tokens * G54_MOE_VISITS * GLM_ROUTER_PARAMS,
        "lm_head": 2 * GLM_HIDDEN * GLM_VOCAB,
        "loop_gate": 2 * tokens * 2 * 6144,
    }


#: One read of every non-routed matrix and vector per visit, plus the output head.
G54_WEIGHT_BYTES = (
    (G54_VISITS * GLM_ATTN_PARAMS + 21 * (4096 * 2048 + 128 * 6144)) * 33 // 32
    + (3 * GLM_DENSE_FFN_PARAMS + G54_MOE_VISITS * GLM_SHARED_PARAMS) * 33 // 32
    + 21 * 32 * 6144 * 2
    + G54_MOE_VISITS * (256 * 6144 * 2 + 256 * 4)
    + G54_VISITS * (6144 + 2048 + 512 + 6144) * 2
    + 21 * 256 * 2
    + 6144 * 2
    + 2 * 6145 * 2
    + GLM_VOCAB * GLM_HIDDEN * 2
)


def test_glm54_prefill_goldens(glm54):
    label = glm54.label(Workload.causal_lm(prefill=[(2048, 0)], sampled=1))
    # Every query is below the top-k: the causal triangle. The window saturates at 128.
    triangle = 2048 * 2049 // 2
    window = 128 * 129 // 2 + (2048 - 128) * 128
    pairs = G54_VISITS * triangle + G54_LATER * window
    internal = G54_PAIR_FLOPS * pairs + 21 * 2 * 32 * 128 * triangle
    assert (triangle, window) == (2_098_176, 254_016)
    assert label.flops == {**_glm54_matmul_flops(2048), "attn_internal": internal}
    # Nothing is cached yet; a later cycle keeps the 127 rows the next step can see.
    writes = 2048 * (78 * G54_ROW + 21 * G54_INDEX_ROW) + G54_LATER * 127 * G54_ROW
    assert label.bytes["kv"] == writes == 63_158_656
    assert label.bytes["weights"] == G54_WEIGHT_BYTES + 2048 * 6144 * 2


def test_glm54_decode_goldens(glm54):
    label = glm54.label(Workload.causal_lm(decode=[32768]))
    pairs = G54_VISITS * 2048 + G54_LATER * 128
    internal = G54_PAIR_FLOPS * pairs + 21 * 2 * 32 * 128 * 32768
    assert label.flops == {**_glm54_matmul_flops(1), "attn_internal": internal}
    reads = (G54_VISITS * 2047 + G54_LATER * 127) * G54_ROW + 21 * 32767 * G54_INDEX_ROW
    writes = G54_VISITS * G54_ROW + 21 * G54_INDEX_ROW
    assert label.bytes["kv"] == reads + writes
    assert label.bytes["weights"] == G54_WEIGHT_BYTES + 6144 * 2

    # A later-cycle visit reads both banks and scores no keys.
    segments = _by_name(label)
    later = segments["sparse_later_cycle.attn.decode"]
    assert later.flops == G54_PAIR_FLOPS * (2048 + 128)
    assert later.bytes == (2047 + 127) * G54_ROW
    assert not any("later_cycle.index" in name for name in segments)


@pytest.mark.parametrize(
    ("append", "prefix"), [(1, 0), (5, 125), (300, 0), (300, 1900), (64, 9000)]
)
def test_glm54_attention_matches_brute_force(glm54, append, prefix):
    segments = _by_name(glm54.label(Workload.causal_lm(prefill=[(append, prefix)])))
    contexts = range(prefix + 1, prefix + append + 1)
    bank = sum(min(k, 2048) for k in contexts)
    window = sum(min(k, G54_WINDOW) for k in contexts)
    first = segments["sparse_index_share.attn.prefill"]
    later = segments["sparse_later_cycle.attn.prefill"]
    assert first.flops == G54_PAIR_FLOPS * bank
    assert later.flops == G54_PAIR_FLOPS * (bank + window)
    assert first.bytes == min(prefix, 2047) * G54_ROW
    assert later.bytes == (min(prefix, 2047) + min(prefix, 127)) * G54_ROW
    assert segments["sparse_later_cycle.mla_cache_append"].bytes == min(append, 127) * G54_ROW
    indexer = segments["sparse_full_index.indexer.prefill"]
    assert indexer.flops == 2 * 32 * 128 * sum(contexts)
    assert indexer.bytes == prefix * G54_INDEX_ROW


def test_glm54_batches_and_phases_add_up(glm54):
    prefill = [(100 + i, 37 * i) for i in range(70)]
    decode = [1 + 97 * i for i in range(70)]
    batch = _by_name(glm54.label(Workload.causal_lm(prefill=prefill, decode=decode)))
    singles = [
        _by_name(glm54.label(workload))
        for workload in (
            *(Workload.causal_lm(prefill=[request]) for request in prefill),
            *(Workload.causal_lm(decode=[context]) for context in decode),
        )
    ]
    for name, segment in batch.items():
        if segment.byte_kind == "kv":
            assert segment.flops == sum(one[name].flops for one in singles), name
            assert segment.bytes == sum(one[name].bytes for one in singles), name


def test_glm54_refuses_what_it_cannot_label(glm54):
    summed = AttnInteraction(1, 9000, 9000, "full", phase="decode")
    with pytest.raises(ValueError, match="exact per-request"):
        glm54.label(Workload(matmul_tokens=2, head_positions=2, attn=[summed]))
    # The gates run between layers, so no layer range owns them.
    gate = _by_name(glm54.label(Workload.causal_lm(decode=[8])))["loop_gate.1"]
    with pytest.raises(ValueError, match="cannot be placed"):
        glm54.pipeline_stage_share(gate, (0, 54))

    config = json.loads(GLM54.read_text())
    config["quantization_config"]["moe_nvfp4_layers"].pop()
    with pytest.raises(ValueError, match="moe_nvfp4_layers"):
        build_model(config)
    config = json.loads(GLM54.read_text())
    config["quantization_config"]["moe_quant_algo"] = "MXFP4"
    with pytest.raises(ValueError, match="moe_quant_algo"):
        build_model(config)
    config = json.loads(GLM54.read_text())
    config["quantization_config"]["weight_block_size"] = [128, 128]
    with pytest.raises(ValueError, match="mxfp8 needs"):
        build_model(config)


def test_glm54_dflash2_draft_params_match_the_checkpoint(glm54):
    draft = work_floors._dflash2_model(str(GLM54), str(GLM54.with_name("glm54_dflash2.json")), 2048, 2.0)
    wl = _dflash2_workload([[0, 16]], [[100, 8]])
    body = glm54.label(replace(wl, stages={})).params["total"]
    # The parameter count in the model card of Inferact/GLM-5.4-DFlash2.
    assert draft.label(wl).params["total"] - body == 1_921_442_432


@pytest.mark.parametrize(
    ("arch_type", "config", "kv_bytes"),
    [
        ("glm54_vllm_nvfp4_dp_attn_ep_moe_dflash2", GLM54, 2.0),
        ("glm53_vllm_nvfp4_dp_attn_ep_moe_dflash2", GLM52.with_name("glm52_nvfp4.json"), 1.0),
    ],
)
def test_the_draft_cache_has_the_dtype_its_arch_stores(arch_type, config, kv_bytes):
    """GLM-5.4's speculative config sets a BF16 draft cache; GLM-5.3's draft uses the target's FP8."""
    model = work_floors._model_for_spec({"arch_type": arch_type, "config": str(config)})
    (draft_kv,) = [s.attn for s in model.layers if s.tag == "dflash2_context_kv"]
    assert draft_kv.kv_dtype_bytes == kv_bytes


# ---------------------------------------------------------------------------
# Hy4.1-flash (HYV4FlashForConditionalGeneration), text decoder and DFly draft: 12
# pooled-index sparse layers (32 heads) and 30 window-512 layers (64 heads), gated MLA
# over a 576-wide latent, four gated residual streams, Engram at layers 1/11/21/31, a
# 512-expert top-16 MoE on a 1536-wide latent after the dense layer 0. Every number is
# read by hand off config.json and the safetensors headers of
# RadixArk/Hy4.1-flash-NVFP4 @ 1e84bce5.
# ---------------------------------------------------------------------------

HY_SNAPSHOT = Path(
    "/scratch/hf/hub/models--RadixArk--Hy4.1-flash-NVFP4/snapshots/"
    "1e84bce5843fd80cb48d9bc0c8cfe9bc1b543be9"
)
HY_CONFIG = Path(__file__).resolve().parents[1] / "model/config/hy41_flash_nvfp4.json"

HY_H, HY_V = 3072, 120_832
HY_W = 4 * HY_H  # four streams
HY_TABLE = HY_V * HY_H  # embed_tokens and (untied) lm_head
HY_DSA_LAYERS = (0, 1, *range(5, 42, 4))


def _hy_mla(heads: int) -> int:
    """q_a, kv_a, q_b, kv_b (W_UK 192 + W_UV 256 per head), linear_gate, o_proj."""
    return (
        1024 * HY_H + 576 * HY_H + heads * 256 * 1024 + heads * 448 * 512 + 2 * heads * 256 * HY_H
    )


# The index: query 2048x1024, token key 128x3072, head weight 16x3072 (BF16), then the
# value and gate poolings 128x128 (FP32).
HY_INDEX_BF16 = 2048 * 1024 + 144 * HY_H
HY_POOLING = 2 * 128 * 128
# One layer's two hc_fn 8x12288 (FP32).
HY_HC = 2 * 8 * HY_W
HY_DENSE = 3 * 13_824 * HY_H
HY_ROUTER = 512 * HY_H
HY_LATENT = 2 * 1536 * HY_H
HY_EXPERT = 3 * 1536 * 1536
HY_SHARED = 3 * 1536 * HY_H
HY_ENGRAM = 5 * HY_H * 16 * 96  # four keys and a value from 16 rows of 96
HY_ENGRAM_ROWS = 164_994_380 + 164_999_008 + 165_004_086 + 165_008_942
# BF16 vectors: q_a/kv_a norms and four RMSNorms per layer, token_key_norm; the Engram's
# lookup norm, biases, key/query norms, scales and value norm; the final norm.
HY_VEC_BF16 = 42 * (1024 + 512 + 4 * HY_H) + 12 * 128 + 4 * (16 * 96 + 5 * HY_H + 13 * HY_H) + HY_H
# FP32 vectors: sinks, pooled-key norm and group_ape, hc_base + hc_scale, the head's base
# and scale, the router's selection bias.
HY_VEC_FP32 = 12 * 32 + 30 * 64 + 12 * (128 + 4 * 128) + 42 * 2 * 10 + 5 + 41 * 512
HY_BF16 = (
    12 * (_hy_mla(32) + HY_INDEX_BF16)
    + 30 * _hy_mla(64)
    + HY_DENSE
    + 41 * (HY_ROUTER + HY_LATENT + HY_SHARED)
    + 4 * HY_ENGRAM
    + HY_VEC_BF16
)
HY_FP32 = 12 * HY_POOLING + 42 * HY_HC + 4 * HY_W + HY_VEC_FP32
HY_PARAMS = HY_BF16 + HY_FP32 + 41 * 512 * HY_EXPERT + HY_ENGRAM_ROWS * 96 + 2 * HY_TABLE
# DFly: five layers (32-head MLA, SwiGLU 9216, q_a/kv_a and three RMSNorms, sinks), the
# final norm; fusion (6144 -> 3072, two norms, three gates); correction (gate and up
# 6144 -> 3072 each, down to rank 128, full vocabulary, two norms, seven slot scales).
HY_DFLY_LAYER = _hy_mla(32) + 3 * 9216 * HY_H + 1024 + 512 + 3 * HY_H + 32
HY_DFLY_FUSION = 2 * HY_H * HY_H + 5 * HY_H
HY_DFLY_CORRECTION_MM = 6144 * 6144 + 128 * 3072 + HY_V * 128
HY_DFLY = 5 * HY_DFLY_LAYER + HY_H + HY_DFLY_FUSION + HY_DFLY_CORRECTION_MM + 2 * HY_H + 7


@pytest.fixture(scope="module")
def hy():
    return load_model(HY_CONFIG)


def _hy_speculative(prefill, decode):
    from model.work.speculative import aggregate_workload

    return aggregate_workload(_speculative_totals(prefill, decode), "dfly")


def test_hy41_registry_and_schedule(hy):
    from model.work.models import hy41_flash
    from model.work.speculative import proposer_for

    assert REGISTRY["HYV4FlashForConditionalGeneration"] is hy41_flash.build
    assert hy.num_layers == 42
    body = {stack.tag: stack.layers for stack in hy.layers if stack.stage is None}
    assert body == {
        "dsa_dense": (0,),
        "dsa_engram1": (1,),
        "swa_engram11": (11,),
        "dsa_engram21": (21,),
        "swa_engram31": (31,),
        "dsa": (5, 9, 13, 17, 25, 29, 33, 37, 41),
        "swa": tuple(i for i in range(42) if i not in HY_DSA_LAYERS and i not in (11, 31)),
    }
    stages = {stack.stage for stack in hy.layers if stack.stage}
    assert proposer_for(stages) == "dfly"


def test_hy41_hand_derived_params(hy):
    assert (HY_PARAMS, HY_DFLY) == (218_938_402_893, 852_112_039)
    params = hy.label(Workload.causal_lm(decode=[4096])).params
    assert params["total"] == HY_PARAMS
    # 16 of 512 experts, and 16 table rows of 96 in each Engram layer.
    idle = 41 * 496 * HY_EXPERT + (HY_ENGRAM_ROWS - 4 * 16) * 96
    assert params["activated"]["with_embed_head"] == HY_PARAMS - idle
    assert compute_parameter_counts(HY_CONFIG)["total"] == HY_PARAMS
    assert hy.label(_hy_speculative([], [[4104, 8]])).params["total"] == HY_PARAMS + HY_DFLY


@pytest.mark.skipif(not HY_SNAPSHOT.exists(), reason="Hy4.1-flash checkpoint not present")
def test_hy41_params_and_bytes_reconcile_with_the_safetensors_headers(hy):
    """Left out: the vision tower, the draft's never-run confidence head, the Engram token
    map, and the experts' FP32 global scales (the blocks' FP8 scales count as bytes)."""
    import struct

    index = json.loads((HY_SNAPSHOT / "model.safetensors.index.json").read_text())
    elements = defaultdict(int)
    stored = defaultdict(int)
    for shard in sorted(set(index["weight_map"].values())):
        with open(HY_SNAPSHOT / shard, "rb") as handle:
            header = json.loads(handle.read(struct.unpack("<Q", handle.read(8))[0]))
        for name, tensor in header.items():
            if name == "__metadata__" or name.startswith("vit."):
                continue
            if "confidence_head" in name or name.endswith("lookup_table"):
                continue
            count = math.prod(tensor["shape"])
            expert = ".mlp.experts." in name
            if expert and ("input_scale" in name or "scale_2" in name):
                continue
            if "dfly_layers" in name:
                part = "draft"
            elif expert:
                part = "experts"
            elif "embed_tokens" in name or "multi_head_embedding" in name:
                part = "gathered"
            else:
                part = "body"
            stored[part] += count * {"BF16": 2, "F32": 4, "F8_E4M3": 1, "U8": 1}[tensor["dtype"]]
            if not (expert and "scale" in name):
                elements[part] += count * (2 if tensor["dtype"] == "U8" else 1)
    assert elements["draft"] == HY_DFLY
    assert sum(elements.values()) - HY_DFLY == HY_PARAMS
    assert stored["body"] == 2 * (HY_BF16 + HY_TABLE) + 4 * HY_FP32
    assert stored["draft"] == 2 * HY_DFLY
    experts = sum(
        stack.count * group.total_count * hy.weight_bytes_per_instance(group)
        for stack in hy.layers
        for group in stack.ffn.matmul_groups()
        if group.routed
    )
    assert experts == stored["experts"]


def test_hy41_precision_follows_the_checkpoint(hy):
    groups = {
        f"{stack.tag}.{group.name}": group
        for stack in hy.layers
        for group in (
            *stack.attn.matmul_groups(),
            *stack.ffn.matmul_groups(),
            *stack.extra_matmuls,
            *(stack.mixer.matmul_groups() if stack.mixer else ()),
        )
    }
    assert {name for name, g in groups.items() if hy.matmul_compute_dtype(g) == "fp4"} == {
        name for name in groups if name.split(".")[-1] in ("expert_gate_up", "expert_down")
    }
    fp32 = {name.split(".", 1)[1] for name, g in groups.items() if g.storage_dtype == "fp32"}
    assert fp32 == {
        "ihc.attn_gates",
        "ihc.mlp_gates",
        "indexer.pool_value",
        "indexer.pool_gate",
    }
    raw = json.loads(HY_CONFIG.read_text())
    ignore = raw["quantization_config"]["ignore"]
    ignore.remove("model.layers.*.mlp.shared_experts*")
    with pytest.raises(ValueError, match="only routed experts"):
        build_model(raw)


def _hy_flops(tokens: int, sampled: int, scored: int, selected: int, window: int) -> dict:
    """FLOPs from the brute-forced (query, group) and (query, key) counts of one layer."""
    mla = 12 * (_hy_mla(32) + HY_INDEX_BF16 + HY_POOLING) + 30 * _hy_mla(64)
    return {
        "attn_proj": 2 * tokens * mla,
        # 16 x 128 per scored group; per key and head 576 for Q.K and 512 for P.V.
        "attn_internal": 12 * (4096 * scored + 2 * 32 * 1088 * selected)
        + 30 * 2 * 64 * 1088 * window,
        "ffn": 2 * tokens * (HY_DENSE + 41 * (HY_LATENT + 16 * HY_EXPERT + HY_SHARED)),
        "router": 2 * tokens * 41 * HY_ROUTER,
        "lm_head": 2 * sampled * HY_TABLE,
        # Gates, then 42 x 2 pre contractions and as many posts; the collapsing head
        # (4 x 12288 and one contraction) only where logits are sampled.
        "residual_mix": tokens * (2 * 42 * HY_HC + 168 * 2 * HY_W)
        + sampled * (2 * 4 * HY_W + 2 * HY_W),
        "engram": tokens * 4 * (2 * HY_ENGRAM + 2 * HY_W),
    }


def _hy_counts(contexts) -> tuple[int, int, int]:
    """Per layer, over queries at ``contexts`` (own key included): groups scored, keys
    selected, keys in the window, by walking the groups."""
    scored = selected = window = 0
    for context in contexts:
        position = context - 1
        older = position // 4
        scored += older
        selected += min(older, 511) * 4 + position % 4 + 1
        window += min(context, 512)
    return scored, selected, window


def test_hy41_flop_goldens(hy):
    prefill = hy.label(Workload.causal_lm(prefill=[(8192, 0)]))
    assert prefill.flops == _hy_flops(8192, 1, *_hy_counts(range(1, 8193)))
    chunk = hy.label(Workload.causal_lm(prefill=[(1000, 1501)]))
    assert chunk.flops == _hy_flops(1000, 1, *_hy_counts(range(1502, 2502)))
    # At context 4096: 1023 older groups, 2044 + 4 keys, 512 in the window.
    assert _hy_counts([4096]) == (1023, 2048, 512)
    decode = hy.label(Workload.causal_lm(decode=[4096] * 256))
    assert decode.flops == _hy_flops(256, 256, 256 * 1023, 256 * 2048, 256 * 512)


def test_hy41_byte_goldens(hy):
    weights = 2 * (HY_BF16 + HY_TABLE) + 4 * HY_FP32
    assert weights == 13_272_595_764
    # 256 decodes at context 4096. Per request an index layer reads 1023 entries (128
    # FP8 + an FP32 scale) and min(4095, 2044 + 1 + 2) keys of 1152 B, appends one key
    # and completes one group; a window layer reads 511 keys and appends one.
    decode = hy.label(Workload.causal_lm(decode=[4096] * 256))
    gathered = 256 * (2 * HY_H + 4 * 16 * 192)
    assert decode.bytes["weights"] == weights + gathered
    rows = {s.name: s.bytes_total for s in decode.segments}
    assert rows["dsa.indexer.decode"] == 9 * 256 * 1023 * 132
    assert rows["dsa.attn.decode"] == 9 * 256 * 2047 * 1152
    assert rows["swa.attn.decode"] == 28 * 256 * 511 * 1152
    assert rows["dsa.index_cache_append"] == 9 * 256 * 132
    # A fresh prefill reads nothing; a window layer keeps its last 511 keys.
    prefill = hy.label(Workload.causal_lm(prefill=[(8192, 0)]))
    assert prefill.bytes["weights"] == weights + 8192 * (2 * HY_H + 4 * 16 * 192)
    assert prefill.bytes["kv"] == 12 * (8192 * 1152 + 2048 * 132) + 30 * 511 * 1152


def test_hy41_dfly_goldens(hy):
    """Two requests verify after 4096 and 100 committed tokens, beside a prefill, which
    does not draft."""
    target = replace(_hy_speculative([[0, 64]], [[4104, 8], [108, 8]]), stages={})
    body = hy.label(target)
    label = hy.label(_hy_speculative([[0, 64]], [[4104, 8], [108, 8]]))
    draft = {key: label.flops[key] - body.flops[key] for key in label.flops}
    rows = 2 * 7
    # The last committed token attends 2044 + 4 keys at context 4096, all 100 at 100;
    # seven rows attend them and 1..7 keys of the block.
    selected = 2048 + 100
    pairs = 7 * selected + 2 * 28
    assert draft == {
        "attn_proj": 5 * 2 * rows * _hy_mla(32),
        "attn_internal": 5 * 2 * 32 * 1088 * pairs,
        "ffn": 2 * rows * (5 * 3 * 9216 * HY_H + HY_DFLY_CORRECTION_MM) + 2 * 2 * (2 * HY_H * HY_H),
        "router": 0,
        "lm_head": 2 * rows * HY_TABLE,
        "residual_mix": 0,
        "engram": 0,
    }
    # Weights once (the head is the target's); the selected keys, no write.
    assert label.bytes["weights"] - body.bytes["weights"] == 2 * HY_DFLY
    assert label.bytes["kv"] - body.bytes["kv"] == 5 * 1152 * selected


def test_hy41_prefill_only_step_keeps_the_draft_rows_at_zero(hy):
    """A location map needs one row set for every step of a deployment."""
    idle = hy.label(_hy_speculative([[0, 64]], []))
    busy = hy.label(_hy_speculative([[0, 64]], [[4104, 8]]))
    assert [s.name for s in idle.segments] == [s.name for s in busy.segments]
    body = hy.label(replace(_hy_speculative([[0, 64]], []), stages={}))
    assert (idle.flops, idle.bytes) == (body.flops, body.bytes)
    assert all(
        s.flops_total == s.bytes_total == 0 for s in idle.segments if s.name.startswith("dfly")
    )


def test_hy41_split_steps_do_the_attention_of_one(hy):
    """Cutting a prompt into chunks changes no attention FLOP and no index write."""
    whole = hy.label(Workload.causal_lm(prefill=[(5003, 0)]))
    cuts = [(1, 0), (510, 1), (1539, 511), (2953, 2050)]
    parts = [hy.label(Workload.causal_lm(prefill=[cut])) for cut in cuts]

    def rows(label, suffix, kind):
        return sum(getattr(s, kind) for s in label.segments if s.name.endswith(suffix))

    assert whole.flops["attn_internal"] == sum(part.flops["attn_internal"] for part in parts)
    assert rows(whole, "index_cache_append", "bytes_total") == sum(
        rows(part, "index_cache_append", "bytes_total") for part in parts
    )


def test_hy41_refuses_configs_it_does_not_model(hy):
    for scope, key, value, match in (
        ("text_config", "engram_fp8_embedding", True, "iHC residual and BF16 Engram"),
        ("text_config", "gated_mla", False, "gated MLA"),
        ("text_config", "compressed_indexer_group_topk", 256, "IndexPool"),
        (None, "dfly_has_own_lm_head", True, "DFly"),
    ):
        raw = json.loads(HY_CONFIG.read_text())
        target = raw[scope] if scope else raw
        assert key in target
        target[key] = value
        with pytest.raises(ValueError, match=match):
            build_model(raw)
