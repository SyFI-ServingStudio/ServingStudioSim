"""Spec5 floors count executed candidates, including subsequently rejected ones."""

import json
import subprocess
from pathlib import Path

import pytest

from model.work import floors
from model.work.registry import load_model
from model.work.speculative import aggregate_workload

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "model/config/glm52_nvfp4.json"


def totals(*, depth=5, prefill=((0, 2),), decode=((106, 6), (2053, 6)), copies=1):
    geometry = {"draft_tokens": depth, "max_model_len": 8192, "prefill": prefill, "decode": decode}
    return {
        "matmul_tokens": (sum(q for _, q in prefill) + sum(q for _, q in decode)) * copies,
        "prefill_tokens": sum(q for _, q in prefill) * copies,
        "prefill_requests": len(prefill) * copies,
        "prefill_stateful_requests": sum(p > 0 for p, _ in prefill) * copies,
        "prefill_pairs": sum(q * p + q * (q + 1) / 2 for p, q in prefill) * copies,
        "prefill_cached": sum(p for p, _ in prefill) * copies,
        "decode_passes": len(decode) * copies,
        "decode_kv": sum(kv - q for kv, q in decode) * copies,
        "speculative_geometry": {json.dumps(geometry): copies},
    }


def write_params(tmp_path, *, mode="index_share", depth=5, arch=None):
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw/params.json").write_text(
        json.dumps(
            {
                "pools": {
                    "main": {
                        "groups": [
                            {
                                "gpu": "NVIDIA B200",
                                "arch": arch
                                or {
                                    "type": "glm52_vllm_nvfp4_dsa_moe_speculative",
                                    "model_config": str(CONFIG),
                                    "draft_tokens": depth,
                                    "mtp_mode": mode,
                                },
                            }
                        ]
                    }
                }
            }
        )
    )


def test_q6_and_recurrent_attention_have_independent_causal_goldens():
    workload = aggregate_workload(totals())
    assert workload.matmul_tokens == 14
    assert workload.head_positions == 13
    assert workload.num_attention_steps == 3
    assert workload.stages["mtp_first"].head_positions == 3
    assert workload.stages["mtp_recurrent"].matmul_tokens == 12
    segments = {s.name: s for s in load_model(CONFIG).label(workload).segments}
    # Query contexts are 101..106 and 2048..2053. The second request
    # contributes six capped 2048-key sparse rows, not min(2048, sum(context)).
    assert segments["dense_full_index.indexer.decode"].flops_total == 3 * 8192 * 12924
    assert segments["dense_full_index.attn.decode"].flops_total == 3 * 2 * 64 * 1088 * 12909
    # Draft endpoint contexts: 3..6, 107..110, 2054..2057.
    assert segments["mtp_recurrent.attn.decode"].flops_total == 2 * 64 * 1088 * 8644
    assert segments["mtp_first.lm_head"].flops_total == 2 * 3 * 6144 * 154880
    assert segments["mtp_recurrent.lm_head"].flops_total == 2 * 12 * 6144 * 154880
    # All target q6 rows remain necessary even when their candidates are rejected.
    assert segments["lm_head"].flops_total == 2 * 13 * 6144 * 154880


def mapped_rows(arch_type):
    """The semantic rows of the GLM-5.2 family's location map."""
    mapping = json.loads((ROOT / "model/work/location_maps/glm52.json").read_text())
    assert arch_type in mapping["arch_types"]
    return {row for location in mapping["locations"] for row in location["semantics"]}


@pytest.mark.parametrize(
    "mode,depth",
    [("index_share", 5), ("full_index", 5), ("index_share", 1)],
)
@pytest.mark.parametrize("phase", ["prefill", "decode", "mixed"])
def test_floor_handoff_and_exact_semantic_coverage(tmp_path, mode, depth, phase):
    write_params(tmp_path, mode=mode, depth=depth)
    shape = totals(
        depth=depth,
        prefill=() if phase == "decode" else ((0, 2),),
        decode=() if phase == "prefill" else ((106, depth + 1),),
    )
    result = floors.compute_floors(tmp_path, {"main/0": shape})["main/0"]
    assert "error" not in result, result
    assert result["segmented"] >= result["necessary"] > 0
    names = {s["name"] for s in result["segments"]}
    assert names <= mapped_rows("glm52_vllm_nvfp4_dsa_moe_speculative")
    locked = floors.compute_locked_compositions(
        tmp_path,
        {
            "main/0": {
                "occurrences": [3],
                "totals": {name: [value] for name, value in shape.items()},
            }
        },
    )["main/0"]
    assert "error" not in locked, locked
    assert locked["necessary"] == pytest.approx(3 * result["necessary"])
    assert locked["segmented"] == pytest.approx(3 * result["segmented"])


def test_histogram_replication_preserves_sparse_saturation_and_stages():
    model = load_model(CONFIG)
    single = model.label(aggregate_workload(totals()))
    repeated = model.label(aggregate_workload(totals(copies=1000)))
    assert repeated.flops_total == pytest.approx(1000 * single.flops_total)
    assert repeated.bytes["kv"] == pytest.approx(1000 * single.bytes["kv"])


def test_geometry_cannot_silently_replace_missing_or_different_work():
    broken = totals()
    broken["matmul_tokens"] -= 1
    with pytest.raises(ValueError, match="disagrees with matmul_tokens"):
        aggregate_workload(broken)
    with pytest.raises(ValueError, match="decode query"):
        aggregate_workload(totals(decode=((100, 1),)))


def test_a_verify_clipped_at_the_model_limit_counts_only_its_rows():
    """vLLM verifies two rows of a request whose sampled position is 8191."""
    workload = aggregate_workload(totals(decode=((106, 6), (8191, 2))))
    assert workload.matmul_tokens == 2 + 6 + 2
    assert workload.head_positions == 1 + 6 + 2


def test_logged_depth_must_match_deployment(tmp_path):
    write_params(tmp_path, depth=3)
    result = floors.compute_floors(tmp_path, {"main": totals()})["main"]
    assert "draft depth disagrees" in result["error"]


DFLASH2_ARCH = {
    "type": "glm53_vllm_nvfp4_dsa_moe_dflash2",
    "model_config": str(CONFIG),
    "fp8": False,
    "draft_tokens": 7,
    "draft_sliding_window": 2048,
}


@pytest.mark.parametrize("phase", ["prefill", "decode", "mixed"])
def test_dflash2_floor_handoff_and_exact_semantic_coverage(tmp_path, phase):
    write_params(tmp_path, arch=DFLASH2_ARCH)
    shape = totals(
        depth=7,
        prefill=() if phase == "decode" else ((0, 100),),
        decode=() if phase == "prefill" else ((4104, 8),),
    )
    result = floors.compute_floors(tmp_path, {"main/0": shape})["main/0"]
    assert "error" not in result, result
    assert result["segmented"] >= result["necessary"] > 0
    names = {s["name"] for s in result["segments"]}
    assert not any(name.startswith("mtp") for name in names)
    assert names <= mapped_rows(DFLASH2_ARCH["type"])
    locked = floors.compute_locked_compositions(
        tmp_path,
        {"main/0": {"occurrences": [3], "totals": {k: [v] for k, v in shape.items()}}},
    )["main/0"]
    assert "error" not in locked, locked
    assert locked["necessary"] == pytest.approx(3 * result["necessary"])
    assert locked["segmented"] == pytest.approx(3 * result["segmented"])


def test_dflash2_runs_one_block_pass_not_a_recurrence():
    workload = aggregate_workload(
        totals(depth=7, prefill=((0, 100),), decode=((4104, 8), (300, 8))), "dflash2"
    )
    assert set(workload.stages) == {"dflash2_context", "dflash2_draft", "dflash2_select"}
    # Context: every target row. Draft: 8 query rows per request. Select: 7.
    assert workload.stages["dflash2_context"].matmul_tokens == 116
    assert workload.stages["dflash2_draft"].matmul_tokens == 3 * 8
    assert workload.stages["dflash2_select"].head_positions == 3 * 7
    blocks = sorted((i.num_query, i.num_cached_key) for i in workload.stages["dflash2_draft"].attn)
    assert blocks == [(8, 100), (8, 300), (8, 4104)]


def test_dflash2_geometry_needs_its_arch(tmp_path):
    # The same geometry under a non-speculative arch is refused, not mislabeled.
    write_params(tmp_path, arch={**DFLASH2_ARCH, "type": "glm52_vllm_nvfp4_dsa_moe"})
    result = floors.compute_floors(tmp_path, {"main": totals(depth=7, decode=((4104, 8),))})
    assert "requires a speculative architecture" in result["main"]["error"]


def test_default_draft_depths_match_the_simulator_defaults(debug_sim_bin):
    """params.json omits a defaulted ``draft_tokens``; floors must resolve it to
    the depth the simulator ran, so the hand copy tracks ``list-params``."""
    listing = subprocess.run(
        [debug_sim_bin, "list-params"], capture_output=True, text=True, check=True
    )
    archs = json.loads(listing.stdout)["providers"]["arch"]["iter_wise"]
    depths = {
        arch_type: param
        for arch_type, arch in archs.items()
        for param in arch["params"]
        if param["name"] == "draft_tokens"
    }
    defaults = {arch: param["default"] for arch, param in depths.items() if "default" in param}
    assert defaults == floors._DEFAULT_DRAFT_TOKENS
    # An arch without a default must refuse a config that leaves the depth out.
    assert set(defaults) <= floors._SPECULATIVE_ARCHS
    assert all(depths[arch]["required"] for arch in floors._SPECULATIVE_ARCHS - set(defaults))


def test_locked_floors_do_not_depend_on_the_process_count(tmp_path, monkeypatch):
    write_params(tmp_path)
    shapes = [totals(decode=((106 + row, 6), (2053 + 3 * row, 6))) for row in range(11)]
    composition = {
        "occurrences": [row % 3 + 1 for row in range(11)],
        "totals": {name: [shape[name] for shape in shapes] for name in shapes[0]},
    }
    monkeypatch.setattr(floors, "_LABEL_CHUNK_ROWS", 2)
    results = []
    for processes in ("1", "3"):
        monkeypatch.setenv("MODEL_WORK_PROCESSES", processes)
        results.append(floors.compute_locked_compositions(tmp_path, {"main/0": composition}))
    assert "error" not in results[0]["main/0"]
    assert json.dumps(results[0]) == json.dumps(results[1])
