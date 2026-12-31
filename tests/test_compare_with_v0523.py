"""doc/pr/dsv41-flash-sglang/compare_with_v0523.py: what it derives from the captures."""

import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / "doc/pr/dsv41-flash-sglang/compare_with_v0523.py"


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("compare_with_v0523", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    yield module
    del sys.modules[spec.name]


def node(depth, kind, ms, slot=None):
    return {"depth": depth, "kind": kind, "total_ms": ms, "slot": slot}


def test_a_max_counts_its_longest_child_and_streams_count_both(script):
    nodes = [
        node(0, "sum", 9),
        node(1, "max", 5),
        node(2, "leaf", 3, 0),
        node(2, "sum", 5),
        node(3, "leaf", 5, 1),
        node(1, "parallel", 4),
        node(2, "leaf", 4, 2),
        node(2, "leaf", 2, 3),
        node(1, "leaf", 1, 1),
    ]
    assert script.leaf_times(nodes) == {1: 6, 2: 4, 3: 2}


def test_a_chunk_is_last_when_no_later_step_continues_it(script):
    def step(iteration, pairs):
        metrics = {"prefill_chunk_pairs": pairs, "decode_requests": 0, "decode_kv_lens": []}
        return {"iteration": iteration, "metrics": metrics}

    steps = [step(1, [[0, 512], [0, 512]]), step(2, [[512, 100], [0, 600]]), step(3, [[600, 8]])]
    done = script.complete({"iteration_details": steps}, 6)["iteration_details"]
    assert [item["metrics"]["prefill_chunk_is_last"] for item in done] == [
        [False, True],
        [True, False],
        [True],
    ]


def test_acceptance_comes_from_how_far_contexts_move(script):
    def step(*contexts, prefill=0):
        return {"decode_kv_lens": list(contexts), "prefill_tokens": prefill}

    steps = [
        step(10, 20),
        step(11, 23),
        step(14, 24),
        step(15, prefill=5),  # a prefill
        step(16, 40),
        step(30, 41),  # another request in the first place
    ]
    lengths = script.accepted_lengths(steps, 2)
    assert lengths == [1, 3, 3, 1]
    assert script.acceptance(lengths, 2) == [0.5, 1.0]


def test_kernels_and_ops_meet_in_one_family(script):
    for kernel, kind, backend in (
        ("_w8a8_block_fp8_matmul", "single_gemm", "sglang_triton_block32_fp8"),
        ("void cutlass::Kernel2<gemm_bf16>", "single_gemm", "sglang_tiny_or_linear"),
        ("_mhc_post_split_h_kernel", "mhc_post_combine_rms_norm", "sglang_auto"),
        ("void at::native::mbtopk::gatherTopK<float>", "dense_indexer_select_decode", "x"),
        ("void at::native::vectorized_elementwise_kernel<4>", "elementwise", "torch_sglang"),
    ):
        assert script.family_of_kernel(kernel) == script.family_of_slot(kind, backend)
    with pytest.raises(SystemExit, match="no family"):
        script.family_of_slot("some_new_kind", "x")


@pytest.mark.parametrize("share, apart", [(100, False), (0, True)])
def test_the_engram_lookup_is_comparable_when_the_capture_used_huge_pages(
    script, tmp_path, share, apart
):
    log = tmp_path / "profile_nsys/sglang/case_server.log"
    log.parent.mkdir(parents=True)
    log.write_text(
        f"engram host table layer 1: layout=shared, 9 MiB resident, 9 MiB in huge pages ({share}%)"
    )
    assert (script.ENGRAM in script.not_comparable(tmp_path)) == apart


def test_our_side_takes_the_context_length_of_the_capture(script, tmp_path):
    (tmp_path / "profile_nsys.yaml").write_text(
        "server: {extra_args: [--max-running-requests, '16', --context-length, '16384']}"
    )
    length = script.context_length(tmp_path, "profile_nsys")
    (group,) = script.our_deployment(fabric="pcie", max_model_len=length)["pools"]["main"]["groups"]
    assert (group["arch"]["max_model_len"], group["arch"]["fabric"]) == (16384, "pcie")


def test_a_family_with_missing_rows_is_named_and_left_out_of_the_sums(script):
    def step(kind, missing):
        times = dict.fromkeys((family.name for family in script.FAMILIES), 1.0)
        return script.Step(1, kind, 9, times, 5.0, {}, times, 5.0, missing)

    steps = [step("decode, 16 requests", {"index select": 72}), step("prefill, 2048 tokens", {})]
    rows = {
        (row["step"].split(",")[0], row["kernels"]): row for row in script.kernel_table(steps, {})
    }
    select = rows["decode", "index select"]
    assert (select["ours_ms"], select["incomparable"]) == (None, "72 rows missing, not compared")
    assert rows["decode", "GPU busy, every row"]["ours_ms"] is None
    families = len(script.FAMILIES)
    assert rows["decode", "all comparable rows"]["ours_ms"] == families - 1
    assert rows["prefill", "all comparable rows"]["ours_ms"] == families
    assert rows["prefill", "GPU busy, every row"]["ours_ms"] == 5.0
