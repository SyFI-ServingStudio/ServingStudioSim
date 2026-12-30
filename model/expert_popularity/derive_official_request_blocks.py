"""Derive the request-block populations the official MiniMax-M4 archs price their MoE with.

usage: uv run python model/expert_popularity/derive_official_request_blocks.py
       (writes minimax_m4_official_{dcp8,tp7_batch}.request_blocks.json beside it)

The other MiniMax-M4 layouts route with `routing: popularity` over
minimax_m4_borrowed_dsv41flash_dspark_k5.popularity.json: every token draws its top-k experts
independently, with per-token inclusion probability pi_e = top_k * p_e per MoE layer. The
official archs (`minimax_m4_official_dcp8` / `minimax_m4_official_tp7_batch`,
`request_block_popularity_file`) price their MoE by the distinct experts one verify block
touches, read from a per-layer histogram [blocks that touched an expert, experts with that count]
over `request_blocks` blocks. A block of R = block_size + 1 independent rows includes expert e
with q_e = 1 - (1 - pi_e)^R, so the histogram carries round(N q_e) for each expert: its
expected union of one block is sum_e q_e (to 1/N). Dense layers select the same top-k in every
block.

TP7-batch also needs the multi-request population (`single_request: false`), from which it takes
a batch of B blocks' union as sum_bins n (1 - (1 - blocks/N)^B): requests route independently,
so that population is the same histogram. Its router bias is 0.0; DCP8's is unset.
"""

import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
TREE = HERE.parents[1]
POP = HERE / "minimax_m4_borrowed_dsv41flash_dspark_k5.popularity.json"
OUTS = {
    "dcp8": HERE / "minimax_m4_official_dcp8.request_blocks.json",
    "tp7_batch": HERE / "minimax_m4_official_tp7_batch.request_blocks.json",
}
BIAS = {"dcp8": None, "tp7_batch": 0.0}
N = 1_000_000


def main() -> None:
    m4 = json.loads((TREE / "model/config/minimax_m4.json").read_text())
    draft = json.loads((TREE / "model/config/minimax_m4_dspark.json").read_text())
    pop = json.loads(POP.read_text())
    layers, dense = m4["num_hidden_layers"], m4["first_k_dense_replace"]
    experts, top_k = m4["n_routed_experts"], m4["num_experts_per_tok"]
    rows = draft["block_size"] + 1
    assert pop["num_moe_layers"] == layers - dense and pop["num_logical_experts"] == experts
    assert pop["experts_per_token"] == top_k
    hist = [[[N, top_k]] for _ in range(dense)]
    expected = []
    for counts in pop["counts_by_layer"]:
        total = sum(counts)
        q = [1 - (1 - min(1.0, top_k * c / total)) ** rows for c in counts]
        blocks = Counter(round(N * x) for x in q)
        blocks.pop(0, None)
        hist.append(sorted([b, n] for b, n in blocks.items()))
        expected.append(sum(q))
    for stack, out in OUTS.items():
        singles = (True,) if stack == "dcp8" else (True, False)
        doc = {
            "schema_version": 1,
            "source": {
                "popularity_file": str(POP.relative_to(TREE)),
                "script": str(Path(__file__).relative_to(TREE)),
                "model": "independent rows, pi_e = top_k * p_e, q_e = 1 - (1 - pi_e)^rows",
            },
            "geometry": {
                "layers": layers,
                "dense_layers": dense,
                "experts": experts,
                "top_k": top_k,
                "verify_rows": rows,
            },
            "populations": [
                {
                    "stack": stack,
                    "bias_scale": BIAS[stack],
                    "single_request": single,
                    "request_blocks": N,
                    "layers": hist,
                }
                for single in singles
            ],
        }
        out.write_text(json.dumps(doc, separators=(",", ":")) + "\n")
    uniform = experts * (1 - (1 - top_k / experts) ** rows)
    print(
        *OUTS.values(),
        f"distinct experts per block: min {min(expected):.2f} "
        f"mean {sum(expected) / len(expected):.2f} max {max(expected):.2f} (uniform {uniform:.2f})",
    )


if __name__ == "__main__":
    main()
