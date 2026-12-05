"""Wide-EP (16/32/64) MegaMoE proxy work on an eight-rank B200 rig, with the busiest-rank histogram
drawn from the BORROWED DeepSeek-V4.1-Flash marginal instead of uniform routing.

Same rig as wt-m4-scale/logs/20261204_scale/busiest_work.py: global routed experts E' = 384*8/D, so
each proxy rank holds the true 384/D local experts; the busiest rank's per-expert rows are kept
exactly and the other seven ranks are stratified fills of the remaining true ranks.

What changes versus the uniform version:
  * Routing per M4 MoE layer j is drawn from the borrowed marginal of that layer (top-4, inclusion
    probability 4*p_e, shuffled systematic sampling: exact inclusion marginals, distinct experts), at
    the TRUE width D over D*t source tokens, experts placed contiguously (rank-major, 384/D per rank).
  * The 64 layers are folded the way the simulator folds a popularity source
    (simulator/src/timing/routing.rs fold_layerwise_expert_counts): per layer sort experts within each
    rank, sort ranks by (active experts, rows, shape) descending, average equal canonical slots across
    layers, Hamilton-round. The busiest rank is the folded rank with the most rows.
  * A hot expert can receive more than 8t rows at true width D, which an eight-source rig cannot send
    (one row per source token). Then the rig runs t_rig = ceil(max_expert_rows/8) tokens per rank: the
    busiest rank stays exact, the other seven ranks absorb the extra 32*(t_rig-t) rows, and the row is
    flagged ESTIMATED_TOKEN_INFLATED (rig_tokens recorded). Curves are read back at t.
Usage: python3 busiest_work_borrowed.py <popularity.json> <base_work.json> <out_work.json> <out_shapes.csv>
"""
import csv, json, math, sys
import numpy as np

pop_path, base_path, out_path, shapes_path = sys.argv[1:5]
prof = json.load(open(pop_path))
layers = np.asarray(prof["counts_by_layer"], dtype=np.float64)  # (64, 384)
K = prof["experts_per_token"]
E = layers.shape[1]
incl = K * layers / layers.sum(1, keepdims=True)  # inclusion probabilities, sum K per layer
assert incl.max() <= 1.0 + 1e-12


def apport(heights, total):
    heights = np.asarray(heights, dtype=float)
    if not heights.sum():
        heights = np.ones(len(heights))
    exact = heights * (total / heights.sum())
    n = np.floor(exact).astype(int)
    n[np.argsort(-(exact - n), kind="stable")[: total - n.sum()]] += 1
    return n


def draw_layer(rng, pi, n_tokens):
    """Shuffled systematic top-K: per token u~U[0,1), experts at u, u+1, ..., u+K-1 on a shuffled line."""
    order = rng.permutation(E)
    cum = np.cumsum(pi[order])
    cum[-1] = K  # guard rounding
    u = rng.random(n_tokens)
    counts = np.zeros(E, dtype=np.int64)
    for j in range(K):
        idx = np.searchsorted(cum, u + j, side="right")
        counts += np.bincount(order[np.minimum(idx, E - 1)], minlength=E)
    return counts


def canonical(counts, local):
    ranks = [np.sort(r)[::-1] for r in counts.reshape(-1, local)]
    ranks.sort(key=lambda r: ((r > 0).sum(), r.sum(), tuple(r)), reverse=True)
    return np.concatenate(ranks)


def fold(layer_counts, local):
    sums = np.sum([canonical(c, local) for c in layer_counts], axis=0)
    L = len(layer_counts)
    folded = sums // L
    target = int(layer_counts[0].sum())
    rem = sums % L
    order = sorted(range(len(sums)), key=lambda e: (-rem[e], e))
    folded[order[: target - int(folded.sum())]] += 1
    return folded


src = json.load(open(base_path))
unit = src["units"][0]
base = {k: v for k, v in unit["specs"][0].items()}
work, stats = [], []
for ep in (8, 16, 32, 64):
    local = E // ep
    for t in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192):
        rng = np.random.default_rng([97, ep, t])
        per_layer = [draw_layer(rng, incl[j], ep * t) for j in range(len(incl))]
        h = fold(per_layer, local).reshape(ep, local)
        rank = int(np.argmax(h.sum(1)))
        busy = h[rank]
        others = np.delete(h, rank, axis=0)
        t_rig = max(t, math.ceil(busy.max() / 8))
        if ep == 8 and t_rig == t:
            reduced = others
        else:
            if ep == 8:
                selected = others
            else:
                ids = np.argsort(others.sum(1), kind="stable")[[int((j + .5) * len(others) / 7) for j in range(7)]]
                selected = others[ids]
            rows = apport(selected.sum(1), 32 * t_rig - int(busy.sum()))
            for i in np.flatnonzero(rows > busy.sum()):
                while rows[i] > busy.sum():
                    j = rows.argmin(); rows[i] -= 1; rows[j] += 1
            reduced = np.array([apport(v, nr) for v, nr in zip(selected, rows)])
            # no expert may exceed one row per source token
            for r in range(len(reduced)):
                over = reduced[r] > 8 * t_rig
                while over.any():
                    excess = int((reduced[r][over] - 8 * t_rig).sum()); reduced[r][over] = 8 * t_rig
                    room = np.flatnonzero(reduced[r] < 8 * t_rig)
                    reduced[r][room] += apport(np.ones(len(room)), excess)
                    over = reduced[r] > 8 * t_rig
        hist = np.vstack([busy, reduced])
        assert hist.sum() == 32 * t_rig and hist.sum(1).max() == busy.sum() and hist.max() <= 8 * t_rig
        work.append(dict(base, num_experts=8 * local, num_tokens=int(t_rig), per_slot_rows=hist.ravel().tolist()))
        mean_rank = 4 * t
        stats.append(dict(ep=ep, tokens=t, rig_tokens=int(t_rig), proxy_experts=8 * local,
                          true_busiest_rows=int(busy.sum()), mean_rank_rows=mean_rank,
                          busiest_over_mean=busy.sum() / mean_rank, busiest_max_expert_rows=int(busy.max()),
                          busiest_active_experts=int((busy > 0).sum()),
                          busiest_ranked_slot_rows=json.dumps(busy.tolist()),
                          status=("EP8_CONTROL" if ep == 8 else "ESTIMATED") + ("_TOKEN_INFLATED" if t_rig > t else "")))
unit["specs"] = work
json.dump(src, open(out_path, "w"))
with open(shapes_path, "w") as f:
    w = csv.DictWriter(f, fieldnames=stats[0]); w.writeheader(); w.writerows(stats)
for s in stats:
    print(s["ep"], s["tokens"], s["rig_tokens"], round(s["busiest_over_mean"], 2), s["busiest_max_expert_rows"], s["status"])
