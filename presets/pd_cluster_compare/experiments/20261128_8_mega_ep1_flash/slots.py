# Per-kernel-location GPU time per 1M prefill tokens on the P pool, from cost_log (stride-sampled rows), window [LO,HI) min.
# PP: sum over stage workers of iteration time / stage tokens. DP (lockstep): iteration time x ranks / sum of rank tokens.
import sys, json, glob, collections, pyarrow.parquet as pq
R, LO, HI = sys.argv[1], float(sys.argv[2]) * 6e4, float(sys.argv[3]) * 6e4
tot = collections.Counter(); iters = 0; T = 0.0
for f in sorted(glob.glob(R + '/raw/cost_log/worker_prefill_*.parquet')):
    w = f.split('/')[-1].replace('.parquet', '.json')
    slots = json.load(open(R + '/raw/cost_manifest/' + w))['sections'][0]['slots']
    names = [s['name'] for s in slots]
    t = pq.read_table(f, columns=['wall_start_ms', 'total_time_ms', 'groups', 'slot_time_ms']).to_pylist()
    tok = 0; acc = collections.Counter(); tt = 0.0
    for r in t:
        if not (LO <= r['wall_start_ms'] < HI): continue
        g = r['groups']; n = sum(x['prefill_tokens'] for x in g)
        if n == 0: continue
        ranks = len(g); tok += n; tt += r['total_time_ms'] * ranks
        for nm, st in zip(names, r['slot_time_ms']): acc[nm] += st * ranks
    for k, v in acc.items(): tot[k] += v / tok * 1e6 / 1e3  # GPU-s per 1M tokens
    T += tt / tok * 1e6 / 1e3; iters += 1
print(f'{R}: total {T:.2f} GPU-s/1M (sum of slots {sum(tot.values()):.2f}); workers {iters}')
for k, v in sorted(tot.items(), key=lambda x: -x[1])[:22]: print(f'  {v:6.2f}  {k}')
