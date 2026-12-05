"""Record the profile/config identities actually used for single-device decode."""

import hashlib
import json
import sqlite3

from pathlib import Path

from predict import HERE, RUNTIME
from m4_pricing import profile_db
from select_points import read, write


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def build():
    kinds = {r["kind"] for r in read(HERE / "decode_kernels.csv")}
    db = Path(profile_db(RUNTIME))
    files = {f"profile_db/{k}.db": db / (k + ".db") for k in kinds}
    for name in ["minimax_m4", "minimax_m4_dspark"]:
        files["model/" + name + ".json"] = RUNTIME / "model/config" / (name + ".json")
    for name in ["observer.patch"]:
        files[name] = HERE / name
    write(HERE / "decode_sources.csv", [dict(input=k, sha256=digest(f)) for k, f in sorted(files.items())])
    with sqlite3.connect(f"file:{db / 'mega_moe.db'}?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        rows = list(
            db.execute("""SELECT * FROM mega_moe WHERE ep_size=1 AND gpu_name='NVIDIA B200'
             AND backend='deepgemm_sm100' AND num_experts=384 AND hidden_size=7168 AND intermediate_size=5120
             AND num_shared_experts=1 AND top_k=4 AND is_outlier=0 ORDER BY num_tokens""")
        )
    assert rows
    result = []
    for r in rows:
        work = json.loads(r["per_slot_rows"])
        assert sum(work) == 4 * r["num_tokens"] and len(work) == 384
        result.append(
            dict(
                **{
                    k: r[k]
                    for k in (
                        "num_tokens",
                        "time_ms",
                        "backend",
                        "activation_dtype",
                        "weight_dtype",
                        "profiler_run_at",
                        "tflops",
                        "memory_bandwidth_gbps",
                        "args_hash",
                    )
                },
                min_expert_rows=min(work),
                max_expert_rows=max(work),
                source_commit="8eaab6c6",
            )
        )
    write(HERE / "ep1_moe_measured.csv", result)


if __name__ == "__main__":
    build()
