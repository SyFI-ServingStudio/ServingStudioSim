import json
from select_points import read
from predict import HERE, STEP2


def key(r):
    return tuple(r[k] for k in ("stage", "trace", "cohort", "k", "point", "layout"))


def num(x):
    return float(x) if x not in ("", None) else None


def build():
    data = {}
    for r in read(HERE / "bars.csv"):
        obj = {
            k: (num(v) if k in ("target", "speed", "weight_hi", "ideal_weight_hi", "real", "ideal") else v)
            for k, v in r.items()
        }
        obj.update(cells={}, tf={"real": {}, "ideal": {}}, ranked=r.get("top_blocks", "").split(" | "))
        data[key(r)] = obj
    for r in read(HERE / "blocks.csv"):
        data[key(r)]["cells"][r["block"]] = dict(
            real=num(r["real"]),
            ideal=num(r["ideal"]),
            estimated=num(r["ideal_estimated"]),
            outside=num(r["ideal_outside"]),
            ideal_slower=int(r["ideal_slower"]),
            endpoint_inversion=r["endpoint_inversion"],
        )
    for r in read(HERE / "tflops.csv"):
        data[key(r)]["tf"][r["side"]][r["block"]] = [
            num(r["tflops_gpu_contribution"]),
            num(r["block_local_tflops_gpu"]),
        ]
    library = (STEP2 / "chart.umd.js").read_text().split("//# sourceMappingURL=")[0]
    license = (STEP2 / "Chart.js-LICENSE.md").read_text()
    tpl = (HERE / "chart.template.html").read_text()
    (HERE / "charts.html").write_text(
        tpl.replace("__CHARTJS__", f"/*\n{license}\n*/\n" + library).replace(
            "__DATA__", json.dumps(list(data.values()), ensure_ascii=False, separators=(",", ":"))
        )
    )


if __name__ == "__main__":
    build()
