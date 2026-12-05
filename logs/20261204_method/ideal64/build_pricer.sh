#!/bin/bash
set -eu
D=$(cd "$(dirname "$0")" && pwd)
A=$D/../ideal
R=$D/work/pricer
mkdir -p "$R"
rsync -a --exclude=.git --exclude=target --exclude=.venv --exclude=logs --exclude=trace "$A/work/pricer/" "$R/"
cp -a --reflink=auto "$D/work/observer/target/." "$R/target/"
cd "$R"
cp "$D/price_stream.rs" simulator/src/price_stream.rs
cp "$D/supplement.rs" simulator/src/timing/cache/supplement.rs
python3 - <<'PY'
from pathlib import Path
p=Path('Cargo.toml')
p.write_text(p.read_text().replace('[dependencies]','[dependencies]\nzstd = "0.13"'))
p=Path('simulator/src/timing_predict.rs');s=p.read_text()
i=s.index('            let cases: Vec<SpeculativePredictCase>')
p.write_text(s[:i]+'''            if let Some(path)=std::env::var_os("IDEAL_STREAM") {
                let count=if let Some(out)=cost_log_dir {price_stream(&*model,draft_tokens,Path::new(&path),out)?}else{0};
                return Ok((count,model.gpus_per_replica()))
            }
'''+s[i:]+'\ninclude!("price_stream.rs");\n')
p=Path('simulator/src/timing/cache/backend.rs');s=p.read_text().replace('    axes: Vec<Vec<f64>>,','    axes: Vec<Vec<f64>>,\n    extra: Vec<ExtraTime>,\n    kind: String,').replace('                axes: sweep_grid','                extra: Vec::new(),kind:String::new(),\n                axes: sweep_grid')
i=s.index("        // Below the first measured M")
j=s.index("    }\n\n    /// Whether",i)
s=s[:i]+"        self.adjust(q,anchor,raw,peak,work)\n"+s[j:]
p.write_text(s+'\ninclude!("supplement.rs");\n')
p=Path('simulator/src/timing/kernels/engine.rs');s=p.read_text().replace('let (cache, warnings) = BackendCache::fit','let (mut cache, warnings) = BackendCache::fit').replace('            backend_caches.push(cache);','            cache.attach(S::KIND,backend,config.describe_config());\n            backend_caches.push(cache);')
s=s.replace('=> 9e15','=> 2.526e15').replace('=> 4.5e15','=> 2.526e15').replace('_ => 2.25e15','_ => 1.403e15')
p.write_text(s)
PY
ln -sfn "$R/model" "$D/work/model"
export VIRTUAL_ENV=$(realpath "$D/../step1/runtime_pp/.venv")
export PYO3_PYTHON="$VIRTUAL_ENV/bin/python"
uv run --active --no-sync cargo build --release --bin simulator -j 8
