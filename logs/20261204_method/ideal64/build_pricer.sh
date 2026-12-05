#!/bin/bash
# Build the EP1 replay pricer: the frozen step-1 PP runtime's simulator, unchanged
# except for the replay harness (price_stream.rs: feeds each recorded EP64 step to
# the ordinary single-GPU cost tree). Pricing is the stock profile DB + cache path;
# no kernel time is supplied from outside the DB.
set -eu
D=$(cd "$(dirname "$0")" && pwd)
S=$(realpath "$D/../step1/runtime_pp")
R=$D/work/pricer
mkdir -p "$R"
rsync -a --delete --exclude=.git --exclude=/target --exclude=/.venv --exclude=/logs --exclude=/trace --exclude=/profiling/profile_db "$S/" "$R/"
cd "$R"
cp "$D/price_stream.rs" simulator/src/price_stream.rs
python3 - <<'PY'
from pathlib import Path
p=Path('Cargo.toml')
p.write_text(p.read_text().replace('[dependencies]','[dependencies]\nzstd = "0.13"',1))
p=Path('simulator/src/timing_predict.rs');s=p.read_text()
i=s.index('            let cases: Vec<SpeculativePredictCase>')
p.write_text(s[:i]+'''            if let Some(path)=std::env::var_os("IDEAL_STREAM") {
                let count=if let Some(out)=cost_log_dir {price_stream(&*model,draft_tokens,Path::new(&path),out)?}else{0};
                return Ok((count,model.gpus_per_replica()))
            }
'''+s[i:]+'\ninclude!("price_stream.rs");\n')
PY
export VIRTUAL_ENV="$S/.venv"
export PYO3_PYTHON="$VIRTUAL_ENV/bin/python"
uv run --active --no-sync cargo build --release --bin simulator -j 16
