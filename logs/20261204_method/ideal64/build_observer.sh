#!/bin/bash
set -eu
D=$(cd "$(dirname "$0")" && pwd)
S=$(realpath "$D/../../..")  # this tree: the scale rerun's D-side source
R=$D/work/observer
mkdir -p "$R"
rsync -a --exclude=.git --exclude=.venv --exclude=target --exclude=logs --exclude=trace --exclude=tmp --exclude=artifact "$S/" "$R/"
cp -a --reflink=auto "$S/target/." "$R/target/"
cd "$R"
patch -p1 < "$D/../ideal/observer.patch"
cp "$D/observe_input.rs" simulator/src/worker/observe_input.rs
python3 - "$R" <<'PY'
from pathlib import Path
p=Path("Cargo.toml")
p.write_text(p.read_text().replace("[dependencies]","[dependencies]\nzstd = \"0.13\""))
p=Path("simulator/src/worker/cost_buffers.rs")
s=p.read_text().replace("pub struct CostBuffers {",'include!("observe_input.rs");\npub struct CostBuffers {\n    input_stream: Option<InputStream>,').replace('usage_ms: Vec::new(),','input_stream: std::env::var_os("M4_INPUTS").map(|_| InputStream::new()),\n            usage_ms: Vec::new(),')
marker='        for g in &arch_input.groups {\n            self.record_geometry'
for spec in (False,True):
    fn='pub fn run_speculative_iter<' if spec else 'pub fn run_iter<'
    off=s.index(marker,s.index(fn))
    entries='g.decode_requests.iter().map(|r| (r.kv_len,r.query_len,false))' if spec else 'g.decode_kv_lens.iter().map(|&k| (k,1,false))'
    s=s[:off]+'''        if let Some(writer) = &mut self.input_stream {
            writer.step(now,elapsed,arch_input.groups.iter().flat_map(|g| g.prefill_chunk_pairs.iter()
                .map(|&(p,q)| (p+q,q,true)).chain('''+entries+''')));
        }
'''+s[off:]
p.write_text(s)
PY
export VIRTUAL_ENV="$S/.venv" PYO3_PYTHON="$S/.venv/bin/python"
uv run --active --no-sync cargo build --release --bin simulator -j 8
