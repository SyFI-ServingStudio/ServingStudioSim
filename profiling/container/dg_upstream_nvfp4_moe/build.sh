#!/bin/bash
# Build the deepgemm_sm100_upstream_nvfp4_gs profiler image on the host, no GPU, in two stages:
#   1. the NVFP4 port image: upstream DeepGEMM 09e7d8e + m4_port.py (wide L2 readiness masks, extra
#      source slots) + nvfp4_port.py (NVFP4 W4A4 Mega MoE inference with a fused MXFP8 shared expert),
#      replacing DeepInfer's deep_gemm in the deepinfer profiler image (Dockerfile);
#   2. on top of it, version m_gate_sft's two JIT headers and its BLOCK_M rule (gs/Dockerfile).
#   DEEPGEMM_UPSTREAM=<DeepGEMM checkout at 09e7d8e with submodules>  build.sh
# The tags are the ones profiling/container/derived_images.json names.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
PORT_TAG=localhost/vibesim-profiler-deepinfer:2c7a71d2b5a109a7-dgup09e7d8e-nvfp4-shared
TAG=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['deepinfer_dg_upstream_nvfp4_gs_moe_env']['image'])" "$HERE/../derived_images.json")
test "$(git -C "$DEEPGEMM_UPSTREAM" rev-parse HEAD)" = 09e7d8e7edfb12b84042526bff814844b2c1dbbf
STAGE=$(mktemp -d "${TMPDIR:-/tmp}/dg_nvfp4_ctx.XXXX")
(cd "$DEEPGEMM_UPSTREAM" && tar --exclude=.git --exclude=./build --exclude='*.so' -cf - .) | (mkdir "$STAGE/DeepGEMM" && cd "$STAGE/DeepGEMM" && tar -xf -)
python3 "$HERE/m4_port.py" "$STAGE/DeepGEMM"
python3 "$HERE/nvfp4_port.py" "$STAGE/DeepGEMM"
cp "$HERE/Dockerfile" "$STAGE/"
podman build -t "$PORT_TAG" "$STAGE"
rm -rf "$STAGE"
podman build -t "$TAG" "$HERE/gs"
