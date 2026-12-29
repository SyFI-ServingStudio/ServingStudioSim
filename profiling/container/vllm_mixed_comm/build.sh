#!/bin/bash
# Build the derived image vllm_mixed_comm_env (base vLLM image + FlashInfer MixedComm accepting sm_103), host, no GPU.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
TAG=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["vllm_mixed_comm_env"]["image"])' \
    "$HERE/../derived_images.json")
podman build -t "$TAG" -f "$HERE/Dockerfile" "$HERE"
