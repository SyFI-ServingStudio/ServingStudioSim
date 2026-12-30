#!/bin/bash
# Build the derived image deepinfer_norm_nvfp4_env (base deepinfer image + patched TileLang norm), host, no GPU.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
TAG=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["deepinfer_norm_nvfp4_env"]["image"])' \
    "$HERE/../derived_images.json")
podman build -t "$TAG" -f "$HERE/Dockerfile" "$HERE"
