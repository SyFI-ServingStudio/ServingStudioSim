# syntax=docker/dockerfile:1.7
#
# `msa2_env`: MiniMax's official MSA v2 inference kernels (github.com/MiniMax-AI/MSA,
# branch nv_dev, commit below): the msa2_official_* backends of
# sparse_shared_kv_mqa_attention and fused_block_indexer_decode. The vendor's
# environment (its tests/inference/msa_v2/attention/Dockerfile): CUDA 13.4 nvcc,
# Torch 2.10 cu130 and CuTe DSL >= 4.8.1, which the project stack (cu128) cannot
# take. Installed as frozen in requirements/msa2.txt. The checkout is imported from
# /opt/msa (its `inference`, `datas` and `tests` packages; the runners use the
# vendor's indexer oracle from `tests`). Kernels JIT-compile on first use into
# MSA_V2_AOT_CACHE under /cache. Built and tagged by `profiling/container/images.py`.

ARG CUDA_VERSION=13.4.3
FROM docker.io/nvidia/cuda:${CUDA_VERSION}-devel-ubuntu24.04

ARG CUDA_VERSION
ARG MSA_COMMIT=8d4b5a107654af86bffa3c6051bfc1a95548ce26

ENV DEBIAN_FRONTEND=noninteractive \
    UV_INSTALL_DIR=/usr/local/bin \
    UV_LINK_MODE=copy \
    UV_PYTHON_INSTALL_DIR=/opt/uv-python \
    UV_COMPILE_BYTECODE=1 \
    PYTHONPATH=/opt/vibesim:/opt/msa \
    CUDA_HOME=/usr/local/cuda \
    MSA_V2_AOT_CACHE=/cache/msa2-aot \
    CUDA_CACHE_PATH=/cache/cuda-cache \
    TORCH_EXTENSIONS_DIR=/cache/torch-extensions \
    TRITON_CACHE_DIR=/cache/triton \
    HOME=/cache/home \
    PATH=/opt/venv/bin:/usr/local/cuda/bin:${PATH}

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        curl \
        git \
        ninja-build \
    && rm -rf /var/lib/apt/lists/* \
    && curl -LsSf https://astral.sh/uv/install.sh | sh

COPY profiling/container/requirements/msa2.txt /opt/requirements.txt
RUN --mount=type=cache,target=/root/.cache/uv \
    uv venv --python 3.12 /opt/venv \
    && uv pip install --python /opt/venv/bin/python --no-deps --index-strategy unsafe-best-match -r /opt/requirements.txt \
    && uv pip check --python /opt/venv/bin/python

RUN git clone --branch nv_dev --single-branch https://github.com/MiniMax-AI/MSA.git /opt/msa \
    && git -C /opt/msa checkout --detach ${MSA_COMMIT} \
    && test "$(git -C /opt/msa rev-parse HEAD)" = "${MSA_COMMIT}" \
    && rm -rf /opt/msa/.git

WORKDIR /opt/vibesim
COPY profiling /opt/vibesim/profiling
COPY launcher /opt/vibesim/launcher
COPY gpu /opt/vibesim/gpu

# The envs images.py assigns this image (`selfcheck` loads their runners).
ARG VIBESIM_PROFILE_ENVS
RUN python -c "import torch, cutlass, inference.msa_v2.attention, inference.msa_v2.indexer; assert torch.version.cuda == '13.0'; print(torch.__version__, cutlass.__version__)" \
    && python -m profiling.container.selfcheck ${VIBESIM_PROFILE_ENVS}

# Last, so a new commit only rewrites the labels, not the dependency layers.
ARG VIBESIM_REVISION=unknown
ARG VIBESIM_IMAGE_INPUTS=unknown
# What this image is, for a process running inside it
# (`VIBESIM_PROFILE_RUNTIME=in-image`, profiling/exec/env.py).
RUN /opt/venv/bin/python -c "import json, os; json.dump({'inputs': '${VIBESIM_IMAGE_INPUTS}', 'envs': '${VIBESIM_PROFILE_ENVS}'.split(), 'python': '/opt/venv/bin/python', 'python_paths': [p for p in os.environ['PYTHONPATH'].split(':') if p and p != '/opt/vibesim']}, open('/etc/vibesim-profiler-image.json', 'w'))"
LABEL org.opencontainers.image.title="VibeSim MiniMax MSA v2 kernel profiler" \
      org.opencontainers.image.revision="${VIBESIM_REVISION}" \
      ai.vibesim.image.inputs="${VIBESIM_IMAGE_INPUTS}" \
      ai.vibesim.cuda.version="${CUDA_VERSION}" \
      ai.vibesim.msa.commit="${MSA_COMMIT}" \
      ai.vibesim.profile-envs="${VIBESIM_PROFILE_ENVS}" \
      ai.vibesim.python="/opt/venv/bin/python"

ENTRYPOINT ["/opt/venv/bin/python", "-m", "profiling.exec.local_worker"]
