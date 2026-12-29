# syntax=docker/dockerfile:1.7
#
# `vllm_deepgemm_e1f418c2_env`: mhc_fused_post_pre_rms_norm/deepgemm_mega_nonshifted.
# SSEngine runs DeepGEMM's `mega_mhc` without the shifted collapse, a form that vLLM
# never dispatches and that later DeepGEMM revisions refuse. So the kernel is measured
# at the revision SSEngine pins, not at the one `vllm_env` vendors: DeepGEMM is built
# here from that commit and installed as the `deep_gemm` package, which
# vllm.utils.deep_gemm prefers over vLLM's vendored copy. vLLM itself (a release with
# Torch cu130 and CUDA 13.0's nvcc, which JIT-compiles the kernel, as in SSEngine's
# environment) only supplies the PyTorch reference the outputs are checked against.
# Built and tagged by `profiling/container/images.py`.

# docker.io/vllm/vllm-openai:v0.33.0
FROM docker.io/vllm/vllm-openai@sha256:d825baf9ce4b1b6bfc5ecc7b79880c7e6748c65a72d697ce3d47607aafa84c6e

ARG DEEPGEMM_REPO=https://github.com/vllm-project/DeepGEMM.git
ARG DEEPGEMM_COMMIT=e1f418c2a4f20818221f6b0e578b4c2f634d4c3f

RUN apt-get update \
    && apt-get install -y --no-install-recommends git cmake libdw-dev \
        libcusparse-dev-13-0 libcusolver-dev-13-0 \
    && rm -rf /var/lib/apt/lists/*

RUN git init -q /opt/deepgemm-src && cd /opt/deepgemm-src \
    && git fetch -q --depth 1 "${DEEPGEMM_REPO}" "${DEEPGEMM_COMMIT}" \
    && git checkout -q --detach FETCH_HEAD \
    && test "$(git rev-parse HEAD)" = "${DEEPGEMM_COMMIT}" \
    && git submodule update -q --init --recursive --depth 1 \
    && DG_FORCE_BUILD=1 python3 setup.py -q bdist_wheel --dist-dir /opt/deepgemm-wheel \
    && uv pip install --system --break-system-packages --no-deps /opt/deepgemm-wheel/*.whl \
    && rm -rf /opt/deepgemm-src /opt/deepgemm-wheel

ENV PYTHONPATH=/opt/vibesim \
    TORCH_EXTENSIONS_DIR=/cache/torch-extensions \
    TRITON_CACHE_DIR=/cache/triton \
    HOME=/cache/home

WORKDIR /opt/vibesim
COPY profiling /opt/vibesim/profiling
COPY launcher /opt/vibesim/launcher
COPY gpu /opt/vibesim/gpu

# The envs images.py assigns this image (`selfcheck` loads their runners).
ARG VIBESIM_PROFILE_ENVS
RUN python3 -c "import torch, deep_gemm; assert torch.version.cuda == '13.0', torch.version.cuda; assert 'third_party' not in deep_gemm.__file__ and callable(deep_gemm.mega_mhc)" \
    && python3 -m profiling.container.selfcheck ${VIBESIM_PROFILE_ENVS}

# Last, so a new commit only rewrites the labels, not the dependency layers.
ARG VIBESIM_REVISION=unknown
ARG VIBESIM_IMAGE_INPUTS=unknown
# What this image is, for a process running inside it
# (`VIBESIM_PROFILE_RUNTIME=in-image`, profiling/exec/env.py).
RUN python3 -c "import json; json.dump({'image': 'vllm-deepgemm', 'inputs': '${VIBESIM_IMAGE_INPUTS}', 'envs': '${VIBESIM_PROFILE_ENVS}'.split(), 'python': '/usr/bin/python3', 'python_paths': []}, open('/etc/vibesim-profiler-image.json', 'w'))"
LABEL org.opencontainers.image.title="ServingStudio DeepGEMM kernel profiler" \
      org.opencontainers.image.revision="${VIBESIM_REVISION}" \
      ai.vibesim.image.inputs="${VIBESIM_IMAGE_INPUTS}" \
      ai.vibesim.deepgemm.commit="${DEEPGEMM_COMMIT}" \
      ai.vibesim.profile-envs="${VIBESIM_PROFILE_ENVS}" \
      ai.vibesim.python="/usr/bin/python3"

ENTRYPOINT []
CMD []
