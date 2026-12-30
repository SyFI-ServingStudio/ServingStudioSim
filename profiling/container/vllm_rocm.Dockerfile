# syntax=docker/dockerfile:1.7
#
# `vllm_rocm_env`: vLLM's kernels on AMD GPUs. The official ROCm image of the release that
# reference_engines/vllm/BASE.yaml pins for CUDA; its Python files are those of BASE.yaml's
# upstream commit. The patches only instrument captures, which this image does not run, so
# it goes without them. Built and tagged by `profiling/container/images.py`.

# docker.io/vllm/vllm-openai-rocm:v0.36.0
FROM docker.io/vllm/vllm-openai-rocm@sha256:dd3466f9a2bb631aba3072e8c62fe5c291190cb845aadb85f9d96965834a6dbf

ENV PYTHONPATH=/opt/vibesim \
    TORCH_EXTENSIONS_DIR=/cache/torch-extensions \
    TRITON_CACHE_DIR=/cache/triton \
    HOME=/cache/home

WORKDIR /opt/vibesim
COPY profiling /opt/vibesim/profiling
COPY launcher /opt/vibesim/launcher
COPY gpu /opt/vibesim/gpu
COPY reference_engines /opt/vibesim/reference_engines

# The envs images.py assigns this image (`selfcheck` loads their runners).
ARG VIBESIM_PROFILE_ENVS
RUN python3 -c "import torch; assert torch.version.hip.startswith('7.16.'), torch.version.hip" \
    && python3 -m profiling.container.selfcheck ${VIBESIM_PROFILE_ENVS}

# Last, so a new commit only rewrites the labels, not the dependency layers.
ARG VIBESIM_REVISION=unknown
ARG VIBESIM_IMAGE_INPUTS=unknown
# What this image is, for a process running inside it
# (`VIBESIM_PROFILE_RUNTIME=in-image`, profiling/exec/env.py).
RUN python3 -c "import json; json.dump({'image': 'vllm-rocm', 'inputs': '${VIBESIM_IMAGE_INPUTS}', 'envs': '${VIBESIM_PROFILE_ENVS}'.split(), 'python': '/usr/bin/python3', 'python_paths': []}, open('/etc/vibesim-profiler-image.json', 'w'))"
LABEL org.opencontainers.image.title="ServingStudio vLLM ROCm kernel profiler" \
      org.opencontainers.image.revision="${VIBESIM_REVISION}" \
      ai.vibesim.image.inputs="${VIBESIM_IMAGE_INPUTS}" \
      ai.vibesim.profile-envs="${VIBESIM_PROFILE_ENVS}" \
      ai.vibesim.python="/usr/bin/python3"

ENTRYPOINT []
CMD []
