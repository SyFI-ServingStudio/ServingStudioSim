# syntax=docker/dockerfile:1.7
#
# `vllm_neuron_env`: vLLM Neuron's compiled forward on Trainium2. AWS's released image with
# vllm-neuron 0.29.0.1.2.0 and Neuron SDK 2.33, unpatched. Built and tagged by
# `profiling/container/images.py`.

# public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.29.0.1.2.0-neuronx-py314-sdk2.33.0-ubuntu26.04
FROM public.ecr.aws/neuron/pytorch-inference-vllm-neuronx@sha256:b9a9015b75a0fe6a2e46cce4c355f032979f507054ba33716e10b945d971e49b

ENV PYTHONPATH=/opt/vibesim

WORKDIR /opt/vibesim
COPY profiling /opt/vibesim/profiling
COPY launcher /opt/vibesim/launcher
COPY gpu /opt/vibesim/gpu
COPY reference_engines /opt/vibesim/reference_engines

# The envs images.py assigns this image (`selfcheck` loads their runners).
ARG VIBESIM_PROFILE_ENVS
RUN /opt/conda/bin/python -c "from importlib.metadata import version; assert version('vllm-neuron') == '0.29.0.1.2.0', version('vllm-neuron')" \
    && /opt/conda/bin/python -m profiling.container.selfcheck ${VIBESIM_PROFILE_ENVS}

# Last, so a new commit only rewrites the labels, not the dependency layers.
ARG VIBESIM_REVISION=unknown
ARG VIBESIM_IMAGE_INPUTS=unknown
# What this image is, for a process running inside it
# (`VIBESIM_PROFILE_RUNTIME=in-image`, profiling/exec/env.py).
RUN /opt/conda/bin/python -c "import json; json.dump({'image': 'vllm-neuron', 'inputs': '${VIBESIM_IMAGE_INPUTS}', 'envs': '${VIBESIM_PROFILE_ENVS}'.split(), 'python': '/opt/conda/bin/python', 'python_paths': []}, open('/etc/vibesim-profiler-image.json', 'w'))"
LABEL org.opencontainers.image.title="ServingStudio vLLM Neuron profiler" \
      org.opencontainers.image.revision="${VIBESIM_REVISION}" \
      ai.vibesim.image.inputs="${VIBESIM_IMAGE_INPUTS}" \
      ai.vibesim.profile-envs="${VIBESIM_PROFILE_ENVS}" \
      ai.vibesim.python="/opt/conda/bin/python"

ENTRYPOINT []
CMD []
