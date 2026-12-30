# Stage 1 of build.sh. Upstream DeepGEMM 09e7d8e + M4 port (wide readiness masks, extra source slots) + NVFP4 W4A4
# Mega MoE inference (nvfp4_port.py), replacing DeepInfer's deep_gemm in the deepinfer profiler image.
FROM localhost/vibesim-profiler-deepinfer:2c7a71d2b5a109a7
COPY DeepGEMM /opt/dg-upstream/DeepGEMM
RUN cd /opt/dg-upstream/DeepGEMM && DG_FORCE_BUILD=1 python setup.py bdist_wheel --dist-dir /opt/dg-upstream/wheels \
    && pip install --no-cache-dir --no-deps --force-reinstall /opt/dg-upstream/wheels/deep_gemm-*.whl \
    && rm -rf /opt/dg-upstream/DeepGEMM/build
ENV DG_JIT_CACHE_DIR=/cache/dg-jit-upstream-09e7d8e-m4-nvfp4
