# DeepInfer's TileLang norm with the MegaMoE routed NVFP4 copy (norm(..., nvfp4_out=(q4, sf4, ts)))
# and __launch_bounds__(128, 4) at <= 56 elements per thread: the rms_norm_mxfp8 residual forms.
# The patches are diffs against the base image's files; derived_images.json pins the results' sha256.
FROM localhost/vibesim-profiler-deepinfer:2c7a71d2b5a109a7
COPY norm.patch cuda_norm.patch /tmp/
RUN cd /opt/deepinfer/deepinfer/model_executor/layers/tilelang_ops && \
    patch --forward norm.py < /tmp/norm.patch && \
    patch --forward cuda/norm.py < /tmp/cuda_norm.patch && \
    rm /tmp/norm.patch /tmp/cuda_norm.patch
