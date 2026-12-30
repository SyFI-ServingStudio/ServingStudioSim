# Stage 2 of ../build.sh. deepgemm_sm100_upstream_nvfp4_gs: the NVFP4 port image (stage 1, `-nvfp4-shared`) with the two JIT headers of
# version m_gate_sft (minimax-m4 archive: experiments/m4_decode/nvfp4_moe/versions/, frozen 2026-12-07) and its own BLOCK_M rule.
#   sm100_nvfp4_mega_moe_inference.cuh: port_v1_shared + B300 dispatch SF pull by TMA (EP8, one pull token)
#   inference.cuh (scheduler): port_v2_sl2gate, early shared L2 claimed from the routed loop once its M block's
#   shared L1 output is complete
#   block_m_rule.py: the host launch takes BLOCK_M from get_block_m_for_nvfp4_mega_moe_inference (also in _C, for the
#   runner) instead of the FP8 heuristic. That is host code, so _C is rebuilt from the base image's own DeepGEMM tree
#   (/opt/dg-upstream/DeepGEMM, 09e7d8e + m4_port + nvfp4_port); the JIT headers are copied after the reinstall.
FROM localhost/vibesim-profiler-deepinfer:2c7a71d2b5a109a7-dgup09e7d8e-nvfp4-shared
COPY block_m_rule.py /opt/dg-upstream/block_m_rule.py
RUN cd /opt/dg-upstream/DeepGEMM && python /opt/dg-upstream/block_m_rule.py . \
    && DG_FORCE_BUILD=1 python setup.py bdist_wheel --dist-dir /opt/dg-upstream/wheels-gs \
    && pip install --no-cache-dir --no-deps --force-reinstall /opt/dg-upstream/wheels-gs/deep_gemm-*.whl \
    && rm -rf /opt/dg-upstream/DeepGEMM/build
COPY sm100_nvfp4_mega_moe_inference.cuh /opt/deepinfer-venv/lib/python3.12/site-packages/deep_gemm/include/deep_gemm/impls/sm100_nvfp4_mega_moe_inference.cuh
COPY inference.cuh /opt/deepinfer-venv/lib/python3.12/site-packages/deep_gemm/include/deep_gemm/scheduler/mega_moe/inference.cuh
ENV DG_JIT_CACHE_DIR=/cache/dg-jit-upstream-09e7d8e-m4-nvfp4-gs
