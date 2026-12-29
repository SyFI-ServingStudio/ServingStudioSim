# FlashInfer 0.7.6.post1 with sm_103 added to the GPUs MixedComm's input check accepts (one Python line).
# Its kernels are unchanged and compile for sm_103a; FlashInfer does not list that GPU, so there the
# runner's comparison with Torch is what shows the output is right.
FROM localhost/vibesim-profiler-vllm:06bfcd935548ec9e
COPY mixed_comm.patch /tmp/
RUN cd /usr/local/lib/python3.14/dist-packages/flashinfer/comm && patch --forward mixed_comm.py < /tmp/mixed_comm.patch && rm /tmp/mixed_comm.patch
