FROM localhost/vibesim-profiler-deepinfer:2c7a71d2b5a109a7
COPY wide-readiness.patch /tmp/wide-readiness.patch
RUN cd /opt/deepinfer/vendor/DeepGEMM && git apply --check /tmp/wide-readiness.patch && git apply /tmp/wide-readiness.patch && \
    cd /opt/deepinfer-venv/lib/python3.12/site-packages && patch -p1 < /tmp/wide-readiness.patch && rm /tmp/wide-readiness.patch
