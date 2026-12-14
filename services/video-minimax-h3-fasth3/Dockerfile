# syntax=docker/dockerfile:1.7
FROM vllm/vllm-openai:v0.34.0@sha256:20fdb089454afbb324efa4110a2c025ff7b27cc1a086e07aa580b18df8ad1ce1
USER root
ENV UV_OVERRIDE=""
WORKDIR /opt/h3-fasth3
RUN apt-get update && apt-get install -y --no-install-recommends git tini ffmpeg && rm -rf /var/lib/apt/lists/*
ARG OMNI_REV=244b5fb75ecf2c75db1dc6ae05de8c4b7589a89c
RUN git init omni && cd omni && git fetch --depth 1 https://github.com/vllm-project/vllm-omni.git "$OMNI_REV" \
    && git checkout --detach FETCH_HEAD && test "$(git rev-parse HEAD)" = "$OMNI_REV" \
    && uv pip install --python "$(command -v python3)" --no-cache-dir \
        -r requirements/cuda-runtime.txt --override requirements/cuda-telemetry-overrides.txt \
        --index-strategy unsafe-first-match \
        --extra-index-url https://wheels.vllm.ai/4cc0dd4cb95e7cbe783e2532778520cfda95b914/cu132 \
        --extra-index-url https://download.pytorch.org/whl/cu132 \
        --reinstall-package torch --reinstall-package torchvision --reinstall-package torchaudio \
        nvidia-nccl-cu13==2.30.7 vllm==0.35.0 . \
    && flashinfer download-kernels \
    && cp recipes/FastVideo/fasth3-omni-quantized.yaml ../omni.yaml
COPY pyproject.toml ./
COPY src ./src
RUN python3 -m pip install --no-deps --no-cache-dir . && python3 -m compileall -q /opt/h3-fasth3/src

LABEL org.opencontainers.image.title="VerdantFlare MiniMax H3 FastH3 NVFP4 Ref2VA" \
      org.opencontainers.image.version="0.1.5" \
      org.opencontainers.image.licenses="Apache-2.0 AND MIT AND LicenseRef-MiniMax-H3-Community"

ENV PYTHONPATH=/opt/h3-fasth3/src \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    FASTH3_MODEL_ROOT=/models/MiniMax-H3 \
    HF_HUB_CACHE=/models/MiniMax-H3/omni/hub \
    FASTH3_TASK_ROOT=/data/projects/fasth3/tasks \
    FASTH3_MIN_FREE_VRAM_MIB=28672

EXPOSE 8000
ENTRYPOINT ["tini", "-g", "--", "python3", "-m", "h3_fasth3.api"]
