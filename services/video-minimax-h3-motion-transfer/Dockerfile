# syntax=docker/dockerfile:1.7
FROM python:3.12-slim-bookworm AS tela
ADD --checksum=sha256:d5c3255e4fef20b99bc19b211fb442e3f1e275f90a060e663fc767ed1c5ab917 https://github.com/sfumato-ai/tela/releases/download/v0.5.18/tela-linux-x86_64-cu128.tar.gz /tmp/tela.tar.gz
RUN mkdir /opt/tela && tar -xzf /tmp/tela.tar.gz -C /opt/tela && test -x /opt/tela/bin/tela

FROM python:3.12-slim-bookworm AS worker
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg tini libgomp1 && rm -rf /var/lib/apt/lists/*
COPY --from=tela /opt/tela /opt/tela
WORKDIR /opt/motion
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt
COPY src/ ./src/
COPY --from=lease-fence fence.py ./src/h3_character_swap/fence.py
ENV PATH="/opt/tela/bin:$PATH" PYTHONPATH=/opt/motion/src \
    VIDEO_GPU_GRANT_POLICY=enforce VIDEO_ARTIFACT_ROOT=/data/projects/video \
    MOTION_MODEL_ROOT=/models/MiniMax-H3/motion-transfer/hmt-14s-v2 MOTION_TASK_ROOT=/data/projects/motion-transfer/tasks \
    MOTION_CHECKPOINT=minimax_h3_hybrid_fl2va_ref2va_b25-49-int8.safetensors MOTION_LORA=pika_h3_flex_ref2va_v1_bf16.safetensors
EXPOSE 8000
ENTRYPOINT ["tini", "-g", "--", "python", "-m", "h3_motion_transfer"]
