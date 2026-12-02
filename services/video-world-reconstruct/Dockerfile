FROM registry.cn-qingdao.aliyuncs.com/wod/verdantflare-app:video-minimax-h3-fasth3-v0.1.3

WORKDIR /app
COPY pyproject.toml main.py spz_encoder.py /app/
RUN pip install --no-cache-dir fastapi uvicorn pydantic plyfile timm trimesh omegaconf einops opencv-python-headless scipy huggingface-hub safetensors matplotlib imageio && \
    git clone --depth 1 https://github.com/Tencent-Hunyuan/HY-World-2.0.git /app/hyworld2_repo

ENV WORLD_RECONSTRUCT_WORKSPACE=/workspace
ENV WORLDMIRROR_REPO_ROOT=/app/hyworld2_repo
ENV WORLDMIRROR_WEIGHTS_ROOT=/models
ENV WORLDMIRROR_SUBFOLDER=HY-WorldMirror-2.0
ENV WORLD_RECONSTRUCT_PEAK_BUDGET_MIB=10240
ENV REQUIRE_STATION_LEASE=1

EXPOSE 8000
ENTRYPOINT []
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
