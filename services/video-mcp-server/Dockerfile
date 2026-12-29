FROM docker.io/library/node:22-bookworm-slim AS frontend-build
WORKDIR /frontend
COPY frontend/package.json frontend/pnpm-lock.yaml ./
RUN corepack enable && pnpm install --frozen-lockfile
COPY frontend ./
RUN pnpm run build

FROM scratch AS dashboard-dist
COPY --from=frontend-build /frontend/dist /dist

FROM docker.io/library/golang:1.25-bookworm AS muse-proxy
WORKDIR /src
ADD https://github.com/mengkzhaoyun/verdantflare-app-muse.git#b66825ba043967c4c04ea668fe5616d52e5e02d1:internal/domainproxy /src/
ENV CGO_ENABLED=0 GOWORK=off GOPROXY=off
RUN go mod init github.com/verdantflarehub/verdantflare-app-muse/internal/domainproxy && \
    go test ./... && go build -trimpath -buildvcs=false -o /muse-domain-proxy ./cmd

FROM scratch AS muse-client
ADD https://github.com/mengkzhaoyun/verdantflare-app-muse.git#b66825ba043967c4c04ea668fe5616d52e5e02d1:clients/python /client/

FROM docker.io/library/python:3.11.10-slim

ARG PYPI_INDEX_URL=https://pypi.org/simple
LABEL org.opencontainers.image.source="https://github.com/verdantflarehub/verdantflare-app-video"
LABEL org.opencontainers.image.title="VerdantFlare Video MCP Server"
LABEL org.opencontainers.image.version="0.18.46"
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml .
COPY app ./app
COPY --from=srsource / /opt/refvsr/video_sr/
COPY refvsr_worker /opt/refvsr/refvsr_worker/
COPY app/refvsr.py /opt/refvsr/refvsr.py
RUN pip install --no-cache-dir --index-url "${PYPI_INDEX_URL}" . && pip check
COPY frontend ./frontend
COPY --from=frontend-build /frontend/dist ./frontend/dist
COPY --from=muse-proxy --chmod=0555 /muse-domain-proxy /usr/local/bin/muse-domain-proxy
COPY --from=muse-client /client/muse_*.py /opt/muse-client/
ENV PYTHONPATH=/opt/muse-client
RUN python3 -B -c "from muse_notice import Notice; from muse_collection import collection_session; from muse_execution import installed_creation; from muse_installation import creation_session, collect_original, private_server, text_host, video_reader, video_input_reader, frame_selector; from app.delivery import authorize; from app.tasks import TaskStore; import muse_output, muse_studio, muse_video"
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
  CMD python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)" || exit 1
CMD ["python3", "-m", "uvicorn", "app.server:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
