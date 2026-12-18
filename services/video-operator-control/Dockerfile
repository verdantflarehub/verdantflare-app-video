# One source tree, three operator control-plane images:
#   --build-arg CMD=video-engine-cluster-control | video-lipsync-control | h3-charswap-control
FROM golang:1.24-alpine AS build
ARG CMD=video-engine-cluster-control
WORKDIR /src
COPY go.mod go.sum ./
RUN go mod download
COPY cmd ./cmd
COPY internal ./internal
RUN CGO_ENABLED=0 go build -trimpath -ldflags="-s -w" -o /out/control ./cmd/${CMD}

FROM python:3.12-slim-bookworm AS motion-control
RUN python -m pip install --no-cache-dir av==19.0.2
COPY --from=motion-media media.py probe.py /opt/probe/h3_motion_transfer/
ENV PYTHONPATH=/opt/probe
COPY --from=build /out/control /control
EXPOSE 8080
ENTRYPOINT ["/control"]

FROM debian:bookworm-slim AS tela-control
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg ca-certificates && rm -rf /var/lib/apt/lists/*
COPY --from=build /out/control /control
EXPOSE 8080
ENTRYPOINT ["/control"]

FROM gcr.io/distroless/static AS control
COPY --from=build /out/control /control
EXPOSE 8080
ENTRYPOINT ["/control"]
